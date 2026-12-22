"""Small-strain 3D Chaboche plasticity (Simcoon EPCHA) in pure Warp FP64."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp

from ._typing import kernel
from ._validation import checked_field

Float64 = wp.float64
_RETURN_ITERATIONS = wp.constant(100)
VoigtVector = wp.types.vector(6, Float64)
VoigtMatrix = wp.types.matrix((6, 6), Float64)

if TYPE_CHECKING:
    Array1D = Array2D = Array3D = Any
else:
    Array1D = wp.array[Float64]
    Array2D = wp.array2d[Float64]
    Array3D = wp.array3d[Float64]


@wp.func
def _epcha_primal(
    young_modulus: Float64,
    poisson_ratio: Float64,
    yield_stress: Float64,
    sat_stress: Float64,
    sat_rate: Float64,
    kin_mod_1: Float64,
    recovery_1: Float64,
    kin_mod_2: Float64,
    recovery_2: Float64,
    strain_old: VoigtVector,
    delta_strain: VoigtVector,
    eqp_old: Float64,
    plastic_old: VoigtVector,
    backstrain_1_old: VoigtVector,
    backstrain_2_old: VoigtVector,
):
    r"""Return the Chaboche trial state with two backstresses.

    Let :math:`p` (``eqp``) denote accumulated equivalent plastic strain.
    For backstrains :math:`\alpha_i` and backstresses :math:`X_i=2C_i\alpha_i/3`,
    the yield function and the backstrain update are

    .. math::

        s = \mathrm{dev}(\sigma-X_1-X_2), \quad q=\sqrt{3s:s/2},
        \qquad f=q-\sigma_y-Q(1-e^{-bp}),

        \delta\alpha_i=\delta p\,(3s/(2q)-\gamma_i\alpha_i).

    Here :math:`Q,b` govern saturation and :math:`C_i,\gamma_i` govern
    kinematic hardening and recovery. The Fischer-Burmeister residual
    :math:`\sqrt{f^2+z^2}+f-z` uses :math:`z=D\Delta p`, with :math:`D` the
    local plastic modulus. Strain vectors store engineering shear.
    """
    shear = young_modulus / (Float64(2.0) * (Float64(1.0) + poisson_ratio))
    lame_lambda = (
        Float64(2.0)
        * shear
        * poisson_ratio
        / (Float64(1.0) - Float64(2.0) * poisson_ratio)
    )
    eqp = eqp_old
    plastic_strain = plastic_old
    backstrain_1 = backstrain_1_old
    backstrain_2 = backstrain_2_old
    delta_p = Float64(0.0)
    denominator = Float64(0.0)
    success = wp.int32(1)  # Mutable loop flag in Warp codegen.
    direction = VoigtVector(Float64(0.0))
    stress = VoigtVector(Float64(0.0))

    for iteration in range(_RETURN_ITERATIONS):
        elastic_trace = (
            (strain_old[0] + delta_strain[0] - plastic_strain[0])
            + (strain_old[1] + delta_strain[1] - plastic_strain[1])
            + (strain_old[2] + delta_strain[2] - plastic_strain[2])
        )
        mean_stress = Float64(0.0)
        for k in range(6):
            shear_weight = Float64(1.0) if k < 3 else Float64(0.5)
            sigma_k = Float64(2.0) * shear * shear_weight * (
                strain_old[k] + delta_strain[k] - plastic_strain[k]
            ) + (lame_lambda * elastic_trace if k < 3 else Float64(0.0))
            stress[k] = sigma_k
            shifted_stress = sigma_k - (Float64(2.0) / Float64(3.0)) * shear_weight * (
                kin_mod_1 * backstrain_1[k] + kin_mod_2 * backstrain_2[k]
            )
            direction[k] = shifted_stress
            if k < 3:
                mean_stress += shifted_stress / Float64(3.0)
        norm_squared = Float64(0.0)
        for k in range(6):
            component = direction[k] - (mean_stress if k < 3 else Float64(0.0))
            direction[k] = component
            norm_squared += (
                component * component * (Float64(1.0) if k < 3 else Float64(2.0))
            )
        mises = wp.sqrt(Float64(1.5) * norm_squared)
        decay = wp.exp(-sat_rate * eqp)
        yield_value = mises - yield_stress - sat_stress * (Float64(1.0) - decay)
        if delta_p == Float64(0.0) and yield_value <= Float64(0.0):
            break
        if not (mises > Float64(0.0)):
            success = 0
            break
        denominator = Float64(3.0) * shear + sat_stress * sat_rate * decay
        for k in range(6):
            shear_weight = Float64(1.0) if k < 3 else Float64(0.5)
            component = direction[k] * (Float64(1.5) / (shear_weight * mises))
            direction[k] = component
            denominator += (
                (Float64(2.0) / Float64(3.0))
                * kin_mod_1
                * component
                * shear_weight
                * (component - recovery_1 * backstrain_1[k])
            )
            denominator += (
                (Float64(2.0) / Float64(3.0))
                * kin_mod_2
                * component
                * shear_weight
                * (component - recovery_2 * backstrain_2[k])
            )
        scaled_dp = delta_p * denominator
        residual_norm = wp.sqrt(yield_value * yield_value + scaled_dp * scaled_dp)
        if residual_norm == Float64(0.0):
            break
        residual = residual_norm + yield_value - scaled_dp
        correction = residual / (
            denominator * (Float64(2.0) + (yield_value - scaled_dp) / residual_norm)
        )
        delta_p += correction
        eqp += correction
        for k in range(6):
            component = direction[k]
            plastic_strain[k] = plastic_strain[k] + correction * component
            backstrain_1[k] = backstrain_1[k] + correction * (
                component - recovery_1 * backstrain_1[k]
            )
            backstrain_2[k] = backstrain_2[k] + correction * (
                component - recovery_2 * backstrain_2[k]
            )
        if wp.abs(residual) < Float64(1e-9) * yield_stress:
            break
        if iteration == _RETURN_ITERATIONS - 1:
            success = 0

    elastic_trace = (
        (strain_old[0] + delta_strain[0] - plastic_strain[0])
        + (strain_old[1] + delta_strain[1] - plastic_strain[1])
        + (strain_old[2] + delta_strain[2] - plastic_strain[2])
    )
    for k in range(6):
        stress[k] = (Float64(2.0) * shear if k < 3 else shear) * (
            strain_old[k] + delta_strain[k] - plastic_strain[k]
        ) + (lame_lambda * elastic_trace if k < 3 else Float64(0.0))
    return (
        success,
        eqp,
        plastic_strain,
        backstrain_1,
        backstrain_2,
        stress,
        delta_p,
        denominator,
        direction,
    )


@wp.func
def _epcha_dual_col(
    young_modulus: Float64,
    poisson_ratio: Float64,
    yield_stress: Float64,
    sat_stress: Float64,
    sat_rate: Float64,
    kin_mod_1: Float64,
    recovery_1: Float64,
    kin_mod_2: Float64,
    recovery_2: Float64,
    strain_old: VoigtVector,
    delta_strain: VoigtVector,
    eqp_old: Float64,
    plastic_old: VoigtVector,
    backstrain_1_old: VoigtVector,
    backstrain_2_old: VoigtVector,
    col: int,
):
    r"""Differentiate the same cutting-plane iterations for column ``col``.

    Seed engineering strain component :math:`j` with a unit perturbation.
    Each ``d_`` variable tracks that directional derivative. For a correction
    :math:`c=r/a` we propagate :math:`\partial_j c=(\partial_j r-c\,\partial_j a)/a`.
    """
    shear = young_modulus / (Float64(2.0) * (Float64(1.0) + poisson_ratio))
    lame_lambda = (
        Float64(2.0)
        * shear
        * poisson_ratio
        / (Float64(1.0) - Float64(2.0) * poisson_ratio)
    )
    seed = VoigtVector(Float64(0.0))
    seed[col] = Float64(1.0)

    eqp = eqp_old
    d_eqp = Float64(0.0)
    plastic_strain = plastic_old
    d_plastic_strain = VoigtVector(Float64(0.0))
    backstrain_1 = backstrain_1_old
    d_backstrain_1 = VoigtVector(Float64(0.0))
    backstrain_2 = backstrain_2_old
    d_backstrain_2 = VoigtVector(Float64(0.0))
    delta_p = Float64(0.0)
    d_delta_p = Float64(0.0)
    direction = VoigtVector(Float64(0.0))
    d_direction = VoigtVector(Float64(0.0))
    success = wp.int32(1)  # Mutable loop flag in Warp codegen.

    for iteration in range(_RETURN_ITERATIONS):
        elastic_trace = (
            (strain_old[0] + delta_strain[0] - plastic_strain[0])
            + (strain_old[1] + delta_strain[1] - plastic_strain[1])
            + (strain_old[2] + delta_strain[2] - plastic_strain[2])
        )
        d_elastic_trace = (
            (seed[0] - d_plastic_strain[0])
            + (seed[1] - d_plastic_strain[1])
            + (seed[2] - d_plastic_strain[2])
        )
        mean_stress = Float64(0.0)
        d_mean_stress = Float64(0.0)
        for k in range(6):
            shear_weight = Float64(1.0) if k < 3 else Float64(0.5)
            sigma_k = Float64(2.0) * shear * shear_weight * (
                strain_old[k] + delta_strain[k] - plastic_strain[k]
            ) + (lame_lambda * elastic_trace if k < 3 else Float64(0.0))
            d_sigma_k = Float64(2.0) * shear * shear_weight * (
                seed[k] - d_plastic_strain[k]
            ) + (lame_lambda * d_elastic_trace if k < 3 else Float64(0.0))
            component = sigma_k - (Float64(2.0) / Float64(3.0)) * shear_weight * (
                kin_mod_1 * backstrain_1[k] + kin_mod_2 * backstrain_2[k]
            )
            d_component = d_sigma_k - (Float64(2.0) / Float64(3.0)) * shear_weight * (
                kin_mod_1 * d_backstrain_1[k] + kin_mod_2 * d_backstrain_2[k]
            )
            direction[k] = component
            d_direction[k] = d_component
            if k < 3:
                mean_stress += component / Float64(3.0)
                d_mean_stress += d_component / Float64(3.0)
        norm_squared = Float64(0.0)
        d_norm_squared = Float64(0.0)
        for k in range(6):
            component = direction[k] - (mean_stress if k < 3 else Float64(0.0))
            d_component = d_direction[k] - (d_mean_stress if k < 3 else Float64(0.0))
            direction[k] = component
            d_direction[k] = d_component
            norm_weight = Float64(1.0) if k < 3 else Float64(2.0)
            norm_squared += component * component * norm_weight
            d_norm_squared += Float64(2.0) * component * d_component * norm_weight
        mises = wp.sqrt(Float64(1.5) * norm_squared)
        d_mises = (
            (Float64(1.5) * d_norm_squared) / (Float64(2.0) * mises)
            if mises > Float64(0.0)
            else Float64(0.0)
        )
        decay = wp.exp(-sat_rate * eqp)
        d_decay = decay * (-sat_rate * d_eqp)
        yield_value = mises - yield_stress - sat_stress * (Float64(1.0) - decay)
        d_yield_value = d_mises + sat_stress * d_decay
        if delta_p == Float64(0.0) and yield_value <= Float64(0.0):
            break
        if not (mises > Float64(0.0)):
            success = 0
            break
        denominator = Float64(3.0) * shear + sat_stress * sat_rate * decay
        d_denominator = sat_stress * sat_rate * d_decay
        for k in range(6):
            shear_weight = Float64(1.0) if k < 3 else Float64(0.5)
            # Normalize the flow direction and differentiate the same quotient.
            c_scale = Float64(1.5) / shear_weight
            component = direction[k] * c_scale / mises
            d_component = (d_direction[k] * c_scale - component * d_mises) / mises
            direction[k] = component
            d_direction[k] = d_component
            term_1 = component - recovery_1 * backstrain_1[k]
            d_term_1 = d_component - recovery_1 * d_backstrain_1[k]
            denominator += (
                (Float64(2.0) / Float64(3.0))
                * kin_mod_1
                * shear_weight
                * component
                * term_1
            )
            d_denominator += (
                (Float64(2.0) / Float64(3.0))
                * kin_mod_1
                * shear_weight
                * (d_component * term_1 + component * d_term_1)
            )
            term_2 = component - recovery_2 * backstrain_2[k]
            d_term_2 = d_component - recovery_2 * d_backstrain_2[k]
            denominator += (
                (Float64(2.0) / Float64(3.0))
                * kin_mod_2
                * shear_weight
                * component
                * term_2
            )
            d_denominator += (
                (Float64(2.0) / Float64(3.0))
                * kin_mod_2
                * shear_weight
                * (d_component * term_2 + component * d_term_2)
            )
        scaled_dp = delta_p * denominator
        d_scaled_dp = d_delta_p * denominator + delta_p * d_denominator
        residual_sq = yield_value * yield_value + scaled_dp * scaled_dp
        residual_norm = wp.sqrt(residual_sq)
        if residual_norm == Float64(0.0):
            break
        d_residual_norm = (
            yield_value * d_yield_value + scaled_dp * d_scaled_dp
        ) / residual_norm
        residual = residual_norm + yield_value - scaled_dp
        d_residual = d_residual_norm + d_yield_value - d_scaled_dp
        # Differentiate the denominator using the normalized yield residual.
        ratio = (yield_value - scaled_dp) / residual_norm
        d_ratio = (
            (d_yield_value - d_scaled_dp) - ratio * d_residual_norm
        ) / residual_norm
        divisor = denominator * (Float64(2.0) + ratio)
        d_divisor = d_denominator * (Float64(2.0) + ratio) + denominator * d_ratio
        correction = residual / divisor
        d_correction = (d_residual - correction * d_divisor) / divisor
        delta_p += correction
        d_delta_p += d_correction
        eqp += correction
        d_eqp += d_correction
        for k in range(6):
            component = direction[k]
            d_component = d_direction[k]
            plastic_strain[k] = plastic_strain[k] + correction * component
            d_plastic_strain[k] = d_plastic_strain[k] + (
                d_correction * component + correction * d_component
            )
            term_1 = component - recovery_1 * backstrain_1[k]
            d_term_1 = d_component - recovery_1 * d_backstrain_1[k]
            backstrain_1[k] = backstrain_1[k] + correction * term_1
            d_backstrain_1[k] = d_backstrain_1[k] + (
                d_correction * term_1 + correction * d_term_1
            )
            term_2 = component - recovery_2 * backstrain_2[k]
            d_term_2 = d_component - recovery_2 * d_backstrain_2[k]
            backstrain_2[k] = backstrain_2[k] + correction * term_2
            d_backstrain_2[k] = d_backstrain_2[k] + (
                d_correction * term_2 + correction * d_term_2
            )
        if wp.abs(residual) < Float64(1e-9) * yield_stress:
            break
        if iteration == _RETURN_ITERATIONS - 1:
            success = 0

    d_elastic_trace = (
        (seed[0] - d_plastic_strain[0])
        + (seed[1] - d_plastic_strain[1])
        + (seed[2] - d_plastic_strain[2])
    )
    ds_col = VoigtVector(Float64(0.0))
    for k in range(6):
        ds_col[k] = (Float64(2.0) * shear if k < 3 else shear) * (
            seed[k] - d_plastic_strain[k]
        ) + (lame_lambda * d_elastic_trace if k < 3 else Float64(0.0))
    return success, ds_col


@wp.func
def epcha_consistent_tangent(
    young_modulus: Float64,
    poisson_ratio: Float64,
    yield_stress: Float64,
    saturation_stress: Float64,
    saturation_rate: Float64,
    kinematic_modulus_1: Float64,
    recovery_rate_1: Float64,
    kinematic_modulus_2: Float64,
    recovery_rate_2: Float64,
    previous_strain: VoigtVector,
    strain_increment: VoigtVector,
    previous_equivalent_strain: Float64,
    previous_plastic_strain: VoigtVector,
    previous_backstrain_1: VoigtVector,
    previous_backstrain_2: VoigtVector,
    plastic_increment: Float64,
    symmetrize: int,
):
    r"""Return the success flag and the algorithmic tangent.

    Column :math:`j` is :math:`\partial\sigma_{n+1}/\partial\varepsilon_j`
    at fixed committed history. Elastic steps use the isotropic stiffness.
    With ``symmetrize`` the result is :math:`(C+C^\mathsf{T})/2`.
    """
    shear = young_modulus / (Float64(2.0) * (Float64(1.0) + poisson_ratio))
    lame_lambda = (
        Float64(2.0)
        * shear
        * poisson_ratio
        / (Float64(1.0) - Float64(2.0) * poisson_ratio)
    )
    tangent = VoigtMatrix(Float64(0.0))
    if plastic_increment <= Float64(0.0):
        for k in range(6):
            for tensor_column in range(6):
                entry = (
                    lame_lambda if (k < 3 and tensor_column < 3) else Float64(0.0)
                ) + (
                    (Float64(2.0) * shear if k < 3 else shear)
                    if k == tensor_column
                    else Float64(0.0)
                )
                tangent[k, tensor_column] = entry
        return 1, tangent

    success = wp.int32(1)  # Mutable loop flag in Warp codegen.
    for col in range(6):
        column_ok, stress_derivative = _epcha_dual_col(
            young_modulus,
            poisson_ratio,
            yield_stress,
            saturation_stress,
            saturation_rate,
            kinematic_modulus_1,
            recovery_rate_1,
            kinematic_modulus_2,
            recovery_rate_2,
            previous_strain,
            strain_increment,
            previous_equivalent_strain,
            previous_plastic_strain,
            previous_backstrain_1,
            previous_backstrain_2,
            col,
        )
        if column_ok == 0:
            success = 0
        for row in range(6):
            tangent[row, col] = stress_derivative[row]

    if symmetrize != 0:
        for i in range(6):
            for j in range(i):
                average = Float64(0.5) * (tangent[i, j] + tangent[j, i])
                tangent[i, j] = average
                tangent[j, i] = average
    return success, tangent


@wp.func
def epcha_work_increments(
    saturation_stress: Float64,
    saturation_rate: Float64,
    kinematic_modulus_1: Float64,
    kinematic_modulus_2: Float64,
    strain_increment: VoigtVector,
    previous_stress: VoigtVector,
    stress: VoigtVector,
    previous_equivalent_strain: Float64,
    equivalent_strain: Float64,
    previous_plastic_strain: VoigtVector,
    plastic_strain: VoigtVector,
    previous_backstrain_1: VoigtVector,
    backstrain_1: VoigtVector,
    previous_backstrain_2: VoigtVector,
    backstrain_2: VoigtVector,
):
    """Return (dw_total, dw_elastic, dw_stored, dw_dissipated)."""
    total_work = Float64(0.0)
    plastic = Float64(0.0)
    stored = Float64(0.0)
    for k in range(6):
        shear_weight = Float64(1.0) if k < 3 else Float64(0.5)
        average_stress = Float64(0.5) * (previous_stress[k] + stress[k])
        total_work += average_stress * strain_increment[k]
        plastic += average_stress * (plastic_strain[k] - previous_plastic_strain[k])
        stored += (kinematic_modulus_1 * shear_weight / Float64(3.0)) * (
            backstrain_1[k] * backstrain_1[k]
            - previous_backstrain_1[k] * previous_backstrain_1[k]
        )
        stored += (kinematic_modulus_2 * shear_weight / Float64(3.0)) * (
            backstrain_2[k] * backstrain_2[k]
            - previous_backstrain_2[k] * previous_backstrain_2[k]
        )
    delta_p = equivalent_strain - previous_equivalent_strain
    isotropic_work = (
        Float64(0.5)
        * saturation_stress
        * (
            Float64(2.0)
            - wp.exp(-saturation_rate * previous_equivalent_strain)
            - wp.exp(-saturation_rate * equivalent_strain)
        )
        * delta_p
    )
    return (
        total_work,
        total_work - plastic + stored,
        isotropic_work,
        plastic - stored - isotropic_work,
    )


@kernel
def _epcha_batch_kernel(
    props: Array1D,
    strain_old: Array2D,
    delta_strain: Array2D,
    previous_stress: Array2D,
    previous_state: Array2D,
    previous_work: Array2D,
    stress: Array2D,
    state: Array2D,
    work: Array2D,
    tangents: Array3D,
    symmetrize: int,
    failure_flag: wp.array[wp.int32],
) -> None:
    point = wp.tid()
    initial_strain = VoigtVector(
        strain_old[0, point],
        strain_old[1, point],
        strain_old[2, point],
        strain_old[3, point],
        strain_old[4, point],
        strain_old[5, point],
    )
    increment = VoigtVector(
        delta_strain[0, point],
        delta_strain[1, point],
        delta_strain[2, point],
        delta_strain[3, point],
        delta_strain[4, point],
        delta_strain[5, point],
    )
    initial_stress = VoigtVector(
        previous_stress[0, point],
        previous_stress[1, point],
        previous_stress[2, point],
        previous_stress[3, point],
        previous_stress[4, point],
        previous_stress[5, point],
    )
    plastic_old = VoigtVector(
        previous_state[2, point],
        previous_state[3, point],
        previous_state[4, point],
        previous_state[5, point],
        previous_state[6, point],
        previous_state[7, point],
    )
    backstrain_1_old = VoigtVector(
        previous_state[8, point],
        previous_state[9, point],
        previous_state[10, point],
        previous_state[11, point],
        previous_state[12, point],
        previous_state[13, point],
    )
    backstrain_2_old = VoigtVector(
        previous_state[14, point],
        previous_state[15, point],
        previous_state[16, point],
        previous_state[17, point],
        previous_state[18, point],
        previous_state[19, point],
    )
    eqp_old = previous_state[1, point]
    (
        success,
        eqp,
        plastic_strain,
        backstrain_1,
        backstrain_2,
        s_out,
        delta_p,
        _den,
        _n,
    ) = _epcha_primal(
        props[0],
        props[1],
        props[3],
        props[4],
        props[5],
        props[6],
        props[7],
        props[8],
        props[9],
        initial_strain,
        increment,
        eqp_old,
        plastic_old,
        backstrain_1_old,
        backstrain_2_old,
    )
    if success == 0:
        wp.atomic_max(failure_flag, 0, 1)  # ty: ignore[invalid-argument-type]
        return
    tangent_ok, point_tangent = epcha_consistent_tangent(
        props[0],
        props[1],
        props[3],
        props[4],
        props[5],
        props[6],
        props[7],
        props[8],
        props[9],
        initial_strain,
        increment,
        eqp_old,
        plastic_old,
        backstrain_1_old,
        backstrain_2_old,
        delta_p,
        symmetrize,
    )
    if tangent_ok == 0:
        wp.atomic_max(failure_flag, 0, 1)  # ty: ignore[invalid-argument-type]
        return
    total_work, elastic_work, stored_work, dissipation = epcha_work_increments(
        props[4],
        props[5],
        props[6],
        props[8],
        increment,
        initial_stress,
        s_out,
        eqp_old,
        eqp,
        plastic_old,
        plastic_strain,
        backstrain_1_old,
        backstrain_1,
        backstrain_2_old,
        backstrain_2,
    )
    state[0, point] = previous_state[0, point]
    state[1, point] = eqp
    for k in range(6):
        stress[k, point] = s_out[k]
        state[2 + k, point] = plastic_strain[k]
        state[8 + k, point] = backstrain_1[k]
        state[14 + k, point] = backstrain_2[k]
    for k in range(20, 33):
        state[k, point] = previous_state[k, point]
    work[0, point] = previous_work[0, point] + total_work
    work[1, point] = previous_work[1, point] + elastic_work
    work[2, point] = previous_work[2, point] + stored_work
    work[3, point] = previous_work[3, point] + dissipation
    for i in range(6):
        for j in range(6):
            tangents[i, j, point] = point_tangent[i, j]


def epcha_trial(
    props: np.ndarray,
    strain_old: np.ndarray,
    dstrain: np.ndarray,
    stress_old: np.ndarray,
    state_old: np.ndarray,
    work_old: np.ndarray,
    *,
    symmetrize: bool = False,
    device: str = "cuda:0",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r"""Return trial stress, state, work and tangent for a batch of EPCHA points.

    Each column is one point in Voigt order :math:`xx,yy,zz,xy,xz,yz`.
    Shear strains use :math:`\gamma_{ij}=2\varepsilon_{ij}`. Shear stresses
    have no factor of two. The trial uses the supplied strain increment and
    leaves the input history unchanged. Set ``symmetrize`` only for solvers
    that need a symmetric approximation to the consistent tangent.
    """
    parameters = checked_field("props", props, (10,))
    if not np.isfinite(parameters).all() or parameters[2] != 0.0:
        msg = "EPCHA requires 10 isothermal properties with alpha == 0"
        raise ValueError(msg)
    strain_shape = np.shape(strain_old)
    point_count = strain_shape[-1] if strain_shape else 0
    strain_old = checked_field("strain_old", strain_old, (6, point_count))
    dstrain = checked_field("dstrain", dstrain, (6, point_count))
    stress_old = checked_field("stress_old", stress_old, (6, point_count))
    state_old = checked_field("state_old", state_old, (33, point_count))
    work_old = checked_field("work_old", work_old, (4, point_count))
    d_props = wp.array(parameters, dtype=Float64, device=device)
    strain_old_dev = wp.array(strain_old, dtype=Float64, device=device)
    delta_strain_dev = wp.array(dstrain, dtype=Float64, device=device)
    stress_old_dev = wp.array(stress_old, dtype=Float64, device=device)
    state_old_dev = wp.array(state_old, dtype=Float64, device=device)
    work_old_dev = wp.array(work_old, dtype=Float64, device=device)
    stress_dev = wp.empty((6, point_count), dtype=Float64, device=device)
    state_dev = wp.empty((33, point_count), dtype=Float64, device=device)
    work_dev = wp.empty((4, point_count), dtype=Float64, device=device)
    tangent_dev = wp.empty((6, 6, point_count), dtype=Float64, device=device)
    failure_flag = wp.zeros(1, dtype=wp.int32, device=device)
    wp.launch(
        _epcha_batch_kernel,
        point_count,
        inputs=[
            d_props,
            strain_old_dev,
            delta_strain_dev,
            stress_old_dev,
            state_old_dev,
            work_old_dev,
            stress_dev,
            state_dev,
            work_dev,
            tangent_dev,
            int(symmetrize),
            failure_flag,
        ],
        device=device,
    )
    if int(failure_flag.numpy()[0]):
        msg = "EPCHA return map failed to converge"
        raise RuntimeError(msg)
    return (
        stress_dev.numpy(),
        state_dev.numpy(),
        work_dev.numpy(),
        tangent_dev.numpy(),
    )


# Preserve imports used by existing custom kernels.
vec6d = VoigtVector
mat66d = VoigtMatrix
