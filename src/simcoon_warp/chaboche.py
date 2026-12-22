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
):
    """Cutting-plane Fischer-Burmeister return map matching Simcoon EPCHA."""
    shear_modulus = young_modulus / (Float64(2.0) * (Float64(1.0) + poisson_ratio))
    lame_lambda = (
        Float64(2.0)
        * shear_modulus
        * poisson_ratio
        / (Float64(1.0) - Float64(2.0) * poisson_ratio)
    )
    equivalent_strain = previous_equivalent_strain
    plastic_strain = previous_plastic_strain
    backstrain_1 = previous_backstrain_1
    backstrain_2 = previous_backstrain_2
    plastic_increment = Float64(0.0)
    denominator = Float64(0.0)
    success = wp.int32(1)  # Mutable loop flag in Warp codegen.
    direction = VoigtVector(Float64(0.0))
    stress = VoigtVector(Float64(0.0))

    for iteration in range(_RETURN_ITERATIONS):
        elastic_trace = (
            (previous_strain[0] + strain_increment[0] - plastic_strain[0])
            + (previous_strain[1] + strain_increment[1] - plastic_strain[1])
            + (previous_strain[2] + strain_increment[2] - plastic_strain[2])
        )
        mean_stress = Float64(0.0)
        for k in range(6):
            shear_weight = Float64(1.0) if k < 3 else Float64(0.5)
            stress_component = Float64(2.0) * shear_modulus * shear_weight * (
                previous_strain[k] + strain_increment[k] - plastic_strain[k]
            ) + (lame_lambda * elastic_trace if k < 3 else Float64(0.0))
            stress[k] = stress_component
            shifted_stress = stress_component - (
                Float64(2.0) / Float64(3.0)
            ) * shear_weight * (
                kinematic_modulus_1 * backstrain_1[k]
                + kinematic_modulus_2 * backstrain_2[k]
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
        equivalent_stress = wp.sqrt(Float64(1.5) * norm_squared)
        exp_val = wp.exp(-saturation_rate * equivalent_strain)
        yield_function = (
            equivalent_stress
            - yield_stress
            - saturation_stress * (Float64(1.0) - exp_val)
        )
        if plastic_increment == Float64(0.0) and yield_function <= Float64(0.0):
            break
        if not (equivalent_stress > Float64(0.0)):
            success = 0
            break
        denominator = (
            Float64(3.0) * shear_modulus + saturation_stress * saturation_rate * exp_val
        )
        for k in range(6):
            shear_weight = Float64(1.0) if k < 3 else Float64(0.5)
            component = direction[k] * (
                Float64(1.5) / (shear_weight * equivalent_stress)
            )
            direction[k] = component
            denominator += (
                (Float64(2.0) / Float64(3.0))
                * kinematic_modulus_1
                * component
                * shear_weight
                * (component - recovery_rate_1 * backstrain_1[k])
            )
            denominator += (
                (Float64(2.0) / Float64(3.0))
                * kinematic_modulus_2
                * component
                * shear_weight
                * (component - recovery_rate_2 * backstrain_2[k])
            )
        scaled_increment = plastic_increment * denominator
        residual_norm = wp.sqrt(
            yield_function * yield_function + scaled_increment * scaled_increment
        )
        if residual_norm == Float64(0.0):
            break
        residual = residual_norm + yield_function - scaled_increment
        correction = residual / (
            denominator
            * (Float64(2.0) + (yield_function - scaled_increment) / residual_norm)
        )
        plastic_increment += correction
        equivalent_strain += correction
        for k in range(6):
            component = direction[k]
            plastic_strain[k] = plastic_strain[k] + correction * component
            backstrain_1[k] = backstrain_1[k] + correction * (
                component - recovery_rate_1 * backstrain_1[k]
            )
            backstrain_2[k] = backstrain_2[k] + correction * (
                component - recovery_rate_2 * backstrain_2[k]
            )
        if wp.abs(residual) < Float64(1e-9) * yield_stress:
            break
        if iteration == _RETURN_ITERATIONS - 1:
            success = 0

    elastic_trace = (
        (previous_strain[0] + strain_increment[0] - plastic_strain[0])
        + (previous_strain[1] + strain_increment[1] - plastic_strain[1])
        + (previous_strain[2] + strain_increment[2] - plastic_strain[2])
    )
    for k in range(6):
        stress[k] = (Float64(2.0) * shear_modulus if k < 3 else shear_modulus) * (
            previous_strain[k] + strain_increment[k] - plastic_strain[k]
        ) + (lame_lambda * elastic_trace if k < 3 else Float64(0.0))
    return (
        success,
        equivalent_strain,
        plastic_strain,
        backstrain_1,
        backstrain_2,
        stress,
        plastic_increment,
        denominator,
        direction,
    )


@wp.func
def _epcha_dual_col(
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
    col: int,
):
    """Differentiate the return map with respect to one strain component.

    Each d_ variable tracks the derivative of the matching state or residual
    with respect to the engineering strain in column col.
    """
    shear_modulus = young_modulus / (Float64(2.0) * (Float64(1.0) + poisson_ratio))
    lame_lambda = (
        Float64(2.0)
        * shear_modulus
        * poisson_ratio
        / (Float64(1.0) - Float64(2.0) * poisson_ratio)
    )
    strain_seed = VoigtVector(Float64(0.0))
    strain_seed[col] = Float64(1.0)

    equivalent_strain = previous_equivalent_strain
    d_equivalent_strain = Float64(0.0)
    plastic_strain = previous_plastic_strain
    d_plastic_strain = VoigtVector(Float64(0.0))
    backstrain_1 = previous_backstrain_1
    d_backstrain_1 = VoigtVector(Float64(0.0))
    backstrain_2 = previous_backstrain_2
    d_backstrain_2 = VoigtVector(Float64(0.0))
    plastic_increment = Float64(0.0)
    d_plastic_increment = Float64(0.0)
    direction = VoigtVector(Float64(0.0))
    d_direction = VoigtVector(Float64(0.0))
    success = wp.int32(1)  # Mutable loop flag in Warp codegen.

    for iteration in range(_RETURN_ITERATIONS):
        elastic_trace = (
            (previous_strain[0] + strain_increment[0] - plastic_strain[0])
            + (previous_strain[1] + strain_increment[1] - plastic_strain[1])
            + (previous_strain[2] + strain_increment[2] - plastic_strain[2])
        )
        d_elastic_trace = (
            (strain_seed[0] - d_plastic_strain[0])
            + (strain_seed[1] - d_plastic_strain[1])
            + (strain_seed[2] - d_plastic_strain[2])
        )
        mean_stress = Float64(0.0)
        d_mean_stress = Float64(0.0)
        for k in range(6):
            shear_weight = Float64(1.0) if k < 3 else Float64(0.5)
            stress_component = Float64(2.0) * shear_modulus * shear_weight * (
                previous_strain[k] + strain_increment[k] - plastic_strain[k]
            ) + (lame_lambda * elastic_trace if k < 3 else Float64(0.0))
            d_stress_component = Float64(2.0) * shear_modulus * shear_weight * (
                strain_seed[k] - d_plastic_strain[k]
            ) + (lame_lambda * d_elastic_trace if k < 3 else Float64(0.0))
            component = stress_component - (
                Float64(2.0) / Float64(3.0)
            ) * shear_weight * (
                kinematic_modulus_1 * backstrain_1[k]
                + kinematic_modulus_2 * backstrain_2[k]
            )
            d_component = d_stress_component - (
                Float64(2.0) / Float64(3.0)
            ) * shear_weight * (
                kinematic_modulus_1 * d_backstrain_1[k]
                + kinematic_modulus_2 * d_backstrain_2[k]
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
        equivalent_stress = wp.sqrt(Float64(1.5) * norm_squared)
        d_equivalent_stress = (
            (Float64(1.5) * d_norm_squared) / (Float64(2.0) * equivalent_stress)
            if equivalent_stress > Float64(0.0)
            else Float64(0.0)
        )
        decay = wp.exp(-saturation_rate * equivalent_strain)
        d_decay = decay * (-saturation_rate * d_equivalent_strain)
        yield_function = (
            equivalent_stress
            - yield_stress
            - saturation_stress * (Float64(1.0) - decay)
        )
        d_yield_function = d_equivalent_stress + saturation_stress * d_decay
        if plastic_increment == Float64(0.0) and yield_function <= Float64(0.0):
            break
        if not (equivalent_stress > Float64(0.0)):
            success = 0
            break
        denominator = (
            Float64(3.0) * shear_modulus + saturation_stress * saturation_rate * decay
        )
        d_denominator = saturation_stress * saturation_rate * d_decay
        for k in range(6):
            shear_weight = Float64(1.0) if k < 3 else Float64(0.5)
            # Normalize the flow direction and differentiate the same quotient.
            c_scale = Float64(1.5) / shear_weight
            component = direction[k] * c_scale / equivalent_stress
            d_component = (
                d_direction[k] * c_scale - component * d_equivalent_stress
            ) / equivalent_stress
            direction[k] = component
            d_direction[k] = d_component
            term_1 = component - recovery_rate_1 * backstrain_1[k]
            d_term_1 = d_component - recovery_rate_1 * d_backstrain_1[k]
            denominator += (
                (Float64(2.0) / Float64(3.0))
                * kinematic_modulus_1
                * shear_weight
                * component
                * term_1
            )
            d_denominator += (
                (Float64(2.0) / Float64(3.0))
                * kinematic_modulus_1
                * shear_weight
                * (d_component * term_1 + component * d_term_1)
            )
            term_2 = component - recovery_rate_2 * backstrain_2[k]
            d_term_2 = d_component - recovery_rate_2 * d_backstrain_2[k]
            denominator += (
                (Float64(2.0) / Float64(3.0))
                * kinematic_modulus_2
                * shear_weight
                * component
                * term_2
            )
            d_denominator += (
                (Float64(2.0) / Float64(3.0))
                * kinematic_modulus_2
                * shear_weight
                * (d_component * term_2 + component * d_term_2)
            )
        scaled_increment = plastic_increment * denominator
        d_scaled_increment = (
            d_plastic_increment * denominator + plastic_increment * d_denominator
        )
        residual_squared = (
            yield_function * yield_function + scaled_increment * scaled_increment
        )
        residual_norm = wp.sqrt(residual_squared)
        if residual_norm == Float64(0.0):
            break
        d_residual_norm = (
            yield_function * d_yield_function + scaled_increment * d_scaled_increment
        ) / residual_norm
        residual = residual_norm + yield_function - scaled_increment
        d_residual = d_residual_norm + d_yield_function - d_scaled_increment
        # Differentiate the denominator using the normalized yield residual.
        qv_pz = (yield_function - scaled_increment) / residual_norm
        qd_pz = (
            (d_yield_function - d_scaled_increment) - qv_pz * d_residual_norm
        ) / residual_norm
        dv_tot = denominator * (Float64(2.0) + qv_pz)
        dd_tot = d_denominator * (Float64(2.0) + qv_pz) + denominator * qd_pz
        correction = residual / dv_tot
        d_correction = (d_residual - correction * dd_tot) / dv_tot
        plastic_increment += correction
        d_plastic_increment += d_correction
        equivalent_strain += correction
        d_equivalent_strain += d_correction
        for k in range(6):
            component = direction[k]
            d_component = d_direction[k]
            plastic_strain[k] = plastic_strain[k] + correction * component
            d_plastic_strain[k] = d_plastic_strain[k] + (
                d_correction * component + correction * d_component
            )
            term_1 = component - recovery_rate_1 * backstrain_1[k]
            d_term_1 = d_component - recovery_rate_1 * d_backstrain_1[k]
            backstrain_1[k] = backstrain_1[k] + correction * term_1
            d_backstrain_1[k] = d_backstrain_1[k] + (
                d_correction * term_1 + correction * d_term_1
            )
            term_2 = component - recovery_rate_2 * backstrain_2[k]
            d_term_2 = d_component - recovery_rate_2 * d_backstrain_2[k]
            backstrain_2[k] = backstrain_2[k] + correction * term_2
            d_backstrain_2[k] = d_backstrain_2[k] + (
                d_correction * term_2 + correction * d_term_2
            )
        if wp.abs(residual) < Float64(1e-9) * yield_stress:
            break
        if iteration == _RETURN_ITERATIONS - 1:
            success = 0

    d_elastic_trace = (
        (strain_seed[0] - d_plastic_strain[0])
        + (strain_seed[1] - d_plastic_strain[1])
        + (strain_seed[2] - d_plastic_strain[2])
    )
    ds_col = VoigtVector(Float64(0.0))
    for k in range(6):
        ds_col[k] = (Float64(2.0) * shear_modulus if k < 3 else shear_modulus) * (
            strain_seed[k] - d_plastic_strain[k]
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
    """Return (ok, 6x6 algorithmic tangent) matching Simcoon EPCHA."""
    shear_modulus = young_modulus / (Float64(2.0) * (Float64(1.0) + poisson_ratio))
    lame_lambda = (
        Float64(2.0)
        * shear_modulus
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
                    (Float64(2.0) * shear_modulus if k < 3 else shear_modulus)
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
    plastic_increment = equivalent_strain - previous_equivalent_strain
    isotropic_work = (
        Float64(0.5)
        * saturation_stress
        * (
            Float64(2.0)
            - wp.exp(-saturation_rate * previous_equivalent_strain)
            - wp.exp(-saturation_rate * equivalent_strain)
        )
        * plastic_increment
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
    previous_strain: Array2D,
    strain_increment: Array2D,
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
        previous_strain[0, point],
        previous_strain[1, point],
        previous_strain[2, point],
        previous_strain[3, point],
        previous_strain[4, point],
        previous_strain[5, point],
    )
    increment = VoigtVector(
        strain_increment[0, point],
        strain_increment[1, point],
        strain_increment[2, point],
        strain_increment[3, point],
        strain_increment[4, point],
        strain_increment[5, point],
    )
    initial_stress = VoigtVector(
        previous_stress[0, point],
        previous_stress[1, point],
        previous_stress[2, point],
        previous_stress[3, point],
        previous_stress[4, point],
        previous_stress[5, point],
    )
    initial_plastic_strain = VoigtVector(
        previous_state[2, point],
        previous_state[3, point],
        previous_state[4, point],
        previous_state[5, point],
        previous_state[6, point],
        previous_state[7, point],
    )
    initial_backstrain_1 = VoigtVector(
        previous_state[8, point],
        previous_state[9, point],
        previous_state[10, point],
        previous_state[11, point],
        previous_state[12, point],
        previous_state[13, point],
    )
    initial_backstrain_2 = VoigtVector(
        previous_state[14, point],
        previous_state[15, point],
        previous_state[16, point],
        previous_state[17, point],
        previous_state[18, point],
        previous_state[19, point],
    )
    previous_equivalent_strain = previous_state[1, point]
    (
        success,
        equivalent_strain,
        plastic_strain,
        backstrain_1,
        backstrain_2,
        s_out,
        plastic_increment,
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
        previous_equivalent_strain,
        initial_plastic_strain,
        initial_backstrain_1,
        initial_backstrain_2,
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
        previous_equivalent_strain,
        initial_plastic_strain,
        initial_backstrain_1,
        initial_backstrain_2,
        plastic_increment,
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
        previous_equivalent_strain,
        equivalent_strain,
        initial_plastic_strain,
        plastic_strain,
        initial_backstrain_1,
        backstrain_1,
        initial_backstrain_2,
        backstrain_2,
    )
    state[0, point] = previous_state[0, point]
    state[1, point] = equivalent_strain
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
    """Return trial stress, state, work and tangent for a batch of EPCHA points."""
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
    previous_strain_device = wp.array(strain_old, dtype=Float64, device=device)
    increment_device = wp.array(dstrain, dtype=Float64, device=device)
    previous_stress_device = wp.array(stress_old, dtype=Float64, device=device)
    previous_state_device = wp.array(state_old, dtype=Float64, device=device)
    previous_work_device = wp.array(work_old, dtype=Float64, device=device)
    stress_device = wp.empty((6, point_count), dtype=Float64, device=device)
    state_device = wp.empty((33, point_count), dtype=Float64, device=device)
    work_device = wp.empty((4, point_count), dtype=Float64, device=device)
    tangent_device = wp.empty((6, 6, point_count), dtype=Float64, device=device)
    failure_flag = wp.zeros(1, dtype=wp.int32, device=device)
    wp.launch(
        _epcha_batch_kernel,
        point_count,
        inputs=[
            d_props,
            previous_strain_device,
            increment_device,
            previous_stress_device,
            previous_state_device,
            previous_work_device,
            stress_device,
            state_device,
            work_device,
            tangent_device,
            int(symmetrize),
            failure_flag,
        ],
        device=device,
    )
    if int(failure_flag.numpy()[0]):
        msg = "EPCHA return map failed to converge"
        raise RuntimeError(msg)
    return (
        stress_device.numpy(),
        state_device.numpy(),
        work_device.numpy(),
        tangent_device.numpy(),
    )


# Preserve imports used by existing custom kernels.
vec6d = VoigtVector
mat66d = VoigtMatrix
