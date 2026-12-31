"""Small-strain 3D Chaboche plasticity (Simcoon EPCHA) for Warp and Numba in FP64."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp

from ._typing import kernel
from ._validation import checked_field

Float64 = wp.float64
VoigtVector = wp.types.vector(6, Float64)
VoigtMatrix = wp.types.matrix((6, 6), Float64)

if TYPE_CHECKING:
    from collections.abc import Callable

    Array1D = Array2D = Array3D = Any
else:
    Array1D = wp.array[Float64]
    Array2D = wp.array2d[Float64]
    Array3D = wp.array3d[Float64]


def directional(
    scalar: Callable[..., Any],
    vector: Callable[[], Any],
    sqrt: Callable[..., Any],
    exp: Callable[..., Any],
    *,
    split: bool = False,
) -> Callable[..., Any]:
    r"""Integrate once with a unit seed in one engineering strain component.

    With shifted deviator s and q = sqrt(3 s:s / 2), the flow is n = 3s/(2q).
    Each correction changes both backstrains according to
    :math:`d\alpha_i=(n-\gamma_i\alpha_i)\,dp`. The two compilers follow
    the same stopping rule and differentiate at fixed committed history.
    Solve the Fischer-Burmeister residual sqrt(f² + z²) + f - z with
    z = D Δp. Variables prefixed with d_ carry the strain derivative.
    """
    start = 11 if split else 8

    def column(strain: Any, old_state: Any, point: int, props: Any, col: int):  # ruff: ignore[too-many-branches]  # One JIT loop keeps the return and derivative on the same branch.
        zero = scalar(0.0)
        one = scalar(1.0)
        two = scalar(2.0)
        three = scalar(3.0)
        third = one / three
        shear = props[0] / (two * (one + props[1]))
        lame = two * shear * props[1] / (one - two * props[1])
        eqp = old_state[1, point]
        increment = scalar(0.0)
        d_increment = scalar(0.0)
        plastic = vector()
        first = vector()
        second = vector()
        seed = vector()
        seed[col] = one
        for i in range(6):
            if not split:
                plastic[i] = old_state[i + 2, point]
            first[i] = old_state[i + start, point]
            second[i] = old_state[i + start + 6, point]
        d_plastic = vector()
        d_first = vector()
        d_second = vector()
        flow = vector()
        d_flow = vector()
        stress = vector()
        d_stress = vector()
        converged = int(0)  # ruff: ignore[unnecessary-cast-to-int, unnecessary-literal-constructor] - Warp needs a mutable flag in the return loop.
        for _iteration in range(100):
            mean = scalar(0.0)
            d_mean = scalar(0.0)
            for i in range(6):
                weight = one if i < 3 else scalar(0.5)
                flow[i] = (
                    two
                    * weight
                    * (
                        shear * (strain[i] - plastic[i])
                        - (props[6] * first[i] + props[8] * second[i]) * third
                    )
                )
                d_flow[i] = (
                    two
                    * weight
                    * (
                        shear * (seed[i] - d_plastic[i])
                        - (props[6] * d_first[i] + props[8] * d_second[i]) * third
                    )
                )
                if i < 3:
                    mean += flow[i] * third
                    d_mean += d_flow[i] * third
            norm_sq = scalar(0.0)
            projection = scalar(0.0)
            for i in range(6):
                if i < 3:
                    flow[i] = flow[i] - mean
                    d_flow[i] = d_flow[i] - d_mean
                multiplicity = one if i < 3 else two
                norm_sq += multiplicity * flow[i] * flow[i]
                projection += multiplicity * flow[i] * d_flow[i]
            mises = sqrt(scalar(1.5) * norm_sq)
            decay = exp(-props[5] * eqp)
            excess = mises - props[3] - props[4] * (one - decay)
            if increment == zero and excess <= zero:
                converged = 1
                break
            if not (mises > zero):
                break
            inv_mises = one / mises
            d_mises = scalar(1.5) * projection * inv_mises
            hardening = props[4] * props[5] * decay
            d_excess = d_mises - hardening * d_increment
            modulus = three * shear + hardening
            d_modulus = -props[5] * hardening * d_increment
            for i in range(6):
                weight = one if i < 3 else scalar(0.5)
                scale = scalar(1.5) / weight
                normal = flow[i] * scale * inv_mises
                d_normal = (d_flow[i] * scale - normal * d_mises) * inv_mises
                flow[i] = normal
                d_flow[i] = d_normal
                kin = props[6] * (normal - props[7] * first[i]) + props[8] * (
                    normal - props[9] * second[i]
                )
                d_kin = props[6] * (d_normal - props[7] * d_first[i]) + props[8] * (
                    d_normal - props[9] * d_second[i]
                )
                modulus += two * weight * normal * kin * third
                d_modulus += two * weight * (d_normal * kin + normal * d_kin) * third
            scaled = increment * modulus
            d_scaled = d_increment * modulus + increment * d_modulus
            norm = sqrt(excess * excess + scaled * scaled)
            if norm == zero:
                converged = 1
                break
            d_norm = (excess * d_excess + scaled * d_scaled) / norm
            residual = norm + excess - scaled
            ratio = (excess - scaled) / norm
            d_ratio = (d_excess - d_scaled - ratio * d_norm) / norm
            divisor = modulus * (two + ratio)
            d_divisor = d_modulus * (two + ratio) + modulus * d_ratio
            if divisor == zero:
                break
            correction = residual / divisor
            d_correction = (
                d_norm + d_excess - d_scaled - correction * d_divisor
            ) / divisor
            increment += correction
            eqp += correction
            d_increment += d_correction
            for i in range(6):
                rate1 = flow[i] - props[7] * first[i]
                rate2 = flow[i] - props[9] * second[i]
                d_plastic[i] = (
                    d_plastic[i] + d_correction * flow[i] + correction * d_flow[i]
                )
                d_first[i] = (
                    d_first[i]
                    + d_correction * rate1
                    + correction * (d_flow[i] - props[7] * d_first[i])
                )
                d_second[i] = (
                    d_second[i]
                    + d_correction * rate2
                    + correction * (d_flow[i] - props[9] * d_second[i])
                )
                plastic[i] = plastic[i] + correction * flow[i]
                first[i] = first[i] + correction * rate1
                second[i] = second[i] + correction * rate2
            if abs(residual) < scalar(1e-9) * props[3]:
                converged = 1
                break

        trace = scalar(0.0)
        d_trace = scalar(0.0)
        for i in range(3):
            trace += strain[i] - plastic[i]
            d_trace += seed[i] - d_plastic[i]
        for i in range(6):
            coefficient = two * shear if i < 3 else shear
            stress[i] = coefficient * (strain[i] - plastic[i]) + (
                lame * trace if i < 3 else zero
            )
            d_stress[i] = coefficient * (seed[i] - d_plastic[i]) + (
                lame * d_trace if i < 3 else zero
            )
        return converged == 1, stress, eqp, plastic, first, second, d_stress, increment

    return column


def return_map(
    scalar: Callable[..., Any], matrix: Callable[[], Any], column: Callable[..., Any]
) -> Callable[..., Any]:
    """Solve EPCHA and differentiate the six directions before any solver projection."""

    def integrate(
        strain: Any, old_state: Any, point: int, props: Any, active: int = -1
    ):
        valid, stress, eqp, plastic, first, second, derivative, increment = column(
            strain, old_state, point, props, 0
        )
        tangent = matrix()
        one = scalar(1.0)
        two = scalar(2.0)
        # The standalone tangent accepts a prescribed branch. Coupled trials
        # use the actual return increment, even if the stored p rounded down.
        if active == 0 or (active < 0 and increment <= scalar(0.0)):
            shear = props[0] / (two * (one + props[1]))
            lame = two * shear * props[1] / (one - two * props[1])
            for i in range(6):
                for j in range(6):
                    entry = lame if i < 3 and j < 3 else scalar(0.0)
                    if i == j:
                        entry += two * shear if i < 3 else shear
                    tangent[i, j] = entry
        else:
            for i in range(6):
                tangent[i, 0] = derivative[i]
            for j in range(1, 6):
                ok, _stress, _eqp, _plastic, _first, _second, slope, _step = column(
                    strain, old_state, point, props, j
                )
                valid = valid and ok
                for i in range(6):
                    tangent[i, j] = slope[i]

        return valid, stress, eqp, plastic, first, second, tangent

    return integrate


# The first directional solve also gives the primal state. Plastic points
# require only five further directions. Elastic points use the closed form.
_column = wp.func(directional(Float64, VoigtVector, wp.sqrt, wp.exp))
_integrate = wp.func(return_map(Float64, VoigtMatrix, _column))
_Properties = wp.types.vector(10, Float64)
_History = wp.types.matrix((20, 1), Float64)


@wp.func
def _project(tangent: VoigtMatrix, symmetrize: int) -> VoigtMatrix:
    if symmetrize != 0:
        for i in range(6):
            for j in range(i):
                average = Float64(0.5) * (tangent[i, j] + tangent[j, i])
                tangent[i, j] = average
                tangent[j, i] = average
    return tangent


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
    # Adapt the public scalar interface to a single local history column.
    props = _Properties(
        young_modulus,
        poisson_ratio,
        Float64(0.0),
        yield_stress,
        saturation_stress,
        saturation_rate,
        kinematic_modulus_1,
        recovery_rate_1,
        kinematic_modulus_2,
        recovery_rate_2,
    )
    history = _History()
    history[1, 0] = previous_equivalent_strain
    for i in range(6):
        history[2 + i, 0] = previous_plastic_strain[i]
        history[8 + i, 0] = previous_backstrain_1[i]
        history[14 + i, 0] = previous_backstrain_2[i]
    active = int(plastic_increment > Float64(0.0))
    valid, _stress, _eqp, _plastic, _first, _second, tangent = _integrate(
        previous_strain + strain_increment, history, 0, props, active
    )
    return int(valid or active == 0), _project(tangent, symmetrize)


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


@wp.func
def load_voigt(field: Array2D, offset: int, point: int) -> VoigtVector:
    """Read one six-component block from a Simcoon column."""
    value = VoigtVector()
    for k in range(6):
        value[k] = field[offset + k, point]
    return value


@wp.func
def epcha_point(
    props: Array1D,
    initial_strain: VoigtVector,
    increment: VoigtVector,
    initial_stress: VoigtVector,
    previous_state: Array2D,
    state: Array2D,
    point: int,
    symmetrize: int,
):
    """Update a single column for either a batch or a fused finite-element kernel.

    Read only the committed state, write the trial state and return stress,
    tangent and work increments. Discard the trial if the success flag is zero.
    """
    plastic_old = load_voigt(previous_state, 2, point)
    backstrain_1_old = load_voigt(previous_state, 8, point)
    backstrain_2_old = load_voigt(previous_state, 14, point)
    eqp_old = previous_state[1, point]
    ok, s_out, eqp, plastic_strain, backstrain_1, backstrain_2, tangent = _integrate(
        initial_strain + increment, previous_state, point, props, -1
    )
    if not ok:
        return 0, s_out, VoigtMatrix(), wp.vec4d()
    point_tangent = _project(tangent, symmetrize)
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
        state[2 + k, point] = plastic_strain[k]
        state[8 + k, point] = backstrain_1[k]
        state[14 + k, point] = backstrain_2[k]
    for k in range(20, 33):
        state[k, point] = previous_state[k, point]
    return (
        1,
        s_out,
        point_tangent,
        wp.vec4d(total_work, elastic_work, stored_work, dissipation),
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
    point = int(wp.tid())  # ty: ignore[invalid-argument-type]  # 1D launch.
    success, value, point_tangent, increments = epcha_point(
        props,
        load_voigt(strain_old, 0, point),
        load_voigt(delta_strain, 0, point),
        load_voigt(previous_stress, 0, point),
        previous_state,
        state,
        point,
        symmetrize,
    )
    if success == 0:
        wp.atomic_max(failure_flag, 0, 1)  # ty: ignore[invalid-argument-type]
        return
    for k in range(4):
        work[k, point] = previous_work[k, point] + increments[k]
    for k in range(6):
        stress[k, point] = value[k]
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
    if parameters[0] <= 0 or not -1 < parameters[1] < 0.5 or parameters[3] <= 0:
        msg = "EPCHA requires valid elastic moduli and positive yield stress"
        raise ValueError(msg)
    strain_shape = np.shape(strain_old)
    point_count = strain_shape[-1] if strain_shape else 0
    fields = [
        checked_field(name, field, (rows, point_count))
        for name, field, rows in (
            ("strain_old", strain_old, 6),
            ("dstrain", dstrain, 6),
            ("stress_old", stress_old, 6),
            ("state_old", state_old, 33),
            ("work_old", work_old, 4),
        )
    ]
    if not all(np.isfinite(field).all() for field in fields) or np.any(
        fields[3][1] < 0
    ):
        msg = "EPCHA requires finite fields and nonnegative accumulated plastic strain"
        raise ValueError(msg)
    inputs = [
        wp.array(field, dtype=Float64, device=device) for field in (parameters, *fields)
    ]
    outputs = [
        wp.empty((*shape, point_count), dtype=Float64, device=device)
        for shape in ((6,), (33,), (4,), (6, 6))
    ]
    failure_flag = wp.zeros(1, dtype=wp.int32, device=device)
    wp.launch(
        _epcha_batch_kernel,
        point_count,
        inputs=[*inputs, *outputs, int(symmetrize), failure_flag],
        device=device,
    )
    if int(failure_flag.numpy()[0]):
        msg = "EPCHA return map failed to converge"
        raise RuntimeError(msg)
    stress, state, work, tangent = outputs
    return stress.numpy(), state.numpy(), work.numpy(), tangent.numpy()


# Preserve imports used by existing custom kernels.
vec6d = VoigtVector
mat66d = VoigtMatrix
