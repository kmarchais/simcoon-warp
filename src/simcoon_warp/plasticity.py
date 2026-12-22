"""Isothermal Simcoon EPICP with linear isotropic hardening."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp

from ._typing import kernel

if TYPE_CHECKING:
    from typing import Protocol

    class Field(Protocol):
        """Warp kernel arrays have a callable scalar dtype."""

        dtype: type

        def __getitem__(self, key: object) -> Any: ...
        def __setitem__(self, key: object, value: object) -> None: ...

else:
    Field = wp.array2d[Any]


@wp.func
def return_point(
    point: int,
    strain: Field,
    state: Field,
    stress: Field,
    bulk_modulus: Any,
    shear_modulus: Any,
    yield_stress: Any,
    hardening_modulus: Any,
) -> None:
    """Apply the J2 radial return at one material point."""
    three = stress.dtype(3.0)
    two = stress.dtype(2.0)
    mean_strain = (strain[0, point] + strain[1, point] + strain[2, point]) / three
    deviator_norm_squared = stress.dtype(0.0)
    for j in range(3):
        normal = (
            two * shear_modulus * (strain[j, point] - state[j + 2, point] - mean_strain)
        )
        shear = shear_modulus * (strain[j + 3, point] - state[j + 5, point])
        stress[j, point] = normal
        stress[j + 3, point] = shear
        deviator_norm_squared += normal * normal + two * shear * shear
    equivalent_stress = wp.sqrt(three * deviator_norm_squared / two)
    yield_function = (
        equivalent_stress - yield_stress - hardening_modulus * state[1, point]
    )
    scale = stress.dtype(1.0)
    if yield_function > stress.dtype(0.0):
        plastic_increment = yield_function / (three * shear_modulus + hardening_modulus)
        state[1, point] += plastic_increment
        flow_scale = three * plastic_increment / equivalent_stress
        scale -= shear_modulus * flow_scale
        for j in range(3):
            state[j + 2, point] += flow_scale * stress[j, point] / two
            state[j + 5, point] += flow_scale * stress[j + 3, point]
    for j in range(3):
        stress[j, point] = scale * stress[j, point] + three * bulk_modulus * mean_strain
        stress[j + 3, point] *= scale


@kernel
def _return_map(
    strain: Field,
    state: Field,
    stress: Field,
    bulk_modulus: Any,
    shear_modulus: Any,
    yield_stress: Any,
    hardening_modulus: Any,
) -> None:
    return_point(
        wp.tid(),  # ty: ignore[invalid-argument-type]  # The launch grid is one-dimensional.
        strain,
        state,
        stress,
        bulk_modulus,
        shear_modulus,
        yield_stress,
        hardening_modulus,
    )


class EPICP:
    """One material point per column. Each update commits the plastic state."""

    def __init__(
        self,
        n: int,
        young: float,
        poisson: float,
        yield_stress: float,
        hardening: float,
        *,
        device: str = "cuda:0",
        dtype: type = wp.float64,
    ) -> None:
        if (
            n < 1
            or not np.isfinite([young, poisson, yield_stress, hardening]).all()
            or young <= 0
            or not -1 < poisson < 0.5
            or yield_stress <= 0
            or hardening < 0
        ):
            msg = "invalid point count or EPICP material"
            raise ValueError(msg)
        if dtype not in {wp.float32, wp.float64}:
            msg = "unsupported precision"
            raise ValueError(msg)
        self.n = n
        self.state = wp.zeros((8, n), dtype=dtype, device=device)
        self.stress = wp.empty((6, n), dtype=dtype, device=device)
        self.params = [
            dtype(v)
            for v in (
                young / (3 * (1 - 2 * poisson)),
                young / (2 * (1 + poisson)),
                yield_stress,
                hardening,
            )
        ]

    def update(self, strain: wp.array[Any]) -> wp.array[Any]:
        """Pass total engineering strain. The next call overwrites the result."""
        if (
            strain.shape != (6, self.n)
            or strain.dtype != self.state.dtype
            or strain.device != self.state.device
        ):
            msg = "expected colocated matching-precision total strain (6, N)"
            raise ValueError(msg)
        wp.launch(
            _return_map,
            self.n,
            inputs=[strain, self.state, self.stress, *self.params],
            device=self.state.device,
        )
        return self.stress


@kernel
def plane_tangent(
    previous: Field,
    state: Field,
    stress: Field,
    tangent: Field,
    bulk_modulus: Any,
    shear_modulus: Any,
    yield_stress: Any,
    hardening_modulus: Any,
) -> None:
    """Consistent derivative in (xx, yy, engineering xy), packed upper triangle."""
    point = wp.tid()
    three = stress.dtype(3.0)
    two = stress.dtype(2.0)
    plastic_increment = state[1, point] - previous[1, point]
    mean_stress = (stress[0, point] + stress[1, point] + stress[2, point]) / three
    deviator_xx = stress[0, point] - mean_stress
    deviator_yy = stress[1, point] - mean_stress
    shear_xy = stress[3, point]
    shear = shear_modulus
    rank_coefficient = stress.dtype(0.0)
    if plastic_increment > stress.dtype(0.0):
        equivalent_stress = yield_stress + hardening_modulus * state[1, point]
        trial_stress = equivalent_stress + three * shear_modulus * plastic_increment
        shear = shear_modulus * equivalent_stress / trial_stress
        rank_coefficient = (
            (three * shear_modulus / equivalent_stress)
            * (three * shear_modulus / equivalent_stress)
            * (
                stress.dtype(1.0) / (three * shear_modulus + hardening_modulus)
                - plastic_increment / trial_stress
            )
        )
    lame_lambda = bulk_modulus - two * shear / three
    tangent[0, point] = (
        lame_lambda + two * shear - rank_coefficient * deviator_xx * deviator_xx
    )
    tangent[1, point] = lame_lambda - rank_coefficient * deviator_xx * deviator_yy
    tangent[2, point] = -rank_coefficient * deviator_xx * shear_xy
    tangent[3, point] = (
        lame_lambda + two * shear - rank_coefficient * deviator_yy * deviator_yy
    )
    tangent[4, point] = -rank_coefficient * deviator_yy * shear_xy
    tangent[5, point] = shear - rank_coefficient * shear_xy * shear_xy


Float64 = wp.float64
VoigtVector = wp.types.vector(6, Float64)
VoigtMatrix = wp.types.matrix((6, 6), Float64)


@wp.func
def epicp_plane_point(
    shear_modulus: Float64,
    bulk_modulus: Float64,
    yield_stress: Float64,
    hardening_modulus: Float64,
    strain_xx: Float64,
    strain_yy: Float64,
    shear_strain: Float64,
    previous_equivalent_strain: Float64,
    previous_plastic_xx: Float64,
    previous_plastic_yy: Float64,
    previous_plastic_zz: Float64,
    previous_plastic_xy: Float64,
    is_eliso: int,
):
    """Compute the plane-strain J2 radial return and consistent tangent."""
    mean_strain = (strain_xx + strain_yy) / Float64(3.0)
    trial_xx = (
        Float64(2.0) * shear_modulus * (strain_xx - mean_strain - previous_plastic_xx)
    )
    trial_yy = (
        Float64(2.0) * shear_modulus * (strain_yy - mean_strain - previous_plastic_yy)
    )
    trial_zz = Float64(2.0) * shear_modulus * (-mean_strain - previous_plastic_zz)
    trial_xy = shear_modulus * (shear_strain - previous_plastic_xy)
    if is_eliso != 0:
        lame_lambda = bulk_modulus - Float64(2.0) * shear_modulus / Float64(3.0)
        mean_stress = Float64(3.0) * bulk_modulus * mean_strain
        return (
            previous_equivalent_strain,
            previous_plastic_xx,
            previous_plastic_yy,
            previous_plastic_zz,
            previous_plastic_xy,
            mean_stress + trial_xx,
            mean_stress + trial_yy,
            mean_stress + trial_zz,
            trial_xy,
            lame_lambda + Float64(2.0) * shear_modulus,
            lame_lambda,
            Float64(0.0),
            lame_lambda + Float64(2.0) * shear_modulus,
            Float64(0.0),
            shear_modulus,
        )
    equivalent_stress = wp.sqrt(
        Float64(1.5)
        * (
            trial_xx * trial_xx
            + trial_yy * trial_yy
            + trial_zz * trial_zz
            + Float64(2.0) * trial_xy * trial_xy
        )
    )
    yield_function = (
        equivalent_stress
        - yield_stress
        - hardening_modulus * previous_equivalent_strain
    )
    plastic_increment = (
        yield_function / (Float64(3.0) * shear_modulus + hardening_modulus)
        if yield_function > Float64(0.0)
        else Float64(0.0)
    )
    flow_scale = (
        (Float64(3.0) * plastic_increment / equivalent_stress)
        if yield_function > Float64(0.0)
        else Float64(0.0)
    )
    equivalent_plastic_strain = previous_equivalent_strain + plastic_increment
    plastic_xx = previous_plastic_xx + Float64(0.5) * flow_scale * trial_xx
    plastic_yy = previous_plastic_yy + Float64(0.5) * flow_scale * trial_yy
    plastic_zz = previous_plastic_zz + Float64(0.5) * flow_scale * trial_zz
    plastic_xy = previous_plastic_xy + flow_scale * trial_xy
    radial_scale = (
        (
            Float64(1.0)
            - Float64(3.0) * shear_modulus * plastic_increment / equivalent_stress
        )
        if yield_function > Float64(0.0)
        else Float64(1.0)
    )
    tangent_scale = (
        Float64(1.0)
        / (Float64(1.0) + hardening_modulus / (Float64(3.0) * shear_modulus))
        - (Float64(1.0) - radial_scale)
        if yield_function > Float64(0.0)
        else Float64(0.0)
    )
    rank_coefficient = (
        (
            Float64(3.0)
            * shear_modulus
            * tangent_scale
            / (equivalent_stress * equivalent_stress)
        )
        if yield_function > Float64(0.0)
        else Float64(0.0)
    )
    effective_shear = shear_modulus * radial_scale
    lame_lambda = bulk_modulus - Float64(2.0) * effective_shear / Float64(3.0)
    mean_stress = Float64(3.0) * bulk_modulus * mean_strain
    return (
        equivalent_plastic_strain,
        plastic_xx,
        plastic_yy,
        plastic_zz,
        plastic_xy,
        mean_stress + radial_scale * trial_xx,
        mean_stress + radial_scale * trial_yy,
        mean_stress + radial_scale * trial_zz,
        radial_scale * trial_xy,
        lame_lambda
        + Float64(2.0) * effective_shear
        - rank_coefficient * trial_xx * trial_xx,
        lame_lambda - rank_coefficient * trial_xx * trial_yy,
        -rank_coefficient * trial_xx * trial_xy,
        lame_lambda
        + Float64(2.0) * effective_shear
        - rank_coefficient * trial_yy * trial_yy,
        -rank_coefficient * trial_yy * trial_xy,
        effective_shear - rank_coefficient * trial_xy * trial_xy,
    )


@wp.func
def _root_hardening(equivalent_plastic_strain: wp.float64):
    # Simcoon's C1 continuation of sqrt(p) at initial yield.
    if equivalent_plastic_strain < Float64(1.0e-6):
        return equivalent_plastic_strain * (
            Float64(1500.0) - Float64(5.0e8) * equivalent_plastic_strain
        )
    return wp.sqrt(equivalent_plastic_strain)


@wp.func
def epicp_3d_point(
    strain: VoigtVector,
    previous_strain: VoigtVector,
    previous_stress: VoigtVector,
    previous_equivalent_strain: wp.float64,
    previous_plastic_strain: VoigtVector,
    bulk_modulus: wp.float64,
    shear_modulus: wp.float64,
    yield_stress: wp.float64,
    hardening_modulus: wp.float64,
    sqrt_hardening: bool = False,  # ruff: ignore[boolean-positional-parameter-default]  # Positional Warp device function.
):
    """3D J2 radial return + consistent 6x6 tangent + work increments."""
    three = Float64(3.0)
    two = Float64(2.0)
    mean_strain = (strain[0] + strain[1] + strain[2]) / three
    trial_deviator = VoigtVector(Float64(0.0))
    deviator_norm_squared = Float64(0.0)
    for j in range(3):
        normal_stress = (
            two * shear_modulus * (strain[j] - previous_plastic_strain[j] - mean_strain)
        )
        shear_stress = shear_modulus * (strain[j + 3] - previous_plastic_strain[j + 3])
        trial_deviator[j] = normal_stress
        trial_deviator[j + 3] = shear_stress
        deviator_norm_squared += (
            normal_stress * normal_stress + two * shear_stress * shear_stress
        )
    equivalent_stress = wp.sqrt(Float64(1.5) * deviator_norm_squared)
    previous_hardening = (
        _root_hardening(previous_equivalent_strain)
        if sqrt_hardening
        else previous_equivalent_strain
    )
    yield_function = (
        equivalent_stress - yield_stress - hardening_modulus * previous_hardening
    )
    plastic_increment = Float64(0.0)
    equivalent_plastic_strain = previous_equivalent_strain
    plastic_strain = previous_plastic_strain
    radial_scale = Float64(1.0)
    tangent_scale = Float64(0.0)
    if yield_function > Float64(0.0):
        three_shear = three * shear_modulus
        hardening_slope = hardening_modulus
        if not sqrt_hardening:
            plastic_increment = yield_function / (three_shear + hardening_modulus)
        elif previous_equivalent_strain < Float64(
            1.0e-6
        ) and equivalent_stress - yield_stress <= three_shear * (
            Float64(1.0e-6) - previous_equivalent_strain
        ) + hardening_modulus * Float64(0.001):
            # Smaller root in the quadratic continuation. Rationalize to avoid
            # subtracting nearly equal numbers for tiny plastic increments.
            linear_term = three_shear + hardening_modulus * (
                Float64(1500.0) - Float64(1.0e9) * previous_equivalent_strain
            )
            plastic_increment = (
                two
                * yield_function
                / (
                    linear_term
                    + wp.sqrt(
                        linear_term * linear_term
                        - Float64(2.0e9) * hardening_modulus * yield_function
                    )
                )
            )
            hardening_slope = hardening_modulus * (
                Float64(1500.0)
                - Float64(1.0e9) * (previous_equivalent_strain + plastic_increment)
            )
        else:
            previous_root = wp.sqrt(previous_equivalent_strain)
            linear_term = two * three_shear * previous_root + hardening_modulus
            yield_excess = (
                equivalent_stress - yield_stress - hardening_modulus * previous_root
            )
            root_increment = (
                two
                * yield_excess
                / (
                    linear_term
                    + wp.sqrt(
                        linear_term * linear_term
                        + Float64(4.0) * three_shear * yield_excess
                    )
                )
            )
            plastic_increment = root_increment * (two * previous_root + root_increment)
            hardening_slope = hardening_modulus / (
                two * (previous_root + root_increment)
            )
        equivalent_plastic_strain = previous_equivalent_strain + plastic_increment
        flow_scale = three * plastic_increment / equivalent_stress
        radial_scale = Float64(1.0) - shear_modulus * flow_scale
        tangent_scale = Float64(1.0) / (
            Float64(1.0) + hardening_slope / three_shear
        ) - (Float64(1.0) - radial_scale)
        for j in range(3):
            plastic_strain[j] = (
                previous_plastic_strain[j]
                + Float64(0.5) * flow_scale * trial_deviator[j]
            )
            plastic_strain[j + 3] = (
                previous_plastic_strain[j + 3] + flow_scale * trial_deviator[j + 3]
            )
    stress = VoigtVector(Float64(0.0))
    for j in range(3):
        stress[j] = (
            radial_scale * trial_deviator[j] + three * bulk_modulus * mean_strain
        )
        stress[j + 3] = radial_scale * trial_deviator[j + 3]
    effective_shear = shear_modulus * radial_scale
    lame_lambda = bulk_modulus - two * effective_shear / three
    rank_coefficient = (
        (
            three
            * shear_modulus
            * tangent_scale
            / (equivalent_stress * equivalent_stress)
        )
        if yield_function > Float64(0.0)
        else Float64(0.0)
    )
    tangent = VoigtMatrix(Float64(0.0))
    for i in range(6):
        for j in range(6):
            entry = (lame_lambda if (i < 3 and j < 3) else Float64(0.0)) + (
                (two * effective_shear if i < 3 else effective_shear)
                if i == j
                else Float64(0.0)
            )
            entry -= rank_coefficient * trial_deviator[i] * trial_deviator[j]
            tangent[i, j] = entry
    total_work = Float64(0.0)
    plastic_work = Float64(0.0)
    for k in range(6):
        average_stress = Float64(0.5) * (previous_stress[k] + stress[k])
        total_work += average_stress * (strain[k] - previous_strain[k])
        plastic_work += average_stress * (
            plastic_strain[k] - previous_plastic_strain[k]
        )
    current_hardening = (
        _root_hardening(equivalent_plastic_strain)
        if sqrt_hardening
        else equivalent_plastic_strain
    )
    stored_work = (
        Float64(0.5)
        * hardening_modulus
        * (previous_hardening + current_hardening)
        * plastic_increment
    )
    return (
        stress,
        equivalent_plastic_strain,
        plastic_strain,
        tangent,
        total_work,
        total_work - plastic_work,
        stored_work,
        plastic_work - stored_work,
    )


# Preserve imports used by existing custom kernels.
vec6d = VoigtVector
mat66d = VoigtMatrix
