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
    dev_norm_sq = stress.dtype(0.0)
    for j in range(3):
        normal = (
            two * shear_modulus * (strain[j, point] - state[j + 2, point] - mean_strain)
        )
        shear = shear_modulus * (strain[j + 3, point] - state[j + 5, point])
        stress[j, point] = normal
        stress[j + 3, point] = shear
        dev_norm_sq += normal * normal + two * shear * shear
    mises = wp.sqrt(three * dev_norm_sq / two)
    yield_value = mises - yield_stress - hardening_modulus * state[1, point]
    scale = stress.dtype(1.0)
    if yield_value > stress.dtype(0.0):
        delta_p = yield_value / (three * shear_modulus + hardening_modulus)
        state[1, point] += delta_p
        flow_scale = three * delta_p / mises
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
    delta_p = state[1, point] - previous[1, point]
    mean_stress = (stress[0, point] + stress[1, point] + stress[2, point]) / three
    deviator_xx = stress[0, point] - mean_stress
    deviator_yy = stress[1, point] - mean_stress
    shear_xy = stress[3, point]
    shear = shear_modulus
    rank_coefficient = stress.dtype(0.0)
    if delta_p > stress.dtype(0.0):
        mises = yield_stress + hardening_modulus * state[1, point]
        trial_stress = mises + three * shear_modulus * delta_p
        shear = shear_modulus * mises / trial_stress
        rank_coefficient = (
            (three * shear_modulus / mises)
            * (three * shear_modulus / mises)
            * (
                stress.dtype(1.0) / (three * shear_modulus + hardening_modulus)
                - delta_p / trial_stress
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
    r"""Compute the plane-strain J2 radial return and consistent tangent.

    With shear modulus :math:`G` and linear hardening modulus :math:`H`,
    the plastic step is :math:`\Delta p=\max(f_\mathrm{trial},0)/(3G+H)`.
    Plane strain fixes :math:`\varepsilon_{zz}=0` but retains the out-of-plane
    stress and plastic strain. The shear input is :math:`\gamma_{xy}=2\varepsilon_{xy}`.
    """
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
    mises = wp.sqrt(
        Float64(1.5)
        * (
            trial_xx * trial_xx
            + trial_yy * trial_yy
            + trial_zz * trial_zz
            + Float64(2.0) * trial_xy * trial_xy
        )
    )
    yield_value = mises - yield_stress - hardening_modulus * previous_equivalent_strain
    delta_p = (
        yield_value / (Float64(3.0) * shear_modulus + hardening_modulus)
        if yield_value > Float64(0.0)
        else Float64(0.0)
    )
    flow_scale = (
        (Float64(3.0) * delta_p / mises) if yield_value > Float64(0.0) else Float64(0.0)
    )
    eqp = previous_equivalent_strain + delta_p
    plastic_xx = previous_plastic_xx + Float64(0.5) * flow_scale * trial_xx
    plastic_yy = previous_plastic_yy + Float64(0.5) * flow_scale * trial_yy
    plastic_zz = previous_plastic_zz + Float64(0.5) * flow_scale * trial_zz
    plastic_xy = previous_plastic_xy + flow_scale * trial_xy
    radial_scale = (
        (Float64(1.0) - Float64(3.0) * shear_modulus * delta_p / mises)
        if yield_value > Float64(0.0)
        else Float64(1.0)
    )
    tangent_scale = (
        Float64(1.0)
        / (Float64(1.0) + hardening_modulus / (Float64(3.0) * shear_modulus))
        - (Float64(1.0) - radial_scale)
        if yield_value > Float64(0.0)
        else Float64(0.0)
    )
    rank_coefficient = (
        (Float64(3.0) * shear_modulus * tangent_scale / (mises * mises))
        if yield_value > Float64(0.0)
        else Float64(0.0)
    )
    effective_shear = shear_modulus * radial_scale
    lame_lambda = bulk_modulus - Float64(2.0) * effective_shear / Float64(3.0)
    mean_stress = Float64(3.0) * bulk_modulus * mean_strain
    return (
        eqp,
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
def _root_hardening(eqp: wp.float64):
    # Simcoon's C1 continuation of sqrt(p) at initial yield.
    r"""Evaluate the regularized square root for accumulated plastic strain.

    For :math:`p<10^{-6}`, :math:`h(p)=1500p-5\cdot10^8p^2`. The value
    and slope match :math:`\sqrt{p}` at the transition.
    """
    if eqp < Float64(1.0e-6):
        return eqp * (Float64(1500.0) - Float64(5.0e8) * eqp)
    return wp.sqrt(eqp)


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
    r"""Return J2 stress, updated history, consistent tangent and work increments.

    For a plastic trial, solve the scalar consistency equation

    .. math::

        q_\mathrm{trial}-3G\Delta p=\sigma_y+Hh(p_n+\Delta p).

    Here :math:`p` (``eqp``) is equivalent plastic strain. Linear hardening
    uses :math:`h(p)=p`. The square-root option uses the regularization in
    ``_root_hardening``. The tangent uses the slope at the updated strain.
    """
    three = Float64(3.0)
    two = Float64(2.0)
    mean_strain = (strain[0] + strain[1] + strain[2]) / three
    trial_deviator = VoigtVector(Float64(0.0))
    dev_norm_sq = Float64(0.0)
    for j in range(3):
        normal_stress = (
            two * shear_modulus * (strain[j] - previous_plastic_strain[j] - mean_strain)
        )
        shear_stress = shear_modulus * (strain[j + 3] - previous_plastic_strain[j + 3])
        trial_deviator[j] = normal_stress
        trial_deviator[j + 3] = shear_stress
        dev_norm_sq += normal_stress * normal_stress + two * shear_stress * shear_stress
    mises = wp.sqrt(Float64(1.5) * dev_norm_sq)
    previous_hardening = (
        _root_hardening(previous_equivalent_strain)
        if sqrt_hardening
        else previous_equivalent_strain
    )
    yield_value = mises - yield_stress - hardening_modulus * previous_hardening
    delta_p = Float64(0.0)
    eqp = previous_equivalent_strain
    plastic_strain = previous_plastic_strain
    radial_scale = Float64(1.0)
    tangent_scale = Float64(0.0)
    if yield_value > Float64(0.0):
        three_shear = three * shear_modulus
        hardening_slope = hardening_modulus
        if not sqrt_hardening:
            delta_p = yield_value / (three_shear + hardening_modulus)
        elif previous_equivalent_strain < Float64(
            1.0e-6
        ) and mises - yield_stress <= three_shear * (
            Float64(1.0e-6) - previous_equivalent_strain
        ) + hardening_modulus * Float64(0.001):
            # Smaller root in the quadratic continuation. Rationalize to avoid
            # subtracting nearly equal numbers for tiny plastic increments.
            linear_term = three_shear + hardening_modulus * (
                Float64(1500.0) - Float64(1.0e9) * previous_equivalent_strain
            )
            delta_p = (
                two
                * yield_value
                / (
                    linear_term
                    + wp.sqrt(
                        linear_term * linear_term
                        - Float64(2.0e9) * hardening_modulus * yield_value
                    )
                )
            )
            hardening_slope = hardening_modulus * (
                Float64(1500.0)
                - Float64(1.0e9) * (previous_equivalent_strain + delta_p)
            )
        else:
            previous_root = wp.sqrt(previous_equivalent_strain)
            linear_term = two * three_shear * previous_root + hardening_modulus
            yield_excess = mises - yield_stress - hardening_modulus * previous_root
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
            delta_p = root_increment * (two * previous_root + root_increment)
            hardening_slope = hardening_modulus / (
                two * (previous_root + root_increment)
            )
        eqp = previous_equivalent_strain + delta_p
        flow_scale = three * delta_p / mises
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
        (three * shear_modulus * tangent_scale / (mises * mises))
        if yield_value > Float64(0.0)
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
    current_hardening = _root_hardening(eqp) if sqrt_hardening else eqp
    stored_work = (
        Float64(0.5)
        * hardening_modulus
        * (previous_hardening + current_hardening)
        * delta_p
    )
    return (
        stress,
        eqp,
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
