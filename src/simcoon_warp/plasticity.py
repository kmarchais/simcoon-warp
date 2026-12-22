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


def j2(
    scalar: Any,
    sqrt: Any,
    vector: Any,
    matrix: Any,
    hardening: Any,
    *,
    moduli: bool = False,
) -> Any:
    r"""Build a J2 point update with a caller-provided hardening law.

    The law solves the consistency equation for the plastic increment and
    returns both hardening stresses and the final slope. The first two inputs
    are Young's modulus and Poisson's ratio unless ``moduli`` selects K and G.
    """

    def update(
        strain: Any,
        old_strain: Any,
        old_stress: Any,
        previous: Any,
        plastic_old: Any,
        props: Any,
    ):
        one = scalar(1.0)
        two = scalar(2.0)
        three = scalar(3.0)
        if moduli:
            bulk = props[0]
            shear = props[1]
        else:
            shear = props[0] / (two * (one + props[1]))
            bulk = props[0] / (three * (one - two * props[1]))
        mean = (strain[0] + strain[1] + strain[2]) / three
        trial = vector()
        norm_sq = scalar(0.0)
        for i in range(3):
            trial[i] = two * shear * (strain[i] - plastic_old[i] - mean)
            trial[i + 3] = shear * (strain[i + 3] - plastic_old[i + 3])
            norm_sq += trial[i] * trial[i] + two * trial[i + 3] * trial[i + 3]
        mises = sqrt(scalar(1.5) * norm_sq)
        old_strength, new_strength, slope, delta = hardening(
            mises, previous, three * shear, props
        )
        flow = scalar(0.0)
        rank = scalar(0.0)
        if delta > scalar(0.0):
            flow = three * delta / mises
            rank = (
                three
                * shear
                * (one / (one + slope / (three * shear)) - shear * flow)
                / (mises * mises)
            )
        scale = one - shear * flow
        stress = vector()
        plastic = vector()
        for i in range(3):
            stress[i] = scale * trial[i] + three * bulk * mean
            stress[i + 3] = scale * trial[i + 3]
            plastic[i] = plastic_old[i] + scalar(0.5) * flow * trial[i]
            plastic[i + 3] = plastic_old[i + 3] + flow * trial[i + 3]
        effective = shear * scale
        lame = bulk - two * effective / three
        tangent = matrix()
        total = scalar(0.0)
        inelastic = scalar(0.0)
        for i in range(6):
            average = scalar(0.5) * (old_stress[i] + stress[i])
            total += average * (strain[i] - old_strain[i])
            inelastic += average * (plastic[i] - plastic_old[i])
            for j in range(6):
                entry = lame if i < 3 and j < 3 else scalar(0.0)
                if i == j:
                    entry += two * effective if i < 3 else effective
                tangent[i, j] = entry - rank * trial[i] * trial[j]
        stored = scalar(0.5) * (old_strength + new_strength) * delta
        return (
            stress,
            previous + delta,
            plastic,
            tangent,
            total,
            total - inelastic,
            stored,
            inelastic - stored,
        )

    return update


_Moduli = wp.types.vector(5, Float64)


@wp.func
def _epicp_hardening(
    mises: Float64, previous: Float64, three_shear: Float64, props: _Moduli
):
    two = Float64(2.0)
    yield_stress = props[2]
    hardening_modulus = props[3]
    sqrt_hardening = props[4] != Float64(0.0)
    previous_hardening = _root_hardening(previous) if sqrt_hardening else previous
    yield_value = mises - yield_stress - hardening_modulus * previous_hardening
    delta_p = Float64(0.0)
    hardening_slope = hardening_modulus
    if yield_value > Float64(0.0):
        if not sqrt_hardening:
            delta_p = yield_value / (three_shear + hardening_modulus)
        elif previous < Float64(1.0e-6) and mises - yield_stress <= three_shear * (
            Float64(1.0e-6) - previous
        ) + hardening_modulus * Float64(0.001):
            # Smaller root in the quadratic continuation. Rationalize to avoid
            # subtracting nearly equal numbers for tiny plastic increments.
            linear_term = three_shear + hardening_modulus * (
                Float64(1500.0) - Float64(1.0e9) * previous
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
                Float64(1500.0) - Float64(1.0e9) * (previous + delta_p)
            )
        else:
            previous_root = wp.sqrt(previous)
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
    eqp = previous + delta_p
    current = _root_hardening(eqp) if sqrt_hardening else eqp
    return (
        hardening_modulus * previous_hardening,
        hardening_modulus * current,
        hardening_slope,
        delta_p,
    )


_radial = wp.func(
    j2(Float64, wp.sqrt, VoigtVector, VoigtMatrix, _epicp_hardening, moduli=True)
)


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
    props = _Moduli(
        bulk_modulus,
        shear_modulus,
        yield_stress,
        hardening_modulus,
        Float64(sqrt_hardening),
    )
    return _radial(
        strain,
        previous_strain,
        previous_stress,
        previous_equivalent_strain,
        previous_plastic_strain,
        props,
    )


# Preserve imports used by existing custom kernels.
vec6d = VoigtVector
mat66d = VoigtMatrix
