"""Isothermal Simcoon EPICP with linear isotropic hardening."""

from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp

if TYPE_CHECKING:
    from typing import Protocol

    class Field(Protocol):
        """Warp kernel arrays have a callable scalar dtype."""

        dtype: type

        def __getitem__(self, key) -> Any: ...
        def __setitem__(self, key, value) -> None: ...

else:
    Field = wp.array2d[Any]


@wp.func
def return_point(
    i: int,
    e: Field,
    state: Field,
    stress: Field,
    bulk: Any,
    g: Any,
    sy: Any,
    h: Any,
):

    three = stress.dtype(3.0)
    two = stress.dtype(2.0)
    mean = (e[0, i] + e[1, i] + e[2, i]) / three
    norm = stress.dtype(0.0)
    for j in range(3):
        normal = two * g * (e[j, i] - state[j + 2, i] - mean)
        shear = g * (e[j + 3, i] - state[j + 5, i])
        stress[j, i] = normal
        stress[j + 3, i] = shear
        norm += normal * normal + two * shear * shear
    q = wp.sqrt(three * norm / two)
    f = q - sy - h * state[1, i]
    scale = stress.dtype(1.0)
    if f > stress.dtype(0.0):
        dp = f / (three * g + h)
        state[1, i] += dp
        a = three * dp / q
        scale -= g * a
        for j in range(3):
            state[j + 2, i] += a * stress[j, i] / two
            state[j + 5, i] += a * stress[j + 3, i]
    for j in range(3):
        stress[j, i] = scale * stress[j, i] + three * bulk * mean
        stress[j + 3, i] *= scale


@wp.kernel
def _return_map(
    e: Field,
    state: Field,
    stress: Field,
    bulk: Any,
    g: Any,
    sy: Any,
    h: Any,
):
    return_point(wp.tid(), e, state, stress, bulk, g, sy, h)  # ty: ignore[invalid-argument-type]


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
        dtype=wp.float64,
    ):
        if (
            n < 1
            or not np.isfinite([young, poisson, yield_stress, hardening]).all()
            or young <= 0
            or not -1 < poisson < 0.5
            or yield_stress <= 0
            or hardening < 0
        ):
            raise ValueError("invalid point count or EPICP material")
        if dtype not in (wp.float32, wp.float64):
            raise ValueError("unsupported precision")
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

    def update(self, strain: wp.array) -> wp.array:
        """Pass total engineering strain. The next call overwrites the result."""
        if (
            strain.shape != (6, self.n)
            or strain.dtype != self.state.dtype
            or strain.device != self.state.device
        ):
            raise ValueError(
                "expected colocated matching-precision total strain (6, N)"
            )
        wp.launch(
            _return_map,
            self.n,
            inputs=[strain, self.state, self.stress, *self.params],
            device=self.state.device,
        )
        return self.stress


@wp.kernel
def plane_tangent(
    previous: Field,
    state: Field,
    stress: Field,
    c: Field,
    bulk: Any,
    g: Any,
    sy: Any,
    h: Any,
):
    """Consistent derivative in (xx, yy, engineering xy), packed upper triangle."""
    i = wp.tid()
    three = stress.dtype(3.0)
    two = stress.dtype(2.0)
    dp = state[1, i] - previous[1, i]
    p = (stress[0, i] + stress[1, i] + stress[2, i]) / three
    x = stress[0, i] - p
    y = stress[1, i] - p
    t = stress[3, i]
    shear = g
    rank = stress.dtype(0.0)
    if dp > stress.dtype(0.0):
        q = sy + h * state[1, i]
        trial = q + three * g * dp
        shear = g * q / trial
        rank = (
            (three * g / q)
            * (three * g / q)
            * (stress.dtype(1.0) / (three * g + h) - dp / trial)
        )
    lam = bulk - two * shear / three
    c[0, i] = lam + two * shear - rank * x * x
    c[1, i] = lam - rank * x * y
    c[2, i] = -rank * x * t
    c[3, i] = lam + two * shear - rank * y * y
    c[4, i] = -rank * y * t
    c[5, i] = shear - rank * t * t


_D64 = wp.float64
vec6d = wp.types.vector(6, _D64)
mat66d = wp.types.matrix((6, 6), _D64)


@wp.func
def epicp_plane_point(
    g: _D64,
    k: _D64,
    sy: _D64,
    h: _D64,
    ex: _D64,
    ey: _D64,
    gam: _D64,
    p0: _D64,
    ep_xx0: _D64,
    ep_yy0: _D64,
    ep_zz0: _D64,
    ep_xy0: _D64,
    is_eliso: int,
):
    """Inline plane-strain J2 radial return + consistent tangent matching Simcoon EPICP."""
    mean = (ex + ey) / _D64(3.0)
    x = _D64(2.0) * g * (ex - mean - ep_xx0)
    y = _D64(2.0) * g * (ey - mean - ep_yy0)
    z = _D64(2.0) * g * (-mean - ep_zz0)
    t = g * (gam - ep_xy0)
    if is_eliso != 0:
        lam = k - _D64(2.0) * g / _D64(3.0)
        pr = _D64(3.0) * k * mean
        return (
            p0,
            ep_xx0,
            ep_yy0,
            ep_zz0,
            ep_xy0,
            pr + x,
            pr + y,
            pr + z,
            t,
            lam + _D64(2.0) * g,
            lam,
            _D64(0.0),
            lam + _D64(2.0) * g,
            _D64(0.0),
            g,
        )
    q = wp.sqrt(_D64(1.5) * (x * x + y * y + z * z + _D64(2.0) * t * t))
    f = q - sy - h * p0
    dp = f / (_D64(3.0) * g + h) if f > _D64(0.0) else _D64(0.0)
    flow = (_D64(3.0) * dp / q) if f > _D64(0.0) else _D64(0.0)
    p1 = p0 + dp
    ep_xx1 = ep_xx0 + _D64(0.5) * flow * x
    ep_yy1 = ep_yy0 + _D64(0.5) * flow * y
    ep_zz1 = ep_zz0 + _D64(0.5) * flow * z
    ep_xy1 = ep_xy0 + flow * t
    theta = (_D64(1.0) - _D64(3.0) * g * dp / q) if f > _D64(0.0) else _D64(1.0)
    theta_bar = (
        _D64(1.0) / (_D64(1.0) + h / (_D64(3.0) * g)) - (_D64(1.0) - theta)
        if f > _D64(0.0)
        else _D64(0.0)
    )
    rank = (_D64(3.0) * g * theta_bar / (q * q)) if f > _D64(0.0) else _D64(0.0)
    mu = g * theta
    lam = k - _D64(2.0) * mu / _D64(3.0)
    pr = _D64(3.0) * k * mean
    return (
        p1,
        ep_xx1,
        ep_yy1,
        ep_zz1,
        ep_xy1,
        pr + theta * x,
        pr + theta * y,
        pr + theta * z,
        theta * t,
        lam + _D64(2.0) * mu - rank * x * x,
        lam - rank * x * y,
        -rank * x * t,
        lam + _D64(2.0) * mu - rank * y * y,
        -rank * y * t,
        mu - rank * t * t,
    )


@wp.func
def _root_hardening(p: wp.float64):
    # Simcoon's C1 continuation of sqrt(p) at initial yield.
    if p < _D64(1.0e-6):
        return p * (_D64(1500.0) - _D64(5.0e8) * p)
    return wp.sqrt(p)


@wp.func
def epicp_3d_point(
    e_new: vec6d,
    e_old: vec6d,
    s_old: vec6d,
    p_old: wp.float64,
    ep_old: vec6d,
    bulk: wp.float64,
    g: wp.float64,
    sy: wp.float64,
    h: wp.float64,
    root: bool = False,
):
    """3D J2 radial return + consistent 6x6 tangent + work increments."""
    three = _D64(3.0)
    two = _D64(2.0)
    mean = (e_new[0] + e_new[1] + e_new[2]) / three
    dev = vec6d(_D64(0.0))
    norm2 = _D64(0.0)
    for j in range(3):
        dj = two * g * (e_new[j] - ep_old[j] - mean)
        sj = g * (e_new[j + 3] - ep_old[j + 3])
        dev[j] = dj
        dev[j + 3] = sj
        norm2 += dj * dj + two * sj * sj
    q = wp.sqrt(_D64(1.5) * norm2)
    r_old = _root_hardening(p_old) if root else p_old
    f = q - sy - h * r_old
    dp = _D64(0.0)
    p_new = p_old
    ep_new = ep_old
    theta = _D64(1.0)
    theta_bar = _D64(0.0)
    if f > _D64(0.0):
        a = three * g
        slope = h
        if not root:
            dp = f / (a + h)
        elif p_old < _D64(1.0e-6) and q - sy <= a * (_D64(1.0e-6) - p_old) + h * _D64(
            0.001
        ):
            # Smaller root in the quadratic continuation. Rationalize to avoid
            # subtracting nearly equal numbers for tiny plastic increments.
            b = a + h * (_D64(1500.0) - _D64(1.0e9) * p_old)
            dp = two * f / (b + wp.sqrt(b * b - _D64(2.0e9) * h * f))
            slope = h * (_D64(1500.0) - _D64(1.0e9) * (p_old + dp))
        else:
            x = wp.sqrt(p_old)
            b = two * a * x + h
            rhs = q - sy - h * x
            dx = two * rhs / (b + wp.sqrt(b * b + _D64(4.0) * a * rhs))
            dp = dx * (two * x + dx)
            slope = h / (two * (x + dx))
        p_new = p_old + dp
        flow = three * dp / q
        theta = _D64(1.0) - g * flow
        theta_bar = _D64(1.0) / (_D64(1.0) + slope / a) - (_D64(1.0) - theta)
        for j in range(3):
            ep_new[j] = ep_old[j] + _D64(0.5) * flow * dev[j]
            ep_new[j + 3] = ep_old[j + 3] + flow * dev[j + 3]
    s_new = vec6d(_D64(0.0))
    for j in range(3):
        s_new[j] = theta * dev[j] + three * bulk * mean
        s_new[j + 3] = theta * dev[j + 3]
    mu = g * theta
    lam = bulk - two * mu / three
    rank = (three * g * theta_bar / (q * q)) if f > _D64(0.0) else _D64(0.0)
    c = mat66d(_D64(0.0))
    for i in range(6):
        for j in range(6):
            val = (lam if (i < 3 and j < 3) else _D64(0.0)) + (
                (two * mu if i < 3 else mu) if i == j else _D64(0.0)
            )
            val -= rank * dev[i] * dev[j]
            c[i, j] = val
    dw = _D64(0.0)
    plastic = _D64(0.0)
    for k in range(6):
        avg = _D64(0.5) * (s_old[k] + s_new[k])
        dw += avg * (e_new[k] - e_old[k])
        plastic += avg * (ep_new[k] - ep_old[k])
    r_new = _root_hardening(p_new) if root else p_new
    stored = _D64(0.5) * h * (r_old + r_new) * dp
    return s_new, p_new, ep_new, c, dw, dw - plastic, stored, plastic - stored
