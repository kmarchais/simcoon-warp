"""Small-strain 3D viscoelasticity (Simcoon ZENER_closed / PRONK_closed) in Warp FP64."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp

D: Any = wp.float64
M: Any = wp.mat33d
I3: Any = wp.constant(
    M(D(1.0), D(0.0), D(0.0), D(0.0), D(1.0), D(0.0), D(0.0), D(0.0), D(1.0))
)

if TYPE_CHECKING:
    Scalars = Matrices = History = Any
else:
    Scalars = wp.array2d[D]
    Matrices = wp.array[M]
    History = wp.array2d[M]


def visco_coefficients(
    law: str, dt: float, properties: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Convert Simcoon ZENER_closed / PRONK_closed props into (mat, tangent_kg)."""
    if law not in ("ZENER_closed", "PRONK_closed") or not np.isfinite(dt) or dt <= 0:
        raise ValueError("expected ZENER_closed or PRONK_closed and positive dt")
    p = np.asarray(properties, dtype=np.float64).ravel()
    if p.ndim != 1 or len(p) < 7 or not np.isfinite(p).all() or p[2] != 0.0:
        raise ValueError("require finite isothermal properties with alpha == 0")
    z = law == "ZENER_closed"
    if (z and len(p) != 7) or (
        not z and (p[3] < 1 or p[3] != int(p[3]) or len(p) != 4 + 4 * int(p[3]))
    ):
        raise ValueError("invalid viscoelastic branch count")
    mat = np.vstack(([p[0], p[1], 0.0, 0.0], p[3 if z else 4 :].reshape(-1, 4)))
    young, nu = mat[:, :2].T.copy()
    if (
        np.any(young <= 0)
        or np.any((nu <= -1) | (nu >= 0.5))
        or np.any(mat[1:, 2:] <= 0)
    ):
        raise ValueError("invalid elastic moduli or viscosity")
    mat[:, 0] = young / (3.0 * (1.0 - 2.0 * nu))
    mat[:, 1] = young / (2.0 * (1.0 + nu))
    base = mat[0, :2]
    branch = mat[1:, :2]
    if not z and np.any(base <= branch.sum(axis=0)):
        raise ValueError("require positive relaxed bulk and shear moduli")
    visc = mat[1:, 2:] / dt
    tangent = base - (
        base**2 / (base + branch[0] + visc[0])
        if z
        else (branch**2 / (branch + visc)).sum(axis=0)
    )
    return np.ascontiguousarray(mat, dtype=np.float64), np.ascontiguousarray(
        tangent, dtype=np.float64
    )


@wp.func
def isotropic_3d(e: M, k: D, g: D) -> M:
    tr = e[0, 0] + e[1, 1] + e[2, 2]
    return (e - I3 * (tr / D(3.0))) * (D(2.0) * g) + I3 * (k * tr)


@wp.func
def visco_point_update(
    t: int,
    start: int,
    strain: M,
    mat: Scalars,
    zener: int,
    dt: D,
    ev_old: History,
    ev_new: History,
    accum_old: Scalars,
    accum_new: Scalars,
    prev_strain: Matrices,
    prev_stress: Matrices,
    work_old: Scalars,
    work_new: Scalars,
    write_trial: int,
) -> M:
    """Evaluate closed-form Zener or generalized Maxwell stress and optional state."""
    k = mat[start, 0]
    g = mat[start, 1]
    sigma = isotropic_3d(strain, k, g)
    diss = D(0.0)
    nb = ev_old.shape[1]
    for b in range(nb):
        kb = mat[start + b + 1, 0]
        gb = mat[start + b + 1, 1]
        h = mat[start + b + 1, 2] / dt
        m = mat[start + b + 1, 3] / dt
        old = ev_old[t, b]
        trial = isotropic_3d(old, h, m)
        modulus = kb
        shear = gb
        if zener != 0:
            trial += isotropic_3d(strain, k, g)
            modulus += k
            shear += g
        else:
            trial += isotropic_3d(strain, kb, gb)
        new_ev = isotropic_3d(
            trial,
            D(1.0) / (D(9.0) * (modulus + h)),
            D(1.0) / (D(4.0) * (shear + m)),
        )
        if zener != 0:
            sigma -= isotropic_3d(new_ev, k, g)
        else:
            sigma -= isotropic_3d(new_ev, kb, gb)
        if write_trial != 0:
            de_v = new_ev - old
            if zener != 0:
                f0 = prev_stress[t] - isotropic_3d(old, kb, gb)
                f1 = sigma - isotropic_3d(new_ev, kb, gb)
            else:
                f0 = isotropic_3d(prev_strain[t] - old, kb, gb)
                f1 = isotropic_3d(strain - new_ev, kb, gb)
            diss += D(0.5) * wp.ddot(f0 + f1, de_v)
            ev_new[t, b] = new_ev
            accum_new[t, b] = accum_old[t, b] + wp.sqrt(wp.ddot(de_v, de_v))
    if write_trial != 0:
        dw = D(0.5) * wp.ddot(prev_stress[t] + sigma, strain - prev_strain[t])
        work_new[0, t] = work_old[0, t] + dw
        work_new[1, t] = work_old[1, t] + dw - diss
        work_new[2, t] = work_old[2, t]
        work_new[3, t] = work_old[3, t] + diss
    return sigma
