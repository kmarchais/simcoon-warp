"""Finite-strain compressible Neo-Hookean hyperelasticity (Simcoon NEOHC) in Warp FP64."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp

D: Any = wp.float64
vec6d: Any = wp.types.vector(6, D)
vec6i: Any = wp.types.vector(6, wp.int32)
mat33d: Any = wp.mat33d
mat66d: Any = wp.types.matrix((6, 6), D)

if TYPE_CHECKING:
    Array1D = Array2D = Array3D = Any
else:
    Array1D = wp.array[D]
    Array2D = wp.array2d[D]
    Array3D = wp.array3d[D]


@wp.func
def hencky_log_strain(F: mat33d) -> vec6d:
    """Compute H = 0.5 * log(F^T F) in engineering Voigt order (xx, yy, zz, xy, xz, yz)."""
    a = wp.transpose(F) * F
    v = mat33d(D(1.0), D(0.0), D(0.0), D(0.0), D(1.0), D(0.0), D(0.0), D(0.0), D(1.0))
    for _sweep in range(7):
        for i in range(2):
            for j in range(i + 1, 3):
                aij = a[i, j]
                if wp.abs(aij) < D(1e-16):
                    continue
                z = (a[j, j] - a[i, i]) / (D(2.0) * aij)
                sgn = D(1.0) if z >= D(0.0) else D(-1.0)
                t = sgn / (wp.abs(z) + wp.sqrt(D(1.0) + z * z))
                c = D(1.0) / wp.sqrt(D(1.0) + t * t)
                s = t * c
                a[i, i] = a[i, i] - t * aij
                a[j, j] = a[j, j] + t * aij
                a[i, j] = D(0.0)
                a[j, i] = D(0.0)
                for k in range(3):
                    if k != i and k != j:
                        xk = a[k, i]
                        yk = a[k, j]
                        val_i = c * xk - s * yk
                        val_j = s * xk + c * yk
                        a[i, k] = val_i
                        a[k, i] = val_i
                        a[j, k] = val_j
                        a[k, j] = val_j
                    vx = v[k, i]
                    vy = v[k, j]
                    v[k, i] = c * vx - s * vy
                    v[k, j] = s * vx + c * vy
    e = vec6d(D(0.0))
    for k in range(3):
        h = D(0.5) * wp.log(a[k, k])
        e[0] = e[0] + h * v[0, k] * v[0, k]
        e[1] = e[1] + h * v[1, k] * v[1, k]
        e[2] = e[2] + h * v[2, k] * v[2, k]
        e[3] = e[3] + D(2.0) * h * v[0, k] * v[1, k]
        e[4] = e[4] + D(2.0) * h * v[0, k] * v[2, k]
        e[5] = e[5] + D(2.0) * h * v[1, k] * v[2, k]
    return e


@wp.func
def neohc_cauchy_and_pk1(mu0: D, kappa: D, F: mat33d):
    """Return (ok, cauchy_voigt, pk1_mat, invT_mat, J, mu_bar, v_vol, tr_b)."""
    J = wp.determinant(F)
    if not (J > D(0.0)):
        return 0, vec6d(D(0.0)), mat33d(), mat33d(), D(0.0), D(0.0), D(0.0), D(0.0)
    b = F * wp.transpose(F)
    tr = b[0, 0] + b[1, 1] + b[2, 2]
    mu = mu0 * wp.pow(J, D(-2.0) / D(3.0))
    v = kappa * J * wp.log(J)
    invT = wp.transpose(wp.inverse(F))
    pk1 = F * mu + invT * (v - mu * tr / D(3.0))
    cauchy = vec6d(
        (mu * (b[0, 0] - tr / D(3.0)) + v) / J,
        (mu * (b[1, 1] - tr / D(3.0)) + v) / J,
        (mu * (b[2, 2] - tr / D(3.0)) + v) / J,
        (mu * b[0, 1]) / J,
        (mu * b[0, 2]) / J,
        (mu * b[1, 2]) / J,
    )
    return 1, cauchy, pk1, invT, J, mu, v, tr


@wp.func
def neohc_work_increment(mu0: D, kappa: D, F: mat33d, F0: mat33d, de: vec6d) -> D:
    """Elastic work increment in reference log-strain frame matching Simcoon NEOHC."""
    J = wp.determinant(F)
    J0 = wp.determinant(F0)
    C = wp.transpose(F) * F
    C0 = wp.transpose(F0) * F0
    tr = C[0, 0] + C[1, 1] + C[2, 2]
    tr0 = C0[0, 0] + C0[1, 1] + C0[2, 2]
    mu = mu0 * wp.pow(J, D(-2.0) / D(3.0))
    mu0_bar = mu0 * wp.pow(J0, D(-2.0) / D(3.0))
    v = kappa * J * wp.log(J)
    v0 = kappa * J0 * wp.log(J0)
    t00 = mu * (C[0, 0] - tr / D(3.0)) + v
    t11 = mu * (C[1, 1] - tr / D(3.0)) + v
    t22 = mu * (C[2, 2] - tr / D(3.0)) + v
    t01 = mu * C[0, 1]
    t02 = mu * C[0, 2]
    t12 = mu * C[1, 2]
    s00 = mu0_bar * (C0[0, 0] - tr0 / D(3.0)) + v0
    s11 = mu0_bar * (C0[1, 1] - tr0 / D(3.0)) + v0
    s22 = mu0_bar * (C0[2, 2] - tr0 / D(3.0)) + v0
    s01 = mu0_bar * C0[0, 1]
    s02 = mu0_bar * C0[0, 2]
    s12 = mu0_bar * C0[1, 2]
    return D(0.5) * (
        (t00 + s00) * de[0]
        + (t11 + s11) * de[1]
        + (t22 + s22) * de[2]
        + (t01 + s01) * de[3]
        + (t02 + s02) * de[4]
        + (t12 + s12) * de[5]
    )


@wp.func
def neohc_material_tangent(mu0: D, kappa: D, F: mat33d) -> mat66d:
    """Material tangent dS/dE in Voigt order matching Simcoon NEOHC."""
    J = wp.determinant(F)
    invF = wp.inverse(F)
    Cinv = invF * wp.transpose(invF)  # ty: ignore[unsupported-operator]
    b = F * wp.transpose(F)
    tr = b[0, 0] + b[1, 1] + b[2, 2]
    mu = mu0 * wp.pow(J, D(-2.0) / D(3.0))
    v = kappa * J * wp.log(J)
    c_bulk = v + kappa * J + D(2.0) * mu * tr / D(9.0)
    c_iso = mu * tr / D(3.0) - v
    tang = mat66d(D(0.0))
    ix = vec6i(0, 1, 2, 0, 0, 1)
    iy = vec6i(0, 1, 2, 1, 2, 2)
    for r in range(6):
        i = ix[r]
        l = iy[r]
        u = Cinv[i, l]
        for s in range(6):
            k = ix[s]
            m = iy[s]
            w = Cinv[k, m]
            diag_r = w if i == l else D(0.0)
            diag_s = u if k == m else D(0.0)
            tang[r, s] = (
                c_bulk * u * w
                - (D(2.0) * mu / D(3.0)) * (diag_r + diag_s)
                + c_iso * (Cinv[i, k] * Cinv[l, m] + Cinv[i, m] * Cinv[l, k])
            )
    return tang


@wp.kernel
def _neohc_batch_kernel(
    mu0: D,
    kappa: D,
    F_new: wp.array[mat33d],
    F_old: wp.array[mat33d],
    w_old: Array2D,
    cauchy_out: Array2D,
    strain_out: Array2D,
    work_out: Array2D,
    tang_out: Array3D,
    bad: wp.array[wp.int32],
):
    q = wp.tid()
    F = F_new[q]
    F0 = F_old[q]
    ok, cauchy, _pk1, _invT, _J, _mu, _v, _tr = neohc_cauchy_and_pk1(mu0, kappa, F)
    if ok == 0 or not (wp.determinant(F0) > D(0.0)):
        wp.atomic_max(bad, 0, 1)  # ty: ignore[invalid-argument-type]
        return
    e_new = hencky_log_strain(F)
    e_old = hencky_log_strain(F0)
    de = e_new - e_old
    dw = neohc_work_increment(mu0, kappa, F, F0, de)
    tang = neohc_material_tangent(mu0, kappa, F)
    for k in range(6):
        cauchy_out[k, q] = cauchy[k]
        strain_out[k, q] = e_new[k]
    work_out[0, q] = w_old[0, q] + dw
    work_out[1, q] = w_old[1, q] + dw
    work_out[2, q] = w_old[2, q]
    work_out[3, q] = w_old[3, q]
    for i in range(6):
        for j in range(6):
            tang_out[i, j, q] = tang[i, j]


def neohc_trial(
    props: np.ndarray,
    F_new: np.ndarray,
    F_old: np.ndarray,
    work_old: np.ndarray,
    *,
    device: str = "cuda:0",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate NEOHC batch on Warp. F_new/F_old have shape (N, 3, 3)."""
    p = np.asarray(props, dtype=np.float64)
    if p.shape != (2,) or not (p[0] > 0.0 and p[1] > 0.0):
        raise ValueError("NEOHC requires 2 positive properties [mu, kappa]")
    n = len(F_new)
    d_F = wp.array(
        np.ascontiguousarray(F_new, dtype=np.float64), dtype=mat33d, device=device
    )
    d_F0 = wp.array(
        np.ascontiguousarray(F_old, dtype=np.float64), dtype=mat33d, device=device
    )
    d_wo = wp.array(
        np.ascontiguousarray(work_old, dtype=np.float64), dtype=D, device=device
    )
    d_s = wp.empty((6, n), dtype=D, device=device)
    d_e = wp.empty((6, n), dtype=D, device=device)
    d_w = wp.empty((4, n), dtype=D, device=device)
    d_c = wp.empty((6, 6, n), dtype=D, device=device)
    bad = wp.zeros(1, dtype=wp.int32, device=device)
    wp.launch(
        _neohc_batch_kernel,
        n,
        inputs=[D(p[0]), D(p[1]), d_F, d_F0, d_wo, d_s, d_e, d_w, d_c, bad],
        device=device,
    )
    if int(bad.numpy()[0]):
        raise RuntimeError("NEOHC encountered non-positive Jacobian")
    return d_s.numpy(), d_e.numpy(), d_w.numpy(), d_c.numpy()
