"""Small-strain 3D Chaboche plasticity (Simcoon EPCHA) in pure Warp FP64."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp

D = wp.float64
vec6d = wp.types.vector(6, D)
mat66d = wp.types.matrix((6, 6), D)

if TYPE_CHECKING:
    Array1D = Array2D = Array3D = Any
else:
    Array1D = wp.array[D]
    Array2D = wp.array2d[D]
    Array3D = wp.array3d[D]


@wp.func
def _epcha_primal(
    p0: D,
    p1: D,
    p3: D,
    p4: D,
    p5: D,
    p6: D,
    p7: D,
    p8: D,
    p9: D,
    e_old: vec6d,
    de: vec6d,
    p_old: D,
    ep_old: vec6d,
    a1_old: vec6d,
    a2_old: vec6d,
):
    """Cutting-plane Fischer-Burmeister return map matching Simcoon EPCHA."""
    g = p0 / (D(2.0) * (D(1.0) + p1))
    lam = D(2.0) * g * p1 / (D(1.0) - D(2.0) * p1)
    p_cur = p_old
    ep = ep_old
    a1 = a1_old
    a2 = a2_old
    dp = D(0.0)
    den = D(0.0)
    ok = wp.int32(1)  # Mutable loop flag in Warp codegen.
    n_vec = vec6d(D(0.0))
    out = vec6d(D(0.0))

    for it in range(100):
        tr = (
            (e_old[0] + de[0] - ep[0])
            + (e_old[1] + de[1] - ep[1])
            + (e_old[2] + de[2] - ep[2])
        )
        mean = D(0.0)
        for k in range(6):
            w = D(1.0) if k < 3 else D(0.5)
            s_k = D(2.0) * g * w * (e_old[k] + de[k] - ep[k]) + (
                lam * tr if k < 3 else D(0.0)
            )
            out[k] = s_k
            n_k = s_k - (D(2.0) / D(3.0)) * w * (p6 * a1[k] + p8 * a2[k])
            n_vec[k] = n_k
            if k < 3:
                mean += n_k / D(3.0)
        q2 = D(0.0)
        for k in range(6):
            nk = n_vec[k] - (mean if k < 3 else D(0.0))
            n_vec[k] = nk
            q2 += nk * nk * (D(1.0) if k < 3 else D(2.0))
        q = wp.sqrt(D(1.5) * q2)
        exp_val = wp.exp(-p5 * p_cur)
        phi = q - p3 - p4 * (D(1.0) - exp_val)
        if dp == D(0.0) and phi <= D(0.0):
            break
        if not (q > D(0.0)):
            ok = 0
            break
        den = D(3.0) * g + p4 * p5 * exp_val
        for k in range(6):
            w = D(1.0) if k < 3 else D(0.5)
            nk = n_vec[k] * (D(1.5) / (w * q))
            n_vec[k] = nk
            den += (D(2.0) / D(3.0)) * p6 * nk * w * (nk - p7 * a1[k])
            den += (D(2.0) / D(3.0)) * p8 * nk * w * (nk - p9 * a2[k])
        z = dp * den
        r = wp.sqrt(phi * phi + z * z)
        if r == D(0.0):
            break
        fb = r + phi - z
        ds = fb / (den * (D(2.0) + (phi - z) / r))
        dp += ds
        p_cur += ds
        for k in range(6):
            nk = n_vec[k]
            ep[k] = ep[k] + ds * nk
            a1[k] = a1[k] + ds * (nk - p7 * a1[k])
            a2[k] = a2[k] + ds * (nk - p9 * a2[k])
        if wp.abs(fb) < D(1e-9) * p3:
            break
        if it == 99:
            ok = 0

    tr = (
        (e_old[0] + de[0] - ep[0])
        + (e_old[1] + de[1] - ep[1])
        + (e_old[2] + de[2] - ep[2])
    )
    for k in range(6):
        out[k] = (D(2.0) * g if k < 3 else g) * (e_old[k] + de[k] - ep[k]) + (
            lam * tr if k < 3 else D(0.0)
        )
    return ok, p_cur, ep, a1, a2, out, dp, den, n_vec


@wp.func
def _epcha_dual_col(
    p0: D,
    p1: D,
    p3: D,
    p4: D,
    p5: D,
    p6: D,
    p7: D,
    p8: D,
    p9: D,
    e_old: vec6d,
    de: vec6d,
    p_old: D,
    ep_old: vec6d,
    a1_old: vec6d,
    a2_old: vec6d,
    col: int,
):
    """Forward-mode directional derivative of the cutting-plane update."""
    g = p0 / (D(2.0) * (D(1.0) + p1))
    lam = D(2.0) * g * p1 / (D(1.0) - D(2.0) * p1)
    de_d = vec6d(D(0.0))
    de_d[col] = D(1.0)

    pv = p_old
    pd = D(0.0)
    epv = ep_old
    epd = vec6d(D(0.0))
    a1v = a1_old
    a1d = vec6d(D(0.0))
    a2v = a2_old
    a2d = vec6d(D(0.0))
    dpv = D(0.0)
    dpd = D(0.0)
    nv = vec6d(D(0.0))
    nd = vec6d(D(0.0))
    ok = wp.int32(1)  # Mutable loop flag in Warp codegen.

    for it in range(100):
        trv = (
            (e_old[0] + de[0] - epv[0])
            + (e_old[1] + de[1] - epv[1])
            + (e_old[2] + de[2] - epv[2])
        )
        trd = (de_d[0] - epd[0]) + (de_d[1] - epd[1]) + (de_d[2] - epd[2])
        mv = D(0.0)
        md = D(0.0)
        for k in range(6):
            w = D(1.0) if k < 3 else D(0.5)
            sv = D(2.0) * g * w * (e_old[k] + de[k] - epv[k]) + (
                lam * trv if k < 3 else D(0.0)
            )
            sd = D(2.0) * g * w * (de_d[k] - epd[k]) + (lam * trd if k < 3 else D(0.0))
            nvk = sv - (D(2.0) / D(3.0)) * w * (p6 * a1v[k] + p8 * a2v[k])
            ndk = sd - (D(2.0) / D(3.0)) * w * (p6 * a1d[k] + p8 * a2d[k])
            nv[k] = nvk
            nd[k] = ndk
            if k < 3:
                mv += nvk / D(3.0)
                md += ndk / D(3.0)
        q2v = D(0.0)
        q2d = D(0.0)
        for k in range(6):
            nvk = nv[k] - (mv if k < 3 else D(0.0))
            ndk = nd[k] - (md if k < 3 else D(0.0))
            nv[k] = nvk
            nd[k] = ndk
            wt = D(1.0) if k < 3 else D(2.0)
            q2v += nvk * nvk * wt
            q2d += D(2.0) * nvk * ndk * wt
        qv = wp.sqrt(D(1.5) * q2v)
        qd = (D(1.5) * q2d) / (D(2.0) * qv) if qv > D(0.0) else D(0.0)
        ev = wp.exp(-p5 * pv)
        ed = ev * (-p5 * pd)
        phiv = qv - p3 - p4 * (D(1.0) - ev)
        phid = qd + p4 * ed
        if dpv == D(0.0) and phiv <= D(0.0):
            break
        if not (qv > D(0.0)):
            ok = 0
            break
        denv = D(3.0) * g + p4 * p5 * ev
        dend = p4 * p5 * ed
        for k in range(6):
            w = D(1.0) if k < 3 else D(0.5)
            # n_k = n_k * (1.5 / (w * q))
            c_scale = D(1.5) / w
            nvk = nv[k] * c_scale / qv
            ndk = (nd[k] * c_scale - nvk * qd) / qv
            nv[k] = nvk
            nd[k] = ndk
            t1v = nvk - p7 * a1v[k]
            t1d = ndk - p7 * a1d[k]
            denv += (D(2.0) / D(3.0)) * p6 * w * nvk * t1v
            dend += (D(2.0) / D(3.0)) * p6 * w * (ndk * t1v + nvk * t1d)
            t2v = nvk - p9 * a2v[k]
            t2d = ndk - p9 * a2d[k]
            denv += (D(2.0) / D(3.0)) * p8 * w * nvk * t2v
            dend += (D(2.0) / D(3.0)) * p8 * w * (ndk * t2v + nvk * t2d)
        zv = dpv * denv
        zd = dpd * denv + dpv * dend
        r2v = phiv * phiv + zv * zv
        rv = wp.sqrt(r2v)
        if rv == D(0.0):
            break
        rd = (phiv * phid + zv * zd) / rv
        fbv = rv + phiv - zv
        fbd = rd + phid - zd
        # denom = den * (2 + (phi - z) / r)
        qv_pz = (phiv - zv) / rv
        qd_pz = ((phid - zd) - qv_pz * rd) / rv
        dv_tot = denv * (D(2.0) + qv_pz)
        dd_tot = dend * (D(2.0) + qv_pz) + denv * qd_pz
        dsv = fbv / dv_tot
        dsd = (fbd - dsv * dd_tot) / dv_tot
        dpv += dsv
        dpd += dsd
        pv += dsv
        pd += dsd
        for k in range(6):
            nvk = nv[k]
            ndk = nd[k]
            epv[k] = epv[k] + dsv * nvk
            epd[k] = epd[k] + (dsd * nvk + dsv * ndk)
            t1v = nvk - p7 * a1v[k]
            t1d = ndk - p7 * a1d[k]
            a1v[k] = a1v[k] + dsv * t1v
            a1d[k] = a1d[k] + (dsd * t1v + dsv * t1d)
            t2v = nvk - p9 * a2v[k]
            t2d = ndk - p9 * a2d[k]
            a2v[k] = a2v[k] + dsv * t2v
            a2d[k] = a2d[k] + (dsd * t2v + dsv * t2d)
        if wp.abs(fbv) < D(1e-9) * p3:
            break
        if it == 99:
            ok = 0

    trd = (de_d[0] - epd[0]) + (de_d[1] - epd[1]) + (de_d[2] - epd[2])
    ds_col = vec6d(D(0.0))
    for k in range(6):
        ds_col[k] = (D(2.0) * g if k < 3 else g) * (de_d[k] - epd[k]) + (
            lam * trd if k < 3 else D(0.0)
        )
    return ok, ds_col


@wp.func
def epcha_consistent_tangent(
    p0: D,
    p1: D,
    p3: D,
    p4: D,
    p5: D,
    p6: D,
    p7: D,
    p8: D,
    p9: D,
    e_old: vec6d,
    de: vec6d,
    p_old: D,
    ep_old: vec6d,
    a1_old: vec6d,
    a2_old: vec6d,
    dp: D,
    symmetrize: int,
):
    """Return (ok, 6x6 algorithmic tangent) matching Simcoon EPCHA."""
    g = p0 / (D(2.0) * (D(1.0) + p1))
    lam = D(2.0) * g * p1 / (D(1.0) - D(2.0) * p1)
    c = mat66d(D(0.0))
    if dp <= D(0.0):
        for k in range(6):
            for l in range(6):
                val = (lam if (k < 3 and l < 3) else D(0.0)) + (
                    (D(2.0) * g if k < 3 else g) if k == l else D(0.0)
                )
                c[k, l] = val
        return 1, c

    ok = wp.int32(1)  # Mutable loop flag in Warp codegen.
    for col in range(6):
        ok_c, dcol = _epcha_dual_col(
            p0,
            p1,
            p3,
            p4,
            p5,
            p6,
            p7,
            p8,
            p9,
            e_old,
            de,
            p_old,
            ep_old,
            a1_old,
            a2_old,
            col,
        )
        if ok_c == 0:
            ok = 0
        for row in range(6):
            c[row, col] = dcol[row]

    if symmetrize != 0:
        for i in range(6):
            for j in range(i):
                avg = D(0.5) * (c[i, j] + c[j, i])
                c[i, j] = avg
                c[j, i] = avg
    return ok, c


@wp.func
def epcha_work_increments(
    p4: D,
    p5: D,
    p6: D,
    p8: D,
    de: vec6d,
    s_old: vec6d,
    s_new: vec6d,
    p_old: D,
    p_new: D,
    ep_old: vec6d,
    ep_new: vec6d,
    a1_old: vec6d,
    a1_new: vec6d,
    a2_old: vec6d,
    a2_new: vec6d,
):
    """Return (dw_total, dw_elastic, dw_stored, dw_dissipated)."""
    dw = D(0.0)
    plastic = D(0.0)
    stored = D(0.0)
    for k in range(6):
        w = D(1.0) if k < 3 else D(0.5)
        avg = D(0.5) * (s_old[k] + s_new[k])
        dw += avg * de[k]
        plastic += avg * (ep_new[k] - ep_old[k])
        stored += (p6 * w / D(3.0)) * (a1_new[k] * a1_new[k] - a1_old[k] * a1_old[k])
        stored += (p8 * w / D(3.0)) * (a2_new[k] * a2_new[k] - a2_old[k] * a2_old[k])
    dp = p_new - p_old
    iso = D(0.5) * p4 * (D(2.0) - wp.exp(-p5 * p_old) - wp.exp(-p5 * p_new)) * dp
    return dw, dw - plastic + stored, iso, plastic - stored - iso


@wp.kernel
def _epcha_batch_kernel(
    props: Array1D,
    e_old: Array2D,
    de: Array2D,
    s_old: Array2D,
    v_old: Array2D,
    w_old: Array2D,
    s_new: Array2D,
    v_new: Array2D,
    w_new: Array2D,
    tang: Array3D,
    symmetrize: int,
    bad: wp.array[wp.int32],
):
    q = wp.tid()
    eo = vec6d(
        e_old[0, q], e_old[1, q], e_old[2, q], e_old[3, q], e_old[4, q], e_old[5, q]
    )
    inc = vec6d(de[0, q], de[1, q], de[2, q], de[3, q], de[4, q], de[5, q])
    so = vec6d(
        s_old[0, q], s_old[1, q], s_old[2, q], s_old[3, q], s_old[4, q], s_old[5, q]
    )
    ep0 = vec6d(
        v_old[2, q], v_old[3, q], v_old[4, q], v_old[5, q], v_old[6, q], v_old[7, q]
    )
    a10 = vec6d(
        v_old[8, q], v_old[9, q], v_old[10, q], v_old[11, q], v_old[12, q], v_old[13, q]
    )
    a20 = vec6d(
        v_old[14, q],
        v_old[15, q],
        v_old[16, q],
        v_old[17, q],
        v_old[18, q],
        v_old[19, q],
    )
    p_old = v_old[1, q]
    ok, p_new, ep_new, a1_new, a2_new, s_out, dp, _den, _n = _epcha_primal(
        props[0],
        props[1],
        props[3],
        props[4],
        props[5],
        props[6],
        props[7],
        props[8],
        props[9],
        eo,
        inc,
        p_old,
        ep0,
        a10,
        a20,
    )
    if ok == 0:
        wp.atomic_max(bad, 0, 1)  # ty: ignore[invalid-argument-type]
        return
    ok_t, c = epcha_consistent_tangent(
        props[0],
        props[1],
        props[3],
        props[4],
        props[5],
        props[6],
        props[7],
        props[8],
        props[9],
        eo,
        inc,
        p_old,
        ep0,
        a10,
        a20,
        dp,
        symmetrize,
    )
    if ok_t == 0:
        wp.atomic_max(bad, 0, 1)  # ty: ignore[invalid-argument-type]
        return
    dw0, dw1, dw2, dw3 = epcha_work_increments(
        props[4],
        props[5],
        props[6],
        props[8],
        inc,
        so,
        s_out,
        p_old,
        p_new,
        ep0,
        ep_new,
        a10,
        a1_new,
        a20,
        a2_new,
    )
    v_new[0, q] = v_old[0, q]
    v_new[1, q] = p_new
    for k in range(6):
        s_new[k, q] = s_out[k]
        v_new[2 + k, q] = ep_new[k]
        v_new[8 + k, q] = a1_new[k]
        v_new[14 + k, q] = a2_new[k]
    for k in range(20, 33):
        v_new[k, q] = v_old[k, q]
    w_new[0, q] = w_old[0, q] + dw0
    w_new[1, q] = w_old[1, q] + dw1
    w_new[2, q] = w_old[2, q] + dw2
    w_new[3, q] = w_old[3, q] + dw3
    for i in range(6):
        for j in range(6):
            tang[i, j, q] = c[i, j]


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
    """Evaluate one EPCHA trial batch on Warp and return (stress, state, work, tangent)."""
    p = np.asarray(props, dtype=np.float64)
    if p.shape != (10,) or p[2] != 0.0:
        raise ValueError("EPCHA requires 10 isothermal properties with alpha == 0")
    n = strain_old.shape[1]
    d_props = wp.array(p, dtype=D, device=device)
    d_eo = wp.array(
        np.ascontiguousarray(strain_old, dtype=np.float64), dtype=D, device=device
    )
    d_de = wp.array(
        np.ascontiguousarray(dstrain, dtype=np.float64), dtype=D, device=device
    )
    d_so = wp.array(
        np.ascontiguousarray(stress_old, dtype=np.float64), dtype=D, device=device
    )
    d_vo = wp.array(
        np.ascontiguousarray(state_old, dtype=np.float64), dtype=D, device=device
    )
    d_wo = wp.array(
        np.ascontiguousarray(work_old, dtype=np.float64), dtype=D, device=device
    )
    d_sn = wp.empty((6, n), dtype=D, device=device)
    d_vn = wp.empty((33, n), dtype=D, device=device)
    d_wn = wp.empty((4, n), dtype=D, device=device)
    d_c = wp.empty((6, 6, n), dtype=D, device=device)
    bad = wp.zeros(1, dtype=wp.int32, device=device)
    wp.launch(
        _epcha_batch_kernel,
        n,
        inputs=[
            d_props,
            d_eo,
            d_de,
            d_so,
            d_vo,
            d_wo,
            d_sn,
            d_vn,
            d_wn,
            d_c,
            int(symmetrize),
            bad,
        ],
        device=device,
    )
    if int(bad.numpy()[0]):
        raise RuntimeError("EPCHA return map failed to converge")
    return d_sn.numpy(), d_vn.numpy(), d_wn.numpy(), d_c.numpy()
