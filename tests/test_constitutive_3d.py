"""Verify 3D Warp constitutive laws against upstream Simcoon UMATs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import simcoon as sim
import warp as wp

from simcoon_warp._typing import kernel
from simcoon_warp.chaboche import epcha_consistent_tangent, epcha_trial, load_voigt
from simcoon_warp.hyperelastic import neohc_trial
from simcoon_warp.plasticity import epicp_3d_point, vec6d
from simcoon_warp.viscoelastic import (
    M,
    visco_coefficients,
    visco_point_update,
)

pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA required")

if TYPE_CHECKING:
    Arr2D = Arr3D = ArrM = Arr2DM = Any
else:
    Arr2D = wp.array2d[wp.float64]
    Arr3D = wp.array3d[wp.float64]
    ArrM = wp.array[M]
    Arr2DM = wp.array2d[M]


def _simcoon_step(
    law: str,
    props: np.ndarray,
    e_old: np.ndarray,
    de: np.ndarray,
    s_old: np.ndarray,
    v_old: np.ndarray,
    w_old: np.ndarray,
    dt: float = 0.25,
    gradient: np.ndarray | None = None,
    old_gradient: np.ndarray | None = None,
    kinematic_form: str | None = None,
    tangent_output: str = "box",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = e_old.shape[1]
    eye = np.broadcast_to(np.eye(3)[:, :, None], (3, 3, n)).copy()
    f0_arr = (
        eye
        if old_gradient is None
        else np.ascontiguousarray(np.transpose(old_gradient, (1, 2, 0)))
    )
    f1_arr = (
        eye
        if gradient is None
        else np.ascontiguousarray(np.transpose(gradient, (1, 2, 0)))
    )
    props_f = np.asfortranarray(props[:, None])
    kwargs = {}
    if kinematic_form is not None:
        kwargs["kinematic_form"] = kinematic_form
    res = sim.umat(  # ty: ignore[missing-attribute]
        law,
        np.asfortranarray(e_old),
        np.asfortranarray(de),
        f0_arr,
        f1_arr,
        np.asfortranarray(s_old),
        eye,
        props_f,
        np.asfortranarray(v_old),
        0.0,
        dt,
        np.asfortranarray(w_old),
        ndi=3,
        nshr=3,
        n_threads=1,
        tangent_mode=2,
        tangent_output=tangent_output,
        start=False,
        **kwargs,
    )
    return res[0], res[1], res[2], res[3]


@kernel
def _standalone_tangent(delta: Arr2D, state: Arr2D, result: Arr3D) -> None:
    point = int(wp.tid())  # ty: ignore[invalid-argument-type]  # 1D launch.
    ok, tangent = epcha_consistent_tangent(
        wp.float64(70000.0),
        wp.float64(0.3),
        wp.float64(200.0),
        wp.float64(100.0),
        wp.float64(10.0),
        wp.float64(5000.0),
        wp.float64(50.0),
        wp.float64(2000.0),
        wp.float64(20.0),
        vec6d(),
        load_voigt(delta, 0, point),
        wp.float64(0.0),
        vec6d(),
        vec6d(),
        vec6d(),
        state[1, point],
        point,
    )
    if ok != 0:
        for i in range(6):
            for j in range(6):
                result[i, j, point] = tangent[i, j]


def test_standalone_epcha_tangent_matches_elastic_and_plastic_batches() -> None:
    props = np.array([
        70000.0,
        0.3,
        0.0,
        200.0,
        100.0,
        10.0,
        5000.0,
        50.0,
        2000.0,
        20.0,
    ])
    zero = np.zeros((6, 3))
    delta = zero.copy()
    delta[3] = [0.01, 1.0e-6, -0.01]
    _, state, _, expected = epcha_trial(
        props, zero, delta, zero, np.zeros((33, 3)), np.zeros((4, 3))
    )
    assert state[1, 0] > 0
    assert state[1, 1] == 0
    assert state[1, 2] > 0
    expected[:, :, 1:] = 0.5 * (expected[:, :, 1:] + expected.swapaxes(0, 1)[:, :, 1:])
    with wp.ScopedDevice("cuda:0"):
        out = wp.zeros((6, 6, 3), dtype=wp.float64)
        wp.launch(
            _standalone_tangent, 3, inputs=[wp.array(delta), wp.array(state), out]
        )
        np.testing.assert_allclose(out.numpy(), expected, rtol=1e-12, atol=1e-10)


def test_epcha_matches_simcoon_multiaxial_cyclic() -> None:
    props = np.array([
        70000.0,
        0.3,
        0.0,
        200.0,
        100.0,
        10.0,
        5000.0,
        50.0,
        2000.0,
        20.0,
    ])
    n = 4
    rng = np.random.default_rng(7)
    base = np.array([
        [0.008, -0.004, 0.006, -0.002],
        [-0.003, 0.007, -0.002, 0.005],
        [-0.002, -0.001, 0.004, -0.003],
        [0.010, -0.008, 0.005, 0.009],
        [0.004, 0.006, -0.007, 0.002],
        [-0.005, 0.003, 0.008, -0.006],
    ])
    factors = [0.6, 0.5, -0.9, -0.4, 0.7]
    e_old = np.zeros((6, n))
    s_old = np.zeros((6, n))
    v_old = np.zeros((33, n))
    w_old = np.zeros((4, n))
    s_ref = s_old.copy()
    v_ref = v_old.copy()
    w_ref = w_old.copy()

    for f in factors:
        de = base * f + rng.normal(0.0, 1e-4, size=(6, n))
        s_wp, v_wp, w_wp, c_wp = epcha_trial(
            props, e_old, de, s_old, v_old, w_old, symmetrize=False
        )
        s_u, v_u, w_u, _ = _simcoon_step("EPCHA", props, e_old, de, s_ref, v_ref, w_ref)
        np.testing.assert_allclose(s_wp, s_u, rtol=1e-9, atol=1e-6)
        np.testing.assert_allclose(v_wp[:20], v_u[:20], rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(w_wp, w_u, rtol=1e-8, atol=1e-8)

        # Verify algorithmic tangent against central differences of the discrete map
        eps = 1e-7
        for col in range(6):
            de_p = de.copy()
            de_p[col] += eps
            de_m = de.copy()
            de_m[col] -= eps
            s_p, _, _, _ = epcha_trial(props, e_old, de_p, s_old, v_old, w_old)
            s_m, _, _, _ = epcha_trial(props, e_old, de_m, s_old, v_old, w_old)
            fd_col = (s_p - s_m) / (2 * eps)
            np.testing.assert_allclose(c_wp[:, col, :], fd_col, rtol=1e-7, atol=1e-4)

        e_old += de
        s_old, v_old, w_old = s_wp, v_wp, w_wp
        s_ref, v_ref, w_ref = np.asarray(s_u), np.asarray(v_u), np.asarray(w_u)


def test_neohc_matches_simcoon_finite_strain() -> None:
    props = np.array([3.0, 150.0])
    old_gradient = np.broadcast_to(np.eye(3), (3, 3, 3)).copy()
    new_gradient = np.array([
        [[1.15, 0.25, -0.05], [0.02, 0.94, 0.08], [-0.03, 0.04, 0.96]],
        [[0.92, -0.18, 0.10], [0.12, 1.12, -0.06], [0.05, -0.04, 1.03]],
        [[1.0, 0.3, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    ])
    w0 = np.zeros((4, 3))
    s_wp, e_wp, w_wp, c_wp = neohc_trial(props, new_gradient, old_gradient, w0)

    e0 = np.zeros((6, 3))
    s_ref = np.zeros((6, 3))
    v_ref = np.zeros((1, 3))
    s_u, _v_u, w_u, c_u = _simcoon_step(
        "NEOHC",
        props,
        e0,
        e_wp,
        s_ref,
        v_ref,
        w0,
        gradient=new_gradient,
        old_gradient=old_gradient,
        kinematic_form="total",
        tangent_output="material",
    )
    np.testing.assert_allclose(s_wp, s_u, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(w_wp, w_u, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(c_wp, c_u, rtol=1e-11, atol=1e-11)


@kernel
def _test_epicp3d_k(
    e_new: Arr2D,
    e_old: Arr2D,
    s_old: Arr2D,
    v_old: Arr2D,
    bulk: wp.float64,
    g: wp.float64,
    sy: wp.float64,
    h: wp.float64,
    root: bool,  # ruff: ignore[boolean-annotated-positional-parameter]  # Positional Warp launch.
    s_out: Arr2D,
    v_out: Arr2D,
    w_out: Arr2D,
    c_out: Arr3D,
) -> None:
    q = wp.tid()
    en = vec6d(
        e_new[0, q], e_new[1, q], e_new[2, q], e_new[3, q], e_new[4, q], e_new[5, q]
    )
    eo = vec6d(
        e_old[0, q], e_old[1, q], e_old[2, q], e_old[3, q], e_old[4, q], e_old[5, q]
    )
    so = vec6d(
        s_old[0, q], s_old[1, q], s_old[2, q], s_old[3, q], s_old[4, q], s_old[5, q]
    )
    ep0 = vec6d(
        v_old[2, q], v_old[3, q], v_old[4, q], v_old[5, q], v_old[6, q], v_old[7, q]
    )
    sn, pn, epn, c, w0, w1, w2, w3 = epicp_3d_point(
        en, eo, so, v_old[1, q], ep0, bulk, g, sy, h, root
    )
    v_out[0, q] = v_old[0, q]
    v_out[1, q] = pn
    for k in range(6):
        s_out[k, q] = sn[k]
        v_out[2 + k, q] = epn[k]
    w_out[0, q] = w0
    w_out[1, q] = w1
    w_out[2, q] = w2
    w_out[3, q] = w3
    for i in range(6):
        for j in range(6):
            c_out[i, j, q] = c[i, j]


@pytest.mark.parametrize("exponent", [1.0, 0.5])
def test_epicp_3d_matches_simcoon(exponent: float) -> None:
    props = np.array([210000.0, 0.3, 0.0, 250.0, 1000.0, exponent])
    e0 = np.zeros((6, 2))
    de = np.array([
        [0.004, -0.003],
        [-0.001, 0.002],
        [0.0005, -0.001],
        [0.005, 0.004],
        [-0.002, 0.003],
        [0.001, -0.004],
    ])
    s0 = np.zeros((6, 2))
    v0 = np.zeros((8, 2))
    w0 = np.zeros((4, 2))
    s_u, v_u, w_u, c_u = _simcoon_step("EPICP", props, e0, de, s0, v0, w0)

    bulk = props[0] / (3 * (1 - 2 * props[1]))
    g = props[0] / (2 * (1 + props[1]))
    d_en = wp.array(de, dtype=wp.float64, device="cuda:0")
    d_eo = wp.array(e0, dtype=wp.float64, device="cuda:0")
    d_so = wp.array(s0, dtype=wp.float64, device="cuda:0")
    d_vo = wp.array(v0, dtype=wp.float64, device="cuda:0")
    d_sn = wp.empty((6, 2), dtype=wp.float64, device="cuda:0")
    d_vn = wp.empty((8, 2), dtype=wp.float64, device="cuda:0")
    d_wn = wp.empty((4, 2), dtype=wp.float64, device="cuda:0")
    d_cn = wp.empty((6, 6, 2), dtype=wp.float64, device="cuda:0")
    wp.launch(
        _test_epicp3d_k,
        2,
        inputs=[
            d_en,
            d_eo,
            d_so,
            d_vo,
            wp.float64(bulk),
            wp.float64(g),
            wp.float64(props[3]),
            wp.float64(props[4]),
            exponent == 0.5,
            d_sn,
            d_vn,
            d_wn,
            d_cn,
        ],
        device="cuda:0",
    )
    np.testing.assert_allclose(d_sn.numpy(), s_u, rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(d_vn.numpy(), v_u, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(d_wn.numpy(), w_u, rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(d_cn.numpy(), c_u, rtol=1e-10, atol=1e-8)


@kernel
def _test_visco_k(
    strain: ArrM,
    mat: Arr2D,
    zener: int,
    dt: wp.float64,
    ev_old: Arr2DM,
    ev_new: Arr2DM,
    acc_old: Arr2D,
    acc_new: Arr2D,
    prev_e: ArrM,
    prev_s: ArrM,
    w_old: Arr2D,
    w_new: Arr2D,
    s_out: ArrM,
) -> None:
    t = int(wp.tid())  # ty: ignore[invalid-argument-type]
    s_out[t] = visco_point_update(
        t,
        0,
        strain[t],
        mat,
        zener,
        dt,
        ev_old,
        ev_new,
        acc_old,
        acc_new,
        prev_e,
        prev_s,
        w_old,
        w_new,
        1,
    )


@pytest.mark.parametrize(
    ("law", "props"),
    [
        ("ZENER_closed", np.array([3000.0, 0.3, 0.0, 1000.0, 0.25, 200.0, 100.0])),
        (
            "PRONK_closed",
            np.array([
                3000.0,
                0.3,
                0.0,
                2.0,
                1000.0,
                0.25,
                200.0,
                100.0,
                500.0,
                0.2,
                400.0,
                250.0,
            ]),
        ),
    ],
)
def test_visco_matches_simcoon(law: str, props: np.ndarray) -> None:
    dt = 0.25
    mat, (kb, gb) = visco_coefficients(law, dt, props)
    nb = len(mat) - 1
    z = law == "ZENER_closed"
    e_voigt = np.array([[0.01], [-0.002], [0.001], [0.004], [-0.003], [0.002]])
    e_mat = np.array([
        [[0.01, 0.002, -0.0015], [0.002, -0.002, 0.001], [-0.0015, 0.001, 0.001]]
    ])
    n_sv = 8 if z else 7 + 7 * nb
    s_u, _v_u, w_u, c_u = _simcoon_step(
        law,
        props,
        np.zeros((6, 1)),
        e_voigt,
        np.zeros((6, 1)),
        np.zeros((n_sv, 1)),
        np.zeros((4, 1)),
        dt=dt,
    )
    d_e = wp.array(e_mat, dtype=M, device="cuda:0")
    d_mat = wp.array(mat, dtype=wp.float64, device="cuda:0")
    ev0 = wp.zeros((1, nb), dtype=M, device="cuda:0")
    ev1 = wp.zeros((1, nb), dtype=M, device="cuda:0")
    acc0 = wp.zeros((1, nb), dtype=wp.float64, device="cuda:0")
    acc1 = wp.zeros((1, nb), dtype=wp.float64, device="cuda:0")
    pe = wp.zeros(1, dtype=M, device="cuda:0")
    ps = wp.zeros(1, dtype=M, device="cuda:0")
    w0 = wp.zeros((4, 1), dtype=wp.float64, device="cuda:0")
    w1 = wp.zeros((4, 1), dtype=wp.float64, device="cuda:0")
    so = wp.zeros(1, dtype=M, device="cuda:0")
    wp.launch(
        _test_visco_k,
        1,
        inputs=[
            d_e,
            d_mat,
            int(z),
            wp.float64(dt),
            ev0,
            ev1,
            acc0,
            acc1,
            pe,
            ps,
            w0,
            w1,
            so,
        ],
        device="cuda:0",
    )
    sm = so.numpy()[0]
    s_wp = np.array([
        [sm[0, 0]],
        [sm[1, 1]],
        [sm[2, 2]],
        [sm[0, 1]],
        [sm[0, 2]],
        [sm[1, 2]],
    ])
    np.testing.assert_allclose(s_wp, s_u, rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(w1.numpy(), w_u, rtol=1e-12, atol=1e-10)
    # Check tangent modulus matches Simcoon
    lam = kb - 2 * gb / 3
    c_expected = np.diag([2 * gb] * 3 + [gb] * 3)
    c_expected[:3, :3] += lam
    np.testing.assert_allclose(c_expected, c_u[:, :, 0], rtol=1e-12, atol=1e-10)
