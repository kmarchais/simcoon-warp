from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import warp as wp

from benchmarks.reference import Reference
from simcoon_warp._typing import kernel
from simcoon_warp.plasticity import EPICP, epicp_plane_point, plane_tangent

if TYPE_CHECKING:
    from simcoon_warp.plasticity import Field
else:
    Field = wp.array2d[wp.float64]


@kernel
def plane_trial(e: Field, out: Field) -> None:
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    p, e0, e1, e2, e3, xx, yy, zz, xy, c0, c1, c2, c3, c4, c5 = epicp_plane_point(
        wp.float64(210000.0) / wp.float64(2.6),
        wp.float64(175000.0),
        wp.float64(250.0),
        wp.float64(1000.0),
        e[0, i],
        e[1, i],
        e[3, i],
        out[0, i],
        out[1, i],
        out[2, i],
        out[3, i],
        out[4, i],
        0,
    )
    out[0, i] = p
    out[1, i] = e0
    out[2, i] = e1
    out[3, i] = e2
    out[4, i] = e3
    out[5, i] = xx
    out[6, i] = yy
    out[7, i] = zz
    out[8, i] = xy
    out[9, i] = c0
    out[10, i] = c1
    out[11, i] = c2
    out[12, i] = c3
    out[13, i] = c4
    out[14, i] = c5


def test_plane_point_against_simcoon_under_reversal(device: str) -> None:
    ref = Reference(12)
    out = wp.zeros((15, 12), dtype=wp.float64, device=device)
    rng = np.random.default_rng(16)
    e = np.zeros((6, 12))
    for level in (1e-4, 0.004, -0.002, 0.0):
        e[[0, 1, 3]] = rng.normal(size=(3, 12)) * level
        wp.launch(
            plane_trial,
            12,
            inputs=[wp.array(e, dtype=wp.float64, device=device), out],
            device=device,
        )
        stress = ref.update(e)
        expected = ref.tangent[[0, 0, 0, 1, 1, 3], [0, 1, 3, 1, 3, 3]]
        result = out.numpy()
        np.testing.assert_allclose(result[:5], ref.state[1:6], rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(result[5:9], stress[:4], rtol=1e-10, atol=1e-8)
        np.testing.assert_allclose(result[9:], expected, rtol=1e-9, atol=1e-7)


def test_history(device: str) -> None:
    n = 48
    law = EPICP(n, 210000.0, 0.3, 250.0, 1000.0, device=device)
    ref = Reference(n)
    rng = np.random.default_rng(42)
    direction = rng.normal(size=(6, n))
    direction[:, :6] = np.eye(6)
    for level in (0.0001, 0.003, 0.004, 0.002, -0.003, 0.0):
        e = direction * level
        previous = wp.clone(law.state)
        actual = law.update(wp.array(e, dtype=wp.float64, device=device)).numpy()
        np.testing.assert_allclose(actual, ref.update(e), rtol=1e-10, atol=1e-8)
        c = wp.empty_like(law.stress)
        wp.launch(
            plane_tangent,
            n,
            inputs=[previous, law.state, law.stress, c, *law.params],
            device=device,
        )
        expected = ref.tangent[[0, 0, 0, 1, 1, 3], [0, 1, 3, 1, 3, 3]]
        np.testing.assert_allclose(c.numpy(), expected, rtol=1e-9, atol=1e-7)
        np.testing.assert_allclose(law.state.numpy(), ref.state, rtol=1e-10, atol=1e-12)


def test_float32_material(device: str) -> None:
    n = 48
    law = EPICP(n, 210000.0, 0.3, 250.0, 1000.0, device=device, dtype=wp.float32)
    reference = Reference(n)
    direction = np.random.default_rng(42).normal(size=(6, n))
    for level in (0.0001, 0.003, 0.004, 0.002, -0.003, 0.0):
        e = direction * level
        actual = law.update(wp.array(e, dtype=wp.float32, device=device)).numpy()
        assert actual.dtype == np.float32
        np.testing.assert_allclose(actual, reference.update(e), rtol=1e-5, atol=1e-3)
        np.testing.assert_allclose(
            law.state.numpy(), reference.state, rtol=1e-5, atol=1e-8
        )
