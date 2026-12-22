from __future__ import annotations

import numpy as np
import pytest

import simcoon_warp as sw
from benchmarks.cases import umat_case


@pytest.mark.parametrize("nu", [-0.3, 0.0, 0.3, 0.499])
def test_umat(device: str, nu: float) -> None:
    strain = np.asfortranarray(
        np.column_stack((
            np.eye(6),
            np.zeros(6),
            np.random.default_rng(42).normal(size=(6, 257)),
        ))
        * 1e-3
    )
    actual = sw.eliso(strain, 210000.0, nu, device=device)
    assert actual.dtype == np.float64
    np.testing.assert_allclose(
        actual, umat_case(strain, 210000.0, nu)(), rtol=1e-12, atol=1e-10
    )


@pytest.mark.parametrize(
    ("n", "e", "nu", "reason"),
    [(5, 1.0, 0.0, "shape"), (6, 0.0, 0.0, "finite E"), (6, 1.0, 0.5, "nu")],
)
def test_invalid(n: int, e: float, nu: float, reason: str, device: str) -> None:
    with pytest.raises(ValueError, match=reason):
        sw.eliso(np.ones((n, 3)), e, nu, device=device)
