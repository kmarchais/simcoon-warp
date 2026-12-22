import numpy as np
import pytest

from benchmarks.cases import umat_case
from simcoon_warp import eliso


@pytest.mark.parametrize("nu", [-0.3, 0.0, 0.3, 0.499])
def test_umat(device, nu):
    strain = np.asfortranarray(
        np.column_stack((
            np.eye(6),
            np.zeros(6),
            np.random.default_rng(42).normal(size=(6, 257)),
        ))
        * 1e-3
    )
    actual = eliso(strain, 210000.0, nu, device=device)
    assert actual.dtype == np.float64
    np.testing.assert_allclose(
        actual, umat_case(strain, 210000.0, nu)(), rtol=1e-12, atol=1e-10
    )


@pytest.mark.parametrize("n,e,nu", [(5, 1.0, 0.0), (6, 0.0, 0.0), (6, 1.0, 0.5)])
def test_invalid(n, e, nu, device):
    with pytest.raises(ValueError):
        eliso(np.ones((n, 3)), e, nu, device=device)
