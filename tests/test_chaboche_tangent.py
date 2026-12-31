"""Cross-check the discrete EPCHA derivative without using Warp as reference."""

import numpy as np

import simcoon_warp as sw
from examples.chaboche_tangent import PROPS, compare


def test_native_stress_derivative_after_reversal(device: str) -> None:
    compare(device)


def test_transverse_shear_identity(device: str) -> None:
    # For virgin isotropic J2 plasticity, the shear stress vector is parallel
    # to the shear strain vector. A transverse perturbation only rotates it
    # to first order, so d(tau_xz)/d(gamma_xz) = tau_xy/gamma_xy.
    increment = np.zeros((6, 2))
    increment[3] = [0.01, -0.01]
    zero = np.zeros_like(increment)
    stress, state, _, tangent = sw.epcha_trial(
        PROPS, zero, increment, zero, np.zeros((33, 2)), np.zeros((4, 2)), device=device
    )
    assert np.all(state[1] > 0)
    np.testing.assert_allclose(tangent[4, 4], stress[3] / increment[3], rtol=1e-12)
