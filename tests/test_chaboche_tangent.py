"""Cross-check the discrete EPCHA derivative without using Warp as reference."""

import numpy as np
import pytest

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


def test_substep_derivative_and_replay(device: str) -> None:
    # Each finite difference changes the interior substep locations too.
    initial = np.zeros((6, 1))
    initial[3] = 0.012
    zero = np.zeros_like(initial)
    stress, state, work, _ = sw.epcha_trial(
        PROPS, zero, initial, zero, np.zeros((33, 1)), np.zeros((4, 1)), device=device
    )
    change = np.array([-0.002, 0.003, 0.001, -0.018, 0.008, -0.003])[:, None]
    limit = 0.0013
    step = 1e-7
    batch = change + step * np.column_stack((np.zeros(6), np.eye(6), -np.eye(6)))
    trial = sw.epcha_trial(
        PROPS,
        np.repeat(initial, 13, axis=1),
        batch,
        *(np.repeat(field, 13, axis=1) for field in (stress, state, work)),
        max_equivalent_increment=limit,
        device=device,
    )
    np.testing.assert_allclose(
        trial[3][:, :, 0],
        (trial[0][:, 1:7] - trial[0][:, 7:]) / (2 * step),
        rtol=2e-6,
        atol=1e-4,
    )
    dev = change.copy()
    dev[:3] -= dev[:3].mean()
    length = np.sqrt((2 * np.sum(dev[:3] ** 2) + np.sum(dev[3:] ** 2)) / 3)
    strain = initial.copy()
    for end in np.append(np.arange(limit, length, limit), length):
        target = initial + change * (end / length)
        stress, state, work, _ = sw.epcha_trial(
            PROPS, strain, target - strain, stress, state, work, device=device
        )
        strain = target
    for actual, expected in zip(trial[:3], (stress, state, work), strict=True):
        np.testing.assert_allclose(actual[:, :1], expected, atol=1e-10, rtol=1e-10)


def test_substep_limit(device: str) -> None:
    zero = np.zeros((6, 1))
    delta = zero.copy()
    delta[3] = 0.012
    with pytest.raises(RuntimeError, match="128 substeps"):
        sw.epcha_trial(
            PROPS,
            zero,
            delta,
            zero,
            np.zeros((33, 1)),
            np.zeros((4, 1)),
            max_equivalent_increment=1e-6,
            device=device,
        )
    with pytest.raises(ValueError, match="positive"):
        sw.SubsteppedChaboche(0.0)


def _exact_shear(plastic: float) -> tuple[float, float]:
    # Prescribe p, integrate the backstresses analytically and recover gamma.
    young, nu, _, strength, q, b, c1, d1, c2, d2 = PROPS
    shear = young / (2 * (1 + nu))
    back = c1 / d1 * (1 - np.exp(-d1 * plastic)) + c2 / d2 * (1 - np.exp(-d2 * plastic))
    exact = (strength + q * (1 - np.exp(-b * plastic)) + back) / np.sqrt(3)
    return float(exact / shear + np.sqrt(3) * plastic), float(exact)


def test_substeps_approach_monotone_shear_solution(device: str) -> None:
    gamma, exact = _exact_shear(0.01)
    zero = np.zeros((6, 2))
    strain = zero.copy()
    strain[3, 0] = gamma
    strain[:3, 1] = 0.001  # No deviatoric strain at the other point.
    errors = []
    for limit in (None, 0.002, 0.00025):
        stress, state, _, _ = sw.epcha_trial(
            PROPS,
            zero,
            strain,
            zero,
            np.zeros((33, 2)),
            np.zeros((4, 2)),
            max_equivalent_increment=limit,
            device=device,
        )
        assert state[1, 1] == 0
        errors.append(abs(stress[3, 0] - exact))
    assert errors[2] < errors[1] < errors[0]
    assert errors[2] / exact < 0.001
