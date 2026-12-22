"""Reject inconsistent material histories before any Warp allocation."""

from unittest.mock import patch

import numpy as np
import pytest

from simcoon_warp import epcha_trial, neohc_trial


def test_chaboche_requires_a_full_state_for_each_point() -> None:
    parameters = np.array([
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
    strain = np.zeros((6, 2))
    with (
        patch("warp.array", side_effect=AssertionError("premature device allocation")),
        pytest.raises(ValueError, match="state_old"),
    ):
        epcha_trial(
            parameters, strain, strain, strain, np.zeros((33, 1)), np.zeros((4, 2))
        )


def test_neo_hookean_requires_matching_gradients_and_work() -> None:
    parameters = np.array([3.0, 150.0])
    gradients = np.stack([np.eye(3), np.eye(3)])
    work = np.zeros((4, 2))
    with patch("warp.array", side_effect=AssertionError("premature device allocation")):
        with pytest.raises(ValueError, match="F_old"):
            neohc_trial(parameters, gradients, gradients[:1], work)
        with pytest.raises(ValueError, match="work_old"):
            neohc_trial(parameters, gradients, gradients, work[:, :1])


def test_neo_hookean_rejects_empty_complex_or_nonfinite_inputs() -> None:
    parameters = np.array([3.0, 150.0])
    gradients = np.eye(3)[np.newaxis]
    work = np.zeros((4, 1))
    with pytest.raises(ValueError, match="F_new"):
        neohc_trial(parameters, gradients[:0], gradients[:0], work[:, :0])
    with pytest.raises(ValueError, match="F_old"):
        neohc_trial(parameters, gradients, gradients + 1j, work)
    with pytest.raises(ValueError, match="positive"):
        neohc_trial(np.array([3.0, np.inf]), gradients, gradients, work)
