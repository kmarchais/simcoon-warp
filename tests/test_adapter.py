"""Exercise the plugin at Simcoon's batch boundary."""

from __future__ import annotations

import subprocess  # ruff: ignore[suspicious-subprocess-import]  # Verify imports in a clean interpreter.
import sys
from importlib import import_module
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

import simcoon_warp as sw

sim: Any = import_module("simcoon")


def _batch() -> dict[str, Any]:
    points = 7
    zero = np.zeros((6, points), order="F")
    increment = np.zeros_like(zero)
    increment[0] = np.linspace(0, 0.006, points)
    increment[3] = np.linspace(-0.001, 0.001, points)
    return {
        "umat_name": "EPICP",
        "etot": zero,
        "Detot": increment,
        "F0": np.empty(0),
        "F1": np.empty(0),
        "sigma": zero.copy(order="F"),
        "DR": np.asfortranarray(np.repeat(np.eye(3)[:, :, None], points, axis=2)),
        "props": np.array([210000.0, 0.3, 0.0, 250.0, 1000.0, 1.0])[:, None],
        "statev": np.zeros((8, points), order="F"),
        "time": 0.0,
        "dtime": 1.0,
        "Wm": np.zeros((4, points), order="F"),
    }


def test_plugin_import_and_compatibility() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from importlib.metadata import entry_points
import simcoon as sim
original = sim.umat
assert "simcoon_warp" not in sys.modules
if hasattr(sim, "get_umat"):
    assert sim.get_umat() is original
    assert "simcoon_warp" not in sys.modules
    provider = sim.get_umat("wp_umat")
    assert "warp" not in sys.modules
else:
    entry, = entry_points(group="simcoon.umat_backends", name="wp_umat")
    provider = entry.load()
import simcoon_warp as sw
assert provider is sw.umat
assert callable(sw.umat)
assert sim.umat is original
laws = ("batch", "elastic", "chaboche", "hyperelastic", "plasticity", "viscoelastic")
assert not any(f"simcoon_warp.{law}" in sys.modules for law in laws)
assert set(sw.__all__) == {"umat", "solid_umat", "eliso", "eliso_device"}
assert callable(sw.eliso)
assert "simcoon_warp.plasticity" not in sys.modules
from simcoon_warp import EPICP, epcha_trial, neohc_trial
from simcoon_warp import plane_tangent, visco_point_update
legacy = EPICP, epcha_trial, neohc_trial, plane_tangent, visco_point_update
assert all(callable(fn) for fn in legacy)
""",
        ],
        check=True,
    )


@pytest.mark.parametrize("exponent", [0.5, 1.0])
def test_simcoon_increment_and_retry(device: str, exponent: float) -> None:
    umat = sim.get_umat("wp_umat") if hasattr(sim, "get_umat") else sw.umat
    batch = _batch()
    batch["props"][-1] = exponent
    for step, factor in enumerate((1.0, -0.75, 1.25)):
        batch["Detot"] = _batch()["Detot"] * factor
        batch["time"] = float(step)
        expected = sim.umat(**batch, tangent_mode=2)
        original = {k: v.copy() for k, v in batch.items() if isinstance(v, np.ndarray)}
        trial = sw.umat(**batch, device=device, tangent_mode=2)
        second = umat(*batch.values(), device=device, start=step == 0, corate=3)
        for actual, ref, retry in zip(trial, expected, second, strict=True):
            np.testing.assert_array_equal(actual, retry)
            np.testing.assert_allclose(actual, ref, atol=1e-8, rtol=1e-8)
            assert actual.flags.f_contiguous
        for key, value in original.items():
            np.testing.assert_array_equal(batch[key], value)
        batch["etot"] += batch["Detot"]
        batch["sigma"], batch["statev"], batch["Wm"], _ = trial


def test_fallback_is_explicit_and_preserves_simcoon_arguments() -> None:
    batch = _batch()
    batch["umat_name"] = "ELISO"
    batch["statev"] = batch["statev"][:1].copy()
    batch["props"] = batch["props"][:3]
    with pytest.raises(NotImplementedError, match="ELISO"):
        sw.umat(**batch)
    expected = sim.umat(**batch, ndi=3, start=True)
    with pytest.warns(RuntimeWarning, match="Using Simcoon"):
        result = sw.umat(**batch, ndi=3, start=True, fallback="simcoon")
    for actual, ref in zip(result, expected, strict=True):
        np.testing.assert_array_equal(actual, ref)


@pytest.mark.parametrize(
    "change",
    [
        {"ndi": 2},
        {"nshr": 1},
        {"tangent_mode": 1},
        {"temp": np.array([293.0])},
        {"F1": np.eye(3)},
        {"kinematic_form": "total"},
        {"corate": 1},
        {"integrator": "other"},
        {"DR": np.zeros((3, 3, 7))},
        {"props": np.ones((6, 7))},
        {"sigma": np.ones((6, 7))},
    ],
)
def test_unsupported_configuration(change: dict[str, Any]) -> None:
    with pytest.raises(NotImplementedError):
        sw.umat(**(_batch() | change))


def test_device_failure_never_changes_provider() -> None:
    batch = _batch()
    batch["DR"] = np.broadcast_to(np.eye(3)[:, :, None], batch["DR"].shape)
    with (
        patch(
            "simcoon_warp.batch.solid_umat", side_effect=RuntimeError("trial failed")
        ),
        pytest.raises(RuntimeError, match="trial failed"),
    ):
        sw.umat(**batch, fallback="simcoon")


def test_late_rotation_and_malformed_history() -> None:
    batch = _batch()
    batch["DR"][0, 1, -1] = 1e-12
    with pytest.raises(NotImplementedError, match="identity"):
        sw.umat(**batch)
    batch = _batch()
    batch["statev"][1] = -1.0
    with pytest.raises(ValueError, match="negative"):
        sw.umat(**batch, start=False, fallback="simcoon")
