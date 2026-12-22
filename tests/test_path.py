"""An installed path backend must reproduce all fields of the native history."""

from importlib.metadata import entry_points
from inspect import signature

import numpy as np
import pytest
from simcoon import solver


def test_installed_backend() -> None:
    (entry,) = entry_points(group="simcoon.solver_backends", name="wp_eliso")
    assert callable(entry.load())


pytest_backend = pytest.mark.skipif(
    "backend" not in signature(solver.solve).parameters,
    reason="requires Simcoon's solver backend hook",
)


@pytest_backend
@pytest.mark.parametrize("record_tangent", [False, True])
def test_load_reversal(device: str, *, record_tangent: bool) -> None:
    tension = solver.StepMeca(
        "strain", value=[0.002, 0, 0, -0.003, 0, 0.001], ninc=21, time=0.25
    )
    reverse = solver.StepMeca("strain", value=[-0.004, 0, 0, 0, 0.002, 0], ninc=12)
    path = [solver.Block(steps=[tension, reverse], ncycle=2), tension]
    args = (path, "ELISO", [210000.0, 0.3, 1e-5], 1)
    reference = solver.solve(*args, record_tangent=record_tangent)
    result = solver.solve(
        *args, record_tangent=record_tangent, backend="wp_eliso", device=device
    )
    for actual, expected in (
        (result.scalar_data, reference.scalar_data),
        (result.field_data, reference.field_data),
    ):
        assert actual.keys() == expected.keys()
        for field in expected:
            np.testing.assert_allclose(
                actual[field], expected[field], atol=1e-10, rtol=1e-10, err_msg=field
            )
    # Engineering shear stress equals G gamma for each component.
    np.testing.assert_allclose(
        result["Stress"][3:], result["Strain"][3:] * (210000.0 / 2.6), atol=1e-12
    )


@pytest_backend
@pytest.mark.parametrize(
    "step",
    [
        solver.StepMeca("stress", value=[0.0] * 6),
        solver.StepMeca("strain", value=[0.0] * 6, T_final=400.0),
        solver.StepMeca("strain", value=[0.0] * 6, mode="sinusoidal"),
    ],
)
def test_unsupported_steps_raise(step: solver.StepMeca) -> None:
    with pytest.raises(NotImplementedError):
        solver.solve(step, "ELISO", [210000.0, 0.3, 0.0], 1, backend="wp_eliso")
