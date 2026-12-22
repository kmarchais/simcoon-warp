"""Reference problems for solver tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable


def umat_case(
    strain: np.ndarray, young: float, poisson: float
) -> Callable[[], np.ndarray]:
    """Return a callable that evaluates the elastic reference stresses."""
    n = strain.shape[1]
    zero = np.zeros_like(strain, order="F")
    rotation = np.asfortranarray(np.repeat(np.eye(3)[:, :, None], n, axis=2))
    args = (
        "ELISO",
        zero,
        np.asfortranarray(strain),
        np.array([]),
        np.array([]),
        zero,
        rotation,
        np.array([[young], [poisson], [0.0]]),
        np.zeros((1, n)),
        0.0,
        1.0,
        np.zeros((4, n), order="F"),
    )
    import simcoon as sim

    return lambda: sim.umat(*args)[0]  # ty: ignore[missing-attribute]
