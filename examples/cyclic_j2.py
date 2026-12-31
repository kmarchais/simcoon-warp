"""Compare separate Simcoon and Warp histories under strain reversal."""

import logging
from collections.abc import Callable, Iterator

import numpy as np
import simcoon as sim

import simcoon_warp as sw

Trial = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def history(umat: Callable[..., Trial]) -> Iterator[Trial]:
    """Advance stress, plastic state and work only after each accepted step.

    Yields:
        Stress, state, work and tangent for the current load step.

    """
    amplitude = np.linspace(0.0, 0.004, 4096)
    points = amplitude.size
    props = np.array([210000.0, 0.3, 0.0, 250.0, 1000.0, 1.0])[:, None]
    rotation = np.broadcast_to(np.eye(3)[:, :, None], (3, 3, points))
    strain = np.zeros((6, points), order="F")
    stress = np.zeros_like(strain)
    state = np.zeros((8, points), order="F")
    work = np.zeros((4, points), order="F")

    for step, factor in enumerate((1.0, 0.0, -1.0, 0.0)):
        increment = np.zeros_like(strain)
        increment[0] = factor * amplitude - strain[0]
        stress, state, work, tangent = umat(
            "EPICP",
            strain,
            increment,
            np.empty(0),
            np.empty(0),
            stress,
            rotation,
            props,
            state,
            float(step),
            1.0,
            work,
            start=step == 0,
            tangent_mode=2,
        )
        strain += increment
        yield stress, state, work, tangent


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    cpu_path = history(sim.umat)  # ty: ignore[missing-attribute]  # Simcoon exports umat from its compiled extension.
    for step, (cpu, gpu) in enumerate(zip(cpu_path, history(sw.umat), strict=True), 1):
        for reference, actual in zip(cpu, gpu, strict=True):
            np.testing.assert_allclose(actual, reference, rtol=1e-8, atol=1e-8)
        logger.info(
            "Step %d, last point: stress xx %.3f MPa, equivalent plastic strain %.6f",
            step,
            gpu[0][0, -1],
            gpu[1][1, -1],
        )
