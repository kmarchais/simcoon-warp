"""Check the EPCHA tangent against derivatives of native Simcoon stresses."""

import logging

import numpy as np
import simcoon as sim

import simcoon_warp as sw

STEP_SIZE = 1e-7

# E, nu, thermal expansion, yield stress, Voce Q and b, two (C, D) pairs.
PROPS = np.array([70000.0, 0.3, 0.0, 200.0, 100.0, 10.0, 5000.0, 50.0, 2000.0, 20.0])


def compare(device: str = "cuda:0") -> np.ndarray:
    """Check all six columns before committing each native load increment."""
    shear = np.array([0.001, 0.001, 0.001, 0.01, 0.001, 0.001])
    turn = np.array([-0.006, 0.005, 0.001, -0.003, 0.009, 0.002])
    path = (shear, -0.6 * shear, turn, -2 * turn, shear)
    offsets = STEP_SIZE * np.column_stack((np.zeros(6), np.eye(6), -np.eye(6)))
    rotation = np.broadcast_to(np.eye(3)[:, :, None], (3, 3, offsets.shape[1]))
    strain = np.zeros_like(offsets, order="F")
    stress = np.zeros_like(strain)
    state = np.zeros((33, offsets.shape[1]), order="F")
    work = np.zeros((4, offsets.shape[1]), order="F")

    errors = []
    for index, increment in enumerate(path):
        # The 13 columns share one committed history. Only the increment varies.
        args = (
            "EPCHA",
            strain,
            np.asfortranarray(increment[:, None] + offsets),
            np.empty(0),
            np.empty(0),
            stress,
            rotation,
            PROPS[:, None],
            state,
            index * 0.25,
            0.25,
            work,
        )
        native = sim.umat(  # ty: ignore[missing-attribute]  # Native extension export.
            *args, start=index == 0, tangent_mode=2
        )
        trial = sw.umat(*args, start=index == 0, tangent_mode=2, device=device)
        for field, reference in zip(trial[:3], native[:3], strict=True):
            np.testing.assert_allclose(field, reference, rtol=1e-9, atol=1e-9)

        slope = (native[0][:, 1:7] - native[0][:, 7:]) / (2 * STEP_SIZE)
        tangent = trial[3][:, :, 0]
        np.testing.assert_allclose(tangent, slope, rtol=1e-7, atol=1e-4)
        errors.append([
            np.max(abs(native[3][:, :, 0] - slope)),
            np.max(abs(tangent - slope)),
            np.max(abs(0.5 * (tangent + tangent.T) - slope)),
        ])
        logging.getLogger(__name__).info(
            "Step %d, max tangent error (MPa)  Simcoon %.4g  Warp %.4g  symmetric %.4g",
            index + 1,
            *errors[-1],
        )
        strain += increment[:, None]
        stress[:] = native[0][:, :1]
        state[:] = native[1][:, :1]
        work[:] = native[2][:, :1]
    return np.array(errors)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    compare()
