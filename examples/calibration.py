"""Fit yield stress from a reversed deviatoric strain path, in MPa."""

import logging

import numpy as np
import warp as wp
from scipy.optimize import minimize

import simcoon_warp as sw
from simcoon_warp.chaboche import epcha_trial

STRAINS = (0.001, 0.006, 0.012, 0.004, -0.008, -0.015, 0.005)
PROPS = np.array([70000.0, 0.3, 0.0, 200.0, 100.0, 10.0, 5000.0, 50.0, 2000.0, 20.0])
Real = wp.float64


def observations(strength: float, *, cyclic: bool) -> np.ndarray:
    """Generate synthetic data with the full 3D plugin, independent of the fit."""
    props = PROPS.copy()
    props[3] = strength
    old = np.zeros((6, 1))
    stress = np.zeros_like(old)
    state = np.zeros((33 if cyclic else 8, 1))
    work = np.zeros((4, 1))
    data = []
    for value in STRAINS:
        strain = value * np.array([1.0, -0.5, -0.5, 0.0, 0.0, 0.0])[:, None]
        fields = (old, strain - old, stress, state, work)
        if cyclic:
            stress, state, work, _ = epcha_trial(props, *fields)
        else:
            stress, state, work, _ = sw.solid_umat(
                *fields, 70000.0, 0.3, strength, 1000.0, 1.0
            )
        data.append(stress[0, 0] - stress[1, 0])
        old = strain
    return np.array(data)


@wp.kernel  # ty: ignore[dynamic-function-decorator-return]  # Warp JIT returns a kernel.
def step(  # ruff: ignore[too-many-parameters, too-many-positional-parameters, too-many-locals] - Warp launches use separate input and output buffers.
    strength: wp.array[Real],
    previous: wp.array[wp.vec4d],
    strain: Real,
    cyclic: int,
    history: wp.array[wp.vec4d],
    prediction: wp.array[Real],
) -> None:
    """Store signed and accumulated plastic strain and both backstrains."""
    old = previous[0]
    plastic, accumulated, first, second = old[0], old[1], old[2], old[3]
    stiffness = Real(3.0) * Real(70000.0) / (Real(2.0) * (Real(1.0) + Real(0.3)))
    trial = stiffness * (strain - plastic)
    if cyclic == 0:
        excess = wp.abs(trial) - strength[0] - Real(1000.0) * accumulated
        change = wp.max(excess, Real(0.0)) / (stiffness + Real(1000.0))
        plastic += wp.sign(trial) * change
        accumulated += change
    else:
        # Match the 3D Chaboche correction along this fixed deviatoric axis.
        # Static unrolling preserves intermediate values for reverse mode.
        increment = Real(0.0)
        for _ in range(10):
            relative = (
                stiffness * (strain - plastic)
                - Real(5000.0) * first
                - Real(2000.0) * second
            )
            decay = wp.exp(-Real(10.0) * accumulated)
            excess = wp.abs(relative) - strength[0] - Real(100.0) * (Real(1.0) - decay)
            if (increment > Real(0.0) or excess > Real(0.0)) and wp.abs(excess) > Real(
                1.0e-10
            ):
                direction = wp.sign(relative)
                rate1 = direction - Real(50.0) * first
                rate2 = direction - Real(20.0) * second
                modulus = (
                    stiffness
                    + Real(1000.0) * decay
                    + direction * (Real(5000.0) * rate1 + Real(2000.0) * rate2)
                )
                scaled = increment * modulus
                norm = wp.sqrt(excess * excess + scaled * scaled)
                change = (norm + excess - scaled) / (
                    modulus * (Real(2.0) + (excess - scaled) / norm)
                )
                increment += change
                plastic += direction * change
                accumulated += change
                first += rate1 * change
                second += rate2 * change
    history[0] = wp.vec4d(plastic, accumulated, first, second)  # ty: ignore[invalid-assignment]  # Writable in device code.
    prediction[0] = stiffness * (strain - plastic)  # ty: ignore[invalid-assignment]  # Writable in device code.


def fit(*, cyclic: bool, history: list[float] | None = None) -> float:
    """Check all stress samples and the loss gradient before calibration."""
    target = observations(PROPS[3], cyclic=cyclic)

    def objective(x: np.ndarray) -> tuple[float, np.ndarray]:
        strength = wp.array(x, dtype=Real, requires_grad=True)
        history = wp.zeros(1, dtype=wp.vec4d, requires_grad=True)
        outputs = []
        with wp.Tape() as tape:
            for value in STRAINS:
                updated = wp.empty_like(history, requires_grad=True)
                stress = wp.empty_like(strength, requires_grad=True)
                wp.launch(
                    step,
                    1,
                    inputs=[strength, history, value, int(cyclic)],
                    outputs=[updated, stress],
                )
                history = updated
                outputs.append(stress)
        residual = np.array([out.numpy()[0] for out in outputs]) - target
        tape.backward(
            grads={
                out: wp.array([err], dtype=Real)
                for out, err in zip(outputs, residual, strict=True)
            }
        )
        return float(residual @ residual / 2), strength.grad.numpy().copy()

    start = np.array([160.0])
    delta = 1.0e-3

    def reference_loss(strength: float) -> float:
        residual = observations(strength, cyclic=cyclic) - target
        return float(residual @ residual / 2)

    fd = (reference_loss(start[0] + delta) - reference_loss(start[0] - delta)) / (
        2 * delta
    )
    logging.getLogger(__name__).info(
        "dL/dY Warp %.9f, 3D difference %.9f", objective(start)[1][0], fd
    )
    np.testing.assert_allclose(objective(start)[1], fd, rtol=1.0e-6)

    # Exclude gradient checks and line-search probes from the history.
    def accepted(x: np.ndarray) -> None:
        if history is not None:
            history.append(float(x[0]))

    accepted(start)
    result = minimize(
        objective, start, jac=True, bounds=[(100.0, 300.0)], callback=accepted
    )
    np.testing.assert_allclose(result.x, PROPS[3], atol=1.0e-4, rtol=0.0)
    np.testing.assert_allclose(np.sqrt(2 * result.fun), 0.0, atol=1.0e-4)
    return float(result.x[0])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    with wp.ScopedDevice("cuda:0"):
        for model in ("J2", "Chaboche"):
            logging.getLogger(__name__).info(
                "%s yield stress %.6f MPa", model, fit(cyclic=model == "Chaboche")
            )
