"""Collect verified material example histories for the documentation plots."""

import argparse
import logging
from pathlib import Path

import numpy as np
import simcoon as sim
import warp as wp

import simcoon_warp as sw
from examples.calibration import fit
from examples.chaboche_tangent import compare
from examples.cyclic_j2 import history
from examples.elastic_shear import shear_stress


def collect() -> dict[str, np.ndarray]:
    """Store one row per curve and one column per measured state."""
    cyclic = [0.0]
    native = history(sim.umat)  # ty: ignore[missing-attribute]  # Compiled extension.
    for reference, result in zip(native, history(sw.umat), strict=True):
        np.testing.assert_allclose(result[0], reference[0], rtol=1e-8, atol=1e-8)
        cyclic.append(float(result[0][0, -1]))

    traces: list[list[float]] = [[], []]
    with wp.ScopedDevice("cuda:0"):
        for cyclic_fit, trace in zip((False, True), traces, strict=True):
            fit(cyclic=cyclic_fit, history=trace)
    # A shorter optimization stops at its final iterate.
    fits = np.full((2, max(map(len, traces))), np.nan)
    for row, trace in zip(fits, traces, strict=True):
        row[: len(trace)] = trace
    return {
        "calibration": fits,
        "cyclic": np.array([cyclic]),
        "tangent": compare().T,
        "elastic": shear_stress()[None, :],
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new archive name")
    measurements = collect()
    with args.output.open("xb") as stream:
        np.savez(stream, allow_pickle=False, **measurements)
