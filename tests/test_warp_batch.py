"""Validate accepted and rejected FP64 EPICP trials against original Simcoon."""

import os
from importlib import import_module
from typing import Any

import numpy as np
import pytest
from simcoon_warp import solid_umat


@pytest.mark.parametrize("m", [0.5, 1.0])
def test_cyclic_trial(m):
    simcoon: Any = import_module("simcoon")
    n = 67
    e = np.zeros((6, n), order="F")
    s = e.copy(order="F")
    v = np.zeros((8, n), order="F")
    w = np.zeros((4, n), order="F")
    rotation = np.asfortranarray(np.repeat(np.eye(3)[:, :, None], n, axis=2))
    params = (210000.0, 0.3, 250.0, 1000.0, m)
    props = np.array([*params[:2], 0.0, *params[2:]])[:, None]
    rng = np.random.default_rng(42)
    for i, level in enumerate([0.001, 0.002, 0.0003, -0.001]):
        target = rng.normal(size=e.shape) * level
        if not i:
            target[:, :3] = 0
            target[5, :2] = np.array([250.3, 251.5]) / (np.sqrt(3) * 210000 / 2.6)
        de = np.asfortranarray(target - e)
        args = (e, de, s, v, w)
        saved = [a.copy() for a in args]

        def trial(args=args):
            return solid_umat(
                *args, *params, device=os.environ.get("UMAT_DEVICE", "cpu")
            )

        result = trial()
        for a, b in zip(result, trial(), strict=True):
            np.testing.assert_array_equal(a, b)
        for a, b in zip(args, saved, strict=True):
            np.testing.assert_array_equal(a, b)
        ref = simcoon.umat(
            "EPICP",
            e,
            de,
            np.array([]),
            np.array([]),
            s,
            rotation,
            props,
            v,
            float(i),
            1.0,
            w,
            ndi=3,
            tangent_mode=2,
            start=i == 0,
        )
        for a, b in zip(result, ref, strict=True):
            assert a.flags.f_contiguous
            np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-8)
        s, v, w, _ = result
        np.testing.assert_allclose(v[2:5].sum(axis=0), 0.0, atol=1e-14)
        np.testing.assert_allclose(w[0], w[1:].sum(axis=0), atol=1e-12)
        e = e + de


def test_reject_invalid_trials():
    e = np.zeros((6, 3))
    v = np.zeros((8, 3))
    w = np.zeros((4, 3))
    args = (e, e, e, v, w, 210000.0, 0.3, 250.0, 1000.0, 1.0)
    for i, bad in [(0, e.T), (1, e[:, :1]), (5, np.inf), (9, 0.75)]:
        with pytest.raises(ValueError):
            solid_umat(*args[:i], bad, *args[i + 1 :])
    v[1, 0] = -1.0
    with pytest.raises(ValueError, match="negative"):
        solid_umat(*args)
