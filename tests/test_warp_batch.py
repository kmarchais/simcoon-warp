"""Validate accepted and rejected FP64 EPICP trials against original Simcoon."""

from __future__ import annotations

import os
from importlib import import_module
from typing import Any

import numpy as np
import pytest

import simcoon_warp as sw


@pytest.mark.parametrize("exponent", [0.5, 1.0])
def test_cyclic_trial(exponent: float) -> None:
    simcoon: Any = import_module("simcoon")
    point_count = 67
    strain = np.zeros((6, point_count), order="F")
    stress = strain.copy(order="F")
    state = np.zeros((8, point_count), order="F")
    work = np.zeros((4, point_count), order="F")
    rotation = np.asfortranarray(np.repeat(np.eye(3)[:, :, None], point_count, axis=2))
    params = (210000.0, 0.3, 250.0, 1000.0, exponent)
    props = np.array([*params[:2], 0.0, *params[2:]])[:, None]
    rng = np.random.default_rng(42)
    for i, level in enumerate([0.001, 0.002, 0.0003, -0.001]):
        target = rng.normal(size=strain.shape) * level
        if not i:
            target[:, :3] = 0
            target[5, :2] = np.array([250.3, 251.5]) / (np.sqrt(3) * 210000 / 2.6)
        increment = np.asfortranarray(target - strain)
        args = (strain, increment, stress, state, work)
        saved = [actual.copy() for actual in args]

        def trial(
            args: tuple[np.ndarray, ...] = args,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            return sw.solid_umat(
                *args, *params, device=os.environ.get("UMAT_DEVICE", "cpu")
            )

        result = trial()
        for actual, expected in zip(result, trial(), strict=True):
            np.testing.assert_array_equal(actual, expected)
        for actual, expected in zip(args, saved, strict=True):
            np.testing.assert_array_equal(actual, expected)
        reference = simcoon.umat(
            "EPICP",
            strain,
            increment,
            np.array([]),
            np.array([]),
            stress,
            rotation,
            props,
            state,
            float(i),
            1.0,
            work,
            ndi=3,
            tangent_mode=2,
            start=i == 0,
        )
        for actual, expected in zip(result, reference, strict=True):
            assert actual.flags.f_contiguous
            np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-8)
        stress, state, work, _ = result
        np.testing.assert_allclose(state[2:5].sum(axis=0), 0.0, atol=1e-14)
        np.testing.assert_allclose(work[0], work[1:].sum(axis=0), atol=1e-12)
        strain += increment


def test_reject_invalid_trials() -> None:
    strain = np.zeros((6, 3))
    state = np.zeros((8, 3))
    work = np.zeros((4, 3))
    args = (strain, strain, strain, state, work, 210000.0, 0.3, 250.0, 1000.0, 1.0)
    with pytest.raises(ValueError, match="invalid solid arrays"):
        sw.solid_umat(strain.T, *args[1:])
    with pytest.raises(ValueError, match="invalid solid arrays"):
        sw.solid_umat(strain, strain[:, :1], *args[2:])
    with pytest.raises(ValueError, match="invalid solid parameters"):
        sw.solid_umat(*args[:5], np.inf, *args[6:])
    with pytest.raises(ValueError, match="invalid solid parameters"):
        sw.solid_umat(*args[:9], 0.75)
    state[1, 0] = -1.0
    with pytest.raises(ValueError, match="negative"):
        sw.solid_umat(*args)


def test_shear_tangent_at_smooth_yield_onset() -> None:
    # Prescribe plastic strain and recover the exact shear loading it requires.
    # This avoids using Simcoon 2.7.1's old hardening slope as a reference.
    young, poisson, yield_stress, hardening = 210000.0, 0.3, 250.0, 1000.0
    shear_modulus = young / (2 * (1 + poisson))
    plastic_strain = np.array([2e-7, 7.5e-7, 1e-6])
    strength = hardening * plastic_strain * (1500 - 5e8 * plastic_strain)
    slope = hardening * (1500 - 1e9 * plastic_strain)
    increment = np.zeros((6, plastic_strain.size))
    increment[5] = (yield_stress + strength + 3 * shear_modulus * plastic_strain) / (
        np.sqrt(3) * shear_modulus
    )
    stress, state, work, tangent = sw.solid_umat(
        np.zeros_like(increment),
        increment,
        np.zeros_like(increment),
        np.zeros((8, plastic_strain.size)),
        np.zeros((4, plastic_strain.size)),
        young,
        poisson,
        yield_stress,
        hardening,
        0.5,
        device=os.environ.get("UMAT_DEVICE", "cpu"),
    )
    expected_tangent = shear_modulus * slope / (3 * shear_modulus + slope)
    np.testing.assert_allclose(tangent[5, 5], expected_tangent, rtol=1e-11)
    np.testing.assert_allclose(
        stress[5], (yield_stress + strength) / np.sqrt(3), rtol=1e-12
    )
    np.testing.assert_allclose(state[1], plastic_strain, rtol=1e-11, atol=1e-18)
    np.testing.assert_allclose(
        work[2], 0.5 * plastic_strain * strength, rtol=1e-11, atol=1e-18
    )
