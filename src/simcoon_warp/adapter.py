"""Opt into a Warp batch without replacing Simcoon's process-wide UMAT."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from importlib import import_module
from typing import TYPE_CHECKING, Literal, cast

import numpy as np

if TYPE_CHECKING:
    from typing import Any

    Trial = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]

# Simcoon 2.7 infers initialization up to this time if start is omitted.
_INITIAL_TIME = 1e-9
# Fedoo passes Simcoon's default logarithmic_R rate even for small strains.
_DEFAULT_RATE = 3

# Only these Simcoon options have equivalent behavior in the small-strain kernel.
_DEFAULTS = {
    "ndi": 3,
    "nshr": 3,
    "tangent_mode": 2,
    "kinematic_form": None,
    "corate": None,
    "work_correction": True,
    "tangent_output": "box",
    "DT": None,
    "condense": "spatial_face",
    "ncp": "fischer_burmeister",
    "integrator": "default",
}


def _unsupported_option(options: dict[str, object]) -> str | None:
    for name, value in options.items():
        if name == "n_threads":  # Simcoon's CPU thread count only affects fallback.
            continue
        if (
            name == "corate"
            and isinstance(value, (int, np.integer))
            and value == _DEFAULT_RATE
        ):
            continue
        if name == "nshr" and value is None:
            continue
        if (
            name not in _DEFAULTS
            or isinstance(value, np.ndarray)
            or value != _DEFAULTS[name]
        ):
            return f"unsupported Simcoon option {name}"
    return None


LINEAR_LAWS = frozenset({"ELISO", "ZENER_closed", "PRONK_closed"})
SOLID_LAWS = LINEAR_LAWS | {"EPICP", "EPCHA"}
_PROPERTY_COUNTS = {"EPICP": 6, "EPCHA": 10, "ELISO": 3, "ZENER_closed": 7}


def _unsupported_material(
    name: str, props: np.ndarray, temp: np.ndarray | None, count: int
) -> str | None:
    if name not in SOLID_LAWS:
        return f"no Warp UMAT for {name}"
    size = _PROPERTY_COUNTS.get(name, props.size)
    if (
        props.shape not in {(size,), (size, 1)}
        or np.iscomplexobj(props)
        or size < _PROPERTY_COUNTS["ELISO"]
    ):
        return f"{name} requires one homogeneous set of real properties"
    values = props.ravel()
    if values[2]:
        return f"{name} requires zero thermal expansion"
    if name == "EPICP" and values[-1] not in {0.5, 1.0}:
        return "EPICP requires exponent 0.5 or 1"
    if temp is not None and (np.size(temp) not in {1, count} or np.any(temp)):
        return "only zero reference temperature is supported"
    return None


def _fixed_axes(rotation: np.ndarray, count: int) -> bool:
    if rotation.shape != (3, 3, count) or np.iscomplexobj(rotation):
        return False
    identity = np.eye(3)[:, :, None]
    if not np.array_equal(rotation[:, :, :1], identity):
        return False
    # Compare contiguous neighbors in Simcoon's Fortran layout. A broadcast
    # array has one matrix, so checking the first point already covers it.
    return rotation.strides[2] == 0 or np.array_equal(
        rotation[:, :, 1:], rotation[:, :, :-1]
    )


def _check_substeps(
    umat_name: str, fallback: str, max_equivalent_increment: float | None
) -> None:
    if max_equivalent_increment is not None and (
        umat_name != "EPCHA" or fallback != "raise"
    ):
        msg = "Local substeps require EPCHA without fallback"
        raise ValueError(msg)


def umat(
    umat_name: str,
    etot: np.ndarray,
    Detot: np.ndarray,
    F0: np.ndarray,
    F1: np.ndarray,
    sigma: np.ndarray,
    DR: np.ndarray,
    props: np.ndarray,
    statev: np.ndarray,
    time: float,
    dtime: float,
    Wm: np.ndarray,
    temp: np.ndarray | None = None,
    *,
    start: bool | None = None,
    device: str = "cuda:0",
    fallback: Literal["raise", "simcoon"] = "raise",
    max_equivalent_increment: float | None = None,
    **options: object,
) -> Trial:
    """Evaluate one Simcoon-format batch of small-strain material points.

    Pass the usual Simcoon inputs through temp and any further options by
    keyword. Each column holds one point. Use empty deformation gradients,
    identity rotations and the algorithmic tangent. On initialization the
    stress, state and work must be zero. The returned stress, state, work and
    tangent are trial values. The Warp path never edits the input history.

    EPCHA differentiates the cutting-plane update at fixed history. Its
    tangent may be nonsymmetric and differs from Simcoon 2.7.1's approximation.

    With fallback="simcoon", unsupported calls issue a warning and run the
    original UMAT, including its in-place behavior for reduced states.
    Device and numerical errors always propagate.
    """
    _check_substeps(umat_name, fallback, max_equivalent_increment)
    if fallback not in {"raise", "simcoon"}:
        msg = "fallback must be 'raise' or 'simcoon'"
        raise ValueError(msg)
    if start is not None and not isinstance(start, (bool, np.bool_)):
        msg = "start must be a boolean or None"
        raise TypeError(msg)
    initial = time <= _INITIAL_TIME if start is None else start
    count = etot.shape[-1] if etot.ndim else 0
    reason = _unsupported_material(
        umat_name, props, temp, count
    ) or _unsupported_option(options)
    if reason is None:
        if np.size(F0) or np.size(F1) or not _fixed_axes(DR, count):
            reason = "expected small strains and identity rotations"
        elif initial and (np.any(sigma) or np.any(statev) or np.any(Wm)):
            reason = "initialization requires zero stress, state and work"
    if reason is not None:
        if fallback == "raise":
            raise NotImplementedError(reason)
        warnings.warn(
            f"Using Simcoon instead of Warp: {reason}", RuntimeWarning, stacklevel=2
        )
        sim: Any = import_module("simcoon")
        return cast(
            "Trial",
            sim.umat(
                umat_name,
                etot,
                Detot,
                F0,
                F1,
                sigma,
                DR,
                props,
                statev,
                time,
                dtime,
                Wm,
                temp,
                start=start,
                **options,
            ),
        )

    # Load Warp only after dispatch, so a Simcoon fallback needs no device.
    if umat_name == "EPCHA":
        from .chaboche import epcha_trial  # ruff: ignore[import-outside-top-level]

        stress, state, work, tangent = epcha_trial(
            props.ravel(),
            etot,
            Detot,
            sigma,
            statev,
            Wm,
            device=device,
            max_equivalent_increment=max_equivalent_increment,
        )
        return (
            np.asfortranarray(stress),
            np.asfortranarray(state),
            np.asfortranarray(work),
            np.asfortranarray(tangent),
        )

    if umat_name in LINEAR_LAWS:
        from .viscoelastic import linear_trial  # ruff: ignore[import-outside-top-level]

        return linear_trial(
            umat_name,
            props.ravel(),
            etot,
            Detot,
            sigma,
            statev,
            Wm,
            dtime,
            device=device,
        )

    from .batch import solid_umat  # ruff: ignore[import-outside-top-level]

    young, poisson, _, strength, hardening, exponent = props.ravel()
    return solid_umat(
        etot,
        Detot,
        sigma,
        statev,
        Wm,
        young,
        poisson,
        strength,
        hardening,
        exponent,
        device=device,
    )


@dataclass(frozen=True)
class SubsteppedChaboche:
    """Limit the equivalent deviatoric strain per local EPCHA update."""

    max_equivalent_increment: float

    def __post_init__(self) -> None:
        if (
            not np.isfinite(self.max_equivalent_increment)
            or self.max_equivalent_increment <= 0
        ):
            msg = "max_equivalent_increment must be finite and positive"
            raise ValueError(msg)

    def __call__(self, *args: Any, **kwargs: Any) -> Trial:  # ruff: ignore[any-type]  # Forward the Simcoon UMAT signature.
        """Evaluate the same EPCHA batch during initialization or CPU Newton."""
        return umat(
            *args, **kwargs, max_equivalent_increment=self.max_equivalent_increment
        )
