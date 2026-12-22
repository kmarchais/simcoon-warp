"""Evaluate prescribed small-strain elastic histories as one batch of strains."""

from __future__ import annotations

from typing import TypedDict, Unpack

import numpy as np
from simcoon import solver

from .elastic import eliso


# The normalized keyword arguments of Simcoon's solver_run binding.
class _Step(TypedDict):
    mode: int
    cBC_meca: list[int]
    BC_T: float
    BC_meca: np.ndarray
    Dn_inc: float
    time: float


class _Block(TypedDict):
    type: int
    control_type: int
    ncycle: int
    steps: list[_Step]


class _Path(TypedDict):
    blocks: list[_Block]
    T_init: float
    umat_name: str
    props: np.ndarray
    nstatev: int
    orientation: dict[str, float]
    solver_type: int
    corate_type: int
    params: dict[str, int | float | str]
    record_tangent: bool
    phases: object


def _check_path(path: _Path) -> None:
    if (
        path["umat_name"] != "ELISO"
        or path["nstatev"] != 1
        or path["props"].shape != (3,)
        or path["phases"] is not None
    ):
        msg = "wp_eliso expects single-phase ELISO with three properties and one state"
        raise NotImplementedError(msg)
    if not np.isfinite(path["props"]).all() or not np.isfinite(path["T_init"]):
        msg = "material properties and temperature must be finite"
        raise ValueError(msg)
    options = {k: v for k, v in path["params"].items() if k != "device"}
    if (
        options
        != {
            "tangent_mode": solver.TANGENT_MODES["algorithmic"],
            "ncp": solver.NCP_METHODS["fischer_burmeister"],
            "integrator": solver.INTEGRATORS["default"],
        }
        or path["solver_type"] != 0
        or path["corate_type"] != solver.CORATE_TYPES["logarithmic_R"]
        or any(path["orientation"].values())
    ):
        msg = "wp_eliso requires the default solver controls and material axes"
        raise NotImplementedError(msg)


def _prescribed(step: _Step, temperature: float) -> None:
    if (
        step["mode"] != solver.STEP_MODES["linear"]
        or any(step["cBC_meca"])
        or step["BC_T"] != temperature
        or "BC_w" in step
    ):
        msg = "wp_eliso requires linear prescribed strain at constant temperature"
        raise NotImplementedError(msg)
    if (
        not np.isfinite(step["BC_meca"]).all()
        or not np.isfinite(step["time"])
        or step["time"] <= 0
    ):
        msg = "expected finite strains and a positive finite duration"
        raise ValueError(msg)


def _history(blocks: list[_Block], temperature: float) -> dict[str, np.ndarray]:
    previous = np.zeros(6)
    elapsed = 0.0
    segments = []
    for index, block in enumerate(blocks):
        if (
            block["type"] != solver.BLOCK_TYPES["mechanical"]
            or block["control_type"] != solver.CONTROL_TYPES["small_strain"]
            or block["ncycle"] < 1
        ):
            msg = "wp_eliso requires mechanical small-strain blocks"
            raise NotImplementedError(msg)
        for cycle in range(block["ncycle"]):
            for number, step in enumerate(block["steps"]):
                _prescribed(step, temperature)
                count = round(1 / step["Dn_inc"])
                fraction = np.arange(1, count + 1) / count
                target = step["BC_meca"]
                segments.append({
                    "time": elapsed + step["time"] * fraction,
                    "etot": previous + fraction[:, None] * (target - previous),
                    "block": np.full(count, index, dtype=np.int32),
                    "cycle": np.full(count, cycle, dtype=np.int32),
                    "step": np.full(count, number, dtype=np.int32),
                    "inc": np.arange(count, dtype=np.int32),
                })
                previous = target
                elapsed += step["time"]
    if not segments:
        msg = "empty loading path"
        raise ValueError(msg)
    return {k: np.concatenate([s[k] for s in segments]) for k in segments[0]}


def solve(**path: Unpack[_Path]) -> dict[str, object]:
    r"""Evaluate a prescribed ELISO path, including the elastic work.

    All increments are independent. Evaluating the six unit strains in the
    same launch gives the constant tangent in engineering Voigt order.
    Elastic work is :math:`W = \tfrac12 \sigma^T \varepsilon`.
    """
    _check_path(path)
    fields = _history(path["blocks"], path["T_init"])
    strain = fields["etot"]
    count = len(strain)
    inputs = np.vstack((strain, np.eye(6))) if path["record_tangent"] else strain
    young, poisson, _ = path["props"]
    device = path["params"].get("device", "cuda:0")
    if not isinstance(device, str):
        msg = "device must be a Warp device name"
        raise TypeError(msg)
    response = eliso(inputs.T, young, poisson, device=device).T
    stress = response[:count]
    if path["record_tangent"]:
        fields["Lt"] = np.tile(response[count:].T.reshape(1, 36), (count, 1))
    work = np.zeros((count, 4))
    work[:, :2] = 0.5 * np.sum(strain * stress, axis=1, keepdims=True)
    identity = np.tile(np.eye(3).reshape(1, 9), (count, 1))
    return {
        **fields,
        "status": 0,
        "sv_type": 1,
        "Etot": strain.copy(),
        "sigma": stress,
        "tau": stress.copy(),
        "PKII": stress.copy(),
        "F1": identity,
        "R": identity.copy(),
        "DR": identity.copy(),
        "T": np.full(count, path["T_init"]),
        "statev": np.full((count, 1), path["T_init"]),
        "Wm": work,
    }
