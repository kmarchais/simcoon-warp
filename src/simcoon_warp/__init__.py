"""Optional batched updates for Simcoon and device functions for Warp solvers."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

from .adapter import SubsteppedChaboche as SubsteppedChaboche
from .adapter import umat

if TYPE_CHECKING:
    from .batch import solid_umat
    from .chaboche import epcha_consistent_tangent as epcha_consistent_tangent
    from .chaboche import epcha_trial as epcha_trial
    from .chaboche import epcha_work_increments as epcha_work_increments
    from .elastic import eliso, eliso_device
    from .hyperelastic import hencky_log_strain as hencky_log_strain
    from .hyperelastic import neohc_cauchy_and_pk1 as neohc_cauchy_and_pk1
    from .hyperelastic import neohc_material_tangent as neohc_material_tangent
    from .hyperelastic import neohc_trial as neohc_trial
    from .hyperelastic import neohc_work_increment as neohc_work_increment
    from .plasticity import EPICP as EPICP
    from .plasticity import epicp_3d_point as epicp_3d_point
    from .plasticity import epicp_plane_point as epicp_plane_point
    from .plasticity import plane_tangent as plane_tangent
    from .plasticity import return_point as return_point
    from .viscoelastic import isotropic_3d as isotropic_3d
    from .viscoelastic import visco_coefficients as visco_coefficients
    from .viscoelastic import visco_point_update as visco_point_update

__all__ = ["eliso", "eliso_device", "solid_umat", "umat"]


def __getattr__(name: str) -> object:
    """Keep earlier named imports without loading every material on startup."""
    modules = {
        "solid_umat": ".batch",
        "epcha_consistent_tangent": ".chaboche",
        "epcha_trial": ".chaboche",
        "epcha_work_increments": ".chaboche",
        "eliso": ".elastic",
        "eliso_device": ".elastic",
        "hencky_log_strain": ".hyperelastic",
        "neohc_cauchy_and_pk1": ".hyperelastic",
        "neohc_material_tangent": ".hyperelastic",
        "neohc_trial": ".hyperelastic",
        "neohc_work_increment": ".hyperelastic",
        "EPICP": ".plasticity",
        "epicp_3d_point": ".plasticity",
        "epicp_plane_point": ".plasticity",
        "plane_tangent": ".plasticity",
        "return_point": ".plasticity",
        "isotropic_3d": ".viscoelastic",
        "visco_coefficients": ".viscoelastic",
        "visco_point_update": ".viscoelastic",
    }
    if name not in modules:
        msg = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(msg)
    value = getattr(import_module(modules[name], __name__), name)
    globals()[name] = value
    return value
