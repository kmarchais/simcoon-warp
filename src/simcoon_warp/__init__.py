"""Warp implementations of Simcoon material models."""

from .batch import solid_umat
from .chaboche import epcha_consistent_tangent, epcha_trial, epcha_work_increments
from .elastic import eliso, eliso_device
from .hyperelastic import (
    hencky_log_strain,
    neohc_cauchy_and_pk1,
    neohc_material_tangent,
    neohc_trial,
    neohc_work_increment,
)
from .plasticity import (
    EPICP,
    epicp_3d_point,
    epicp_plane_point,
    plane_tangent,
    return_point,
)
from .viscoelastic import isotropic_3d, visco_coefficients, visco_point_update

__all__ = [
    "EPICP",
    "eliso",
    "eliso_device",
    "epcha_consistent_tangent",
    "epcha_trial",
    "epcha_work_increments",
    "epicp_3d_point",
    "epicp_plane_point",
    "hencky_log_strain",
    "isotropic_3d",
    "neohc_cauchy_and_pk1",
    "neohc_material_tangent",
    "neohc_trial",
    "neohc_work_increment",
    "plane_tangent",
    "return_point",
    "solid_umat",
    "visco_coefficients",
    "visco_point_update",
]
