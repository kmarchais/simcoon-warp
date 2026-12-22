"""Small-strain isotropic elasticity in Simcoon's engineering Voigt order."""

from typing import TYPE_CHECKING

import numpy as np
import warp as wp

# Warp implements indexing only inside compiled kernels.
if TYPE_CHECKING:
    StrainArray = np.ndarray
else:
    StrainArray = wp.array2d[wp.float64]


@wp.kernel
def _elastic(
    strain: StrainArray,
    lame_lambda: wp.float64,
    shear_modulus: wp.float64,
    stress: StrainArray,
):
    point = wp.tid()
    pressure = lame_lambda * (strain[0, point] + strain[1, point] + strain[2, point])
    for j in range(3):
        stress[j, point] = pressure + (shear_modulus + shear_modulus) * strain[j, point]
        stress[j + 3, point] = shear_modulus * strain[j + 3, point]


def eliso_device(strain: wp.array, young: float, poisson: float) -> wp.array:
    """Return device stresses for total strain (6, N) at constant temperature."""
    if strain.ndim != 2 or strain.shape[0] != 6 or strain.dtype != wp.float64:
        raise ValueError("expected float64 strain of shape (6, N)")
    if not np.isfinite(young) or young <= 0 or not -1 < poisson < 0.5:
        raise ValueError("require finite E > 0 and -1 < nu < 0.5")
    shear_modulus = young / (2 * (1 + poisson))
    lame_lambda = 2 * shear_modulus * poisson / (1 - 2 * poisson)
    stress = wp.empty_like(strain)
    if strain.shape[1]:
        wp.launch(
            _elastic,
            dim=strain.shape[1],
            inputs=[strain, wp.float64(lame_lambda), wp.float64(shear_modulus)],
            outputs=[stress],
            device=strain.device,
        )
    return stress


def eliso(
    strain: np.ndarray, young: float, poisson: float, *, device: str = "cuda:0"
) -> np.ndarray:
    """Compute ELISO stress only, without thermal strain or initial stress."""
    if np.iscomplexobj(strain):
        raise ValueError("strain must be real")
    return eliso_device(
        wp.array(
            np.ascontiguousarray(strain, dtype=np.float64),
            dtype=wp.float64,
            device=device,
        ),
        young,
        poisson,
    ).numpy()


from .batch import solid_umat
from .chaboche import epcha_consistent_tangent, epcha_trial, epcha_work_increments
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
