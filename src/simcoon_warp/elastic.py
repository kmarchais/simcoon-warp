"""Small-strain isotropic elasticity in Simcoon's engineering Voigt order."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import warp as wp

from ._typing import kernel

# Warp implements indexing only inside compiled kernels.
if TYPE_CHECKING:
    StrainArray = np.ndarray
else:
    StrainArray = wp.array2d[wp.float64]


@kernel
def _elastic(
    strain: StrainArray,
    lame_lambda: wp.float64,
    shear_modulus: wp.float64,
    stress: StrainArray,
) -> None:
    point = wp.tid()
    pressure = lame_lambda * (strain[0, point] + strain[1, point] + strain[2, point])
    for j in range(3):
        stress[j, point] = pressure + (shear_modulus + shear_modulus) * strain[j, point]
        stress[j + 3, point] = shear_modulus * strain[j + 3, point]


def eliso_device(
    strain: wp.array[Any], young: float, poisson: float
) -> wp.array[wp.float64]:
    """Return device stresses for total strain (6, N) at constant temperature."""
    if strain.ndim != 2 or strain.shape[0] != 6 or strain.dtype != wp.float64:
        msg = "expected float64 strain of shape (6, N)"
        raise ValueError(msg)
    if not np.isfinite(young) or young <= 0 or not -1 < poisson < 0.5:
        msg = "require finite E > 0 and -1 < nu < 0.5"
        raise ValueError(msg)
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
    return cast("wp.array[wp.float64]", stress)


def eliso(
    strain: np.ndarray, young: float, poisson: float, *, device: str = "cuda:0"
) -> np.ndarray:
    """Compute ELISO stress only, without thermal strain or initial stress."""
    if np.iscomplexobj(strain):
        msg = "strain must be real"
        raise ValueError(msg)
    return eliso_device(
        wp.array(
            np.ascontiguousarray(strain, dtype=np.float64),
            dtype=wp.float64,
            device=device,
        ),
        young,
        poisson,
    ).numpy()
