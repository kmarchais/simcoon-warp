"""Check the engineering shear convention against Hooke's law (MPa)."""

import argparse
import logging

import numpy as np

import simcoon_warp as sw


def shear_stress(device: str = "cuda:0") -> np.ndarray:
    """Apply a different engineering shear strain at each material point."""
    young, poisson = 210000.0, 0.3
    shear = np.linspace(-0.002, 0.002, 4097)
    strain = np.zeros((6, shear.size))
    strain[3] = shear  # Voigt order: xx, yy, zz, xy, xz, yz
    stress = sw.eliso(strain, young, poisson, device=device)

    shear_modulus = young / (2 * (1 + poisson))
    np.testing.assert_allclose(stress[3], shear_modulus * shear, rtol=1e-12)
    np.testing.assert_array_equal(stress[[0, 1, 2, 4, 5]], 0.0)
    return stress[3]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", default="cuda:0", help="Warp device, e.g. cpu or cuda:0"
    )
    stress = shear_stress(parser.parse_args().device)
    logging.getLogger(__name__).info("Peak shear stress %.3f MPa", stress.max())
