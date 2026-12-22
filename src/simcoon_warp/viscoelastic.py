"""Small-strain 3D viscoelasticity for Simcoon ZENER and PRONK in FP64."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp

Float64: Any = wp.float64
Tensor3D: Any = wp.mat33d
IDENTITY: Any = wp.constant(
    Tensor3D(
        Float64(1.0),
        Float64(0.0),
        Float64(0.0),
        Float64(0.0),
        Float64(1.0),
        Float64(0.0),
        Float64(0.0),
        Float64(0.0),
        Float64(1.0),
    )
)

if TYPE_CHECKING:
    Scalars = Matrices = History = Any
else:
    Scalars = wp.array2d[Float64]
    Matrices = wp.array[Tensor3D]
    History = wp.array2d[Tensor3D]


def visco_coefficients(
    law: str, dt: float, properties: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Convert Simcoon ZENER_closed / PRONK_closed props into (mat, tangent_kg)."""
    if law not in {"ZENER_closed", "PRONK_closed"} or not np.isfinite(dt) or dt <= 0:
        msg = "expected ZENER_closed or PRONK_closed and positive dt"
        raise ValueError(msg)
    parameters = np.asarray(properties, dtype=np.float64).ravel()
    if (
        parameters.ndim != 1
        or len(parameters) < 7
        or not np.isfinite(parameters).all()
        or parameters[2] != 0.0
    ):
        msg = "require finite isothermal properties with alpha == 0"
        raise ValueError(msg)
    is_zener = law == "ZENER_closed"
    if (is_zener and len(parameters) != 7) or (
        not is_zener
        and (
            parameters[3] < 1
            or parameters[3] != int(parameters[3])
            or len(parameters) != 4 + 4 * int(parameters[3])
        )
    ):
        msg = "invalid viscoelastic branch count"
        raise ValueError(msg)
    coefficients = np.vstack((
        [parameters[0], parameters[1], 0.0, 0.0],
        parameters[3 if is_zener else 4 :].reshape(-1, 4),
    ))
    young, poisson = coefficients[:, :2].T.copy()
    if (
        np.any(young <= 0)
        or np.any((poisson <= -1) | (poisson >= 0.5))
        or np.any(coefficients[1:, 2:] <= 0)
    ):
        msg = "invalid elastic moduli or viscosity"
        raise ValueError(msg)
    coefficients[:, 0] = young / (3.0 * (1.0 - 2.0 * poisson))
    coefficients[:, 1] = young / (2.0 * (1.0 + poisson))
    base = coefficients[0, :2]
    branch = coefficients[1:, :2]
    if not is_zener and np.any(base <= branch.sum(axis=0)):
        msg = "require positive relaxed bulk and shear moduli"
        raise ValueError(msg)
    viscous_moduli = coefficients[1:, 2:] / dt
    tangent = base - (
        base**2 / (base + branch[0] + viscous_moduli[0])
        if is_zener
        else (branch**2 / (branch + viscous_moduli)).sum(axis=0)
    )
    return np.ascontiguousarray(coefficients, dtype=np.float64), np.ascontiguousarray(
        tangent, dtype=np.float64
    )


@wp.func
def isotropic_3d(
    strain: Tensor3D, bulk_modulus: Float64, shear_modulus: Float64
) -> Tensor3D:
    """Apply the isotropic bulk and shear response to a strain tensor."""
    trace = strain[0, 0] + strain[1, 1] + strain[2, 2]
    return (strain - IDENTITY * (trace / Float64(3.0))) * (
        Float64(2.0) * shear_modulus
    ) + IDENTITY * (bulk_modulus * trace)


@wp.func
def visco_point_update(
    point: int,
    start: int,
    strain: Tensor3D,
    coefficients: Scalars,
    zener: int,
    dt: Float64,
    previous_viscous_strain: History,
    viscous_strain: History,
    accum_old: Scalars,
    accum_new: Scalars,
    prev_strain: Matrices,
    prev_stress: Matrices,
    work_old: Scalars,
    work_new: Scalars,
    write_trial: int,
) -> Tensor3D:
    r"""Evaluate closed-form Zener or generalized Maxwell stress and optional state.

    Each Maxwell branch solves for the viscous strain :math:`v` using the
    branch stiffness :math:`C_b` and viscosity :math:`D_b`,

    .. math::

        (C_b + D_b/\Delta t)v_{n+1}
        = C_b\varepsilon_{n+1} + (D_b/\Delta t)v_n.

    For Zener the left side also includes :math:`C_0 v_{n+1}` and the
    strain term on the right uses the main spring :math:`C_0`.
    """
    bulk_modulus = coefficients[start, 0]
    shear_modulus = coefficients[start, 1]
    sigma = isotropic_3d(strain, bulk_modulus, shear_modulus)
    dissipation = Float64(0.0)
    branch_count = previous_viscous_strain.shape[1]
    for branch in range(branch_count):
        branch_bulk = coefficients[start + branch + 1, 0]
        branch_shear = coefficients[start + branch + 1, 1]
        viscous_bulk = coefficients[start + branch + 1, 2] / dt
        viscous_shear = coefficients[start + branch + 1, 3] / dt
        previous_strain = previous_viscous_strain[point, branch]
        trial = isotropic_3d(previous_strain, viscous_bulk, viscous_shear)
        modulus = branch_bulk
        shear = branch_shear
        if zener != 0:
            trial += isotropic_3d(strain, bulk_modulus, shear_modulus)
            modulus += bulk_modulus
            shear += shear_modulus
        else:
            trial += isotropic_3d(strain, branch_bulk, branch_shear)
        branch_strain = isotropic_3d(
            trial,
            Float64(1.0) / (Float64(9.0) * (modulus + viscous_bulk)),
            Float64(1.0) / (Float64(4.0) * (shear + viscous_shear)),
        )
        if zener != 0:
            sigma -= isotropic_3d(branch_strain, bulk_modulus, shear_modulus)
        else:
            sigma -= isotropic_3d(branch_strain, branch_bulk, branch_shear)
        if write_trial != 0:
            viscous_increment = branch_strain - previous_strain
            if zener != 0:
                previous_force = prev_stress[point] - isotropic_3d(
                    previous_strain, branch_bulk, branch_shear
                )
                current_force = sigma - isotropic_3d(
                    branch_strain, branch_bulk, branch_shear
                )
            else:
                previous_force = isotropic_3d(
                    prev_strain[point] - previous_strain, branch_bulk, branch_shear
                )
                current_force = isotropic_3d(
                    strain - branch_strain, branch_bulk, branch_shear
                )
            dissipation += Float64(0.5) * wp.ddot(
                previous_force + current_force, viscous_increment
            )
            viscous_strain[point, branch] = branch_strain
            accum_new[point, branch] = accum_old[point, branch] + wp.sqrt(
                wp.ddot(viscous_increment, viscous_increment)
            )
    if write_trial != 0:
        work_increment = Float64(0.5) * wp.ddot(
            prev_stress[point] + sigma, strain - prev_strain[point]
        )
        work_new[0, point] = work_old[0, point] + work_increment
        work_new[1, point] = work_old[1, point] + work_increment - dissipation
        work_new[2, point] = work_old[2, point]
        work_new[3, point] = work_old[3, point] + dissipation
    return sigma


# Existing kernels import the tensor type when allocating branch histories.
M = Tensor3D
