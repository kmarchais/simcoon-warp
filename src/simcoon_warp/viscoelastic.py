"""Small-strain 3D viscoelasticity for Simcoon ZENER and PRONK in FP64."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp

from ._typing import kernel
from ._validation import checked_field
from .elastic import eliso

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


@kernel
def _visco_batch(
    strain: Matrices,
    coefficients: Scalars,
    zener: int,
    dt: Float64,
    old_viscous: History,
    new_viscous: History,
    old_accum: Scalars,
    new_accum: Scalars,
    old_strain: Matrices,
    old_stress: Matrices,
    old_work: Scalars,
    new_work: Scalars,
    stress: Matrices,
) -> None:
    point = int(wp.tid())  # ty: ignore[invalid-argument-type]  # 1D launch.
    stress[point] = visco_point_update(
        point,
        0,
        strain[point],
        coefficients,
        zener,
        dt,
        old_viscous,
        new_viscous,
        old_accum,
        new_accum,
        old_strain,
        old_stress,
        old_work,
        new_work,
        1,
    )


def _tensor(voigt: np.ndarray, *, strain: bool) -> np.ndarray:
    values = voigt[[0, 3, 4, 3, 1, 5, 4, 5, 2]].reshape(3, 3, -1)
    if strain:
        values[~np.eye(3, dtype=bool)] *= 0.5
    return np.ascontiguousarray(values.transpose(2, 0, 1))


def _voigt(tensor: np.ndarray, *, strain: bool) -> np.ndarray:
    result = tensor[:, [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
    if strain:
        result[:, 3:] *= 2.0
    return result.T


def _tangent(bulk: float, shear: float, count: int) -> np.ndarray:
    matrix = np.eye(6) * shear
    matrix[:3, :3] = bulk - 2 * shear / 3
    matrix[:3, :3] += np.eye(3) * (2 * shear)
    return np.asfortranarray(np.broadcast_to(matrix[:, :, None], (6, 6, count)))


def linear_trial(
    law: str,
    props: np.ndarray,
    strain: np.ndarray,
    increment: np.ndarray,
    stress: np.ndarray,
    state: np.ndarray,
    work: np.ndarray,
    dt: float,
    *,
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate an isothermal linear UMAT using the same update as resident solids."""
    count = strain.shape[-1]
    elastic = law == "ELISO"
    zener = law == "ZENER_closed"
    if not np.isfinite(dt) or dt < 0:
        msg = "expected a finite nonnegative time increment"
        raise ValueError(msg)
    parameters = None
    if elastic:
        young, poisson = props[:2]
        if not np.isfinite(young) or young <= 0 or not -1 < poisson < 0.5:
            msg = "invalid elastic moduli"
            raise ValueError(msg)
        rows = 1
    else:
        # Fedoo requests the instantaneous elastic tangent at initialization.
        parameters = visco_coefficients(law, dt or 1.0, props)
        rows = 8 if zener else 7 * len(parameters[0])

    strain, increment, stress, state, work = (
        checked_field(name, field, (size, count))
        for name, field, size in (
            ("strain", strain, 6),
            ("increment", increment, 6),
            ("stress", stress, 6),
            ("state", state, rows),
            ("work", work, 4),
        )
    )
    if not all(
        np.isfinite(field).all() for field in (strain, increment, stress, state, work)
    ):
        msg = "nonfinite material input"
        raise ValueError(msg)
    if parameters is None or dt == 0:
        young, poisson = props[:2]
        bulk = young / (3 * (1 - 2 * poisson))
        shear = young / (2 * (1 + poisson))
        if not elastic and any(
            np.any(x) for x in (strain, increment, stress, state, work)
        ):
            msg = "zero viscoelastic time step requires zero initial fields"
            raise ValueError(msg)
        updated = eliso(strain + increment, young, poisson, device=device)
        energy = 0.5 * np.sum((stress + updated) * increment, axis=0)
        new_work = work.copy(order="F")
        new_work[:2] += energy
        return (
            np.asfortranarray(updated),
            state.copy(order="F"),
            new_work,
            _tangent(bulk, shear, count),
        )

    # Each branch stores accumulated length followed by six engineering strains.
    coefficients, moduli = parameters
    branches = len(coefficients) - 1
    offset = 1 if zener else 7
    history = state[offset:].reshape(branches, 7, count)
    viscous = _tensor(history[:, 1:].transpose(1, 2, 0), strain=True)
    old_viscous = wp.array(
        viscous.reshape(count, branches, 3, 3), dtype=Tensor3D, device=device
    )
    old_accum = wp.array(
        np.ascontiguousarray(history[:, 0].T), dtype=Float64, device=device
    )
    old_work = wp.array(work, dtype=Float64, device=device)
    new_viscous = wp.empty_like(old_viscous)
    new_accum = wp.empty_like(old_accum)
    updated_work = wp.empty_like(old_work)
    updated_stress = wp.empty(count, dtype=Tensor3D, device=device)
    wp.launch(
        _visco_batch,
        count,
        device=device,
        inputs=[
            wp.array(
                _tensor(strain + increment, strain=True), dtype=Tensor3D, device=device
            ),
            wp.array(coefficients, dtype=Float64, device=device),
            int(zener),
            dt,
            old_viscous,
            new_viscous,
            old_accum,
            new_accum,
            wp.array(_tensor(strain, strain=True), dtype=Tensor3D, device=device),
            wp.array(_tensor(stress, strain=False), dtype=Tensor3D, device=device),
            old_work,
            updated_work,
            updated_stress,
        ],
    )
    trial = np.zeros_like(state, order="F")
    trial[0] = state[0]
    trial[offset::7] = new_accum.numpy().T
    for branch, tensor in enumerate(new_viscous.numpy().swapaxes(0, 1)):
        start = offset + 7 * branch + 1
        values = _voigt(tensor, strain=True)
        trial[start : start + 6] = values
        if not zener:
            bulk_ratio, shear_ratio = coefficients[branch + 1, :2] / coefficients[0, :2]
            trial[1:7] += shear_ratio * values
            trial[1:4] += (bulk_ratio - shear_ratio) * values[:3].mean(axis=0)
    return (
        np.asfortranarray(_voigt(updated_stress.numpy(), strain=False)),
        trial,
        np.asfortranarray(updated_work.numpy()),
        _tangent(*moduli, count),
    )
