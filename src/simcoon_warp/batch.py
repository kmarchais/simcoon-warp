"""Array interface for the same EPICP kernel used by Fedoo."""

from typing import TYPE_CHECKING

import numpy as np
import warp as wp

from .plasticity import VoigtVector, epicp_3d_point

if TYPE_CHECKING:
    from typing import Any, Protocol

    class Field(Protocol):
        def __getitem__(self, key) -> Any: ...
        def __setitem__(self, key, value) -> None: ...

else:
    Field = wp.array2d[wp.float64]


@wp.kernel
def _trial(
    strain: Field,
    strain_increment: Field,
    previous_stress: Field,
    previous_state: Field,
    previous_work: Field,
    bulk_modulus: wp.float64,
    shear_modulus: wp.float64,
    yield_stress: wp.float64,
    hardening_modulus: wp.float64,
    sqrt_hardening: bool,
    next_stress: Field,
    next_state: Field,
    next_work: Field,
    next_tangent: Field,
):
    point = wp.tid()
    total_strain = VoigtVector()
    previous_strain = VoigtVector()
    initial_stress = VoigtVector()
    previous_plastic_strain = VoigtVector()
    for component in range(6):
        previous_strain[component] = strain[point, component]
        total_strain[component] = (
            previous_strain[component] + strain_increment[point, component]
        )
        initial_stress[component] = previous_stress[point, component]
        previous_plastic_strain[component] = previous_state[point, component + 2]
    (
        stress,
        equivalent_plastic_strain,
        plastic_strain,
        tangent,
        total_work,
        elastic_work,
        stored_work,
        dissipation,
    ) = epicp_3d_point(
        total_strain,
        previous_strain,
        initial_stress,
        previous_state[point, 1],
        previous_plastic_strain,
        bulk_modulus,
        shear_modulus,
        yield_stress,
        hardening_modulus,
        sqrt_hardening,
    )
    next_state[point, 0] = previous_state[point, 0]
    next_state[point, 1] = equivalent_plastic_strain
    for component in range(6):
        next_stress[point, component] = stress[component]
        next_state[point, component + 2] = plastic_strain[component]
        for column in range(6):
            next_tangent[point, 6 * component + column] = tangent[component, column]
    next_work[point, 0] = previous_work[point, 0] + total_work
    next_work[point, 1] = previous_work[point, 1] + elastic_work
    next_work[point, 2] = previous_work[point, 2] + stored_work
    next_work[point, 3] = previous_work[point, 3] + dissipation


def solid_umat(
    strain,
    increment,
    stress,
    state,
    work,
    young,
    poisson,
    yield_stress,
    hardening,
    exponent,
    *,
    device="cuda:0",
):
    """FP64 EPICP trial. Return stress, state, work and tangent in Simcoon order."""
    material = [young, poisson, yield_stress, hardening, exponent]
    if not np.isfinite(material).all() or not (
        young > 0
        and -1 < poisson < 0.5
        and yield_stress > 0
        and hardening >= 0
        and exponent in (0.5, 1.0)
    ):
        raise ValueError("invalid solid parameters")
    arrays = []
    for field, rows in zip(
        (strain, increment, stress, state, work), (6, 6, 6, 8, 4), strict=True
    ):
        if np.iscomplexobj(field):
            raise ValueError("real fields required")
        point_values = np.ascontiguousarray(np.asarray(field).T, dtype=np.float64)
        if (
            point_values.ndim != 2
            or not len(point_values)
            or point_values.shape[1] != rows
            or (arrays and len(point_values) != len(arrays[0]))
            or not np.isfinite(point_values).all()
        ):
            raise ValueError("invalid solid arrays")
        arrays.append(point_values)
    if np.any(arrays[3][:, 1] < 0):
        raise ValueError("negative accumulated plastic strain")
    point_count = len(arrays[0])
    parameters = (
        young / (3 * (1 - 2 * poisson)),
        young / (2 * (1 + poisson)),
        yield_stress,
        hardening,
        exponent == 0.5,
    )

    fields = [wp.array(field, dtype=wp.float64, device=device) for field in arrays]
    outputs = [
        wp.empty((point_count, width), dtype=wp.float64, device=device)
        for width in (6, 8, 4, 36)
    ]
    wp.launch(
        _trial,
        dim=point_count,
        inputs=[*fields, *parameters],
        outputs=outputs,
        device=device,
    )
    updated_stress, updated_state, updated_work, tangent = (
        field.numpy() for field in outputs
    )
    return (
        updated_stress.T,
        updated_state.T,
        updated_work.T,
        tangent.reshape(point_count, 6, 6).T,
    )
