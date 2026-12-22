"""Array interface for the same EPICP kernel used by Fedoo."""

from typing import TYPE_CHECKING

import numpy as np
import warp as wp

from .plasticity import epicp_3d_point, vec6d

if TYPE_CHECKING:
    from typing import Any, Protocol

    class Field(Protocol):
        def __getitem__(self, key) -> Any: ...
        def __setitem__(self, key, value) -> None: ...
else:
    Field = wp.array2d[wp.float64]


@wp.kernel
def _trial(
    e: Field,
    de: Field,
    s0: Field,
    v: Field,
    w: Field,
    bulk: wp.float64,
    g: wp.float64,
    sy: wp.float64,
    h: wp.float64,
    root: bool,
    s: Field,
    u: Field,
    work: Field,
    c: Field,
):
    i = wp.tid()
    total = vec6d()
    old = vec6d()
    stress = vec6d()
    ep = vec6d()
    for j in range(6):
        old[j] = e[i, j]
        total[j] = old[j] + de[i, j]
        stress[j] = s0[i, j]
        ep[j] = v[i, j + 2]
    sig, p, plastic, tangent, d0, d1, d2, d3 = epicp_3d_point(
        total, old, stress, v[i, 1], ep, bulk, g, sy, h, root
    )
    u[i, 0] = v[i, 0]
    u[i, 1] = p
    for j in range(6):
        s[i, j] = sig[j]
        u[i, j + 2] = plastic[j]
        for k in range(6):
            c[i, 6 * j + k] = tangent[j, k]
    work[i, 0] = w[i, 0] + d0
    work[i, 1] = w[i, 1] + d1
    work[i, 2] = w[i, 2] + d2
    work[i, 3] = w[i, 3] + d3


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
    for a, rows in zip(
        (strain, increment, stress, state, work), (6, 6, 6, 8, 4), strict=True
    ):
        if np.iscomplexobj(a):
            raise ValueError("real fields required")
        x = np.ascontiguousarray(np.asarray(a).T, dtype=np.float64)
        if (
            x.ndim != 2
            or not len(x)
            or x.shape[1] != rows
            or (arrays and len(x) != len(arrays[0]))
            or not np.isfinite(x).all()
        ):
            raise ValueError("invalid solid arrays")
        arrays.append(x)
    if np.any(arrays[3][:, 1] < 0):
        raise ValueError("negative accumulated plastic strain")
    n = len(arrays[0])
    props = (
        young / (3 * (1 - 2 * poisson)),
        young / (2 * (1 + poisson)),
        yield_stress,
        hardening,
        exponent == 0.5,
    )

    fields = [wp.array(a, dtype=wp.float64, device=device) for a in arrays]
    outputs = [wp.empty((n, k), dtype=wp.float64, device=device) for k in (6, 8, 4, 36)]
    wp.launch(_trial, dim=n, inputs=[*fields, *props], outputs=outputs, device=device)
    s, v, w, c = (a.numpy() for a in outputs)
    return s.T, v.T, w.T, c.reshape(n, 6, 6).T
