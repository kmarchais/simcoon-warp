"""Validate host inputs before allocating a material trial on the device."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


def checked_field(
    name: str, values: NDArray[np.generic], shape: tuple[int, ...]
) -> NDArray[np.float64]:
    """Check extents before casting so a short history cannot reach a kernel."""
    if np.shape(values) != shape or 0 in shape or np.iscomplexobj(values):
        message = f"{name} must be a nonempty real array of shape {shape}"
        raise ValueError(message)
    return np.ascontiguousarray(values, dtype=np.float64)
