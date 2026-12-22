"""Static types for the Warp decorators used by this package."""

from typing import TYPE_CHECKING, cast

import warp as wp

if TYPE_CHECKING:
    from collections.abc import Callable

# Warp's decorator also supports configured factories. Here we use its direct form.
kernel = cast("Callable[[Callable[..., None]], wp.Kernel]", wp.kernel)
