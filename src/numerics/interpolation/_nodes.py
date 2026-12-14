"""Node validation shared by the interpolation routines (internal)."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def check_nodes(x: ArrayLike, y: ArrayLike) -> tuple[NDArray, NDArray]:
    """Validate interpolation data: equal length, at least one point, distinct nodes."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y)
    if x.ndim != 1 or y.shape != x.shape:
        raise ValueError("x and y must be 1-D arrays of the same length")
    if x.size == 0:
        raise ValueError("at least one node is required")
    if np.unique(x).size != x.size:
        raise ValueError("interpolation nodes must be distinct")
    if not np.issubdtype(y.dtype, np.inexact):
        y = y.astype(float)
    return x, y
