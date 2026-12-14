"""Small input-validation helpers shared by all modules (internal)."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def as_square_matrix(a: ArrayLike, name: str = "A") -> NDArray:
    """Return ``a`` as a 2-D square floating/complex array (a copy, safe to mutate)."""
    arr = np.array(a)  # copies
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"{name} must be a square 2-D matrix, got shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.inexact):
        arr = arr.astype(float)
    return arr


def as_rhs(b: ArrayLike, n: int, name: str = "b") -> NDArray:
    """Return right-hand side ``b`` as an array of shape ``(n,)`` or ``(n, k)`` (a copy)."""
    arr = np.array(b)
    if arr.ndim not in (1, 2) or arr.shape[0] != n:
        raise ValueError(f"{name} must have shape ({n},) or ({n}, k), got {arr.shape}")
    if not np.issubdtype(arr.dtype, np.inexact):
        arr = arr.astype(float)
    return arr


def as_vector(v: ArrayLike, name: str = "v") -> NDArray:
    """Return ``v`` as a 1-D array (a copy)."""
    arr = np.array(v)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.inexact):
        arr = arr.astype(float)
    return arr


class SingularMatrixError(np.linalg.LinAlgError):
    """Raised when a (numerically) singular matrix or zero pivot is encountered."""


class NotPositiveDefiniteError(np.linalg.LinAlgError):
    """Raised when Cholesky factorisation meets a non-positive pivot."""
