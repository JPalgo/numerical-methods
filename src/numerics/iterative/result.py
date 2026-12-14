"""Result container shared by the iterative solvers."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numerics._validation import as_rhs, as_square_matrix


@dataclass(frozen=True)
class IterativeResult:
    """Outcome of an iterative linear solve.

    Attributes
    ----------
    x : final iterate
    iterations : number of iterations performed
    converged : whether the relative residual dropped below ``tol``
    residuals : relative residual ``||b - A x_k|| / ||b||`` for ``k = 0..iterations``
    """

    x: NDArray
    iterations: int
    converged: bool
    residuals: list[float] = field(default_factory=list)


def prepare(A: ArrayLike, b: ArrayLike, x0: ArrayLike | None) -> tuple[NDArray, NDArray, NDArray]:
    """Validate inputs and build the starting vector (zeros by default)."""
    A = as_square_matrix(A)
    b = as_rhs(b, A.shape[0])
    if b.ndim != 1:
        raise ValueError("iterative solvers take a single right-hand side")
    dtype = np.result_type(A, b, float)
    x = np.zeros(A.shape[0], dtype=dtype) if x0 is None else np.array(x0, dtype=dtype)
    if x.shape != b.shape:
        raise ValueError("x0 must have the same shape as b")
    return A.astype(dtype, copy=False), b.astype(dtype, copy=False), x


def relative_residual(A: NDArray, b: NDArray, x: NDArray) -> float:
    """``||b - A x||_2 / ||b||_2`` (absolute residual when ``b`` is zero)."""
    nb = np.linalg.norm(b)
    return float(np.linalg.norm(b - A @ x) / (nb if nb > 0 else 1.0))
