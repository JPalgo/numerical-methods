"""Jacobi iteration."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from numerics._validation import SingularMatrixError
from numerics.iterative.result import IterativeResult, prepare, relative_residual


def jacobi(
    A: ArrayLike,
    b: ArrayLike,
    x0: ArrayLike | None = None,
    tol: float = 1e-10,
    max_iter: int = 10_000,
) -> IterativeResult:
    r"""Solve :math:`Ax = b` with the Jacobi method.

    Split :math:`A = D + R` (``D`` diagonal); iterate
    :math:`x^{(k+1)} = D^{-1}(b - R x^{(k)})`. Every component is updated from the
    *previous* iterate, so one sweep is trivially parallel (and vectorised here).

    Converges for strictly diagonally dominant matrices (and, more generally, whenever
    the spectral radius of :math:`-D^{-1}R` is below 1).

    Complexity
    ----------
    :math:`O(n^2)` per iteration for a dense matrix, :math:`O(n^2)` space.
    """
    A, b, x = prepare(A, b, x0)
    d = np.diag(A).copy()
    if np.any(d == 0):
        raise SingularMatrixError("Jacobi needs a non-zero diagonal")
    R = A - np.diagflat(d)
    residuals = [relative_residual(A, b, x)]
    for k in range(1, max_iter + 1):
        if residuals[-1] <= tol:
            return IterativeResult(x, k - 1, True, residuals)
        x = (b - R @ x) / d
        residuals.append(relative_residual(A, b, x))
        if not np.isfinite(residuals[-1]):
            return IterativeResult(x, k, False, residuals)
    return IterativeResult(x, max_iter, residuals[-1] <= tol, residuals)
