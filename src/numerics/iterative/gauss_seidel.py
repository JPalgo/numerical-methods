"""Gauss-Seidel iteration (and its SOR generalisation)."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from numerics._validation import SingularMatrixError
from numerics.iterative.result import IterativeResult, prepare, relative_residual


def gauss_seidel(
    A: ArrayLike,
    b: ArrayLike,
    x0: ArrayLike | None = None,
    tol: float = 1e-10,
    max_iter: int = 10_000,
    omega: float = 1.0,
) -> IterativeResult:
    r"""Solve :math:`Ax = b` with Gauss-Seidel (``omega = 1``) or SOR (``omega != 1``).

    Row ``i`` is updated using the *already updated* components ``x[:i]``:

    .. math::
        x_i \leftarrow (1-\omega)x_i + \frac{\omega}{a_{ii}}
        \Big(b_i - \sum_{j<i} a_{ij}x_j - \sum_{j>i} a_{ij}x_j\Big)

    Typically needs about half as many sweeps as Jacobi, but the sweep is inherently
    sequential. Converges for strictly diagonally dominant matrices and for SPD matrices
    (with ``0 < omega < 2`` for SOR).

    Complexity
    ----------
    :math:`O(n^2)` per sweep for a dense matrix.
    """
    if not 0 < omega < 2:
        raise ValueError("omega must lie in (0, 2)")
    A, b, x = prepare(A, b, x0)
    if np.any(np.diag(A) == 0):
        raise SingularMatrixError("Gauss-Seidel needs a non-zero diagonal")
    n = b.size
    residuals = [relative_residual(A, b, x)]
    for k in range(1, max_iter + 1):
        if residuals[-1] <= tol:
            return IterativeResult(x, k - 1, True, residuals)
        for i in range(n):
            sigma = A[i, :i] @ x[:i] + A[i, i + 1 :] @ x[i + 1 :]
            x[i] = (1 - omega) * x[i] + omega * (b[i] - sigma) / A[i, i]
        residuals.append(relative_residual(A, b, x))
        if not np.isfinite(residuals[-1]):
            return IterativeResult(x, k, False, residuals)
    return IterativeResult(x, max_iter, residuals[-1] <= tol, residuals)
