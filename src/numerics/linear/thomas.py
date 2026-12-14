"""Thomas algorithm: O(n) solver for tridiagonal systems."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numerics._validation import SingularMatrixError, as_vector


def tridiagonal_to_dense(lower: ArrayLike, diag: ArrayLike, upper: ArrayLike) -> NDArray:
    """Assemble the dense ``(n, n)`` matrix from its three diagonals (for tests and plots)."""
    lower, diag, upper = (as_vector(v) for v in (lower, diag, upper))
    return np.diag(lower, -1) + np.diag(diag) + np.diag(upper, 1)


def thomas_solve(lower: ArrayLike, diag: ArrayLike, upper: ArrayLike, rhs: ArrayLike) -> NDArray:
    r"""Solve a tridiagonal system with the Thomas algorithm.

    The matrix is given by its diagonals::

        diag[0] upper[0]
        lower[0] diag[1] upper[1]
                 ...
                         lower[n-2] diag[n-1]

    This is Gaussian elimination specialised to the tridiagonal pattern: a forward
    sweep eliminates ``lower`` and a backward sweep recovers the solution.
    **No pivoting** is performed, so the method is only guaranteed stable for
    diagonally dominant or symmetric positive-definite matrices (typical for
    finite-difference discretisations and cubic splines).

    Parameters
    ----------
    lower : (n-1,) sub-diagonal
    diag : (n,) main diagonal
    upper : (n-1,) super-diagonal
    rhs : (n,) right-hand side

    Raises
    ------
    SingularMatrixError
        If a zero pivot is met.

    Complexity
    ----------
    :math:`O(n)` time and space (about :math:`8n` flops) versus :math:`O(n^3)` for a dense solve.
    """
    a = as_vector(lower, "lower")
    b = as_vector(diag, "diag")
    c = as_vector(upper, "upper")
    d = as_vector(rhs, "rhs")
    n = b.size
    if a.size != n - 1 or c.size != n - 1 or d.size != n:
        raise ValueError("expected len(lower) == len(upper) == n-1 and len(diag) == len(rhs) == n")
    dtype = np.result_type(a, b, c, d)
    c_star = np.zeros(n - 1, dtype=dtype)
    d_star = np.zeros(n, dtype=dtype)

    if b[0] == 0:
        raise SingularMatrixError("zero pivot at row 0")
    if n > 1:
        c_star[0] = c[0] / b[0]
    d_star[0] = d[0] / b[0]
    for i in range(1, n):
        denom = b[i] - a[i - 1] * c_star[i - 1]
        if denom == 0:
            raise SingularMatrixError(f"zero pivot at row {i}")
        if i < n - 1:
            c_star[i] = c[i] / denom
        d_star[i] = (d[i] - a[i - 1] * d_star[i - 1]) / denom

    x = np.zeros(n, dtype=dtype)
    x[-1] = d_star[-1]
    for i in range(n - 2, -1, -1):
        x[i] = d_star[i] - c_star[i] * x[i + 1]
    return x
