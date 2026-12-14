"""Gaussian elimination with partial pivoting."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numerics._validation import SingularMatrixError, as_rhs, as_square_matrix
from numerics.linear.substitution import back_substitution


def gauss_solve(A: ArrayLike, b: ArrayLike, pivot_tol: float = 1e-14) -> NDArray:
    r"""Solve :math:`Ax = b` by Gaussian elimination with partial (row) pivoting.

    At step ``k`` the row with the largest :math:`|a_{ik}|`, ``i >= k``, is swapped
    into the pivot position. This bounds the multipliers by 1 and keeps the
    elimination backward stable in practice.

    Parameters
    ----------
    A : (n, n) array_like, real or complex
    b : (n,) or (n, k) array_like
    pivot_tol : float
        A pivot smaller than ``pivot_tol * max|A|`` is treated as zero.

    Raises
    ------
    SingularMatrixError
        If no usable pivot exists.

    Complexity
    ----------
    :math:`O(n^3)` time (about :math:`\tfrac{2}{3}n^3` flops), :math:`O(n^2)` space.
    """
    A = as_square_matrix(A)
    n = A.shape[0]
    b = as_rhs(b, n)
    dtype = np.result_type(A, b)
    A = A.astype(dtype, copy=False)
    b = b.astype(dtype, copy=False)
    scale = np.max(np.abs(A)) if A.size else 0.0

    for k in range(n):
        p = k + int(np.argmax(np.abs(A[k:, k])))
        if abs(A[p, k]) <= pivot_tol * scale or A[p, k] == 0:
            raise SingularMatrixError(f"matrix is singular to working precision (column {k})")
        if p != k:
            A[[k, p]] = A[[p, k]]
            b[[k, p]] = b[[p, k]]
        factors = A[k + 1 :, k] / A[k, k]
        A[k + 1 :, k:] -= np.outer(factors, A[k, k:])
        b[k + 1 :] -= np.multiply.outer(factors, b[k]) if b.ndim == 2 else factors * b[k]

    return back_substitution(np.triu(A), b)
