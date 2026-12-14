"""Cholesky factorisation for symmetric / Hermitian positive-definite matrices."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numerics._validation import NotPositiveDefiniteError, as_square_matrix
from numerics.linear.substitution import back_substitution, forward_substitution


def cholesky(A: ArrayLike) -> NDArray:
    r"""Return lower-triangular ``L`` with :math:`A = LL^{H}`.

    Only the lower triangle of ``A`` is read. Works for real symmetric and
    complex Hermitian positive-definite matrices.

    Raises
    ------
    NotPositiveDefiniteError
        If a non-positive pivot appears (``A`` is not positive definite).

    Complexity
    ----------
    :math:`O(n^3)` time (about :math:`\tfrac{1}{3}n^3` flops - half of LU),
    :math:`O(n^2)` space.
    """
    A = as_square_matrix(A)
    n = A.shape[0]
    L = np.zeros_like(A)
    for j in range(n):
        d = A[j, j].real - np.sum(np.abs(L[j, :j]) ** 2)
        if d <= 0:
            raise NotPositiveDefiniteError(f"non-positive pivot at index {j}: matrix is not SPD")
        L[j, j] = np.sqrt(d)
        L[j + 1 :, j] = (A[j + 1 :, j] - L[j + 1 :, :j] @ L[j, :j].conj()) / L[j, j]
    return L


def cholesky_solve(A: ArrayLike, b: ArrayLike) -> NDArray:
    r"""Solve :math:`Ax = b` for SPD / Hermitian PD ``A``: :math:`Ly = b`, :math:`L^H x = y`."""
    L = cholesky(A)
    y = forward_substitution(L, b)
    return back_substitution(L.conj().T, y)
