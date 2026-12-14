"""LU factorisation with partial pivoting (Doolittle form)."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numerics._validation import SingularMatrixError, as_rhs, as_square_matrix
from numerics.linear.substitution import back_substitution, forward_substitution


def lu_decompose(A: ArrayLike, pivot_tol: float = 1e-14) -> tuple[NDArray, NDArray, NDArray]:
    r"""Factorise :math:`PA = LU` with row pivoting.

    Returns
    -------
    P : (n, n) permutation matrix
    L : (n, n) unit lower triangular
    U : (n, n) upper triangular

    Parameters
    ----------
    pivot_tol : float
        A pivot smaller than ``pivot_tol * max|A|`` is treated as zero (same rule as
        :func:`numerics.linear.gauss_solve`).

    Raises
    ------
    SingularMatrixError
        If a column has no non-zero pivot.

    Complexity
    ----------
    :math:`O(n^3)` time (about :math:`\tfrac{2}{3}n^3` flops), :math:`O(n^2)` space.
    Once factorised, every additional right-hand side costs only :math:`O(n^2)`.
    """
    U = as_square_matrix(A)
    n = U.shape[0]
    scale = np.max(np.abs(U)) if U.size else 0.0
    L = np.eye(n, dtype=U.dtype)
    perm = np.arange(n)

    for k in range(n):
        p = k + int(np.argmax(np.abs(U[k:, k])))
        if abs(U[p, k]) <= pivot_tol * scale or U[p, k] == 0:
            raise SingularMatrixError(f"matrix is singular to working precision (column {k})")
        if p != k:
            U[[k, p], k:] = U[[p, k], k:]
            L[[k, p], :k] = L[[p, k], :k]
            perm[[k, p]] = perm[[p, k]]
        L[k + 1 :, k] = U[k + 1 :, k] / U[k, k]
        U[k + 1 :, k:] -= np.outer(L[k + 1 :, k], U[k, k:])
        U[k + 1 :, k] = 0

    P = np.eye(n, dtype=U.dtype)[perm]
    return P, L, U


def lu_solve(P: ArrayLike, L: ArrayLike, U: ArrayLike, b: ArrayLike) -> NDArray:
    r"""Solve :math:`Ax = b` given :math:`PA = LU`: :math:`Ly = Pb`, then :math:`Ux = y`.

    Complexity: :math:`O(n^2)` per right-hand side.
    """
    P = as_square_matrix(P, "P")
    b = as_rhs(b, P.shape[0])
    y = forward_substitution(L, P @ b, unit_diagonal=True)
    return back_substitution(U, y)


def solve_lu(A: ArrayLike, b: ArrayLike) -> NDArray:
    """Convenience wrapper: factorise ``A`` and solve for ``b``."""
    P, L, U = lu_decompose(A)
    return lu_solve(P, L, U, b)


def determinant(A: ArrayLike) -> float | complex:
    r"""Determinant via LU: :math:`\det A = \det(P)^{-1}\prod_i u_{ii}`. :math:`O(n^3)`."""
    try:
        P, _, U = lu_decompose(A)
    except SingularMatrixError:
        return 0.0
    n = P.shape[0]
    # sign of the permutation = parity of the number of swaps encoded in P
    perm = np.argmax(P.real, axis=1)
    sign, seen = 1, np.zeros(n, dtype=bool)
    for i in range(n):
        if not seen[i]:
            j, length = i, 0
            while not seen[j]:
                seen[j] = True
                j = perm[j]
                length += 1
            if length % 2 == 0:
                sign = -sign
    return sign * np.prod(np.diag(U))
