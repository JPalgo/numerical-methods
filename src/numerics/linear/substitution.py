"""Forward and backward substitution for triangular systems."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numerics._validation import SingularMatrixError, as_rhs, as_square_matrix


def forward_substitution(L: ArrayLike, b: ArrayLike, unit_diagonal: bool = False) -> NDArray:
    r"""Solve :math:`Lx = b` for lower-triangular ``L``.

    Complexity: :math:`O(n^2)` time per right-hand side, :math:`O(n)` extra space.
    """
    L = as_square_matrix(L, "L")
    n = L.shape[0]
    b = as_rhs(b, n)
    x = np.zeros(b.shape, dtype=np.result_type(L, b))
    for i in range(n):
        acc = b[i] - L[i, :i] @ x[:i]
        if not unit_diagonal:
            if L[i, i] == 0:
                raise SingularMatrixError(f"zero on the diagonal of L at row {i}")
            acc = acc / L[i, i]
        x[i] = acc
    return x


def back_substitution(U: ArrayLike, b: ArrayLike, unit_diagonal: bool = False) -> NDArray:
    r"""Solve :math:`Ux = b` for upper-triangular ``U``.

    Complexity: :math:`O(n^2)` time per right-hand side, :math:`O(n)` extra space.
    """
    U = as_square_matrix(U, "U")
    n = U.shape[0]
    b = as_rhs(b, n)
    x = np.zeros(b.shape, dtype=np.result_type(U, b))
    for i in range(n - 1, -1, -1):
        acc = b[i] - U[i, i + 1 :] @ x[i + 1 :]
        if not unit_diagonal:
            if U[i, i] == 0:
                raise SingularMatrixError(f"zero on the diagonal of U at row {i}")
            acc = acc / U[i, i]
        x[i] = acc
    return x
