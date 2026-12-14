"""Least squares and rank-revealing tools built on the singular value decomposition."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numerics._validation import as_rhs


def lstsq_svd(A: ArrayLike, b: ArrayLike, rcond: float | None = None) -> tuple[NDArray, int]:
    r"""Minimum-norm least-squares solution of :math:`\min_x \|Ax-b\|_2` via the SVD.

    With :math:`A = U\Sigma V^{H}` the solution is :math:`x = V\Sigma^{+}U^{H}b`, where
    singular values below ``rcond * sigma_max`` are treated as zero. Unlike the normal
    equations this does not square the condition number, and it handles rank-deficient
    problems gracefully. The decomposition itself comes from ``numpy.linalg.svd``.

    Returns
    -------
    x : solution of shape ``(n,)`` or ``(n, k)``
    rank : numerical rank of ``A``

    Complexity
    ----------
    :math:`O(mn\min(m,n))` time, dominated by the SVD.
    """
    A = np.asarray(A)
    if A.ndim != 2:
        raise ValueError("A must be 2-D")
    b = as_rhs(b, A.shape[0])
    U, s, Vh = np.linalg.svd(A, full_matrices=False)
    if rcond is None:
        rcond = np.finfo(float).eps * max(A.shape)
    keep = s > rcond * (s[0] if s.size else 0.0)
    rank = int(np.count_nonzero(keep))
    s_inv = np.zeros_like(s)
    s_inv[keep] = 1.0 / s[keep]
    coeffs = U.conj().T @ b
    coeffs = coeffs * (s_inv if coeffs.ndim == 1 else s_inv[:, None])
    return Vh.conj().T @ coeffs, rank


def polyfit_svd(x: ArrayLike, y: ArrayLike, degree: int) -> NDArray:
    """Least-squares polynomial fit; returns coefficients in ascending order."""
    x = np.asarray(x, dtype=float)
    A = np.vander(x, degree + 1, increasing=True)
    coeffs, _ = lstsq_svd(A, y)
    return coeffs
