"""Dominant and nearest eigenpairs by power iteration and inverse iteration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numerics._validation import as_square_matrix
from numerics.linear.lu import lu_decompose, lu_solve


@dataclass(frozen=True)
class EigenResult:
    """Approximate eigenpair ``A v = value * v`` with ``||v|| = 1``."""

    value: complex | float
    vector: NDArray
    iterations: int
    converged: bool


def _start_vector(n: int, dtype) -> NDArray:
    # Deterministic, generic start: avoids being orthogonal to the dominant eigenvector
    # for typical test matrices without relying on a random seed.
    v = np.arange(1, n + 1, dtype=float) ** 0.5 + 0.1
    return (v / np.linalg.norm(v)).astype(dtype)


def power_iteration(
    A: ArrayLike, x0: ArrayLike | None = None, tol: float = 1e-10, max_iter: int = 10_000
) -> EigenResult:
    r"""Dominant eigenpair by the power method with a Rayleigh-quotient estimate.

    Iterates :math:`x \leftarrow Ax / \|Ax\|`; the error shrinks like
    :math:`|\lambda_2/\lambda_1|^k`, so it is slow when the two largest eigenvalues are
    close in modulus, and fails if :math:`|\lambda_1| = |\lambda_2|` (e.g. a complex
    conjugate pair). Works for real and complex matrices; for Hermitian ``A`` the
    Rayleigh quotient is accurate to second order.

    Complexity
    ----------
    :math:`O(n^2)` per iteration (dense mat-vec).
    """
    A = as_square_matrix(A)
    n = A.shape[0]
    x = _start_vector(n, A.dtype) if x0 is None else np.array(x0, dtype=A.dtype)
    x = x / np.linalg.norm(x)
    lam = np.vdot(x, A @ x)
    for k in range(1, max_iter + 1):
        y = A @ x
        norm = np.linalg.norm(y)
        if norm == 0:
            return EigenResult(0.0, x, k, True)
        x = y / norm
        Ax = A @ x
        lam = np.vdot(x, Ax)
        if np.linalg.norm(Ax - lam * x) <= tol * max(1.0, abs(lam)):
            return EigenResult(_tidy(lam), x, k, True)
    return EigenResult(_tidy(lam), x, max_iter, False)


def inverse_iteration(
    A: ArrayLike,
    shift: complex = 0.0,
    x0: ArrayLike | None = None,
    tol: float = 1e-12,
    max_iter: int = 200,
) -> EigenResult:
    r"""Eigenpair closest to ``shift`` by inverse iteration.

    Applies the power method to :math:`(A - \mu I)^{-1}`, whose dominant eigenvalue is
    :math:`1/(\lambda - \mu)` for the eigenvalue :math:`\lambda` nearest :math:`\mu`.
    The matrix is LU-factorised **once**; each step is then a cheap triangular solve.
    A shift very close to an eigenvalue converges in a handful of steps (the matrix is
    nearly singular, but the error in the solve points in the right direction).

    Complexity
    ----------
    :math:`O(n^3)` once for the factorisation, then :math:`O(n^2)` per iteration.
    """
    A = as_square_matrix(A)
    n = A.shape[0]
    dtype = np.result_type(A.dtype, np.asarray(shift).dtype)
    M = A.astype(dtype) - shift * np.eye(n, dtype=dtype)
    P, L, U = lu_decompose(M)
    x = _start_vector(n, dtype) if x0 is None else np.array(x0, dtype=dtype)
    x = x / np.linalg.norm(x)
    lam = np.vdot(x, A @ x)
    for k in range(1, max_iter + 1):
        y = lu_solve(P, L, U, x)
        x = y / np.linalg.norm(y)
        lam_new = np.vdot(x, A @ x)
        if np.linalg.norm(A @ x - lam_new * x) <= tol * max(1.0, abs(lam_new)):
            return EigenResult(_tidy(lam_new), x, k, True)
        lam = lam_new
    return EigenResult(_tidy(lam), x, max_iter, False)


def _tidy(value: complex) -> complex | float:
    """Drop a numerically-zero imaginary part."""
    value = complex(value)
    return value.real if abs(value.imag) <= 1e-12 * max(1.0, abs(value.real)) else value
