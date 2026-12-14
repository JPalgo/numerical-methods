"""Conjugate gradient method for symmetric positive-definite systems."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from numerics.iterative.result import IterativeResult, prepare, relative_residual


def conjugate_gradient(
    A: ArrayLike,
    b: ArrayLike,
    x0: ArrayLike | None = None,
    tol: float = 1e-10,
    max_iter: int | None = None,
) -> IterativeResult:
    r"""Solve :math:`Ax = b` for symmetric (Hermitian) positive-definite ``A``.

    CG minimises the energy norm :math:`\|x - x_*\|_A` over the growing Krylov space
    :math:`\mathrm{span}\{r_0, Ar_0, \dots\}`. Search directions are mutually
    ``A``-conjugate, so in exact arithmetic it terminates after at most ``n`` steps; in
    floating point it is used as an iterative method and the error shrinks like

    .. math::
        \|e_k\|_A \le 2\Big(\frac{\sqrt\kappa - 1}{\sqrt\kappa + 1}\Big)^k \|e_0\|_A,
        \qquad \kappa = \operatorname{cond}_2(A).

    Needs only matrix-vector products, which makes it the method of choice for large
    sparse systems. ``A`` is *not* checked for definiteness.

    Complexity
    ----------
    One mat-vec (:math:`O(n^2)` dense, :math:`O(\mathrm{nnz})` sparse) and a few
    :math:`O(n)` vector operations per iteration; :math:`O(n)` extra space.
    """
    A, b, x = prepare(A, b, x0)
    if max_iter is None:
        max_iter = 10 * b.size
    r = b - A @ x
    p = r.copy()
    rs = np.vdot(r, r).real
    nb = np.linalg.norm(b) or 1.0
    residuals = [float(np.sqrt(rs) / nb)]
    for k in range(1, max_iter + 1):
        if residuals[-1] <= tol:
            return IterativeResult(x, k - 1, True, residuals)
        Ap = A @ p
        denom = np.vdot(p, Ap).real
        if denom <= 0:  # not positive definite (or breakdown)
            return IterativeResult(x, k - 1, False, residuals)
        alpha = rs / denom
        x = x + alpha * p
        r = r - alpha * Ap
        rs_new = np.vdot(r, r).real
        p = r + (rs_new / rs) * p
        rs = rs_new
        residuals.append(float(np.sqrt(rs) / nb))
    # Out of iterations: the recurrence residual drifts from the true one in floating point,
    # so the last history entry is replaced by the true residual to make `converged` honest.
    residuals[-1] = relative_residual(A, b, x)
    return IterativeResult(x, max_iter, residuals[-1] <= tol, residuals)
