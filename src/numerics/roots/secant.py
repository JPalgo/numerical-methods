"""Secant method."""

from __future__ import annotations

from collections.abc import Callable

from numerics.roots.result import RootResult


def secant(
    f: Callable[[float], float],
    x0: float,
    x1: float,
    tol: float = 1e-12,
    max_iter: int = 100,
) -> RootResult:
    r"""Derivative-free Newton: replace :math:`f'(x_k)` by a finite-difference slope.

    .. math::
        x_{k+1} = x_k - f(x_k)\frac{x_k - x_{k-1}}{f(x_k) - f(x_{k-1})}

    Order of convergence is the golden ratio :math:`\varphi \approx 1.618` (superlinear)
    with only one new function evaluation per step, which often beats Newton in
    cost per digit when the derivative is expensive.

    Complexity
    ----------
    One evaluation of ``f`` per iteration.
    """
    f0, f1 = f(x0), f(x1)
    history = [x0, x1]
    for k in range(1, max_iter + 1):
        if f1 == 0:
            return RootResult(x1, k - 1, True, history)
        if f1 == f0:
            return RootResult(x1, k - 1, False, history)
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        history.append(x2)
        if abs(x2 - x1) <= tol:
            return RootResult(x2, k, True, history)
        x0, f0, x1, f1 = x1, f1, x2, f(x2)
    return RootResult(x1, max_iter, False, history)
