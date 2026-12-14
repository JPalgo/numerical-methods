"""Newton-Raphson method."""

from __future__ import annotations

from collections.abc import Callable

from numerics.roots.result import RootResult


def newton(
    f: Callable[[float], float],
    df: Callable[[float], float],
    x0: float,
    tol: float = 1e-12,
    max_iter: int = 100,
) -> RootResult:
    r"""Find a root with :math:`x_{k+1} = x_k - f(x_k)/f'(x_k)`.

    Converges **quadratically** near a simple root (the number of correct digits roughly
    doubles per step) but needs a good starting point and a non-vanishing derivative.
    Stops when :math:`|x_{k+1} - x_k| \le \mathrm{tol}` or :math:`f(x_k) = 0`; returns
    ``converged=False`` if the derivative vanishes or ``max_iter`` is reached.

    Complexity
    ----------
    One evaluation of ``f`` and one of ``df`` per iteration.
    """
    x = x0
    history = [x]
    for k in range(1, max_iter + 1):
        fx = f(x)
        if fx == 0:
            return RootResult(x, k - 1, True, history)
        dfx = df(x)
        if dfx == 0:
            return RootResult(x, k - 1, False, history)
        x_new = x - fx / dfx
        history.append(x_new)
        if abs(x_new - x) <= tol:
            return RootResult(x_new, k, True, history)
        x = x_new
    return RootResult(x, max_iter, False, history)
