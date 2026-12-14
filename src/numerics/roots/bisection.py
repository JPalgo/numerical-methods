"""Bisection method."""

from __future__ import annotations

from collections.abc import Callable

from numerics.roots.result import RootResult


def bisection(
    f: Callable[[float], float],
    a: float,
    b: float,
    tol: float = 1e-12,
    max_iter: int = 200,
) -> RootResult:
    r"""Find a root of ``f`` in ``[a, b]`` by repeated interval halving.

    Requires a sign change, :math:`f(a)f(b) \le 0`. The bracket width after ``k`` steps is
    :math:`(b-a)/2^k`, so about :math:`\log_2((b-a)/\mathrm{tol})` iterations are needed:
    linear convergence, but guaranteed.

    Raises
    ------
    ValueError
        If ``f(a)`` and ``f(b)`` have the same strict sign.

    Complexity
    ----------
    One function evaluation per iteration, :math:`O(\log_2((b-a)/\mathrm{tol}))` total.
    """
    fa, fb = f(a), f(b)
    if fa == 0:
        return RootResult(a, 0, True, [a])
    if fb == 0:
        return RootResult(b, 0, True, [b])
    if fa * fb > 0:
        raise ValueError("f(a) and f(b) must have opposite signs")
    history = []
    for k in range(1, max_iter + 1):
        m = 0.5 * (a + b)
        history.append(m)
        fm = f(m)
        if fm == 0 or 0.5 * (b - a) <= tol:
            return RootResult(m, k, True, history)
        if fa * fm < 0:
            b = m
        else:
            a, fa = m, fm
    return RootResult(history[-1], max_iter, False, history)
