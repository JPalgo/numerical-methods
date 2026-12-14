"""Numerical quadrature: trapezoid, Simpson and Romberg."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def trapezoid(f: Callable[[np.ndarray], np.ndarray], a: float, b: float, n: int) -> float:
    r"""Composite trapezoidal rule with ``n`` panels; error :math:`O(h^2)`; ``n+1`` evaluations."""
    if n < 1:
        raise ValueError("n must be >= 1")
    x = np.linspace(a, b, n + 1)
    y = f(x)
    h = (b - a) / n
    return float(h * (0.5 * y[0] + y[1:-1].sum() + 0.5 * y[-1]))


def simpson(f: Callable[[np.ndarray], np.ndarray], a: float, b: float, n: int) -> float:
    r"""Composite Simpson rule (``n`` even); error :math:`O(h^4)`; ``n+1`` evaluations."""
    if n < 2 or n % 2:
        raise ValueError("n must be an even integer >= 2")
    x = np.linspace(a, b, n + 1)
    y = f(x)
    h = (b - a) / n
    return float(h / 3 * (y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum()))


def romberg(
    f: Callable[[np.ndarray], np.ndarray],
    a: float,
    b: float,
    tol: float = 1e-10,
    max_level: int = 20,
) -> tuple[float, int]:
    r"""Romberg integration: trapezoid halving plus Richardson extrapolation.

    .. math::
        R_{i,j} = R_{i,j-1} + \frac{R_{i,j-1} - R_{i-1,j-1}}{4^j - 1}

    Each column removes one more even power of ``h`` from the error expansion, so smooth
    integrands converge extremely fast. Previously computed function values are reused
    when the step is halved.

    Returns
    -------
    value : estimate of the integral
    levels : number of halvings used

    Complexity
    ----------
    :math:`2^{m}+1` function evaluations after ``m`` halvings; :math:`O(m^2)` extra work.
    """
    h = b - a
    prev = [0.5 * h * float(f(np.array([a, b])).sum())]
    for i in range(1, max_level + 1):
        h /= 2
        mids = a + h * np.arange(1, 2 ** (i - 1) * 2, 2)
        row = [0.5 * prev[0] + h * float(f(mids).sum())]
        for j in range(1, i + 1):
            row.append(row[j - 1] + (row[j - 1] - prev[j - 1]) / (4**j - 1))
        if i > 1 and abs(row[-1] - prev[-1]) <= tol:
            return row[-1], i
        prev = row
    return prev[-1], max_level
