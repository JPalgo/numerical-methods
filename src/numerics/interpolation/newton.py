"""Newton interpolation with divided differences."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numerics.interpolation._nodes import check_nodes


def divided_differences(x: ArrayLike, y: ArrayLike) -> NDArray:
    r"""Newton coefficients :math:`c_k = f[x_0, \dots, x_k]`.

    Built in place from the recurrence
    :math:`f[x_i..x_{i+k}] = (f[x_{i+1}..x_{i+k}] - f[x_i..x_{i+k-1}])/(x_{i+k}-x_i)`.

    Complexity
    ----------
    :math:`O(n^2)` time, :math:`O(n)` space.
    """
    x, y = check_nodes(x, y)
    c = y.copy()
    for k in range(1, x.size):
        c[k:] = (c[k:] - c[k - 1 : -1]) / (x[k:] - x[: x.size - k])
    return c


def newton_interpolate(x: ArrayLike, y: ArrayLike, xq: ArrayLike) -> NDArray:
    r"""Evaluate :math:`p(t) = c_0 + c_1(t-x_0) + c_2(t-x_0)(t-x_1) + \dots` (nested form).

    Adding a new data point only appends one coefficient, unlike Vandermonde or Lagrange.

    Complexity
    ----------
    :math:`O(n^2)` to build the coefficients, then :math:`O(n)` per evaluation point.
    """
    x, y = check_nodes(x, y)
    c = divided_differences(x, y)
    t = np.asarray(xq, dtype=float)
    out = np.full(t.shape, c[-1], dtype=c.dtype)
    for k in range(x.size - 2, -1, -1):
        out = out * (t - x[k]) + c[k]
    return out
