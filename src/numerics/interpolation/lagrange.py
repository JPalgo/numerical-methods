"""Lagrange interpolation: direct form and the numerically friendlier barycentric form."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numerics.interpolation._nodes import check_nodes


def lagrange_interpolate(x: ArrayLike, y: ArrayLike, xq: ArrayLike) -> NDArray:
    r"""Evaluate the interpolating polynomial in Lagrange form.

    .. math::
        p(t) = \sum_i y_i \ell_i(t), \qquad
        \ell_i(t) = \prod_{j\ne i}\frac{t - x_j}{x_i - x_j}

    Complexity
    ----------
    :math:`O(n^2)` per evaluation point, :math:`O(1)` extra space per point.
    """
    x, y = check_nodes(x, y)
    t = np.asarray(xq, dtype=float)
    out = np.zeros(t.shape, dtype=y.dtype)
    for i in range(x.size):
        li = np.ones(t.shape)
        for j in range(x.size):
            if j != i:
                li = li * (t - x[j]) / (x[i] - x[j])
        out = out + y[i] * li
    return out


def barycentric_weights(x: ArrayLike) -> NDArray:
    r""":math:`w_i = 1/\prod_{j\ne i}(x_i - x_j)`; :math:`O(n^2)` once per node set."""
    x = np.asarray(x, dtype=float)
    diff = x[:, None] - x[None, :]
    np.fill_diagonal(diff, 1.0)
    return 1.0 / np.prod(diff, axis=1)


def barycentric_interpolate(x: ArrayLike, y: ArrayLike, xq: ArrayLike) -> NDArray:
    r"""Evaluate the interpolant with the second barycentric formula.

    .. math::
        p(t) = \frac{\sum_i \frac{w_i}{t - x_i}\,y_i}{\sum_i \frac{w_i}{t - x_i}}

    Complexity
    ----------
    :math:`O(n^2)` for the weights, then :math:`O(n)` per evaluation point; it is
    also much more stable than the monomial form. Query points equal to a node return
    the data value exactly.
    """
    x, y = check_nodes(x, y)
    w = barycentric_weights(x)
    t = np.asarray(xq, dtype=float)
    flat = t.ravel()
    diff = flat[:, None] - x[None, :]
    exact = diff == 0
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = w / diff
        result = (terms @ y) / terms.sum(axis=1)
    hit_rows, hit_cols = np.nonzero(exact)
    result[hit_rows] = y[hit_cols]
    return result.reshape(t.shape)
