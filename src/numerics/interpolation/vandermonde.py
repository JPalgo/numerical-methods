"""Monomial-basis interpolation through the Vandermonde system."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numerics.interpolation._nodes import check_nodes
from numerics.linear.gauss import gauss_solve


def vandermonde_coefficients(x: ArrayLike, y: ArrayLike) -> NDArray:
    r"""Coefficients ``c`` (ascending powers) of the polynomial through ``(x_i, y_i)``.

    Solves :math:`Vc = y` with :math:`V_{ij} = x_i^{\,j}`.

    The Vandermonde matrix is notoriously ill-conditioned (its condition number grows
    exponentially with ``n``), so this is only accurate for small ``n`` or well-placed
    nodes; it is included mainly as the textbook baseline for the other methods.

    Complexity
    ----------
    :math:`O(n^3)` time (Gaussian elimination), :math:`O(n^2)` space.
    """
    x, y = check_nodes(x, y)
    V = np.vander(x, increasing=True)
    return gauss_solve(V, y)


def polyval(coeffs: ArrayLike, x: ArrayLike) -> NDArray:
    """Evaluate ``sum_k coeffs[k] * x**k`` with Horner's rule; :math:`O(n)` per point."""
    coeffs = np.asarray(coeffs)
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x, dtype=np.result_type(coeffs, x))
    for c in coeffs[::-1]:
        out = out * x + c
    return out


def vandermonde_interpolate(x: ArrayLike, y: ArrayLike, xq: ArrayLike) -> NDArray:
    """Interpolate ``(x, y)`` and evaluate at ``xq`` via the Vandermonde coefficients."""
    return polyval(vandermonde_coefficients(x, y), xq)


def vandermonde_condition(x: ArrayLike) -> float:
    """2-norm condition number of the Vandermonde matrix for nodes ``x``."""
    return float(np.linalg.cond(np.vander(np.asarray(x, dtype=float), increasing=True)))
