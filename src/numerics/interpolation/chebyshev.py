"""Chebyshev nodes: the near-optimal choice for polynomial interpolation."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def chebyshev_nodes(n: int, a: float = -1.0, b: float = 1.0) -> NDArray:
    r"""The ``n`` Chebyshev nodes (zeros of :math:`T_n`) mapped to ``[a, b]``, ascending.

    .. math::
        x_k = \frac{a+b}{2} + \frac{b-a}{2}\cos\frac{(2k+1)\pi}{2n},\quad k=0..n-1

    Clustering nodes towards the interval ends minimises the node polynomial
    :math:`\prod (x - x_k)`, which removes the Runge oscillations that appear with
    equispaced nodes.

    Complexity: :math:`O(n)`.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    k = np.arange(n)
    t = np.cos((2 * k + 1) * np.pi / (2 * n))
    return np.sort(0.5 * (a + b) + 0.5 * (b - a) * t)


def equispaced_nodes(n: int, a: float = -1.0, b: float = 1.0) -> NDArray:
    """``n`` equally spaced nodes on ``[a, b]`` including both endpoints (for comparison)."""
    if n < 1:
        raise ValueError("n must be >= 1")
    return np.linspace(a, b, n)
