"""Laguerre's method for polynomial roots (real and complex)."""

from __future__ import annotations

import cmath
import warnings

import numpy as np
from numpy.typing import ArrayLike

from numerics.roots.result import RootResult

_EPS = np.finfo(float).eps


def _horner(coeffs: np.ndarray, x: complex) -> tuple[complex, complex, complex, float]:
    """Return ``p(x), p'(x), p''(x)`` and a rounding-error bound for ``p(x)``.

    One Horner pass over ascending coefficients. When ``|p(x)|`` is below the bound the
    value is indistinguishable from zero, i.e. ``x`` is a root to working precision.
    """
    p = complex(coeffs[-1])
    dp = 0j
    ddp = 0j
    err = abs(p)
    ax = abs(x)
    for c in coeffs[-2::-1]:
        ddp = ddp * x + 2 * dp
        dp = dp * x + p
        p = p * x + c
        err = err * ax + abs(c)
    return p, dp, ddp, err * _EPS


def laguerre(
    coeffs: ArrayLike, x0: complex = 0.0, tol: float = 1e-13, max_iter: int = 100
) -> RootResult:
    r"""Find one root of the polynomial :math:`\sum_k c_k x^k` by Laguerre's method.

    With :math:`G = p'/p`, :math:`H = G^2 - p''/p` and degree ``n``,

    .. math::
        x_{k+1} = x_k - \frac{n}{G \pm \sqrt{(n-1)(nH - G^2)}}

    where the sign maximises the denominator. Convergence is cubic near a simple root and,
    remarkably, almost global for polynomials with only real roots. Complex arithmetic is
    used throughout, so complex roots are found from a real starting point.

    Parameters
    ----------
    coeffs : ascending coefficients ``[c0, c1, ..., cn]`` with ``cn != 0``

    Complexity
    ----------
    :math:`O(n)` per iteration.
    """
    c = np.asarray(coeffs, dtype=complex)
    n = c.size - 1
    if n < 1 or c[-1] == 0:
        raise ValueError("need a polynomial of degree >= 1 with non-zero leading coefficient")
    x = complex(x0)
    history = [x]
    for k in range(1, max_iter + 1):
        p, dp, ddp, err = _horner(c, x)
        if abs(p) <= err:
            return RootResult(x, k - 1, True, history)
        with np.errstate(all="ignore"):
            g = dp / p
            h = g * g - ddp / p
            root = cmath.sqrt((n - 1) * (n * h - g * g))
            d_plus, d_minus = g + root, g - root
            denom = d_plus if abs(d_plus) >= abs(d_minus) else d_minus
            if not np.isfinite(denom) or denom == 0:
                # p is tiny relative to p' (overflow) or the update is degenerate:
                # fall back to a Newton step, or nudge off a stationary point
                step = p / dp if dp != 0 else 1.0 + abs(x)
            else:
                step = n / denom
        x = x - step
        history.append(x)
        if abs(step) <= tol * max(1.0, abs(x)):
            return RootResult(x, k, True, history)
    return RootResult(x, max_iter, False, history)


def polynomial_roots(coeffs: ArrayLike, tol: float = 1e-13) -> np.ndarray:
    """All roots of a polynomial: Laguerre + deflation, each root polished on the original.

    Deflation (synthetic division by the found factor) lowers the degree one step at a
    time. Roots found on the deflated polynomial are polished with a few Laguerre
    iterations on the *original* polynomial to undo accumulated deflation error.

    Complexity: :math:`O(n^2)` per full solve for fixed iteration counts.
    """
    full = np.asarray(coeffs, dtype=complex)
    work = full.copy()
    roots = []
    while work.size > 2:
        res = laguerre(work, 0.0, tol)
        polished = laguerre(full, res.root, tol)
        if not (res.converged and polished.converged):
            warnings.warn(
                f"Laguerre iteration did not converge for root {len(roots)}; "
                "the returned root may be inaccurate",
                RuntimeWarning,
                stacklevel=2,
            )
        r = polished.root
        roots.append(r)
        # synthetic division of `work` by (x - res.root), ascending coefficients
        deg = work.size - 1
        q = np.zeros(deg, dtype=complex)
        q[deg - 1] = work[deg]
        for i in range(deg - 2, -1, -1):
            q[i] = work[i + 1] + res.root * q[i + 1]
        work = q
    roots.append(-work[0] / work[1])
    out = np.array(roots)
    return out[np.argsort(out.real + 1e-9 * out.imag)]
