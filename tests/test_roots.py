import math
import sys

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from numerics.roots import bisection, laguerre, newton, polynomial_roots, secant

F = lambda x: x**3 - 2 * x - 5  # noqa: E731
DF = lambda x: 3 * x**2 - 2  # noqa: E731
ROOT = 2.0945514815423265


def test_bisection():
    res = bisection(F, 2, 3, tol=1e-13)
    assert res.converged and res.root == pytest.approx(ROOT, abs=1e-12)
    assert res.iterations == pytest.approx(math.log2(1 / 1e-13), abs=2)


def test_bisection_endpoint_root_and_bad_bracket():
    assert bisection(lambda x: x, 0, 1).root == 0
    with pytest.raises(ValueError):
        bisection(F, 3, 4)


def test_newton_quadratic_convergence():
    res = newton(F, DF, 2.0)
    assert res.converged and res.root == pytest.approx(ROOT, abs=1e-12)
    errs = [abs(h - ROOT) for h in res.history][:4]
    assert errs[2] < errs[1] ** 1.5  # super-linear drop


def test_newton_zero_derivative():
    res = newton(lambda x: x**2 + 1, lambda x: 2 * x, 0.0)
    assert not res.converged


def test_secant_agrees_with_newton_and_needs_few_iterations():
    res = secant(F, 2.0, 3.0)
    assert res.converged and res.root == pytest.approx(ROOT, abs=1e-12)
    assert res.iterations <= 10


def test_secant_flat_function_stops():
    assert not secant(lambda x: 1.0, 0.0, 1.0).converged


def test_methods_find_cosine_fixed_point():
    g = lambda x: math.cos(x) - x  # noqa: E731
    dg = lambda x: -math.sin(x) - 1  # noqa: E731
    ref = 0.7390851332151607
    for res in (bisection(g, 0, 1), newton(g, dg, 1.0), secant(g, 0.0, 1.0)):
        assert res.root == pytest.approx(ref, abs=1e-10)


def test_laguerre_single_root_real_and_complex():
    res = laguerre([-5, -2, 0, 1], 2.0)
    assert res.converged and res.root.real == pytest.approx(ROOT, abs=1e-10)
    res = laguerre([1, 0, 1], 0.5)  # x^2 + 1 -> +-i, found from a real start
    assert res.converged and abs(res.root) == pytest.approx(1.0)


def test_laguerre_rejects_constants():
    with pytest.raises(ValueError):
        laguerre([3.0])


def test_polynomial_roots_matches_numpy():
    coeffs = [-6, 11, -6, 1]  # (x-1)(x-2)(x-3)
    assert np.allclose(polynomial_roots(coeffs).real, [1, 2, 3], atol=1e-10)
    coeffs = [4, 0, 5, 0, 1]  # (x^2+1)(x^2+4)
    expected = np.array([-2j, -1j, 1j, 2j])
    assert np.allclose(np.sort_complex(polynomial_roots(coeffs).round(8)), expected, atol=1e-8)


@settings(max_examples=40, deadline=None)
@given(st.lists(st.floats(-3, 3), min_size=2, max_size=5, unique=True))
def test_property_laguerre_recovers_real_roots(roots):
    roots = sorted(roots)
    if np.min(np.diff(roots)) < 0.2:
        return  # clustered roots make the problem ill-conditioned
    coeffs = np.poly(roots)[::-1]  # ascending
    found = np.sort(polynomial_roots(coeffs).real)
    assert np.allclose(found, roots, atol=1e-6)


def test_polynomial_roots_warns_when_laguerre_does_not_converge(monkeypatch):
    # the package re-exports the function under the module's name, so go through sys.modules
    mod = sys.modules["numerics.roots.laguerre"]

    def failing(coeffs, x0=0.0, tol=1e-13, max_iter=100):
        return mod.RootResult(0.0, max_iter, False, [0.0])

    monkeypatch.setattr(mod, "laguerre", failing)
    with pytest.warns(RuntimeWarning, match="did not converge"):
        polynomial_roots([6.0, -5.0, 1.0, 1.0])
