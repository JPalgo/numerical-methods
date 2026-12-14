import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from numerics.interpolation import (
    barycentric_interpolate,
    chebyshev_nodes,
    divided_differences,
    equispaced_nodes,
    lagrange_interpolate,
    newton_interpolate,
    polyval,
    vandermonde_coefficients,
    vandermonde_condition,
    vandermonde_interpolate,
)

METHODS = [
    vandermonde_interpolate,
    lagrange_interpolate,
    barycentric_interpolate,
    newton_interpolate,
]


@pytest.mark.parametrize("method", METHODS)
def test_reproduces_polynomial_exactly(method):
    x = np.array([-1.0, -0.3, 0.2, 0.9, 1.7])
    poly = np.array([2.0, -1.0, 0.5, 0.0, 0.25])  # ascending
    y = polyval(poly, x)
    q = np.linspace(-1, 2, 25)
    assert np.allclose(method(x, y, q), polyval(poly, q), atol=1e-8)


@pytest.mark.parametrize("method", METHODS)
def test_passes_through_nodes(method):
    x = chebyshev_nodes(8, 0, 3)
    y = np.sin(x)
    assert np.allclose(method(x, y, x), y, atol=1e-9)


@pytest.mark.parametrize("method", METHODS)
def test_scalar_and_validation(method):
    assert np.ndim(method([0.0, 1.0], [0.0, 2.0], 0.25)) == 0
    with pytest.raises(ValueError):
        method([0.0, 0.0], [1.0, 2.0], 0.5)
    with pytest.raises(ValueError):
        method([0.0, 1.0], [1.0], 0.5)


def test_all_methods_agree_with_numpy_polyfit():
    x = np.linspace(0, 2, 6)
    y = np.exp(x)
    q = np.linspace(0, 2, 40)
    ref = np.polyval(np.polyfit(x, y, 5), q)
    for method in METHODS:
        assert np.allclose(method(x, y, q), ref, atol=1e-7)


def test_vandermonde_coefficients():
    assert np.allclose(vandermonde_coefficients([0, 1, 2], [1, 3, 7]), [1, 1, 1])


def test_divided_differences_known_values():
    # f(x) = x^2 on 0,1,2 -> [0, 1, 1]
    assert np.allclose(divided_differences([0, 1, 2], [0, 1, 4]), [0, 1, 1])


def test_complex_values():
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([1j, 2.0, -1j])
    assert np.allclose(newton_interpolate(x, y, x), y)
    assert np.allclose(barycentric_interpolate(x, y, 1.0), 2.0)


def test_chebyshev_nodes_properties():
    n = 11
    nodes = chebyshev_nodes(n)
    assert nodes.shape == (n,) and np.all(np.diff(nodes) > 0)
    assert np.all(np.abs(nodes) < 1)
    assert np.allclose(nodes, -nodes[::-1])  # symmetric
    # they are exactly the zeros of T_n
    assert np.allclose(np.polynomial.chebyshev.chebval(nodes, [0] * n + [1]), 0, atol=1e-12)
    assert np.allclose(chebyshev_nodes(5, 2, 4), 3 + chebyshev_nodes(5))
    with pytest.raises(ValueError):
        chebyshev_nodes(0)
    assert np.allclose(equispaced_nodes(3), [-1, 0, 1])


def test_runge_phenomenon():
    f = lambda t: 1 / (1 + 25 * t**2)  # noqa: E731
    q = np.linspace(-1, 1, 2001)
    n = 21
    err_eq = np.max(
        np.abs(barycentric_interpolate(equispaced_nodes(n), f(equispaced_nodes(n)), q) - f(q))
    )
    cheb = chebyshev_nodes(n)
    err_ch = np.max(np.abs(barycentric_interpolate(cheb, f(cheb), q) - f(q)))
    assert err_eq > 1.0  # equispaced interpolation blows up near the ends
    assert err_ch < 0.1  # Chebyshev nodes keep it under control
    assert err_ch < err_eq / 10


def test_vandermonde_is_ill_conditioned():
    assert vandermonde_condition(np.linspace(0, 1, 5)) < vandermonde_condition(
        np.linspace(0, 1, 15)
    )
    assert vandermonde_condition(np.linspace(0, 1, 15)) > 1e8


@settings(max_examples=50, deadline=None)
@given(st.lists(st.floats(-5, 5), min_size=2, max_size=8, unique=True), st.integers(0, 1000))
def test_property_newton_equals_lagrange(nodes, seed):
    x = np.array(sorted(nodes))
    if np.min(np.diff(x)) < 1e-2:
        return  # nearly coincident nodes are legitimately ill-conditioned
    y = np.random.default_rng(seed).uniform(-1, 1, x.size)
    q = np.linspace(x[0], x[-1], 7)
    assert np.allclose(newton_interpolate(x, y, q), lagrange_interpolate(x, y, q), atol=1e-6)
