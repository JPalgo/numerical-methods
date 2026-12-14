import numpy as np
import pytest

from helpers import spd_matrix
from numerics.eigen import inverse_iteration, power_iteration
from numerics.integration import romberg, simpson, trapezoid


def _with_spectrum(eigenvalues, seed=0):
    """Symmetric matrix with a prescribed spectrum (random orthogonal basis)."""
    Q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((len(eigenvalues),) * 2))
    return Q @ np.diag(eigenvalues) @ Q.T


def test_power_iteration_symmetric():
    A = _with_spectrum([1, 2, 3, 4, 5, 6, 7, 8, 9, 12], seed=1)
    res = power_iteration(A)
    assert res.converged
    assert res.value == pytest.approx(12.0, rel=1e-9)
    assert np.allclose(A @ res.vector, res.value * res.vector, atol=1e-7)


def test_power_iteration_negative_dominant_and_complex():
    A = np.diag([-5.0, 2.0, 1.0])
    assert power_iteration(A).value == pytest.approx(-5.0)
    H = spd_matrix(6, seed=2, hermitian=True)
    res = power_iteration(H)
    assert res.value == pytest.approx(np.linalg.eigvalsh(H)[-1], rel=1e-8)


def test_power_iteration_reports_non_convergence_for_conjugate_pair():
    rot = np.array([[0.0, -1.0], [1.0, 0.0]])  # eigenvalues +-i, equal modulus
    assert not power_iteration(rot, max_iter=200).converged


def test_inverse_iteration_finds_nearest_eigenvalue():
    ev = np.array([0.5, 2.0, 3.5, 5.0, 7.0, 9.0, 11.0, 14.0])
    A = _with_spectrum(ev, seed=3)
    res = inverse_iteration(A, shift=3.4)
    assert res.converged and res.value == pytest.approx(3.5, rel=1e-9)
    assert inverse_iteration(A, shift=0.0).value == pytest.approx(0.5, rel=1e-9)
    assert inverse_iteration(A, shift=15.0).value == pytest.approx(14.0, rel=1e-9)


def test_trapezoid_and_simpson_orders():
    exact = 1 - np.cos(1.0)
    e1 = abs(trapezoid(np.sin, 0, 1, 20) - exact)
    e2 = abs(trapezoid(np.sin, 0, 1, 40) - exact)
    assert 3.5 < e1 / e2 < 4.5  # O(h^2)
    s1 = abs(simpson(np.sin, 0, 1, 20) - exact)
    s2 = abs(simpson(np.sin, 0, 1, 40) - exact)
    assert 14 < s1 / s2 < 18  # O(h^4)
    with pytest.raises(ValueError):
        simpson(np.sin, 0, 1, 5)


def test_romberg_is_accurate_with_few_levels():
    val, levels = romberg(np.exp, 0, 1, tol=1e-12)
    assert val == pytest.approx(np.e - 1, abs=1e-12)
    assert levels <= 6
    val, _ = romberg(lambda t: np.exp(-t * t), -3, 3, tol=1e-10)
    assert val == pytest.approx(np.sqrt(np.pi) * 0.9999779095, abs=1e-8)
