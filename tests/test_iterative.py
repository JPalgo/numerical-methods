import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from helpers import diag_dominant, spd_matrix
from numerics import SingularMatrixError
from numerics.iterative import conjugate_gradient, gauss_seidel, jacobi


def _system(n=40, seed=0):
    A = diag_dominant(n, seed)
    b = np.random.default_rng(seed + 1).standard_normal(n)
    return A, b


@pytest.mark.parametrize("solver", [jacobi, gauss_seidel])
def test_stationary_methods_match_numpy(solver):
    A, b = _system()
    res = solver(A, b, tol=1e-12)
    assert res.converged
    assert np.allclose(res.x, np.linalg.solve(A, b), atol=1e-9)
    assert len(res.residuals) == res.iterations + 1
    assert res.residuals[-1] <= 1e-12


def test_gauss_seidel_is_faster_than_jacobi_on_dominant_matrix():
    A, b = _system(60, seed=3)
    assert gauss_seidel(A, b).iterations < jacobi(A, b).iterations


def test_sor_converges_and_validates_omega():
    A = spd_matrix(20, seed=1)
    b = np.ones(20)
    res = gauss_seidel(A, b, omega=1.2, tol=1e-10)
    assert res.converged and np.allclose(res.x, np.linalg.solve(A, b), atol=1e-7)
    with pytest.raises(ValueError):
        gauss_seidel(A, b, omega=2.5)


def test_conjugate_gradient_matches_numpy():
    A = spd_matrix(50, seed=4)
    b = np.random.default_rng(0).standard_normal(50)
    res = conjugate_gradient(A, b, tol=1e-12)
    assert res.converged
    assert np.allclose(res.x, np.linalg.solve(A, b), atol=1e-9)


def test_cg_finishes_in_at_most_n_steps_for_clustered_spectrum():
    # identity + low-rank => only 3 distinct eigenvalues => CG needs <= 3 iterations
    n = 30
    rng = np.random.default_rng(0)
    u = rng.standard_normal((n, 2))
    A = np.eye(n) + u @ u.T
    res = conjugate_gradient(A, rng.standard_normal(n), tol=1e-10)
    assert res.converged and res.iterations <= 3


def test_cg_hermitian_complex():
    A = spd_matrix(12, seed=6, hermitian=True)
    b = np.random.default_rng(0).standard_normal(12) + 0j
    res = conjugate_gradient(A, b, tol=1e-12)
    assert res.converged and np.allclose(res.x, np.linalg.solve(A, b))


def test_cg_detects_indefinite_matrix():
    A = np.array([[1.0, 0.0], [0.0, -1.0]])
    res = conjugate_gradient(A, [1.0, 1.0])
    assert not res.converged


def test_zero_rhs_and_initial_guess():
    A, _ = _system(10)
    assert np.allclose(jacobi(A, np.zeros(10)).x, 0)
    x_star = np.arange(10.0)
    res = conjugate_gradient(spd_matrix(10), spd_matrix(10) @ x_star, x0=x_star)
    assert res.iterations == 0 and res.converged


def test_non_convergence_is_reported():
    A = np.array([[1.0, 3.0], [3.0, 1.0]])  # not diagonally dominant: Jacobi diverges
    res = jacobi(A, [1.0, 1.0], max_iter=50)
    assert not res.converged


def test_zero_diagonal_rejected():
    with pytest.raises(SingularMatrixError):
        jacobi([[0.0, 1.0], [1.0, 1.0]], [1.0, 1.0])
    with pytest.raises(SingularMatrixError):
        gauss_seidel([[0.0, 1.0], [1.0, 1.0]], [1.0, 1.0])


@settings(max_examples=40, deadline=None)
@given(st.integers(2, 30), st.integers(0, 10_000))
def test_property_cg_residual_history_ends_below_tol(n, seed):
    A = spd_matrix(n, seed)
    b = np.random.default_rng(seed).standard_normal(n)
    res = conjugate_gradient(A, b, tol=1e-9, max_iter=20 * n)
    assert res.converged
    assert np.linalg.norm(A @ res.x - b) <= 1e-8 * max(1.0, np.linalg.norm(b))


def test_cg_finite_termination_on_symmetric_rhs():
    # tridiag(-1, 2, -1) with b = ones: b only excites the n/2 symmetric eigenvectors, so in
    # exact arithmetic CG stops after n/2 steps whatever the condition number is
    n = 50
    A = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    res = conjugate_gradient(A, np.ones(n), tol=1e-10)
    assert res.converged
    assert res.iterations <= n // 2 + 1
    # the residual is not monotone: it stays above its starting value for many steps
    assert max(res.residuals) > 2 * res.residuals[0]
