import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from helpers import random_matrix, spd_matrix
from numerics import NotPositiveDefiniteError, SingularMatrixError
from numerics.linear import (
    back_substitution,
    cholesky,
    cholesky_solve,
    determinant,
    forward_substitution,
    gauss_solve,
    lstsq_svd,
    lu_decompose,
    lu_solve,
    polyfit_svd,
    solve_lu,
    thomas_solve,
    tridiagonal_to_dense,
)


@pytest.mark.parametrize("n", [1, 2, 5, 30])
@pytest.mark.parametrize("cplx", [False, True])
def test_gauss_matches_numpy(n, cplx):
    A = random_matrix(n, seed=n, complex_valued=cplx)
    b = np.random.default_rng(1).standard_normal(n)
    assert np.allclose(gauss_solve(A, b), np.linalg.solve(A, b))


def test_gauss_needs_pivoting():
    A = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert np.allclose(gauss_solve(A, [2.0, 3.0]), [3.0, 2.0])


def test_gauss_multiple_rhs_and_integer_input():
    A = [[2, 1], [1, 3]]
    B = np.array([[1, 0], [0, 1]])
    assert np.allclose(gauss_solve(A, B), np.linalg.inv(A))


def test_gauss_singular_raises():
    with pytest.raises(SingularMatrixError):
        gauss_solve([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0])


def test_gauss_does_not_mutate_inputs():
    A = random_matrix(4)
    b = np.ones(4)
    A0, b0 = A.copy(), b.copy()
    gauss_solve(A, b)
    assert np.array_equal(A, A0) and np.array_equal(b, b0)


def test_shape_validation():
    with pytest.raises(ValueError):
        gauss_solve(np.ones((2, 3)), [1.0, 2.0])
    with pytest.raises(ValueError):
        gauss_solve(np.eye(3), [1.0, 2.0])


@pytest.mark.parametrize("cplx", [False, True])
def test_lu_factorisation_identity(cplx):
    A = random_matrix(12, seed=3, complex_valued=cplx)
    P, L, U = lu_decompose(A)
    assert np.allclose(P @ A, L @ U)
    assert np.allclose(L, np.tril(L)) and np.allclose(np.diag(L), 1)
    assert np.allclose(U, np.triu(U))


def test_lu_solve_reuses_factorisation():
    A = random_matrix(10, seed=4)
    P, L, U = lu_decompose(A)
    for seed in range(3):
        b = np.random.default_rng(seed).standard_normal(10)
        assert np.allclose(lu_solve(P, L, U, b), np.linalg.solve(A, b))
    assert np.allclose(solve_lu(A, np.ones(10)), np.linalg.solve(A, np.ones(10)))


def test_lu_singular_and_determinant():
    with pytest.raises(SingularMatrixError):
        lu_decompose(np.zeros((3, 3)))
    A = random_matrix(6, seed=9)
    assert determinant(A) == pytest.approx(np.linalg.det(A))
    assert determinant(np.zeros((3, 3))) == 0.0
    assert determinant([[0.0, 1.0], [1.0, 0.0]]) == pytest.approx(-1.0)


def test_substitution():
    L = np.tril(random_matrix(6, seed=5))
    b = np.arange(6.0)
    assert np.allclose(forward_substitution(L, b), np.linalg.solve(L, b))
    assert np.allclose(back_substitution(L.T, b), np.linalg.solve(L.T, b))
    with pytest.raises(SingularMatrixError):
        forward_substitution(np.zeros((2, 2)), [1.0, 1.0])


@pytest.mark.parametrize("hermitian", [False, True])
def test_cholesky(hermitian):
    A = spd_matrix(15, seed=2, hermitian=hermitian)
    L = cholesky(A)
    assert np.allclose(L @ L.conj().T, A)
    assert np.allclose(L, np.linalg.cholesky(A))
    b = np.random.default_rng(0).standard_normal(15)
    assert np.allclose(cholesky_solve(A, b), np.linalg.solve(A, b))


def test_cholesky_rejects_indefinite():
    with pytest.raises(NotPositiveDefiniteError):
        cholesky([[1.0, 2.0], [2.0, 1.0]])


def _tridiagonal(n, seed=0):
    rng = np.random.default_rng(seed)
    lower, upper = rng.uniform(-1, 1, n - 1), rng.uniform(-1, 1, n - 1)
    diag = 3 + rng.uniform(0, 1, n)  # strictly diagonally dominant
    return lower, diag, upper


@pytest.mark.parametrize("n", [1, 2, 3, 50])
def test_thomas_matches_dense(n):
    lower, diag, upper = _tridiagonal(n, seed=n)
    d = np.random.default_rng(7).standard_normal(n)
    x = thomas_solve(lower, diag, upper, d)
    assert np.allclose(x, np.linalg.solve(tridiagonal_to_dense(lower, diag, upper), d))


def test_thomas_poisson_1d():
    n = 100
    x = thomas_solve(-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1), np.ones(n))
    grid = np.arange(1, n + 1)
    assert np.allclose(x, grid * (n + 1 - grid) / 2)  # exact solution of -u'' = 1 (h = 1)


def test_thomas_errors():
    with pytest.raises(SingularMatrixError):
        thomas_solve([1.0], [0.0, 1.0], [1.0], [1.0, 1.0])
    with pytest.raises(ValueError):
        thomas_solve([1.0, 2.0], [1.0, 1.0], [1.0], [1.0, 1.0])


def test_lstsq_svd_matches_numpy():
    rng = np.random.default_rng(0)
    A, b = rng.standard_normal((40, 5)), rng.standard_normal(40)
    x, rank = lstsq_svd(A, b)
    assert rank == 5
    assert np.allclose(x, np.linalg.lstsq(A, b, rcond=None)[0])


def test_lstsq_svd_rank_deficient_gives_minimum_norm():
    A = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    b = np.array([1.0, 2.0, 3.0])
    x, rank = lstsq_svd(A, b)
    assert rank == 1
    assert np.allclose(x, [0.5, 0.5])  # minimum-norm among x1 + x2 = 1


def test_polyfit_svd_recovers_polynomial():
    xs = np.linspace(-1, 1, 30)
    ys = 1 - 2 * xs + 0.5 * xs**3
    assert np.allclose(polyfit_svd(xs, ys, 3), [1, -2, 0, 0.5], atol=1e-10)


# ---- property tests -------------------------------------------------------------

_floats = st.floats(-10, 10, allow_nan=False, allow_infinity=False)


@settings(max_examples=60, deadline=None)
@given(
    hnp.arrays(np.float64, (5, 5), elements=_floats),
    hnp.arrays(np.float64, 5, elements=_floats),
)
def test_property_gauss_residual_small(M, b):
    A = M + 60 * np.eye(5)  # diagonally dominant -> well conditioned
    x = gauss_solve(A, b)
    assert np.linalg.norm(A @ x - b) <= 1e-9 * (1 + np.linalg.norm(b))


@settings(max_examples=60, deadline=None)
@given(hnp.arrays(np.float64, (6, 6), elements=_floats))
def test_property_lu_reconstructs(M):
    A = M + 80 * np.eye(6)
    P, L, U = lu_decompose(A)
    assert np.allclose(P @ A, L @ U, atol=1e-8)


@settings(max_examples=60, deadline=None)
@given(st.integers(2, 40), st.integers(0, 10_000))
def test_property_thomas_residual(n, seed):
    lower, diag, upper = _tridiagonal(n, seed)
    d = np.random.default_rng(seed).standard_normal(n)
    x = thomas_solve(lower, diag, upper, d)
    assert np.allclose(tridiagonal_to_dense(lower, diag, upper) @ x, d, atol=1e-10)


def test_lu_and_gauss_agree_on_near_singular_matrix():
    # the third row is the sum of the first two up to rounding noise
    A = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [5.0, 7.0, 9.0 + 1e-16]])
    with pytest.raises(SingularMatrixError):
        lu_decompose(A)
    with pytest.raises(SingularMatrixError):
        gauss_solve(A, np.ones(3))
