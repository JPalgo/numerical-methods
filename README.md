# numerical-methods

[![CI](https://github.com/JPalgo/numerical-methods/actions/workflows/ci.yml/badge.svg)](https://github.com/JPalgo/numerical-methods/actions/workflows/ci.yml)

Numerical methods implemented from scratch in Python/NumPy: linear solvers (Gauss, LU, Cholesky, Thomas, SVD least squares), Jacobi / Gauss-Seidel / CG, interpolation, root finding, power iteration and quadrature. It started as my exercise sheets for the Numerical Methods course at UJ. Later I cleaned them up into one package with tests. The package is `numerics`. NumPy is used for arrays, and `numpy.linalg` only gives the reference answers in the tests.

## Setup

Needs [uv](https://docs.astral.sh/uv/). The C++ part also needs `g++` and `make`.

```bash
uv sync
uv run pytest
uv run python examples/convergence_comparison.py   # writes docs/img/convergence.png
make -C cpp test
```

## Structure

- `src/numerics/linear/` - gauss, lu, cholesky, thomas, substitution, svd
- `src/numerics/iterative/` - jacobi, gauss_seidel (+ SOR), conjugate_gradient; they all return the residual history
- `src/numerics/interpolation/` - vandermonde, lagrange / barycentric, newton, chebyshev nodes
- `src/numerics/roots/` - bisection, newton, secant, laguerre (polynomials, with deflation)
- `src/numerics/eigen.py`, `integration.py` - power / inverse iteration, trapezoid / simpson / romberg
- `examples/` - scripts that make the plots below
- `cpp/` - two of the original C++ programs from the course (Gauss-Seidel + CG, power iteration with Hotelling deflation), each with a small self-check

Singular or non-SPD matrices raise `SingularMatrixError` / `NotPositiveDefiniteError` (both subclass `LinAlgError`), so you get an error instead of NaNs. Complex matrices work too, because the course had Hermitian examples.

## Iterative solvers

2D Poisson matrix (5-point Laplacian on a 16x16 grid, n = 256, cond about 116), random right-hand side, stop at relative residual 1e-10:

![convergence](docs/img/convergence.png)

| method | iterations |
|---|---|
| Jacobi | 1195 |
| Gauss-Seidel | 569 |
| CG | 58 |

Gauss-Seidel needs about half the sweeps of Jacobi, because here rho_GS = rho_J^2. CG depends on sqrt(cond) instead of cond. The standard bound would allow about 130 steps, so 58 is better than that.

Note on CG: it minimises the A-norm of the error, not the residual, so the residual doesn't have to go down at every step. I hit this with tridiag(-1, 2, -1), n = 50 and b = all ones. CG finished in exactly 25 steps, but the residual stayed above its starting value for about 20 of them. That's finite termination (the symmetric b only excites half of the eigenvectors), not the real convergence rate. That's why the plot uses a random b. There is a test for this case in `tests/test_iterative.py`.

## Runge phenomenon

Interpolating f(x) = 1/(1+25x^2) on [-1, 1]:

![runge](docs/img/runge.png)

| n | max error, equispaced | max error, Chebyshev |
|---|---|---|
| 11 | 1.92 | 0.109 |
| 21 | 59.8 | 0.0153 |
| 31 | 2390 | 0.00206 |

(The table uses odd n, so there is a node at x = 0. Even n gives somewhat smaller errors but the same growth.)

## Thomas algorithm

![thomas timing](docs/img/thomas_timing.png)

My `thomas_solve` is a plain Python loop, so for small n `np.linalg.solve` (LAPACK) is faster. On my machine they cross at about n = 200. After that the O(n) vs O(n^3) difference wins easily. At n = 3200 it's ~11 ms vs ~1.5 s. These are best-of-3 timings with single-threaded BLAS, so your numbers will be different.

## Tests

`uv run pytest` runs 85 tests (6 use Hypothesis). They compare the solvers with `numpy.linalg` on real and complex matrices and check things like PA = LU. They also cover the error paths (singular, indefinite, wrong shapes). A few check textbook facts, e.g. trapezoid error drops 4x and Simpson 16x when h is halved, and bisection takes about log2((b-a)/tol) steps. CI runs ruff and pytest on Python 3.12 and 3.13, and builds the C++ programs.

## TODO

- sparse matrices (CSR) for the iterative solvers
- preconditioned CG, GMRES
- Householder QR and shifted QR for eigenvalues. The course version used unshifted QR, which doesn't converge when eigenvalues have the same modulus (e.g. +-2), so I left it out
- cubic splines using the Thomas solver
