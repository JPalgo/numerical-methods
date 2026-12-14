# numerics

**Classic numerical methods - direct and iterative linear solvers, interpolation, root finding - implemented from scratch on top of NumPy, with tests against `numpy.linalg` and plots that show how the methods behave.**

[![CI](https://github.com/JPalgo/numerical-methods/actions/workflows/ci.yml/badge.svg)](https://github.com/JPalgo/numerical-methods/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-4FD8EB.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.12%2B-E9A23B)
![NumPy](https://img.shields.io/badge/numpy-only%20runtime%20dependency-0B1220)
![C++17](https://img.shields.io/badge/C%2B%2B-17-111C2E)

![Convergence of Jacobi, Gauss-Seidel and CG, Runge phenomenon error, Thomas vs dense timing](docs/img/hero.png)

## Overview

This repository started as the exercise sheets of a university Numerical Methods course (Python and C++ scripts). I rebuilt it as a small, type-annotated, documented package where every algorithm:

- is written out explicitly (NumPy is used for arrays and for *reference answers in tests*, not to call the solver for me),
- states its **complexity and failure modes** in the docstring,
- is **tested against `numpy.linalg`** (and, for a few invariants, with property-based tests),
- is demonstrated by an **example script that produces a plot** (see below).

## Features

| Area | Module | What is inside |
|---|---|---|
| Direct solvers | `numerics.linear` | Gaussian elimination with partial pivoting, LU (`PA = LU`, reusable factorisation, determinant), Cholesky (real symmetric and complex Hermitian), **Thomas algorithm** for tridiagonal systems, forward/back substitution, least squares via SVD |
| Iterative solvers | `numerics.iterative` | Jacobi, Gauss-Seidel / SOR, conjugate gradient - all return an `IterativeResult` with the full **residual history** |
| Interpolation | `numerics.interpolation` | Vandermonde, Lagrange, barycentric, Newton divided differences, Chebyshev and equispaced nodes |
| Root finding | `numerics.roots` | Bisection, Newton, secant, Laguerre for polynomials (real and complex roots, deflation) |
| Eigenvalues | `numerics.eigen` | Power iteration, inverse iteration with shift (real and complex matrices) |
| Quadrature | `numerics.integration` | Trapezoid, Simpson, Romberg |

## Quick start

```python
import numpy as np
from numerics.linear import gauss_solve, thomas_solve
from numerics.iterative import conjugate_gradient
from numerics.interpolation import chebyshev_nodes, barycentric_interpolate
from numerics.roots import newton

A = np.array([[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]])
b = np.array([1.0, 2.0, 3.0])

gauss_solve(A, b)  # dense direct solve
thomas_solve(lower=[1, 1], diag=[4, 3, 2], upper=[1, 1], rhs=b)  # O(n) tridiagonal solve

res = conjugate_gradient(A, b, tol=1e-12)
res.converged, res.iterations  # (True, 3)

nodes = chebyshev_nodes(15)
barycentric_interpolate(nodes, 1 / (1 + 25 * nodes**2), np.array([0.5]))

newton(lambda t: t**2 - 2, lambda t: 2 * t, x0=1.0).root  # 1.41421356...
```

## Results

### Iterative solvers: why conjugate gradient wins

Test problem: the 2-D Poisson matrix (five-point Laplacian on a $16\times16$ grid, $A = I\otimes T + T\otimes I$ with $T=\operatorname{tridiag}(-1,2,-1)$), so $n = 256$ and $\operatorname{cond}_2(A) \approx 116$. The right-hand side is a fixed random vector, and the stopping rule is a relative residual of $10^{-10}$.

![Convergence history of Jacobi, Gauss-Seidel and conjugate gradient](docs/img/convergence.png)

| Method | Iterations | Cost per iteration |
|---|---|---|
| Jacobi | 1 195 | one mat-vec |
| Gauss-Seidel | 569 | one mat-vec (sequential) |
| Conjugate gradient | 58 | one mat-vec + a few dot products |

Jacobi and Gauss-Seidel contract the error by the spectral radius $\rho$ of their iteration matrix every sweep. For this matrix $\rho_{GS} = \rho_J^2$ with $\rho_J = \cos\frac{\pi}{m+1}$, so Gauss-Seidel needs about half as many sweeps, and both slow down as the grid is refined ($\rho \to 1$). CG instead minimises the energy norm of the error over a growing Krylov space and satisfies

$$
\|e_k\|_A \le 2\left(\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}\right)^{k}\|e_0\|_A,\qquad \kappa=\operatorname{cond}_2(A),
$$

so its iteration count scales with $\sqrt{\kappa}$ instead of $\kappa$. Here that bound is pessimistic (it would allow roughly 130 steps; CG needed 58) because it ignores the clustering and repeated eigenvalues of the Laplacian. Two caveats worth knowing:

- CG minimises the $A$-norm of the *error*, not the residual, so the residual norm is not monotone in general (see the $n = 50$ example below). On this problem it happens to decrease at every step, but at an uneven rate, hence the kinks in the curve.
- In exact arithmetic CG also terminates after at most as many steps as there are distinct eigenvalues that the starting residual excites. A symmetric right-hand side can therefore make it look unrealistically good: for $\operatorname{tridiag}(-1,2,-1)$ with $n=50$ ($\kappa\approx 1050$) and $b=(1,\dots,1)$, CG finishes in exactly $n/2 = 25$ steps. The $\sqrt\kappa$ bound alone would predict several hundred, and the residual stays above its starting value for about 20 steps before collapsing. That is finite termination, not the convergence rate. `tests/test_iterative.py` checks this case explicitly, which is why the plot above uses a random right-hand side.

Reproduce: `uv run python examples/convergence_comparison.py` (about 25 seconds, dominated by the pure-Python Gauss-Seidel sweeps)

### Interpolation: the Runge phenomenon

Interpolating $f(x) = \dfrac{1}{1+25x^2}$ on $[-1, 1]$ with a degree-$(n-1)$ polynomial. Equispaced nodes diverge near the endpoints; Chebyshev nodes

$$
x_k = \cos\frac{(2k+1)\pi}{2n},\quad k = 0,\dots,n-1
$$

minimise the node polynomial $\prod_k (x - x_k)$ and converge geometrically.

![Runge phenomenon, equispaced versus Chebyshev nodes](docs/img/runge.png)

| nodes `n` | max error, equispaced | max error, Chebyshev |
|---|---|---|
| 11 | 1.92 | 0.109 |
| 21 | 59.8 | 0.0153 |
| 31 | 2 390 | 0.00206 |

The table uses odd `n` (even polynomial degree, so a node sits at $x=0$). Even `n` gives smaller errors at the same size, for example equispaced 8.58 at $n=20$ and 334 at $n=30$ (Chebyshev 0.0376 and 0.00516), but the same exponential growth; the right-hand plot uses even `n` from 4 to 40.

Reproduce: `uv run python examples/runge_phenomenon.py`

### Thomas algorithm: use the structure of the matrix

For a tridiagonal system, forward elimination only touches one sub-diagonal entry per row:

$$
c'_i = \frac{c_i}{b_i - a_{i-1}c'_{i-1}},\qquad
d'_i = \frac{d_i - a_{i-1}d'_{i-1}}{b_i - a_{i-1}c'_{i-1}},\qquad
x_n = d'_n,\quad x_i = d'_i - c'_i x_{i+1}
$$

That is $O(n)$ time and memory instead of $O(n^3)$ time and $O(n^2)$ memory for a dense solve.

![Wall-clock time of Thomas vs dense solvers](docs/img/thomas_timing.png)

An honest reading of this plot: my Thomas solver is a **pure Python loop**, and `np.linalg.solve` is optimised LAPACK, so the dense solver wins for very small systems (the curves cross at roughly $n \approx 200$ on my machine). The asymptotics then dominate - at $n = 3200$ the Python loop is far faster than the dense solve. Timings are best-of-3 wall-clock on one machine with single-threaded BLAS (the script pins the thread count); absolute numbers will differ on yours.

Reproduce: `uv run python examples/thomas_timing.py` (takes about 30 seconds; the dense Gaussian elimination at $n=800$ and the LAPACK solve at $n=3200$ dominate).

## Architecture

```mermaid
flowchart LR
    subgraph linear["numerics.linear"]
        SUB["substitution"]
        GAUSS["gauss"]
        LU["lu"]
        CHOL["cholesky"]
        THOMAS["thomas"]
        SVD["svd"]
    end
    subgraph iterative["numerics.iterative"]
        JAC["jacobi"]
        GS["gauss_seidel"]
        CG["conjugate_gradient"]
        RES["IterativeResult"]
    end
    subgraph interpolation["numerics.interpolation"]
        VAN["vandermonde"]
        LAG["lagrange / barycentric"]
        NEW["newton"]
        CHEB["chebyshev nodes"]
    end
    subgraph other["Standalone"]
        ROOTS["roots: bisection, newton, secant, laguerre"]
        EIG["eigen: power, inverse iteration"]
        INT["integration: trapezoid, simpson, romberg"]
    end
    VAL["_validation"]

    SUB --> GAUSS
    SUB --> LU
    SUB --> CHOL
    GAUSS --> VAN
    LU --> EIG
    JAC --> RES
    GS --> RES
    CG --> RES
    VAL -.-> linear
    VAL -.-> iterative
    VAL -.-> EIG
```

The linear and iterative solvers validate their input in one place (`_validation.py`) and interpolation checks its nodes in `interpolation/_nodes.py`. Singular or indefinite systems raise a typed error (`SingularMatrixError`, `NotPositiveDefiniteError`, both subclasses of `numpy.linalg.LinAlgError`) instead of returning NaNs, and no solver mutates its arguments. The scalar root finders take plain callables and report non-convergence through `RootResult.converged`; `polynomial_roots` emits a `RuntimeWarning` if a Laguerre step fails to converge.

## Tech stack

- **Python 3.12+**, **NumPy** (the only runtime dependency)
- **matplotlib** for the example plots (dev dependency)
- **pytest** + **Hypothesis** for tests, **ruff** for linting/formatting, **uv** for the environment
- **C++17** (standard library only) for two original course programs kept under `cpp/`
- **GitHub Actions**: lint + tests on Python 3.12/3.13, C++ build + self-checks

## Getting started

Requires [uv](https://docs.astral.sh/uv/) (and `g++` + `make` for the optional C++ part).

```bash
git clone https://github.com/JPalgo/numerical-methods.git
cd numerical-methods
uv sync                      # creates .venv and installs the package + dev tools
uv run pytest                # run the test-suite
uv run ruff check .          # lint
uv run python examples/convergence_comparison.py   # regenerate a plot in docs/img
make -C cpp test             # build and self-check the C++ programs
```

Plots are written to `docs/img/`. `examples/hero.py` re-runs all experiments and rebuilds the banner at the top of this page.

## Testing

`uv run pytest` runs 85 tests (6 of them property-based with Hypothesis):

- every solver is compared with `numpy.linalg.solve` / `cholesky` / `lstsq` / `det` on real **and complex** matrices,
- factorisation identities are checked directly: $PA = LU$, $A = LL^H$, $\|Ax - b\|$ small,
- error paths: singular matrices, indefinite matrices, wrong shapes, zero diagonals, divergent iterations,
- numerical-analysis facts are asserted, not just eyeballed: trapezoid error drops 4x and Simpson 16x when `h` is halved, bisection needs about $\log_2((b-a)/\mathrm{tol})$ steps, Newton converges super-linearly, CG on a matrix with 3 distinct eigenvalues finishes in at most 3 steps, equispaced interpolation of the Runge function blows up while Chebyshev stays below 0.1,
- Hypothesis checks invariants on random inputs (Gauss residuals, LU reconstruction, Thomas vs dense, CG convergence, Newton form equals Lagrange form, Laguerre recovers random real roots).

## Project structure

```
numerical-methods/
├── src/numerics/
│   ├── linear/            gauss, lu, cholesky, thomas, substitution, svd
│   ├── iterative/         jacobi, gauss_seidel, conjugate_gradient, result
│   ├── interpolation/     vandermonde, lagrange (+ barycentric), newton, chebyshev
│   ├── roots/             bisection, newton, secant, laguerre, result
│   ├── eigen.py           power iteration, inverse iteration
│   ├── integration.py     trapezoid, simpson, romberg
│   └── _validation.py     input checks and error types
├── tests/                 pytest + Hypothesis
├── examples/              scripts that generate docs/img/*.png
├── cpp/                   Gauss-Seidel + CG, power iteration with deflation (Makefile)
├── docs/img/              generated figures
└── .github/workflows/     CI
```

## Design decisions & trade-offs

- **Clarity over speed.** The loops are explicit and vectorised only where it keeps the algorithm readable (row updates in elimination). The solvers are for learning and verification, not a replacement for LAPACK - the timing plot shows exactly that.
- **Partial pivoting in Gauss and LU, none in Thomas.** Pivoting makes elimination backward stable in practice. Thomas skips it to stay $O(n)$ and is only guaranteed stable for diagonally dominant or SPD matrices; the docstring says so and a zero pivot raises `SingularMatrixError`.
- **LU is factor-once, solve-many.** `lu_decompose` returns `P, L, U`; every extra right-hand side costs $O(n^2)$. Inverse iteration uses this to factor $(A - \mu I)$ a single time.
- **Convergence history is part of the API.** Iterative solvers return the relative residual at every step, which is what makes the comparison plot a three-line script.
- **Barycentric form for evaluation.** The monomial (Vandermonde) route is kept as the textbook baseline, but its condition number grows exponentially - there is a test that demonstrates it.
- **Typed errors instead of silent NaNs.** Failure modes (singular, not SPD, not converged) are explicit; iterative methods report `converged=False` rather than raising.
- **Complex support throughout.** Dot products use `vdot` and conjugate transposes, so Hermitian problems (the course also covered complex matrices) work without special cases.

## What I'd improve next

- Sparse matrix support (CSR) for the iterative solvers, where their per-iteration cost really pays off.
- Preconditioned conjugate gradient (Jacobi / incomplete Cholesky) and GMRES for non-symmetric systems.
- QR factorisation (Householder) and the shifted QR algorithm for full eigenvalue problems. The original course code used the *unshifted* QR iteration, which does not converge when eigenvalues share a modulus (e.g. $\pm 2$), so I did not port it as is.
- Cubic splines built on the Thomas solver, and adaptive quadrature.
- A reproducible benchmark harness (pinned CPU frequency, multiple runs with confidence intervals) instead of best-of-3.

## C++ programs

`cpp/` keeps two cleaned-up programs from the course, with built-in self-checks (non-zero exit code on failure):

- `iterative_solvers.cpp` - Gauss-Seidel and conjugate gradient on $\operatorname{tridiag}(-1, 4, -1)$, $n = 128$.
- `power_deflation.cpp` - power iteration with a Rayleigh-quotient estimate plus Hotelling deflation $B = A - \lambda v v^{T}$, recovering the four eigenvalues of a symmetric matrix with known spectrum $\{10, 6, 3, 1\}$.

```bash
make -C cpp test
```

## License

[MIT](LICENSE) - Copyright (c) 2026 Jakub Pawlikowski
