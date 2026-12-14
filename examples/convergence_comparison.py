"""Jacobi vs Gauss-Seidel vs conjugate gradient on the 2-D Poisson problem.

The matrix is the five-point Laplacian on an ``m x m`` grid, ``A = I (x) T + T (x) I`` with
``T = tridiag(-1, 2, -1)``: symmetric positive definite with condition number growing like
``m^2``. The right-hand side is a fixed pseudo-random vector so that it excites every
eigenvector. (A highly symmetric right-hand side such as all ones would make CG finish early
by *finite termination*, which hides the rate the plot is meant to show.)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from numerics.iterative import conjugate_gradient, gauss_seidel, jacobi
from numerics.linear import tridiagonal_to_dense

M = 16  # grid is M x M, so the system has M**2 = 256 unknowns
TOL = 1e-10
OUT = Path(__file__).resolve().parent.parent / "docs" / "img" / "convergence.png"


def poisson_2d(m: int = M) -> np.ndarray:
    """Dense five-point Laplacian on an ``m x m`` grid (Dirichlet boundary)."""
    T = tridiagonal_to_dense(-np.ones(m - 1), 2 * np.ones(m), -np.ones(m - 1))
    eye = np.eye(m)
    return np.kron(eye, T) + np.kron(T, eye)


def main() -> None:
    A = poisson_2d()
    b = np.random.default_rng(0).standard_normal(M * M)
    kw = {"tol": TOL, "max_iter": 20_000}
    results = {
        "Jacobi": jacobi(A, b, **kw),
        "Gauss-Seidel": gauss_seidel(A, b, **kw),
        "CG": conjugate_gradient(A, b, tol=TOL),
    }
    print(f"cond_2(A) = {np.linalg.cond(A):.1f}")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, res in results.items():
        print(f"{name:14s} iterations={res.iterations:5d} converged={res.converged}")
        # skip k = 0, it can't go on a log x-axis
        k = np.arange(1, len(res.residuals))
        ax.loglog(k, res.residuals[1:], label=f"{name} ({res.iterations} it.)")
    ax.set_xlabel("iteration")
    ax.set_ylabel("relative residual")
    ax.set_title(f"2D Poisson, {M}x{M} grid (n = {M * M})")
    ax.grid(True, which="major", alpha=0.4)
    ax.legend()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=110, bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
