"""Jacobi vs Gauss-Seidel vs conjugate gradient on the 2-D Poisson problem.

The matrix is the five-point Laplacian on an ``m x m`` grid, ``A = I (x) T + T (x) I`` with
``T = tridiag(-1, 2, -1)``: symmetric positive definite with condition number growing like
``m^2``. The right-hand side is a fixed pseudo-random vector so that it excites every
eigenvector. (A highly symmetric right-hand side such as all ones would make CG finish early
by *finite termination*, which hides the rate the plot is meant to show.)
"""

from __future__ import annotations

import numpy as np

from _style import CYAN, ORANGE, WHITE, apply_style, plt, save
from numerics.iterative import conjugate_gradient, gauss_seidel, jacobi
from numerics.linear import tridiagonal_to_dense

M = 16  # grid is M x M, so the system has M**2 = 256 unknowns
TOL = 1e-10


def poisson_2d(m: int = M) -> np.ndarray:
    """Dense five-point Laplacian on an ``m x m`` grid (Dirichlet boundary)."""
    T = tridiagonal_to_dense(-np.ones(m - 1), 2 * np.ones(m), -np.ones(m - 1))
    eye = np.eye(m)
    return np.kron(eye, T) + np.kron(T, eye)


def run(m: int = M):
    A = poisson_2d(m)
    b = np.random.default_rng(0).standard_normal(m * m)
    kw = {"tol": TOL, "max_iter": 20_000}
    results = {
        "Jacobi": jacobi(A, b, **kw),
        "Gauss-Seidel": gauss_seidel(A, b, **kw),
        "Conjugate gradient": conjugate_gradient(A, b, tol=TOL),
    }
    return results, float(np.linalg.cond(A))


def draw(ax, data=None) -> None:
    results, kappa = data or run()
    colors = {"Jacobi": ORANGE, "Gauss-Seidel": WHITE, "Conjugate gradient": CYAN}
    for name, res in results.items():
        # Plain log x-axis (CG needs tens of steps, Jacobi over a thousand), so start at k = 1;
        # the k = 0 point (relative residual 1 for x0 = 0) cannot be placed on a log axis.
        k = np.arange(1, len(res.residuals))
        ax.loglog(k, res.residuals[1:], color=colors[name], label=f"{name} ({res.iterations} it.)")
    ax.set_xlim(left=1)
    ax.set_ylim(bottom=TOL / 10, top=1e4)  # headroom for the legend
    ax.set_xlabel("iteration $k$ (log scale)")
    ax.set_ylabel(r"relative residual $\|b-Ax_k\|/\|b\|$")
    ax.set_title(f"2-D Poisson, {M}x{M} grid (n = {M * M}, cond = {kappa:.0f})")
    ax.legend(loc="upper right")


def main() -> None:
    apply_style()
    data = run()
    results, kappa = data
    print(f"cond_2(A) = {kappa:.1f}")
    for name, res in results.items():
        print(f"{name:20s} iterations={res.iterations:5d} converged={res.converged}")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    draw(ax, data)
    save(fig, "convergence.png")


if __name__ == "__main__":
    main()
