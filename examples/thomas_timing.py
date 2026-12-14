"""Thomas algorithm vs dense solvers on tridiagonal systems (wall-clock timing)."""

from __future__ import annotations

import os

# Single-threaded BLAS keeps the dense-solve timings reproducible (must be set before NumPy loads).
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import time

import numpy as np

from _style import CYAN, ORANGE, WHITE, apply_style, plt, save
from numerics.linear import gauss_solve, thomas_solve, tridiagonal_to_dense

SIZES = [50, 100, 200, 400, 800, 1600, 3200]
GAUSS_LIMIT = 800  # the pure-NumPy elimination gets slow beyond this


def best_of(fn, *args, repeats: int = 3) -> float:
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(*args)
        times.append(time.perf_counter() - t0)
    return min(times)


def measure(sizes=SIZES):
    rows = []
    rng = np.random.default_rng(0)
    for n in sizes:
        lower, upper = rng.uniform(-1, 1, n - 1), rng.uniform(-1, 1, n - 1)
        diag = 3 + rng.uniform(0, 1, n)
        d = rng.standard_normal(n)
        A = tridiagonal_to_dense(lower, diag, upper)
        t_thomas = best_of(thomas_solve, lower, diag, upper, d)
        t_numpy = best_of(np.linalg.solve, A, d)
        t_gauss = best_of(gauss_solve, A, d) if n <= GAUSS_LIMIT else float("nan")
        assert np.allclose(thomas_solve(lower, diag, upper, d), np.linalg.solve(A, d))
        rows.append((n, t_thomas, t_numpy, t_gauss))
    return rows


def draw(ax, rows=None) -> None:
    rows = rows or measure()
    n, t_thomas, t_numpy, t_gauss = map(np.array, zip(*rows, strict=True))
    ax.loglog(n, t_thomas, "o-", color=CYAN, label="Thomas (pure Python loop), O(n)")
    ax.loglog(n, t_numpy, "o-", color=ORANGE, label="np.linalg.solve (LAPACK, dense), O(n$^3$)")
    ax.loglog(n, t_gauss, "o--", color=WHITE, label="gauss_solve (this repo, dense), O(n$^3$)")
    ax.set_xlabel("system size n")
    ax.set_ylabel("time [s] (best of 3)")
    ax.set_title("Tridiagonal solve: exploiting structure")
    ax.legend(fontsize=9)


def main() -> None:
    apply_style()
    rows = measure()
    print(f"{'n':>6} {'thomas [ms]':>12} {'numpy [ms]':>12} {'gauss [ms]':>12}")
    for n, a, b, c in rows:
        print(f"{n:6d} {a * 1e3:12.3f} {b * 1e3:12.3f} {c * 1e3:12.3f}")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    draw(ax, rows)
    save(fig, "thomas_timing.png")


if __name__ == "__main__":
    main()
