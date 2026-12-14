"""Runge phenomenon: equispaced vs Chebyshev nodes for f(x) = 1 / (1 + 25 x^2)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from numerics.interpolation import barycentric_interpolate, chebyshev_nodes, equispaced_nodes

OUT = Path(__file__).resolve().parent.parent / "docs" / "img" / "runge.png"
GRID = np.linspace(-1, 1, 2001)


def f(x):
    return 1.0 / (1.0 + 25.0 * x**2)


def max_error(nodes: np.ndarray) -> float:
    return float(np.max(np.abs(barycentric_interpolate(nodes, f(nodes), GRID) - f(GRID))))


def main() -> None:
    for n in (11, 21, 31):
        print(
            f"n={n}: equispaced={max_error(equispaced_nodes(n)):.3g}  "
            f"chebyshev={max_error(chebyshev_nodes(n)):.3g}"
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    n = 15
    eq, ch = equispaced_nodes(n), chebyshev_nodes(n)
    ax1.plot(GRID, f(GRID), "k", label="f(x)")
    ax1.plot(GRID, barycentric_interpolate(eq, f(eq), GRID), label="equispaced")
    ax1.plot(GRID, barycentric_interpolate(ch, f(ch), GRID), label="Chebyshev")
    ax1.set_ylim(-0.6, 1.4)
    ax1.set_title(f"n = {n} nodes")
    ax1.legend()

    sizes = list(range(4, 41, 2))
    ax2.semilogy(sizes, [max_error(equispaced_nodes(n)) for n in sizes], "o-", label="equispaced")
    ax2.semilogy(sizes, [max_error(chebyshev_nodes(n)) for n in sizes], "o-", label="Chebyshev")
    ax2.set_xlabel("n")
    ax2.set_ylabel("max error on [-1, 1]")
    ax2.set_title("max error vs number of nodes")
    ax2.grid(True, alpha=0.4)
    ax2.legend()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=110, bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
