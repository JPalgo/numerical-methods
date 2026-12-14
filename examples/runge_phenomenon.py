"""Runge phenomenon: equispaced vs Chebyshev nodes for f(x) = 1 / (1 + 25 x^2)."""

from __future__ import annotations

import numpy as np

from _style import CYAN, MUTED, ORANGE, WHITE, apply_style, plt, save
from numerics.interpolation import barycentric_interpolate, chebyshev_nodes, equispaced_nodes


def f(x):
    return 1.0 / (1.0 + 25.0 * x**2)


GRID = np.linspace(-1, 1, 2001)


def max_error(nodes: np.ndarray) -> float:
    return float(np.max(np.abs(barycentric_interpolate(nodes, f(nodes), GRID) - f(GRID))))


def draw_functions(ax, n: int = 15) -> None:
    eq, ch = equispaced_nodes(n), chebyshev_nodes(n)
    ax.plot(GRID, f(GRID), color=WHITE, lw=2.6, label=r"$f(x)=1/(1+25x^2)$")
    ax.plot(GRID, barycentric_interpolate(eq, f(eq), GRID), color=ORANGE, label="equispaced")
    ax.plot(GRID, barycentric_interpolate(ch, f(ch), GRID), color=CYAN, label="Chebyshev")
    ax.plot(eq, f(eq), "o", color=ORANGE, ms=4)
    ax.plot(ch, f(ch), "o", color=CYAN, ms=4)
    ax.set_ylim(-0.6, 1.4)
    ax.set_title(f"Degree-{n - 1} interpolants")
    ax.legend(loc="upper right")


def draw_error(ax, sizes=range(4, 41, 2)) -> None:
    sizes = list(sizes)
    ax.semilogy(
        sizes,
        [max_error(equispaced_nodes(n)) for n in sizes],
        "o-",
        color=ORANGE,
        ms=4,
        label="equispaced",
    )
    ax.semilogy(
        sizes,
        [max_error(chebyshev_nodes(n)) for n in sizes],
        "o-",
        color=CYAN,
        ms=4,
        label="Chebyshev",
    )
    ax.set_xlabel("number of nodes n")
    ax.set_ylabel(r"max error on $[-1,1]$")
    ax.set_title("Maximum interpolation error")
    ax.legend()
    ax.tick_params(colors=MUTED)


def main() -> None:
    apply_style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    draw_functions(a1)
    draw_error(a2)
    for n in (11, 21, 31):
        print(
            f"n={n}: equispaced={max_error(equispaced_nodes(n)):.3g}  "
            f"chebyshev={max_error(chebyshev_nodes(n)):.3g}"
        )
    save(fig, "runge.png")


if __name__ == "__main__":
    main()
