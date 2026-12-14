"""Compose the three result plots into a single README banner (re-runs all experiments)."""

from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import convergence_comparison
import runge_phenomenon
import thomas_timing
from _style import CYAN, WHITE, apply_style, plt, save


def main() -> None:
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    convergence_comparison.draw(axes[0])
    runge_phenomenon.draw_error(axes[1])
    thomas_timing.draw(axes[2])
    for ax in axes:
        ax.title.set_fontsize(12)
    fig.text(0.01, 0.955, "numerics", fontsize=22, fontweight="bold", color=CYAN, va="center")
    fig.text(
        0.01,
        0.885,
        "Direct and iterative solvers, interpolation and root finding, written from scratch",
        color=WHITE,
        fontsize=12.5,
        va="center",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    save(fig, "hero.png")


if __name__ == "__main__":
    main()
