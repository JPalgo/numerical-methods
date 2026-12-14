"""Shared plot style (dark navy theme) and output helpers for the example scripts."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NAVY = "#0B1220"
PANEL = "#111C2E"
CYAN = "#4FD8EB"
ORANGE = "#E9A23B"
WHITE = "#F2F6FA"
MUTED = "#8FA3BC"
GRID = "#24344D"

IMG_DIR = Path(__file__).resolve().parent.parent / "docs" / "img"


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": NAVY,
            "savefig.facecolor": NAVY,
            "axes.facecolor": PANEL,
            "axes.edgecolor": GRID,
            "axes.labelcolor": WHITE,
            "axes.titlecolor": WHITE,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "text.color": WHITE,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "legend.facecolor": PANEL,
            "legend.edgecolor": GRID,
            "legend.labelcolor": WHITE,
            "font.size": 11,
            "lines.linewidth": 2.2,
        }
    )


def save(fig, name: str) -> Path:
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    path = IMG_DIR / name
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")
    return path
