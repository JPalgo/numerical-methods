"""Result container for scalar root finders."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RootResult:
    """Outcome of a root-finding run.

    Attributes
    ----------
    root : best approximation of the root
    iterations : iterations performed
    converged : whether the stopping tolerance was met
    history : successive iterates (including the starting guess)
    """

    root: float | complex
    iterations: int
    converged: bool
    history: list = field(default_factory=list)
