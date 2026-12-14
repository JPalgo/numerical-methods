"""Matrix generators shared by the test-suite."""

from __future__ import annotations

import numpy as np


def random_matrix(n: int, seed: int = 0, complex_valued: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n))
    if complex_valued:
        A = A + 1j * rng.standard_normal((n, n))
    return A + n * np.eye(n)  # keep it comfortably non-singular


def spd_matrix(n: int, seed: int = 0, hermitian: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    B = rng.standard_normal((n, n))
    if hermitian:
        B = B + 1j * rng.standard_normal((n, n))
    return B @ B.conj().T + n * np.eye(n)


def diag_dominant(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.uniform(-1, 1, (n, n))
    np.fill_diagonal(A, np.abs(A).sum(axis=1) + 1.0)
    return A
