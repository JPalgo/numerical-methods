"""Iterative solvers for linear systems, all returning a convergence history."""

from numerics.iterative.conjugate_gradient import conjugate_gradient
from numerics.iterative.gauss_seidel import gauss_seidel
from numerics.iterative.jacobi import jacobi
from numerics.iterative.result import IterativeResult

__all__ = ["IterativeResult", "conjugate_gradient", "gauss_seidel", "jacobi"]
