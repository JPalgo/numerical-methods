"""Scalar root finding."""

from numerics.roots.bisection import bisection
from numerics.roots.laguerre import laguerre, polynomial_roots
from numerics.roots.newton import newton
from numerics.roots.result import RootResult
from numerics.roots.secant import secant

__all__ = ["RootResult", "bisection", "laguerre", "newton", "polynomial_roots", "secant"]
