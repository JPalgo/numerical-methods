"""numerics - classic numerical methods implemented from scratch on top of NumPy.

Sub-packages
------------
``linear``         Gaussian elimination, LU, Cholesky, Thomas algorithm, SVD least squares
``iterative``      Jacobi, Gauss-Seidel, conjugate gradient (with convergence history)
``interpolation``  Vandermonde, Lagrange / barycentric, Newton, Chebyshev nodes
``roots``          Bisection, Newton, secant, Laguerre (polynomials)
``eigen``          Power iteration and inverse iteration (real and complex)
``integration``    Trapezoid, Simpson, Romberg
"""

from numerics._validation import NotPositiveDefiniteError, SingularMatrixError

__all__ = ["NotPositiveDefiniteError", "SingularMatrixError", "__version__"]
__version__ = "0.1.0"
