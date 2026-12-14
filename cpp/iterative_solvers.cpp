// Gauss-Seidel and conjugate gradient on the tridiagonal SPD system tridiag(-1, 4, -1) x = 1.
//
// Dense storage on purpose: the point is to compare the two iterations, not to exploit sparsity.
// Build:  g++ -std=c++17 -O2 -Wall -Wextra iterative_solvers.cpp -o iterative_solvers
// Run:    ./iterative_solvers        (exit code 0 when both solvers reach the tolerance)

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

using Vector = std::vector<double>;
using Matrix = std::vector<Vector>;

namespace {

constexpr std::size_t kSize = 128;
constexpr double kTolerance = 1e-10;
constexpr int kMaxIterations = 10000;

double dot(const Vector& a, const Vector& b) {
    double s = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

Vector multiply(const Matrix& A, const Vector& x) {
    Vector y(x.size());
    for (std::size_t i = 0; i < A.size(); ++i) y[i] = dot(A[i], x);
    return y;
}

double residual_norm(const Matrix& A, const Vector& b, const Vector& x) {
    Vector r = multiply(A, x);
    for (std::size_t i = 0; i < r.size(); ++i) r[i] = b[i] - r[i];
    return std::sqrt(dot(r, r));
}

// One in-place Gauss-Seidel sweep: x_i <- (b_i - sum_{j != i} a_ij x_j) / a_ii, using fresh values.
void gauss_seidel_sweep(const Matrix& A, const Vector& b, Vector& x) {
    for (std::size_t i = 0; i < x.size(); ++i) {
        double sigma = 0.0;
        for (std::size_t j = 0; j < x.size(); ++j) {
            if (j != i) sigma += A[i][j] * x[j];
        }
        x[i] = (b[i] - sigma) / A[i][i];
    }
}

int gauss_seidel(const Matrix& A, const Vector& b, Vector& x) {
    for (int it = 1; it <= kMaxIterations; ++it) {
        gauss_seidel_sweep(A, b, x);
        if (residual_norm(A, b, x) < kTolerance) return it;
    }
    return -1;
}

// Conjugate gradient for symmetric positive-definite A. Returns the iteration count, or -1.
int conjugate_gradient(const Matrix& A, const Vector& b, Vector& x) {
    Vector r = b;  // x starts at 0, so r = b - A x = b
    Vector p = r;
    double rs = dot(r, r);
    for (int it = 1; it <= kMaxIterations; ++it) {
        const Vector Ap = multiply(A, p);
        const double alpha = rs / dot(p, Ap);
        for (std::size_t i = 0; i < x.size(); ++i) {
            x[i] += alpha * p[i];
            r[i] -= alpha * Ap[i];
        }
        const double rs_new = dot(r, r);
        if (std::sqrt(rs_new) < kTolerance) return it;
        const double beta = rs_new / rs;
        for (std::size_t i = 0; i < p.size(); ++i) p[i] = r[i] + beta * p[i];
        rs = rs_new;
    }
    return -1;
}

Matrix make_matrix(std::size_t n) {
    Matrix A(n, Vector(n, 0.0));
    for (std::size_t i = 0; i < n; ++i) {
        A[i][i] = 4.0;
        if (i > 0) A[i][i - 1] = -1.0;
        if (i + 1 < n) A[i][i + 1] = -1.0;
    }
    return A;
}

}  // namespace

int main() {
    const Matrix A = make_matrix(kSize);
    const Vector b(kSize, 1.0);

    Vector x_gs(kSize, 0.0);
    Vector x_cg(kSize, 0.0);
    const int it_gs = gauss_seidel(A, b, x_gs);
    const int it_cg = conjugate_gradient(A, b, x_cg);

    std::cout << "n = " << kSize << ", tolerance = " << kTolerance << "\n";
    std::cout << "Gauss-Seidel       : " << it_gs << " iterations, ||b - Ax|| = "
              << residual_norm(A, b, x_gs) << "\n";
    std::cout << "Conjugate gradient : " << it_cg << " iterations, ||b - Ax|| = "
              << residual_norm(A, b, x_cg) << "\n";

    double max_diff = 0.0;
    for (std::size_t i = 0; i < kSize; ++i) max_diff = std::fmax(max_diff, std::fabs(x_gs[i] - x_cg[i]));
    std::cout << "max |x_gs - x_cg|  : " << max_diff << "\n";

    const bool ok = it_gs > 0 && it_cg > 0 && max_diff < 1e-8;
    std::cout << (ok ? "OK" : "FAILED") << "\n";
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
