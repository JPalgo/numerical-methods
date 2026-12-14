// Power iteration with Hotelling deflation: the k largest eigenvalues of a symmetric matrix.
//
// Test matrix: A = H diag(10, 6, 3, 1) H with the Householder reflector H = I - (1/2) 1 1^T,
// so the exact spectrum is known and the result can be checked.
// Build:  g++ -std=c++17 -O2 -Wall -Wextra power_deflation.cpp -o power_deflation
// Run:    ./power_deflation          (exit code 0 when all eigenvalues match to 1e-8)

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

using Vector = std::vector<double>;
using Matrix = std::vector<Vector>;

namespace {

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

struct EigenPair {
    double value = 0.0;
    Vector vector;
    int iterations = 0;
};

// Power method with a Rayleigh-quotient estimate (keeps the sign of the eigenvalue, unlike
// using ||Ax||). Converges at the rate |lambda_2 / lambda_1|.
EigenPair power_method(const Matrix& A, double tol = 1e-12, int max_iter = 100000) {
    const std::size_t n = A.size();
    EigenPair result;
    result.vector.assign(n, 1.0);
    for (std::size_t i = 0; i < n; ++i) result.vector[i] += 0.1 * static_cast<double>(i);  // generic start
    double norm = std::sqrt(dot(result.vector, result.vector));
    for (double& v : result.vector) v /= norm;

    for (int it = 1; it <= max_iter; ++it) {
        Vector y = multiply(A, result.vector);
        norm = std::sqrt(dot(y, y));
        if (norm == 0.0) break;
        for (double& v : y) v /= norm;
        const double lambda = dot(y, multiply(A, y));
        const bool done = std::fabs(lambda - result.value) < tol * std::fmax(1.0, std::fabs(lambda));
        result.value = lambda;
        result.vector = y;
        result.iterations = it;
        if (done) break;
    }
    return result;
}

// Hotelling deflation: B = A - lambda v v^T removes the found eigenpair (v must be unit length).
void deflate(Matrix& A, const EigenPair& pair) {
    for (std::size_t i = 0; i < A.size(); ++i)
        for (std::size_t j = 0; j < A.size(); ++j) A[i][j] -= pair.value * pair.vector[i] * pair.vector[j];
}

Matrix make_test_matrix(const Vector& spectrum) {
    const std::size_t n = spectrum.size();
    Matrix H(n, Vector(n, 0.0));
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) H[i][j] = (i == j ? 1.0 : 0.0) - 2.0 / static_cast<double>(n);
    Matrix A(n, Vector(n, 0.0));
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            for (std::size_t k = 0; k < n; ++k) A[i][j] += H[i][k] * spectrum[k] * H[k][j];
    return A;
}

}  // namespace

int main() {
    const Vector spectrum = {10.0, 6.0, 3.0, 1.0};
    Matrix A = make_test_matrix(spectrum);

    bool ok = true;
    for (std::size_t k = 0; k < spectrum.size(); ++k) {
        const EigenPair pair = power_method(A);
        const double error = std::fabs(pair.value - spectrum[k]);
        std::cout << "lambda_" << k + 1 << " = " << pair.value << "  (exact " << spectrum[k]
                  << ", error " << error << ", " << pair.iterations << " iterations)\n";
        ok = ok && error < 1e-8;
        deflate(A, pair);
    }
    std::cout << (ok ? "OK" : "FAILED") << "\n";
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
