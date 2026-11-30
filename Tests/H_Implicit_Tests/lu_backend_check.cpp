#include "c_lu.hpp"
#include <cassert>
#include <cmath>
#include <type_traits>
#include <vector>

template<class T> void check_dense(size_t n)
{
    std::vector<T> matrix(n * n), rhs(n), expected(n);
    std::vector<int> pivots(n);
    for (size_t i = 0; i < n; ++i) expected[i] = T(i + 1);
    for (size_t col = 0; col < n; ++col)
        for (size_t row = 0; row < n; ++row)
        {
            // A row-permuted diagonally dominant matrix forces nontrivial pivoting.
            const size_t original_row = (row + 1) % n;
            T value = T(original_row == col ? n + 1.0 : 0.1 * (1 + (row + col) % 5));
            if constexpr (!std::is_same_v<T, double>) value += T(0, 0.02 * (row + col));
            matrix[row + col * n] = value;
            rhs[row] += value * expected[col];
        }
    if constexpr (std::is_same_v<T, double>)
    {
        assert(c_dense_lu_factor(n, matrix.data(), pivots.data()) == 0);
        c_dense_lu_solve(n, matrix.data(), pivots.data(), rhs.data());
    }
    else
    {
        assert(c_complex_dense_lu_factor(n, matrix.data(), pivots.data()) == 0);
        c_complex_dense_lu_solve(n, matrix.data(), pivots.data(), rhs.data());
    }
    for (size_t i = 0; i < n; ++i) assert(std::abs(rhs[i] - expected[i]) < 1e-9);
}

void check_band(size_t lower, size_t upper)
{
    const size_t n = 12, stride = 2 * lower + upper + 3, offset = lower + upper;
    std::vector<double> band(n * stride, 12345.0), rhs(n, 0.0);
    std::vector<int> pivots(n);
    for (size_t col = 0; col < n; ++col)
        for (size_t row = 0; row < n; ++row)
            if (row <= col + lower && col <= row + upper)
            {
                // Large subdiagonals force pivoting and fill-in; padding starts dirty.
                double value = row == col ? 1.0 : (row > col ? 8.0 : -0.3);
                band[offset + row - col + col * stride] = value;
                rhs[row] += value * (col + 1.0);
            }
    assert(c_banded_lu_factor(n, lower, upper, band.data(), stride, pivots.data()) == 0);
    c_banded_lu_solve(n, lower, upper, band.data(), stride, pivots.data(), rhs.data());
    for (size_t i = 0; i < n; ++i) assert(std::abs(rhs[i] - (i + 1.0)) < 1e-5);
}

int main()
{
    for (size_t n : {size_t(0), size_t(1), size_t(3), size_t(80)})
    {
        check_dense<double>(n);
        check_dense<std::complex<double>>(n);
    }
    for (size_t lower : {size_t(0), size_t(1), size_t(2)})
        for (size_t upper : {size_t(0), size_t(1), size_t(2)})
            check_band(lower, upper);
    double singular[4] = {0, 0, 0, 1};
    int pivots[2];
    assert(c_dense_lu_factor(2, singular, pivots) == 1);
    std::complex<double> complex_singular[4] = {0, 0, 0, 1};
    assert(c_complex_dense_lu_factor(2, complex_singular, pivots) == 1);
    double band_singular[2] = {1, 0};
    assert(c_banded_lu_factor(2, 0, 0, band_singular, 1, pivots) == 2);
    assert(c_banded_lu_factor(0, 0, 0, nullptr, 1, nullptr) == 0);
    c_banded_lu_solve(0, 0, 0, nullptr, 1, nullptr, nullptr);
    return 0;
}
