# distutils: language = c++
# cython: language_level=3
"""Native LU bridge to SciPy's public Cython LAPACK API (LP64 only).

Imported once by each solver extension. All exported calls are noexcept/nogil;
SciPy resolves its LAPACK pointers when this module is imported.
"""
from libc.stdlib cimport abort
from libc.limits cimport INT_MAX
from scipy.linalg cimport cython_lapack as lapack


cdef inline int lapack_size(size_t value) noexcept nogil:
    if value > INT_MAX:
        abort()
    return <int>value


cdef inline size_t factor_status(int status) noexcept nogil:
    if status < 0:
        abort()
    return <size_t>status


cdef api size_t dense_factor(size_t size, double* matrix, int* pivots) noexcept nogil:
    cdef int n = lapack_size(size), info = 0
    if n == 0:
        return 0
    lapack.dgetrf(&n, &n, matrix, &n, pivots, &info)
    return factor_status(info)


cdef api void dense_solve(size_t size, const double* matrix, const int* pivots, double* rhs) noexcept nogil:
    cdef int n = lapack_size(size), nrhs = 1, info = 0
    cdef char trans = b'N'
    if n == 0:
        return
    lapack.dgetrs(&trans, &n, &nrhs, <double*>matrix, &n, <int*>pivots, rhs, &n, &info)
    if info != 0:
        abort()


# void pointers keep Cython's complex representation out of the exported C++ ABI.
# LAPACK complex doubles use consecutive real and imaginary doubles, as does std::complex<double>.
cdef api size_t complex_factor(size_t size, void* matrix, int* pivots) noexcept nogil:
    cdef int n = lapack_size(size), info = 0
    if n == 0:
        return 0
    lapack.zgetrf(&n, &n, <lapack.z*>matrix, &n, pivots, &info)
    return factor_status(info)


cdef api void complex_solve(size_t size, const void* matrix, const int* pivots, void* rhs) noexcept nogil:
    cdef int n = lapack_size(size), nrhs = 1, info = 0
    cdef char trans = b'N'
    if n == 0:
        return
    lapack.zgetrs(&trans, &n, &nrhs, <lapack.z*>matrix, &n, <int*>pivots, <lapack.z*>rhs, &n, &info)
    if info != 0:
        abort()


cdef api size_t band_factor(size_t size, size_t lower, size_t upper, double* matrix,
                            size_t stride, int* pivots) noexcept nogil:
    cdef int n = lapack_size(size), kl = lapack_size(lower), ku = lapack_size(upper)
    cdef int ld = lapack_size(stride), info = 0
    if n == 0:
        return 0
    lapack.dgbtrf(&n, &n, &kl, &ku, matrix, &ld, pivots, &info)
    return factor_status(info)


cdef api void band_solve(size_t size, size_t lower, size_t upper, const double* matrix,
                         size_t stride, const int* pivots, double* rhs) noexcept nogil:
    cdef int n = lapack_size(size), kl = lapack_size(lower), ku = lapack_size(upper)
    cdef int ld = lapack_size(stride), nrhs = 1, info = 0
    cdef char trans = b'N'
    if n == 0:
        return
    lapack.dgbtrs(&trans, &n, &kl, &ku, &nrhs, <double*>matrix, &ld, <int*>pivots, rhs, &n, &info)
    if info != 0:
        abort()
