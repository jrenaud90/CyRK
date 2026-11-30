# Executable initialization belongs in the .pyx, since statements in cimported
# .pxd files do not run. Each solver translation unit owns its LAPACK pointers.
cdef extern from "c_lu.hpp":
    int c_lu_initialize() except -1

c_lu_initialize()
