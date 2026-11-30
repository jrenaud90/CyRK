"""Exercise the native LU API independently of adaptive integration decisions."""
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import sysconfig

import pytest


@pytest.mark.parametrize('define_switch', (False, True), ids=('default', 'explicit-zero'))
def test_native_lu(define_switch, tmp_path):
    if os.name == 'nt':
        pytest.skip('Standalone compiler harness uses POSIX compiler flags.')
    compiler = shlex.split(os.environ.get('CXX', sysconfig.get_config_var('CXX') or 'c++'))
    if not shutil.which(compiler[0]):
        pytest.skip('A C++ compiler is required for the native LU harness.')
    root = Path(__file__).resolve().parents[2]
    executable = tmp_path / 'lu_check'
    command = compiler + ['-std=c++20', '-O2', '-I' + str(root / 'CyRK/cy'),
                          str(Path(__file__).with_name('lu_backend_check.cpp')),
                          str(root / 'CyRK/cy/c_lu.cpp'), '-o', str(executable)]
    if define_switch:
        command.append('-DCYRK_USE_SCIPY_LU_BACKEND=0')
    subprocess.run(command, check=True, capture_output=True, text=True)
    subprocess.run([str(executable)], check=True, capture_output=True, text=True,
                   env={**os.environ, 'OPENBLAS_NUM_THREADS': '1'})


def test_scipy_native_lu(tmp_path):
    """Run the same native harness with the GIL released through the SciPy bridge."""
    pytest.importorskip('CyRK.cy.scipy_lapack')
    pytest.importorskip('Cython')
    import CyRK
    package_parent = str(Path(CyRK.__file__).resolve().parent.parent)
    root = Path(__file__).resolve().parents[2]
    harness = Path(__file__).with_name('lu_backend_check.cpp')
    (tmp_path / 'check.pyx').write_text('''
# distutils: language = c++
cdef extern from "c_lu.cpp":
    int c_lu_initialize() except -1
cdef extern from *:
    """
    #undef NDEBUG
    #define main cyrk_check_lu
    #include "lu_backend_check.cpp"
    #undef main
    """
    int cyrk_check_lu() noexcept nogil

def run(bint initialize=True):
    if initialize:
        c_lu_initialize()
    with nogil:
        cyrk_check_lu()
''')
    (tmp_path / 'setup.py').write_text('''
from setuptools import Extension, setup
from Cython.Build import cythonize
import sys
setup(ext_modules=cythonize([Extension(
    'check', ['check.pyx'], language='c++',
    include_dirs=sys.argv.pop().split('|'),
    define_macros=[('CYRK_USE_SCIPY_LU_BACKEND', '1')],
    extra_compile_args=['/std:c++20' if sys.platform == 'win32' else '-std=c++20'],
)], compiler_directives={'language_level': '3'}))
''')
    include_dirs = '|'.join((str(root / 'CyRK/cy'), str(harness.parent)))
    subprocess.run([sys.executable, 'setup.py', 'build_ext', '--inplace', include_dirs],
                   cwd=tmp_path, check=True, capture_output=True, text=True)
    subprocess.run([sys.executable, '-c', 'import check; check.run()'], cwd=tmp_path,
                   check=True, capture_output=True, text=True,
                   env={**os.environ, 'OPENBLAS_NUM_THREADS': '1',
                        'PYTHONPATH': package_parent + os.pathsep + os.environ.get('PYTHONPATH', '')})
    if os.name != 'nt':
        # A missing initialization must give an actionable diagnostic, not a null-pointer crash.
        missing_init = subprocess.run([sys.executable, '-c', '''
import resource
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
import check
check.run(False)
'''], cwd=tmp_path, capture_output=True, text=True,
            env={**os.environ, 'PYTHONPATH': package_parent})
        assert missing_init.returncode != 0
        assert 'CyRK SciPy LU backend is not initialized' in missing_init.stderr
        assert 'lu_initialize.pxi' in missing_init.stderr


def test_scipy_rejects_incompatible_api():
    """An incompatible LAPACK capsule must fail import before native code can use it."""
    pytest.importorskip('CyRK.cy.scipy_lapack')
    result = subprocess.run([sys.executable, '-c', '''
import scipy.linalg.cython_lapack as lapack
lapack.__pyx_capi__['dgetrf'] = lapack.__pyx_capi__['dgbtrf']
import CyRK.cy.scipy_lapack
'''], capture_output=True, text=True)
    assert result.returncode != 0
    assert 'dgetrf' in result.stderr
    assert 'signature' in result.stderr
