"""Build switches must select the requested backend even when caches are reused."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_backend_switch_with_shared_objects_and_multiple_destinations(tmp_path):
    pytest.importorskip('Cython')
    pytest.importorskip('setuptools')
    root = Path(__file__).resolve().parents[2]
    source = tmp_path / 'backend_probe.pyx'
    source.write_text('''# distutils: language=c++
cdef extern from *:
    """
    static int selected_backend() { return CYRK_USE_SCIPY_LU_BACKEND; }
    """
    int selected_backend()

def selected():
    return selected_backend()
''')
    builder = tmp_path / 'build_probe.py'
    builder.write_text(r'''
import os
from pathlib import Path
import runpy
import sys
from setuptools import Distribution, Extension

root, source, destination, objects = sys.argv[1:]
namespace = runpy.run_path(str(Path(root) / 'setup.py'))
command_type = namespace['build_ext']
# The probe needs neither Cython worker processes nor parallel compilation.
command_type.run.__globals__['num_threads'] = 0
extension = Extension('backend_probe', [source], language='c++',
                      define_macros=namespace['macro_list'])
extensions = [extension]
if os.environ.get('CYRK_TEST_FAIL_BUILD'):
    broken = Path(source).with_name('broken_probe.cpp')
    broken.write_text('#error intentional build failure\n')
    extensions.append(Extension('broken_probe', [str(broken)], language='c++'))
command = command_type(Distribution({'ext_modules': extensions}))
command.build_lib = destination
command.build_temp = objects
command.parallel = 1
command.ensure_finalized()
command.run()
''')
    cases = (('0', 'first', False), ('1', 'second', False), ('1', 'first', False),
             ('0', 'first', False), ('1', 'first', True), ('0', 'first', False))
    for backend, name, fail in cases:
        destination = tmp_path / name
        environment = {**os.environ, 'CYRK_USE_SCIPY_LU_BACKEND': backend,
                       'CYRK_TEST_FAIL_BUILD': '1' if fail else ''}
        build = subprocess.run(
            [sys.executable, str(builder), str(root), str(source), str(destination),
             str(tmp_path / 'objects')], cwd=root, env=environment,
            capture_output=True, text=True,
        )
        if fail:
            assert build.returncode != 0
            assert 'intentional build failure' in build.stdout + build.stderr
            continue
        assert build.returncode == 0, build.stdout + build.stderr
        probe = subprocess.run(
            [sys.executable, '-c', 'import backend_probe; print(backend_probe.selected())'],
            cwd=destination, capture_output=True, text=True,
        )
        assert probe.returncode == 0, probe.stdout + probe.stderr
        assert probe.stdout.strip() == backend, (backend, name, build.stdout)
