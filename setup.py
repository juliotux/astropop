#!/usr/bin/env python
# Licensed under a 3-clause BSD style license - see LICENSE.rst

# NOTE: The configuration for the package, including the name, version, and
# other information are set in the pyproject.toml file.

import os
import sys

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.errors import CCompilerError, ExecError

# First provide helpful messages if contributors try and run legacy commands
# for tests or docs.

TEST_HELP = """
Note: running tests is no longer done using 'python setup.py test'. Instead
you will need to run:

    tox -e test

If you don't already have tox installed, you can install it with:

    pip install tox

If you only want to run part of the test suite, you can also use pytest
directly with::

    pip install -e .[test]
    pytest

For more information, see:

  http://docs.astropy.org/en/latest/development/testguide.html#running-tests
"""

if 'test' in sys.argv:
    print(TEST_HELP)
    sys.exit(1)

DOCS_HELP = """
Note: building the documentation is no longer done using
'python setup.py build_docs'. Instead you will need to run:

    tox -e build_docs

If you don't already have tox installed, you can install it with:

    pip install tox

You can also build the documentation with Sphinx directly using::

    pip install -e .[docs]
    cd docs
    make html

For more information, see:

  http://docs.astropy.org/en/latest/install.html#builddocs
"""

if 'build_docs' in sys.argv or 'build_sphinx' in sys.argv:
    print(DOCS_HELP)
    sys.exit(1)


class NativeBuildExt(build_ext):
    """Build the required extension, retrying without OpenMP when unavailable."""

    def build_extensions(self) -> None:
        import numpy as np

        include_dir = np.get_include()
        for ext in self.extensions:
            if include_dir not in ext.include_dirs:
                ext.include_dirs.append(include_dir)

        super().build_extensions()

    def build_extension(self, ext: Extension) -> None:
        # OpenMP is optional; the extension itself must build successfully.
        try:
            super().build_extension(ext)
        except (CCompilerError, ExecError, OSError):
            ext.extra_compile_args = [a for a in ext.extra_compile_args if a not in ('-fopenmp', '/openmp')]
            ext.extra_link_args = [a for a in ext.extra_link_args if a not in ('-fopenmp', '/openmp')]
            # A link failure can leave OpenMP-bearing objects behind. Force a
            # serial recompile as well as a relink, including compiler caches.
            old_force = self.force
            compiler = self.compiler
            compiler_force = getattr(compiler, 'force', None)
            self.force = True
            if compiler_force is not None:
                compiler.force = True
            try:
                super().build_extension(ext)
            finally:
                self.force = old_force
                if compiler_force is not None:
                    compiler.force = compiler_force


def _get_extensions() -> list[Extension]:
    if sys.platform == 'win32':
        compile_args = ['/O2', '/std:c++17', '/openmp']
        link_args = []
    else:
        compile_args = ['-O3', '-std=c++17', '-fopenmp', '-pthread']
        link_args = ['-fopenmp', '-pthread']

    source_dir = 'astropop/astrometry/c_src'
    modules = ('module', 'quads', 'verify', 'registration', 'packing')
    sources = [f'{source_dir}/{name}.cpp' for name in modules]
    return [Extension('astropop.astrometry._core', sources=sources, include_dirs=[source_dir],
                      depends=[f'{source_dir}/core_math.hpp'], extra_compile_args=compile_args,
                      extra_link_args=link_args, language='c++')]


setup(ext_modules=_get_extensions() if os.environ.get('ASTROPOP_BUILD_ASTROMETRY', '1') == '1' else [],
      cmdclass={'build_ext': NativeBuildExt})
