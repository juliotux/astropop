"""Replay the real-data tutorials for plots, using Astropy's download cache."""

from __future__ import annotations

from contextlib import chdir, redirect_stdout
import doctest
from functools import lru_cache
from io import StringIO
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from textwrap import dedent
from typing import Iterator

import numpy as np


PAGES = {
    'hd5980': 'photometry/real_data_hd5980.rst',
    'sparc4': 'polarimetry/real_data_sparc4.rst',
}


def _python_blocks(source: str) -> Iterator[str]:
    """Read prompted Python recipes, excluding plots and output transcripts."""
    from tutorial_notebooks import indented_block

    lines = source.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        index += 1
        if line != '.. code-block:: pycon':
            continue
        while index < len(lines) and not lines[index].strip():
            index += 1
        block, index = indented_block(lines, index)
        if block:
            examples = doctest.DocTestParser().get_examples(dedent('\n'.join(block)))
            yield ''.join(example.source for example in examples)


def real_data(name: str) -> dict[str, np.ndarray]:
    """Reuse a page's reduction across its plots, invalidating on source edits."""
    page = Path(__file__).resolve().parents[1] / 'tutorials' / PAGES[name]
    return _execute(name, page.read_text())


@lru_cache(maxsize=2)
def _execute(name: str, source: str) -> dict[str, np.ndarray]:
    """Execute numerical steps once; WCS solvers and catalog queries stay manual."""
    if name == 'hd5980':
        # The first three sections download, reduce, register and measure stars.
        numerical, separator, _ = source.partition('Solve the WCS with Astrometry.net')
        if not separator:
            raise ValueError('Missing HD 5980 WCS section boundary')
        sections = [numerical]
    else:
        # Only calibration, reference-beam measurement and the final Stokes fit
        # are needed. Sections 3–4 require external indexes and online catalogs.
        headings = list(re.finditer(r'^[35]\. [^\n]+\n-+\n', source, re.MULTILINE))
        if len(headings) != 2:
            raise ValueError('Missing SPARC4 astrometry/polarimetry section boundaries')
        sections = [source[:headings[0].start()], source[headings[1].end():]]

    namespace = {'__name__': '__real_data_tutorial__'}
    with TemporaryDirectory() as temporary, chdir(temporary), redirect_stdout(StringIO()):
        for section in sections:
            for code in _python_blocks(section):
                # The visible recipe calls astropy.utils.data.download_file
                # with cache=True. Do not maintain a second reduction pipeline.
                exec(compile(code, f'{name}.rst', 'exec'), namespace)

        if name == 'hd5980':
            measured = namespace['measured']
            return {
                'combined_adu': np.asarray(namespace['combined'].data),
                'sky_e': namespace['sky_e'],
                'x': np.asarray(measured['x']),
                'y': np.asarray(measured['y']),
                'flux_e': np.asarray(measured['flux']),
                'flux_error_e': np.asarray(measured['flux_error']),
                'bkg_e': np.asarray(measured['bkg']),
                'flags': np.asarray(measured['flags']),
                'gain': np.asarray(namespace['gain']),
            }
        values = {
            'reference_adu': np.asarray(namespace['ref_frame'].data),
            'best': np.asarray(namespace['best']),
            'gain': np.asarray(namespace['gain']),
            'exptime': np.asarray(namespace['exptime']),
            'flux_o_det': np.asarray(namespace['flux_o_det']),
            'total_flux': np.asarray(namespace['total_flux']),
            'total_err': np.asarray(namespace['total_err']),
            'pair_good': np.asarray(namespace['pair_good']),
            'bkg_o': np.asarray(namespace['meas_o']['bkg']),
            'bkg_e': np.asarray(namespace['meas_e']['bkg']),
        }
        for key in ('xo', 'yo', 'xe', 'ye', 'psi2', 'fo2', 'fe2', 'eo2', 'ee2',
                    'psi4', 'fo4', 'fe4', 'eo4', 'ee4'):
            values[key] = np.asarray(namespace[key])
        return values
