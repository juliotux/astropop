"""Keep build helpers and selected tutorials outside doctest collection."""

from pathlib import Path

import pytest


# pytest-doctestplus imports Python modules while collecting documentation.
# These helpers require the docs extra; the Sphinx build validates them.
collect_ignore = [
    '_ext',
    '_build',
    # Real-data tutorials use pre-computed outputs and standalone notebooks;
    # re-executing those notebooks downloads FITS archives separately.
    'tutorials/photometry/real_data_hd5980.rst',
    'tutorials/photometry/real_data_toi1853.rst',
    'tutorials/polarimetry/real_data_sparc4.rst',
    # These walkthroughs retain illustrative numerical transcripts; their
    # plots and notebook companions remain part of documentation validation.
    'tutorials/astrometry_catalogs/astrometric_calibration.rst',
    'tutorials/photometry/light_curve.rst',
    'tutorials/photometry/photometric_calibration.rst',
    'tutorials/photometry/photometry.rst',
    'tutorials/polarimetry/halfwave.rst',
]


@pytest.fixture(autouse=True)
def tutorial_helpers(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest,
                     tmp_path: Path) -> None:
    """Provide tutorial helpers and restore optional-array settings after each page."""
    if not request.node.path.is_relative_to(Path(__file__).parent / 'tutorials'):
        return
    monkeypatch.chdir(tmp_path)
    from astropop.config import AstropopConfig

    monkeypatch.syspath_prepend(str(Path(__file__).parent / '_ext'))
    monkeypatch.setattr(AstropopConfig, 'FRAMEDATA_DISABLE_UNCERTAINTY', False)
    monkeypatch.setattr(AstropopConfig, 'FRAMEDATA_DISABLE_FLAGS', False)
