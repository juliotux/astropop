"""Public imports and metadata for the method-oriented solver names."""

import pickle
from types import ModuleType

import numpy as np
import pytest

from astropop import astrometry
from astropop.astrometry import QuadHashSolver
from astropop.astrometry.logpolar import LogPolarFrameInput


def test_solver_exports():
    """Only solver classes are available directly alongside the submodules."""
    solvers = {'AstrometryNetWrapper': astrometry.astrometrynet.AstrometryNetWrapper,
               'LogPolarSolver': astrometry.logpolar.LogPolarSolver,
               'QuadHashSolver': astrometry.quadhash.QuadHashSolver,
               'TemplateWCSSolver': astrometry.matchers.TemplateWCSSolver}
    assert set(astrometry.__all__) == set(solvers)
    assert {name: obj for name, obj in vars(astrometry).items()
            if not name.startswith('_') and not isinstance(obj, ModuleType)} == solvers


def test_logpolar_frame_pickle_uses_new_package():
    frame = LogPolarFrameInput(xy=np.array([[1.0, 2.0], [3.0, 4.0]]), image_shape=(128, 128), frame_id='frame-a')
    encoded = pickle.dumps(frame)
    assert b'astropop.astrometry.logpolar.types' in encoded
    restored = pickle.loads(encoded)
    assert isinstance(restored, LogPolarFrameInput)
    assert restored.frame_id == frame.frame_id
    np.testing.assert_array_equal(restored.xy, frame.xy)


def test_quad_solver_reports_method_name():
    """Both solve and WCS-check results use the canonical solver identifier."""
    from astropop.astrometry import TemplateWCSSolver
    from astropop.astrometry.quadhash import build_index

    xy = np.random.default_rng(52).uniform(50, 974, (35, 2))
    wcs = TemplateWCSSolver.wcs_from_hint((120.0, -30.0), (1024, 1024), 1.0)
    ra, dec = wcs.all_pix2world(xy[:, 0], xy[:, 1], 0)
    index = build_index(ra, dec, 1.0, 15.0, use_c=False)
    solver = QuadHashSolver([index], use_c=False)
    solution = solver.solve_field(xy, (1024, 1024), sip_order=None)
    checked = solver.check_wcs(xy, (1024, 1024), wcs=wcs, sip_order=None)
    for result in (solution, checked):
        assert result.solver_name == 'QuadHashSolver'
        assert result.n_matched == len(xy)
        assert result.rms_px < 0.001


def test_native_extraction_timeout_reports_new_solver_name():
    from astropop.astrometry.core import backend

    if not backend.HAS_C_EXT:
        pytest.skip('native extension unavailable')
    xy = np.random.default_rng(52).uniform(0.0, 1000.0, (35, 2))
    with pytest.raises(TimeoutError, match='QuadHashSolver'):
        backend._c_ext.extract_quads_c(xy, 0.0, 1000.0, 4, 64, 1, 0.0)
