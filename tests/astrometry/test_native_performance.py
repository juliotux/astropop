"""Native profiling must preserve decisions and retain normalized magnitude data."""

import numpy as np
import pytest

from astropop.astrometry import QuadHashSolver
from astropop.astrometry.core.profiling import PerformanceProfile
from astropop.astrometry.quadhash import build_index
from astropop.astrometry.core import backend
from astropop.astrometry.core.geometry import gnomonic_deproject, radec_to_xyz, xyz_to_radec

from .test_solvers import _simulate_exposure

pytestmark = pytest.mark.skipif(not backend.HAS_C_EXT, reason='Optional C++ extension unavailable')


@pytest.fixture
def native_case(monkeypatch):
    rng = np.random.default_rng(707)
    xyz = gnomonic_deproject(np.radians(rng.uniform(-0.4, 0.4, (180, 2))), radec_to_xyz(45, -30))
    ra, dec = xyz_to_radec(xyz)
    index = build_index(ra, dec, 3.0, 15.0, magnitudes=np.linspace(9, 14, len(ra)), max_quads_per_star=20)
    points, _ = _simulate_exposure(ra, dec, crval_ra=45, crval_dec=-30, scale_arcsec=1.5, rot_deg=63, parity=1,
                                   noise_px=0.15, n_outliers=6, seed=88)
    original = backend._c_ext.evaluate_astrometry_hypotheses_c
    captured = []

    def record(*args):
        result = original(*args)
        if result is not None:
            captured.append((args, result))
        return result

    monkeypatch.setattr(backend._c_ext, 'evaluate_astrometry_hypotheses_c', record)
    solver = QuadHashSolver([index], code_tol=0.025)
    with PerformanceProfile() as profile:
        solver.solve_field(points, (1024, 1024), scale_hint_arcsec=(1.0, 2.2), sip_order=None)
    assert captured
    return original, captured[-1][0][:22], captured[-1][1], profile.report()


def test_native_counts_and_normalized_magnitude_ownership(native_case):
    function, args, expected, profile = native_case
    magnitudes = args[19]
    for values in [magnitudes.astype('>f8'), np.column_stack([magnitudes, magnitudes])[:, 0]]:
        copied = list(args)
        copied[19] = values
        stats = {}
        actual = function(*copied, stats)
        for left, right in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(left, right)
        assert stats['attempted'] == sum(
            stats[k] for k in ['degenerate_rejected', 'hint_rejected', 'scale_rejected', 'fit_rejected', 'cones'])
        assert stats['stars_scanned'] == stats['cones'] * len(args[3])
        assert (stats['cone_candidates'] >= stats['projected_stars'] >= stats['box_stars'])
        assert stats['verifications'] <= stats['cones']
    counts = profile['counters']
    assert counts['native.input_pairs'] >= counts['native.attempted'] > 0
    assert counts['native.magnitude_bytes_borrowed'] > 0
    assert profile['phases']['solver.native_evaluation']['calls'] > 0


def test_native_rejects_inconsistent_magnitude_lengths(native_case):
    function, args, _, _ = native_case
    copied = list(args)
    copied[19] = args[19][:-1]
    with pytest.raises(ValueError, match='one value per catalog star'):
        function(*copied)
    copied[19] = np.zeros((len(args[3]), 1))
    with pytest.raises(ValueError, match='one value per catalog star'):
        function(*copied)
    with pytest.raises(TypeError, match='stats'):
        function(*args, [])
