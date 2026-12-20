"""Independent sky controls for crowded-field alignment."""

import numpy as np
import pytest
from astropy.wcs import WCS

from astropop.astrometry import LogPolarSolver
from astropop.astrometry.core.geometry import radec_to_xyz
from astropop.astrometry.core.kdtree import RadiusKDTree
from astropop.astrometry.logpolar.align import _count_matches


@pytest.mark.parametrize('angle,parity,ratio', [(78, 1, 0.94), (-119, -1, 1.07)])
def test_different_footprints(angle, parity, ratio):
    rng = np.random.default_rng(991)
    w = WCS(naxis=2)
    w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    w.wcs.crval = [120.0, -50.0]
    w.wcs.crpix = [1024.5, 1024.5]
    a = np.deg2rad(angle)
    w.wcs.cd = (np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.diag([parity, 1]) * ratio * 0.34 /
                3600)
    xy = rng.uniform(0, 2048, (320, 2))
    references = np.vstack([xy[:200], rng.uniform(-850, 2900, (600, 2))])
    ra, dec = w.all_pix2world(references, 0).T
    trace = []
    solver = LogPolarSolver(ref_ra_deg=ra, ref_dec_deg=dec, dense_search=True, diagnostics=trace.append,
                            solve_photometry=False, crossid_radius_arcsec=2)
    f = solver.solve_field(xy[:280] + rng.normal(0, 0.15, (280, 2)), (2048, 2048), center=(120.01, -50.01),
                           scale_hint_arcsec=0.34).frames[0]
    assert f.calibrated
    assert trace[-1]['stage'] == 'refined'
    assert any(r['stage'] == 'logpolar' for r in trace)
    assert (np.max(np.abs(f.wcs.all_world2pix(w.all_pix2world(xy[280:], 0), 0) - xy[280:])) < 1)


def test_coarse_support_counts_each_reference_once():
    w = WCS(naxis=2)
    w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    w.wcs.crpix = [1, 1]
    tree = RadiusKDTree(radec_to_xyz(np.array([0.0]), np.array([0.0])))
    assert _count_matches(w, np.zeros((20, 2)), tree, 1, 1e-6) == 1


def test_shifted_header_with_chance_support():
    # A 15 arcsec hint error in a 153 arcsec square field. Nearest-neighbor
    # agreement at 5 arcsec can occur even without the correct translation.
    rng = np.random.default_rng(20261216)
    w = WCS(naxis=2)
    w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    w.wcs.crval = [120.0, -50.0]
    w.wcs.crpix = [512.5, 512.5]
    w.wcs.cd = np.diag([-0.15, 0.15]) / 3600
    xy = rng.uniform(0, 1024, (400, 2))
    ref = np.vstack((xy, rng.uniform(-120, 1144, (400, 2))))
    ra, dec = w.all_pix2world(ref, 0).T
    trace = []

    def solve(dense):
        solver = LogPolarSolver(ref_ra_deg=ra, ref_dec_deg=dec, dense_search=dense, diagnostics=trace.append,
                                solve_photometry=False, crossid_radius_arcsec=2)
        f = solver.solve_field(xy[:300], (1024, 1024), center=(120.0, -50.0 + 15 / 3600), scale_hint_arcsec=0.15).frames[0]
        world = f.wcs.all_pix2world(xy[300:], 0)
        return np.median(np.linalg.norm(w.all_world2pix(world, 0) - xy[300:], axis=1))

    assert solve(False) > 50
    assert trace[1]['stage'] == 'keep_initial'
    # The number of independent random neighbours expected in a uniform
    # field already exceeds the nominal 35 percent early-exit criterion.
    assert 1 - np.exp(-np.pi * 5**2 * len(ref) / (1264 * 0.15)**2) > 0.35
    trace.clear()
    assert solve(True) < 1
    assert any(r['stage'] == 'logpolar' for r in trace)
