"""Unit and integration tests for astropop.astrometry.core.catalog_match."""

from __future__ import annotations

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import Angle
from astropy.time import Time

from astropop.astrometry.core.catalog_match import (CatalogMatchResult, match_catalog_position_magnitude,
                                                    match_sources_catalog)


def test_crowded_double_star_disambiguation():
    """Position+mag picks true bright counterpart over closer faint interloper."""
    ref_ra = np.array([150.0, 150.0 + 0.35 / 3600.0, 150.1], dtype=np.float64)
    ref_dec = np.array([-30.0, -30.0, -30.05], dtype=np.float64)
    ref_mag = np.array([11.0, 17.5, 13.0], dtype=np.float64)

    # Observed star sits 0.70" west of bright star 0, vs only 0.35" west of faint star 1
    cosd = np.cos(np.deg2rad(-30.0))
    obs_ra = np.array([150.0 + 0.55 / (3600.0 * cosd), 150.1], dtype=np.float64)
    obs_dec = np.array([-30.0, -30.05], dtype=np.float64)
    obs_mag = np.array([11.05, 12.98], dtype=np.float64)

    pos_only = match_catalog_position_magnitude(obs_ra, obs_dec, ref_ra, ref_dec, limit_angle_arcsec=2.0)
    # Position-only matching falls for closer faint interloper at index 1
    assert pos_only.ref_indices[0] == 1

    joint = match_catalog_position_magnitude(obs_ra, obs_dec, ref_ra, ref_dec, obs_mag=obs_mag, ref_mag=ref_mag,
                                             limit_angle_arcsec=2.0, max_mag_diff=1.5, pos_sigma_arcsec=0.4,
                                             mag_sigma=0.25, estimate_zp=False)
    assert isinstance(joint, CatalogMatchResult)
    assert joint.ref_indices.tolist() == [0, 2]
    assert joint.n_matched == 2
    assert np.all(joint.matched_mask)
    assert abs(joint.mag_diff[0] - 0.05) < 1e-9
    assert np.isfinite(joint.zp_scatter)


def test_automatic_zeropoint_estimation_and_outlier_rejection():
    """Instrumental magnitudes estimate ZP cleanly even with variables and blends."""
    rng = np.random.default_rng(7)
    n_true = 40
    ref_ra = rng.uniform(120.0, 120.4, n_true)
    ref_dec = rng.uniform(10.0, 10.4, n_true)
    ref_mag = rng.uniform(11.0, 16.0, n_true)

    # Inject a faint interloper 0.25" away from star 0 and star 1
    inter_ra = np.array([ref_ra[0] + 0.25 / 3600.0, ref_ra[1] - 0.25 / 3600.0])
    inter_dec = np.array([ref_dec[0], ref_dec[1]])
    inter_mag = np.array([18.9, 18.8])

    all_ref_ra = np.concatenate([ref_ra, inter_ra])
    all_ref_dec = np.concatenate([ref_dec, inter_dec])
    all_ref_mag = np.concatenate([ref_mag, inter_mag])

    true_zp = 24.35
    # Observed stars sit slightly closer to interlopers on indices 0 and 1
    obs_ra = ref_ra.copy()
    obs_dec = ref_dec.copy()
    obs_ra[0] += 0.18 / 3600.0
    obs_ra[1] -= 0.18 / 3600.0
    obs_ra[2:] += rng.normal(0.0, 0.1 / 3600.0, n_true - 2)
    obs_dec[2:] += rng.normal(0.0, 0.1 / 3600.0, n_true - 2)

    obs_mag = (ref_mag - true_zp) + rng.normal(0.0, 0.04, n_true)
    # Inject 2 strong variable stars shifted by +3.5 mag (exceeds max_mag_diff=1.5)
    obs_mag[5] += 3.5
    obs_mag[12] -= 3.5

    res = match_catalog_position_magnitude(obs_ra, obs_dec, all_ref_ra, all_ref_dec, obs_mag=obs_mag,
                                           ref_mag=all_ref_mag, limit_angle_arcsec=2.0, max_mag_diff=1.5,
                                           pos_sigma_arcsec=0.3, mag_sigma=0.25, estimate_zp=True)

    assert abs(res.zp_offset - true_zp) < 0.05
    assert res.zp_scatter < 0.12
    # Variable outliers at indices 5 and 12 must be rejected
    assert res.ref_indices[5] == -1
    assert res.ref_indices[12] == -1
    # Stars 0 and 1 must match true bright stars (0, 1), NOT interlopers (40, 41)
    assert res.ref_indices[0] == 0
    assert res.ref_indices[1] == 1
    # Remaining 36 normal stars all match exact original indices
    for idx in range(n_true):
        if idx in (5, 12):
            continue
        assert res.ref_indices[idx] == idx


def test_one_to_one_bipartite_assignment_vs_greedy():
    """Global linear_sum_assignment prevents collisions and resolves multi-node graphs."""
    # O0 is slightly closer to R1 than R0, while O1 ONLY has R1 inside search radius.
    # 1-to-1 must assign O0 -> R0 and O1 -> R1; non-1-to-1 assigns both to R1.
    ref_ra = np.array([10.0, 10.0 + 1.0 / 3600.0], dtype=np.float64)
    ref_dec = np.array([0.0, 0.0], dtype=np.float64)
    ref_mag = np.array([12.0, 12.1], dtype=np.float64)

    obs_ra = np.array([10.0 + 0.55 / 3600.0, 10.0 + 2.1 / 3600.0], dtype=np.float64)
    obs_dec = np.array([0.0, 0.0], dtype=np.float64)
    obs_mag = np.array([12.0, 12.1], dtype=np.float64)

    greedy = match_catalog_position_magnitude(obs_ra, obs_dec, ref_ra, ref_dec, obs_mag=obs_mag, ref_mag=ref_mag,
                                              limit_angle_arcsec=1.5, estimate_zp=False, one_to_one=False)
    assert greedy.ref_indices.tolist() == [1, 1]

    optimal = match_catalog_position_magnitude(obs_ra, obs_dec, ref_ra, ref_dec, obs_mag=obs_mag, ref_mag=ref_mag,
                                               limit_angle_arcsec=1.5, estimate_zp=False, one_to_one=True)
    assert optimal.ref_indices.tolist() == [0, 1]
    assert optimal.n_matched == 2

    # Two observed stars competing for a single reference star: only best wins under 1-to-1
    comp = match_catalog_position_magnitude(np.array([10.0 + 0.1 / 3600.0, 10.0 + 0.8 / 3600.0]), np.array([0.0, 0.0]),
                                            np.array([10.0]), np.array([0.0]), limit_angle_arcsec=2.0, one_to_one=True)
    assert comp.ref_indices.tolist() == [0, -1]


def test_nan_magnitudes_errors_and_edge_cases():
    """Handle NaN photometry/coordinates, empty inputs, photometric errors, and validation."""
    # Missing mag on one star falls back to position matching without raising
    res_nan = match_catalog_position_magnitude([10.0, 10.05, np.nan], [0.0, 0.0, 0.0],
                                               [10.0 + 0.2 / 3600.0, 10.05 + 0.2 / 3600.0], [0.0, 0.0],
                                               obs_mag=[12.0, np.nan, 14.0], ref_mag=[12.05, 13.0],
                                               limit_angle_arcsec=2.0, estimate_zp=False)
    assert res_nan.ref_indices.tolist() == [0, 1, -1]
    assert np.isfinite(res_nan.score[1])
    assert np.isnan(res_nan.mag_diff[1])

    # Empty obs or empty ref
    empty_obs = match_catalog_position_magnitude([], [], [10.0], [0.0])
    assert empty_obs.n_matched == 0 and len(empty_obs.ref_indices) == 0

    empty_ref = match_catalog_position_magnitude([10.0], [0.0], [], [], obs_mag=[12.0], ref_mag=[])
    assert empty_ref.n_matched == 0 and empty_ref.ref_indices.tolist() == [-1]

    # Photometric errors downweight noisy faint star residual properly
    # Ref 0 is equidistant with Ref 1 from Obs 0; Obs 0 mag=14.0 vs Ref 0 mag=13.4 (tight err=0.01)
    # vs Ref 1 mag=14.7 (large err=1.2). Larger error variance lowers quadratic penalty on Ref 1!
    err_res = match_catalog_position_magnitude([20.0], [0.0], [20.0 + 0.4 / 3600.0, 20.0 - 0.4 / 3600.0], [0.0, 0.0],
                                               obs_mag=[14.0], ref_mag=[13.4, 14.7], obs_mag_err=[0.05],
                                               ref_mag_err=[0.01, 1.2], limit_angle_arcsec=2.0, max_mag_diff=None,
                                               mag_sigma=0.05, estimate_zp=False)
    assert err_res.ref_indices[0] == 1

    with pytest.raises(ValueError, match='limit_angle_arcsec'):
        match_catalog_position_magnitude([1.0], [1.0], [1.0], [1.0], limit_angle_arcsec=0.0)
    with pytest.raises(ValueError, match='mag_sigma'):
        match_catalog_position_magnitude([1.0], [1.0], [1.0], [1.0], mag_sigma=-0.1)
    with pytest.raises(ValueError, match='obs_mag length'):
        match_catalog_position_magnitude([1.0], [1.0], [1.0], [1.0], obs_mag=[12.0, 13.0])


def test_match_sources_catalog_astropop_integration():
    """Verify full SourcesCatalog roundtrip, QFloat handling, null rows, and PM propagation."""
    from astropop.catalogs import SourcesCatalog
    from astropop.math import QFloat

    ref = SourcesCatalog(
        ids=['BRIGHT_A', 'FAINT_INTERLOPER', 'STAR_C', 'MOVING_D'], ra=[100.0, 100.0 + 0.30 / 3600.0, 100.1, 100.2],
        dec=[-20.0, -20.0, -20.0, -20.0], unit='deg', mag={
            'G': QFloat([11.0, 17.8, 12.5, 13.0], [0.02, 0.15, 0.03, 0.04], 'mag'),
            'R': QFloat([10.5, 17.0, 12.0, 12.4], [0.02, 0.15, 0.03, 0.04], 'mag'),
        }, pm_ra_cosdec=[0.0, 0.0, 0.0, 200.0] * u.mas / u.yr, pm_dec=[0.0, 0.0, 0.0, 0.0] * u.mas / u.yr,
        obstime=Time('J2000'))

    cosd = np.cos(np.deg2rad(-20.0))
    # Query at J2010: MOVING_D moved East by +2.0" over 10 yr at 200 mas/yr
    obs_ra = np.array([
        100.0 + 0.50 / (3600.0 * cosd),
        100.1,
        100.2 + 2.0 / (3600.0 * cosd),
        100.5,  # unmatched sky position
    ])
    obs_dec = np.array([-20.0, -20.0, -20.0, -20.0])
    # Instrumental magnitudes with ZP = +24.0 mag
    zp = 24.0
    obs_qmag = QFloat([11.0 - zp, 12.5 - zp, 13.0 - zp, 14.0 - zp], [0.03] * 4, 'mag')

    # Baseline position-only astropop match_objects swaps star 0 onto FAINT_INTERLOPER
    pos_matched = ref.match_objects(obs_ra[:1], obs_dec[:1], '2.5 arcsec', obstime=Time('J2010'))
    assert pos_matched.sources_id()[0] == 'FAINT_INTERLOPER'

    matched, details = match_sources_catalog(
        ref,
        obs_ra,
        obs_dec,
        2.5 * u.arcsec,
        mag=obs_qmag,
        band=None,  # Auto-selects 'G'
        obstime=Time('J2010'),
        max_mag_diff=1.5,
        pos_sigma_arcsec=0.4,
        mag_sigma=0.25,
        return_details=True)

    assert matched.sources_id().tolist() == ['BRIGHT_A', 'STAR_C', 'MOVING_D', '']
    assert abs(details.zp_offset - zp) < 0.05
    assert np.isnan(matched.ra()[3])
    assert np.isnan(matched.magnitude('G').nominal[3])
    # Input reference catalog must remain intact
    assert ref.sources_id().tolist() == ['BRIGHT_A', 'FAINT_INTERLOPER', 'STAR_C', 'MOVING_D']

    # Partial-NaN proper motions must still propagate finite rows without crashing
    ref_nan_pm = SourcesCatalog(ids=['STAR_C', 'MOVING_D'], ra=[100.1, 100.2], dec=[-20.0, -20.0], unit='deg',
                                mag={'G': QFloat([12.5, 13.0], [0.03, 0.04],
                                                 'mag')}, pm_ra_cosdec=[np.nan, 200.0] * u.mas / u.yr,
                                pm_dec=[np.nan, 0.0] * u.mas / u.yr, obstime=Time('J2000'))
    matched_nan_pm = match_sources_catalog(ref_nan_pm, [100.1, 100.2 + 2.0 / (3600.0 * cosd)], [-20.0, -20.0], 2.0,
                                           mag=[12.5, 13.0], obstime=Time('J2010'))
    assert matched_nan_pm.sources_id().tolist() == ['STAR_C', 'MOVING_D']

    # Ambiguous multi-band catalog without 'G' raises ValueError if band=None
    no_g = SourcesCatalog(ids=['X'], ra=[10.0], dec=[0.0], unit='deg', mag={
        'V': QFloat([12.0], [0.05], 'mag'),
        'R': QFloat([11.5], [0.05], 'mag')
    })
    with pytest.raises(ValueError, match='specify `band=`'):
        match_sources_catalog(no_g, [10.0], [0.0], Angle('1 arcsec'), mag=[12.0])

    # Empty reference SourcesCatalog returns all-null matched SourcesCatalog
    empty_cat = ref[np.array([], dtype=int)]
    empty_match = match_sources_catalog(empty_cat, [10.0, 20.0], [0.0, 1.0], 2.0)
    assert empty_match.sources_id().tolist() == ['', '']


@pytest.mark.parametrize('kwargs', [{
    'obs_mag': [[10.0, 11.0]]
}, {
    'obs_mag_err': [-1.0]
}, {
    'zp_offset': np.nan
}, {
    'missing_mag_penalty': np.inf
}, {
    'missing_mag_penalty': -1.0
}])
def test_catalog_validation_rejects_invalid_scores_and_shapes(kwargs):
    with pytest.raises(ValueError):
        match_catalog_position_magnitude([10.0], [20.0], [10.0], [20.0], **kwargs)


def test_catalog_masked_coordinates_retain_row_map():
    ra = np.ma.array([10.0, 20.0], mask=[True, False])
    result = match_catalog_position_magnitude(ra, [0, 0], [10, 20], [0, 0])
    np.testing.assert_array_equal(result.ref_indices, [-1, 1])


def test_empty_sources_catalog_preserves_photometric_query_schema():
    from astropop.catalogs import SourcesCatalog
    from astropop.math import QFloat
    from astropy.table import Table

    ref = SourcesCatalog(ids=['A'], ra=[10.0], dec=[20.0], unit='deg', mag={'G': QFloat([12.0], [0.1], 'mag')},
                         query_table=Table({
                             'name': ['star'],
                             'flag': [1]
                         }))
    empty = ref[np.empty(0, dtype=int)]
    matched = match_sources_catalog(empty, [10.0, 11.0], [20.0, 21.0], 1.0)
    assert matched.filters == ['G']
    assert np.all(np.isnan(matched.magnitude('G').nominal))
    assert matched.query_table.colnames == ['name', 'flag']
    assert len(matched.query_table) == 2
    np.testing.assert_array_equal(matched.query_table['flag'], [0, 0])


@pytest.mark.parametrize('options, message', [
    ({'obs_ra_deg': [0, 1]}, 'obs_ra'), ({'ref_dec_deg': []}, 'ref_ra'),
    ({'ref_dec_deg': [-91]}, 'Declination'), ({'pos_sigma_arcsec': 0}, 'pos_sigma'),
    ({'max_mag_diff': -1}, 'max_mag_diff')])
def test_invalid_match_parameters(options, message):
    args = dict(obs_ra_deg=[0], obs_dec_deg=[0], ref_ra_deg=[0], ref_dec_deg=[0])
    with pytest.raises(ValueError, match=message):
        match_catalog_position_magnitude(**(args | options))


def test_no_common_photometry():
    result = match_catalog_position_magnitude([0, 1], [0, 0], [0, 1], [0, 0],
                                              obs_mag=[10, np.nan], ref_mag=[np.nan, 11])
    assert result.zp_offset == 0 and result.n_matched == 2
    assert np.isnan(result.mag_diff).all()


def test_band_selection_and_empty_catalogs():
    from astropop.catalogs import SourcesCatalog
    from astropop.astrometry.core.catalogs import extract_nominal_magnitudes, query_astropop_catalog
    from astropop.astrometry.identification import identify_sources_catalog

    args = dict(ids=['a'], ra=[1], dec=[2], unit='deg')
    positions = SourcesCatalog(**args)
    with pytest.raises(TypeError, match='catalog must'):
        query_astropop_catalog((1., 2.), .1, catalog=1)
    assert extract_nominal_magnitudes(positions) is None
    with pytest.raises(ValueError, match='lacks photometry'):
        match_sources_catalog(positions, [1], [2], 1., mag=[10])
    phot = SourcesCatalog(**args, mag={'g': [10]})
    with pytest.raises(ValueError, match='not available'):
        match_sources_catalog(phot, [1], [2], 1., mag=[10], band='r')
    with pytest.raises(ValueError, match='uncertainties'):
        identify_sources_catalog(phot, [1], [2], mag=[10])
    assert len(match_sources_catalog(phot, [], [], 1.)) == 0
    _, details = match_sources_catalog(phot[:0], [1], [2], 1., mag=[10], return_details=True)
    assert details.ref_indices.tolist() == [-1]


def test_candidate_filters(monkeypatch):
    from astropop.astrometry.core import catalog_match

    # A broad spatial preselection must still enforce the angular cut.
    monkeypatch.setattr(catalog_match.RadiusKDTree, 'query_ball_point', lambda *a, **kw: [[0]])
    result = match_catalog_position_magnitude([1], [2], [1.1], [2])
    assert result.n_matched == 0
    edges = [(0, 0, 4., 1., 0.)]
    assert catalog_match._solve_bipartite_components(edges, unmatched_cost=4.) == {}
