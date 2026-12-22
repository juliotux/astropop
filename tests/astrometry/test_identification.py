"""Adversarial magnitude-aware catalog association tests, without network access."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from astropop.astrometry.identification import (calibrate_catalog_field, identify_catalog_sources,
                                                identify_sources_catalog)


def field(n=25):
    ra = 100 + np.arange(n) * 20 / 3600
    dec = np.zeros(n)
    mag = np.linspace(-9, -5, n)
    return dict(obs_ra_deg=ra + 0.03 / 3600, obs_dec_deg=dec, ref_ra_deg=ra, ref_dec_deg=dec, obs_mag=mag,
                ref_mag=mag + 23, obs_mag_err=np.full(n, 0.015), ref_mag_err=np.full(n, 0.01))


def test_auto_zero_point_and_magnitude_resolve_nearby_wrong_star():
    data = field()
    # One closer wrong star: same sky region, incompatible magnitude.
    data['ref_ra_deg'] = np.r_[data['ref_ra_deg'], data['obs_ra_deg'][0]]
    data['ref_dec_deg'] = np.r_[data['ref_dec_deg'], 0.0]
    data['ref_mag'] = np.r_[data['ref_mag'], 20.0]
    data['ref_mag_err'] = np.r_[data['ref_mag_err'], 0.01]
    result = identify_catalog_sources(**data)
    assert result.n_matched == 25
    assert_allclose(result.zero_point, 23)
    assert result.zero_point_error > 0
    assert result.seed_obs_indices.size == 24
    assert result.ref_indices.tolist() == list(range(25))
    assert (result.probability > 0.95).all()


def test_identical_candidates_are_ambiguous_and_never_forced():
    data = field(1)
    data.update(ref_ra_deg=np.repeat(data['ref_ra_deg'], 2), ref_dec_deg=np.zeros(2),
                ref_mag=np.repeat(data['ref_mag'], 2), ref_mag_err=np.full(2, 0.01))
    result = identify_catalog_sources(**data, zero_point=23)
    assert result.n_matched == 0
    assert result.status[0] == 'ambiguous'
    assert 0.45 < result.best_probability[0] < 0.5
    assert result.candidate_count[0] == 2


def test_no_match_hypothesis_rejects_single_bad_candidate():
    data = field(1)
    data['ref_mag'] += 2
    result = identify_catalog_sources(**data, zero_point=23)
    assert result.n_matched == 0
    assert result.no_match_probability[0] > 0.999
    assert result.status[0] == 'incompatible'


def test_conflicting_observations_do_not_duplicate_reference():
    data = field(1)
    for key in ('obs_ra_deg', 'obs_dec_deg', 'obs_mag', 'obs_mag_err'):
        data[key] = np.repeat(data[key], 2)
    data['obs_ra_deg'][1] += 0.6 / 3600
    result = identify_catalog_sources(**data, zero_point=23)
    assert result.n_matched == 1
    assert result.ref_indices.tolist() == [0, -1]
    assert result.status.tolist() == ['matched', 'conflict']


def test_unresolved_duplicate_detections_are_both_rejected():
    data = field(1)
    for key in ('obs_ra_deg', 'obs_dec_deg', 'obs_mag', 'obs_mag_err'):
        data[key] = np.repeat(data[key], 2)
    result = identify_catalog_sources(**data, zero_point=23)
    assert result.n_matched == 0
    assert result.status.tolist() == ['conflict', 'conflict']
    assert np.all(result.reference_probability < 0.5)


def test_uncertain_reference_normalization_does_not_reward_large_errors():
    data = field(1)
    data.update(ref_ra_deg=np.repeat(data['ref_ra_deg'], 2), ref_dec_deg=np.zeros(2),
                ref_mag=np.repeat(data['ref_mag'], 2), ref_mag_err=np.array([0.01, 5.0]))
    result = identify_catalog_sources(**data, zero_point=23)
    assert result.ref_indices[0] == 0


def test_ra_wrap_poles_missing_measurements_and_empty_catalog():
    data = field(6)
    data['obs_ra_deg'] = np.array([359.99999, 60, 80, 90, 20, np.nan])
    data['ref_ra_deg'] = np.array([0.00001, 60, 80, 90, 20, 30])
    data['obs_dec_deg'] = np.array([0, 89.9999, 0, 0, 0, 0])
    data['ref_dec_deg'] = data['obs_dec_deg'].copy()
    data['obs_mag'][2] = np.nan
    data['ref_mag_err'][3] = np.nan
    result = identify_catalog_sources(**data, zero_point=23)
    assert result.ref_indices.tolist() == [0, 1, -1, -1, 4, -1]
    for key in ('ref_ra_deg', 'ref_dec_deg', 'ref_mag', 'ref_mag_err'):
        data[key] = []
    assert identify_catalog_sources(**data, zero_point=23).n_matched == 0


def test_auto_fit_does_not_guess_offset_without_safe_seeds():
    with pytest.raises(ValueError, match='isolated'):
        identify_catalog_sources(**field(3))


def test_memory_guard_counts_before_materializing_pairs():
    with pytest.raises(ValueError, match='candidate pairs'):
        identify_catalog_sources(**field(10), zero_point=23, max_candidate_pairs=2)


def test_field_calibration_excludes_unmatched_and_quality_mask():
    data = field(25)
    data['obs_ra_deg'][-1] += 5 / 3600
    mask = np.arange(25) > 2
    result = calibrate_catalog_field(**data, calibration_options=dict(sample_mask=mask, bootstrap_samples=0))
    assert result.identification.n_matched == 24
    assert result.calibration.n_standards == 21
    assert result.calibration.inlier_mask.shape == (25,)
    assert not result.calibration.inlier_mask[-1]
    assert_allclose(result.calibration.zero_point, 23)


@pytest.mark.parametrize('kwargs', [
    dict(counterpart_prior=1),
    dict(min_probability=0.5),
    dict(background_density_arcsec2=0),
    dict(zero_point=np.nan),
    dict(obs_pos_err_arcsec=-1),
    dict(search_radius_arcsec=4000)])
def test_invalid_statistical_inputs(kwargs):
    with pytest.raises(ValueError):
        identify_catalog_sources(**field(), **kwargs)


def test_astropop_adapter_propagates_epoch_and_preserves_rows():
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astropy.time import Time

    from astropop.catalogs import SourcesCatalog
    from astropop.math import QFloat

    sky = SkyCoord(ra=[20, 21] * u.deg, dec=[0, 0] * u.deg, pm_ra_cosdec=[1000, 0] * u.mas / u.yr,
                   pm_dec=[0, 0] * u.mas / u.yr, obstime='J2000')
    cat = SourcesCatalog(sky, ids=['moving', 'fixed'], mag={'G': QFloat([15.0, 16.0], [0.01, 0.01], 'mag')})
    advanced = sky.apply_space_motion(new_obstime=Time('J2020'))
    matched, result = identify_sources_catalog(cat, advanced.ra.deg, advanced.dec.deg, mag=[-8,
                                                                                            -7], mag_err=[0.01, 0.01],
                                               band='G', obstime='J2020', zero_point=23, return_details=True)
    assert result.n_matched == 2
    assert list(matched.sources_id()) == ['moving', 'fixed']


def test_recovery_with_injected_background_and_variable_stars():
    rng = np.random.default_rng(284)
    data = field(100)
    data['obs_ra_deg'] += rng.normal(0, 0.08 / 3600, 100)
    data['obs_dec_deg'] += rng.normal(0, 0.08 / 3600, 100)
    data['obs_mag'] += rng.normal(0, 0.02, 100)
    data['obs_mag'][[3, 15, 27]] += [1.0, -1.5, 2.0]
    # Half the genuine stars have a close but inconsistent field interloper.
    data['ref_ra_deg'] = np.r_[data['ref_ra_deg'], data['obs_ra_deg'][:50]]
    data['ref_dec_deg'] = np.r_[data['ref_dec_deg'], data['obs_dec_deg'][:50]]
    data['ref_mag'] = np.r_[data['ref_mag'], data['ref_mag'][:50] + 2.5]
    data['ref_mag_err'] = np.r_[data['ref_mag_err'], np.full(50, 0.02)]
    result = identify_catalog_sources(**data)
    assert result.n_matched >= 94
    np.testing.assert_array_equal(result.ref_indices[result.matched_mask], np.flatnonzero(result.matched_mask))
    assert not result.matched_mask[[3, 15, 27]].any()
    assert abs(result.zero_point - 23) < 0.02


def test_background_density_changes_no_counterpart_evidence():
    data = field(1)
    low = identify_catalog_sources(**data, zero_point=23, background_density_arcsec2=0.001)
    high = identify_catalog_sources(**data, zero_point=23, background_density_arcsec2=1000)
    assert low.n_matched == 1
    assert high.n_matched == 0
    assert high.no_match_probability[0] > low.no_match_probability[0]


def test_adapter_respects_masked_observed_photometry():
    from astropy.coordinates import SkyCoord

    from astropop.catalogs import SourcesCatalog
    from astropop.math import QFloat

    cat = SourcesCatalog(SkyCoord([20, 21], [0, 0], unit='deg'), ids=['one', 'two'],
                         mag={'r': QFloat([15, 16], [0.01, 0.01], 'mag')})
    _, details = identify_sources_catalog(cat, [20, 21], [0, 0], band='r', mag=np.ma.array([-8, -7], mask=[False,
                                                                                                           True]),
                                          mag_err=[0.01, 0.01], zero_point=23, return_details=True)
    assert details.ref_indices.tolist() == [0, -1]
    assert details.status.tolist() == ['matched', 'invalid']


def test_shared_assignment_guard_fails_before_dense_allocation():
    from astropop.astrometry.core.catalog_match import _solve_bipartite_components

    # The permissive matcher can have large connected components even though the
    # strict bidirectional probability gates usually leave disconnected edges.
    edges = [(i, j, 1.0, 0.1, 0.01) for i in range(3) for j in range(3)]
    with pytest.raises(ValueError, match='too large'):
        _solve_bipartite_components(edges, max_component_cells=10)


def test_leave_one_out_offset_with_one_dominant_precision_star():
    data = field(6)
    data['obs_mag_err'][0] = data['ref_mag_err'][0] = 1e-12
    with np.errstate(divide='raise', invalid='raise'):
        result = identify_catalog_sources(**data)
    assert result.n_matched == 6
    assert np.isfinite(result.probability).all()
    assert_allclose(result.mag_residual, 0, atol=1e-12)


def test_density_at_reference_magnitude_matches_analytic_odds():
    data = field(1)
    data['obs_ra_deg'] = data['ref_ra_deg']
    result = identify_catalog_sources(**data, zero_point=23, background_mag_pdf=[0.4], background_density_arcsec2=2,
                                      counterpart_prior=0.5, search_radius_arcsec=0.3)
    v = 0.2**2 + 0.1**2 + 0.05**2
    spatial = 1 / (2 * np.pi * v * (1 - np.exp(-(0.3**2) / (2 * v))))
    photometric = 1 / np.sqrt(2 * np.pi * (0.015**2 + 0.01**2 + 0.05**2))
    odds = spatial * photometric / (2 * 0.4)
    assert_allclose(result.best_probability, odds / (1 + odds))
    assert_allclose(result.no_match_probability, 1 / (1 + odds))


def test_field_density_breaks_symmetric_tie_and_preserves_original_indices():
    data = field(1)
    data.update(ref_ra_deg=np.full(3, 100.0), ref_dec_deg=np.zeros(3), ref_mag=[np.nan, 13.96, 14.04],
                ref_mag_err=[0.01] * 3)
    uniform = identify_catalog_sources(**data, zero_point=23)
    assert uniform.status[0] == 'ambiguous'
    for pdf, expected in [([np.nan, 0.01, 0.5], 1), ([np.nan, 0.5, 0.01], 2)]:
        result = identify_catalog_sources(**data, zero_point=23, background_mag_pdf=pdf)
        assert result.ref_indices.tolist() == [expected]
        assert result.candidate_count.tolist() == [2]


@pytest.mark.parametrize('pdf', [[0], [-1], [np.inf], [np.nan], [1, 2]])
def test_invalid_field_density(pdf):
    with pytest.raises(ValueError, match='background_mag_pdf'):
        identify_catalog_sources(**field(1), zero_point=23, background_mag_pdf=pdf)


def test_uniform_density_equivalence_and_exclusive_options():
    data = field()
    old = identify_catalog_sources(**data, background_mag_width=8)
    new = identify_catalog_sources(**data, background_mag_pdf=np.full(25, 1 / 8))
    assert_allclose(old.probability, new.probability)
    with pytest.raises(ValueError, match='background_mag_pdf'):
        identify_catalog_sources(**data, background_mag_width=8, background_mag_pdf=np.ones(25))


def test_reverse_competition_includes_later_batch_and_empty_apertures():
    # Two detections share one reference across 65,536 intervening edges.
    data = field(1)
    data.update(obs_ra_deg=[100, 101, 102, 100], obs_dec_deg=np.zeros(4), obs_mag=np.full(4, -9.0),
                obs_mag_err=np.full(4, 0.015), ref_ra_deg=np.r_[100.0, np.full(65536, 101.0)],
                ref_dec_deg=np.zeros(65537), ref_mag=np.full(65537, 14.0), ref_mag_err=np.full(65537, 0.01))
    result = identify_catalog_sources(**data, zero_point=23)
    assert result.status.tolist() == ['conflict', 'ambiguous', 'no_candidates', 'conflict']
    assert result.n_matched == 0
    assert_allclose(result.reference_probability[[0, 3]], result.reference_probability[0])


@pytest.mark.parametrize('options, message', [
    ({'obs_ra_deg': [[1]]}, 'one-dimensional'), ({'obs_dec_deg': [91.]}, 'Declinations'),
    ({'ref_systematic_error': np.nan}, 'systematic'), ({'color_pivot': np.inf}, 'color'),
    ({'zero_point_error': 1.}, 'explicit')])
def test_invalid_identification_parameters(options, message):
    with pytest.raises(ValueError, match=message):
        identify_catalog_sources(**(field(1) | options))
