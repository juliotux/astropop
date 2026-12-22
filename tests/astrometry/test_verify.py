"""Unit tests for astropop.astrometry.quadhash.verify (Bayesian log-odds verification)."""

from __future__ import annotations

import numpy as np
import pytest

from astropop.astrometry.quadhash.asterisms import HAS_C_EXT
from astropop.astrometry.quadhash.verify import BayesianVerifier


@pytest.mark.parametrize('use_c', [False, True])
@pytest.mark.parametrize(
    'bad',
    [np.ones(3),
     np.ones((3, 0)),
     np.ones((3, 1)),
     np.ones((3, 3)),
     np.array([[np.nan, 0]]),
     np.array([[0, np.inf]])])
def test_verification_rejects_malformed_arrays(use_c, bad):
    """Review 1: never reinterpret columns or read beyond native allocations."""
    good = np.array([[100.0, 100.0], [200.0, 200.0]])
    verifier = BayesianVerifier(use_c=use_c)
    for ref, fld in ((good, bad), (bad, good)):
        with pytest.raises(ValueError):
            verifier.score(ref, fld, 1e6)
        if HAS_C_EXT:
            from astropop.astrometry import _core

            with pytest.raises(ValueError):
                _core.verify_matches_c(ref, fld, 20.0, 1e6, 1.5, 0.25, 2)


@pytest.mark.parametrize('kwargs', [{
    'pixel_error': 0
}, {
    'pixel_error': np.nan
}, {
    'distractor_frac': 0
}, {
    'distractor_frac': 1
}, {
    'max_match_sigma': -1
}])
def test_invalid_verifier_parameters(kwargs):
    with pytest.raises(ValueError):
        BayesianVerifier(**kwargs)


def test_verifier_true_match_vs_random_false():
    rng = np.random.default_rng(101)
    ref = rng.uniform(50, 950, size=(40, 2))
    # Field observes 25 true stars with 0.6 px scatter + 10 distractors
    fld_true = ref[:25] + rng.normal(0.0, 0.6, size=(25, 2))
    fld_dist = rng.uniform(50, 950, size=(10, 2))
    fld = np.vstack([fld_true, fld_dist])

    v_py = BayesianVerifier(pixel_error=1.5, use_c=False)
    res_py = v_py.score(ref, fld, image_area=1e6)
    assert res_py.log_odds > 80.0
    assert res_py.n_matched >= 22

    # Unrelated random catalog yields negative log-odds
    rand_ref = rng.uniform(50, 950, size=(40, 2))
    bad = v_py.score(rand_ref, fld, image_area=1e6)
    assert bad.log_odds < 5.0

    if HAS_C_EXT:
        v_c = BayesianVerifier(pixel_error=1.5, use_c=True)
        res_c = v_c.score(ref, fld, image_area=1e6)
        np.testing.assert_allclose(res_c.log_odds, res_py.log_odds, rtol=1e-12)
        assert res_c.n_matched == res_py.n_matched
        assert res_c.n_distractors == res_py.n_distractors
        assert res_c.n_conflict == res_py.n_conflict
        np.testing.assert_array_equal(res_c.matched_field_idx, res_py.matched_field_idx)
        np.testing.assert_array_equal(res_c.matched_ref_idx, res_py.matched_ref_idx)


def test_verifier_handles_conflicts_and_empty():
    ref = np.array([[100.0, 100.0], [300.0, 300.0]])
    # Two field stars compete for the same ref star -> 1 matched, 1 conflict
    fld = np.array([[100.2, 100.1], [100.5, 99.8], [300.1, 299.9]])

    for use_c in [False, True] if HAS_C_EXT else [False]:
        v = BayesianVerifier(pixel_error=1.5, use_c=use_c)
        res = v.score(ref, fld, image_area=5e5)
        assert res.n_matched == 2
        assert res.n_conflict == 1

        empty_res = v.score(ref, np.empty((0, 2)), image_area=5e5)
        assert empty_res.n_matched == 0
        assert empty_res.log_odds == -np.inf


def test_invalid_verification_thresholds():
    with pytest.raises(ValueError, match='finite'):
        BayesianVerifier(log_odds_threshold=np.inf)
    with pytest.raises(ValueError, match='positive integer'):
        BayesianVerifier().score(np.eye(2), np.eye(2), 100., n_ref_in_field=0)
