"""Match point sources using their detector coordinates."""

from __future__ import annotations

import numpy as np
import pytest

from astropop.astrometry.matchers import PairHistogramMatcher, QuadHashMatcher, find_transform


def _make_point_pair(*, n_true: int = 35, n_outliers: int = 8, rot_deg: float = 32.0, scale: float = 1.08,
                     shift: tuple[float,
                                  float] = (42.5, -28.0), reflect: bool = False, noise: float = 0.25, seed: int = 1234):
    rng = np.random.default_rng(seed)
    src_true = rng.uniform(100, 900, size=(n_true, 2))
    th = np.radians(rot_deg)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    if reflect:
        rot = rot @ np.diag([1.0, -1.0])
    dst_true = (scale * (src_true @ rot.T) + np.asarray(shift) + rng.normal(0.0, noise, size=src_true.shape))

    # Shuffle order slightly and add distractors
    src_out = rng.uniform(50, 950, size=(n_outliers, 2))
    dst_out = rng.uniform(50, 950, size=(n_outliers, 2))
    src = np.vstack([src_true, src_out])
    dst = np.vstack([dst_true, dst_out])
    return src, dst


@pytest.mark.parametrize('method', ['quadhash', 'auto'])
@pytest.mark.parametrize('reflect', [False, True])
def test_find_transform_quad_and_auto(method, reflect):
    src, dst = _make_point_pair(rot_deg=-54.0, scale=1.15, shift=(110.0, -75.0), reflect=reflect, noise=0.25)
    res = find_transform(src, dst, method=method, allow_reflection=reflect, pixel_tol=3.0)
    assert res.n_matched >= 30
    assert res.rms_px < 0.8
    assert res.transform.parity == (-1 if reflect else 1)
    np.testing.assert_allclose(res.transform.scale, 1.15, rtol=0.01)


def test_find_transform_sparse_dimquads3_and_numpy_fallback():
    # Sparse 5-star field automatically uses 3-star Astrometry.net quads (dimquads=3)
    src_5, dst_5 = _make_point_pair(n_true=5, n_outliers=0, rot_deg=41.0, scale=1.12, shift=(25.0, -18.0), noise=0.15,
                                    seed=321)
    res_sparse = find_transform(src_5, dst_5, method='auto', pixel_tol=2.5)
    assert res_sparse.n_matched == 5
    assert res_sparse.rms_px < 0.5

    # Pure-NumPy fallback for dimquads=4 and dimquads=3
    src, dst = _make_point_pair(rot_deg=24.0, scale=0.92, shift=(-35.0, 60.0))
    res_q4 = find_transform(src, dst, method='quadhash', use_c=False)
    res_q3 = QuadHashMatcher(dimquads=3, use_c=False).match(src, dst)
    assert res_q4.n_matched >= 30
    assert res_q3.n_matched >= 30


def test_fft_pair_histogram_matcher_shift_and_small_rotation():
    src, dst = _make_point_pair(n_true=45, n_outliers=10, rot_deg=0.4, scale=1.0, shift=(68.3, -44.7), noise=0.2)
    res = find_transform(src, dst, method='fft', pixel_tol=6.0)
    assert res.method == 'fft'
    assert res.n_matched >= 25
    assert res.rms_px < 1.0


def test_subpixel_centroid_transform():
    stars = np.array([[70.3, 85.7], [165.4, 92.1], [110.8, 178.4], [190.2, 160.6], [82.5, 145.9], [145.1, 65.2],
                      [130.6, 125.3]])

    theta = np.radians(17.5)
    scale = 1.06
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    center = np.array([128.0, 128.0])
    # Define mapping src -> dst: dst = scale * R @ (src - c) + c + shift
    shift = np.array([14.2, -9.6])
    stars_dst = scale * ((stars - center) @ rot.T) + center + shift

    res = find_transform(stars, stars_dst, method='auto', pixel_tol=2.0)
    np.testing.assert_allclose(res.transform.apply(stars), stars_dst, rtol=0, atol=1e-10)


@pytest.mark.parametrize('method', ['quadhash', 'logpolar', 'fft', 'auto'])
def test_translation_family_is_enforced(method):
    """Review 9: all strategies obey the same requested model family."""
    src = np.random.default_rng(52).uniform(50, 974, (60, 2))
    th = np.radians(0.1)
    rotation = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    dst = src @ rotation.T + [3.0, -2.0]
    res = find_transform(src, dst, method=method, transform_type='translation', use_c=False)
    assert res.transform.kind == 'translation'
    np.testing.assert_array_equal(res.transform.matrix[:2, :2], np.eye(2))
    assert res.rms_px > 0.1


@pytest.mark.parametrize('method', ['quadhash', 'logpolar', 'fft', 'auto'])
def test_invalid_transform_family_fails_early(method):
    with pytest.raises(ValueError, match='transform_type'):
        find_transform(np.ones((8, 2)), np.ones((8, 2)), method=method, transform_type='similarty')


def test_large_extent_fft_matching():
    """Review 8: capped grids must increase spacing instead of clipping points."""
    rng = np.random.default_rng(52)
    rng.uniform(50, 974, (60, 2))
    src = rng.uniform(1000, 15000, (60, 2))
    dst = src + [80.0, -45.0]
    res = PairHistogramMatcher().match(src, dst)
    assert res.n_matched == len(src)
    np.testing.assert_allclose(res.transform.translation, [80, -45], atol=1e-7)
    assert res.rms_px < 1e-7
    # Force the smaller log-polar grid to cap as well.
    from astropop.astrometry.core.fft import fft_translation

    shift = fft_translation(src, dst, bin_size=2, max_bins=1024, smooth_sigma=1.25, highpass=True)
    np.testing.assert_allclose(shift, [80, -45], atol=6)


def test_auto_matching_does_not_hide_programming_errors(monkeypatch):
    from astropop.astrometry.matchers.quadhash_matcher import QuadHashMatcher

    def broken(*args, **kwargs):
        raise AttributeError('programming error')

    monkeypatch.setattr(QuadHashMatcher, 'match', broken)
    with pytest.raises(AttributeError, match='programming error'):
        find_transform(np.ones((8, 2)), np.ones((8, 2)), method='auto')


def test_affine_fit_uses_three_noncollinear_pairs():
    src = np.array([[10.0, 10.0], [100.0, 20.0], [40.0, 150.0]])
    dst = src @ np.array([[1.001, 0.001], [0.0, 0.999]]) + [3.0, -2.0]
    result = PairHistogramMatcher(min_matches=3, transform_type='affine').match(src, dst)
    assert result.transform.kind == 'affine'
    assert result.n_matched == 3
    np.testing.assert_allclose(result.transform.apply(src), dst, atol=1e-9)


def test_quadhash_matcher_c_vs_python_parity():
    """Verify score_quad_hypotheses_c matches pure-Python QuadHashMatcher across parity modes."""
    rng = np.random.default_rng(101)
    pts = rng.uniform(50, 950, size=(28, 2))
    th = np.radians(127.0)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    src = np.vstack([pts, rng.uniform(0, 1000, size=(8, 2))])
    dst = np.vstack([
        1.14 * (pts @ (rot @ np.diag([1.0, -1.0])).T) + [75.0, -35.0],
        rng.uniform(0, 1000, size=(8, 2))])

    res_py = QuadHashMatcher(max_control_points=36, allow_reflection=True, use_c=False).match(src, dst)
    res_c = QuadHashMatcher(max_control_points=36, allow_reflection=True, use_c=True).match(src, dst)

    assert res_c.n_matched == res_py.n_matched == 28
    assert abs(res_c.rms_px - res_py.rms_px) < 1e-9
    np.testing.assert_allclose(res_c.transform.matrix, res_py.transform.matrix, atol=1e-9)


def test_unusable_star_lists():
    tiny = np.zeros((5, 2))
    with pytest.raises(ValueError, match='Unknown matching'):
        find_transform(tiny, tiny, method='unknown')
    with pytest.raises(ValueError, match='dimquads'):
        QuadHashMatcher(dimquads=5)
    for matcher in (PairHistogramMatcher(), QuadHashMatcher()):
        with pytest.raises(ValueError, match='points'):
            matcher.match(tiny[:2], tiny)
    with pytest.raises(RuntimeError, match='No valid quads'):
        QuadHashMatcher().match(tiny, tiny)
    rng = np.random.default_rng(57)
    src, dst = rng.uniform(0, 900, (2, 8, 2))
    with pytest.raises(RuntimeError, match='consensus'):
        QuadHashMatcher(code_tol=1e-9).match(src, dst)
    with pytest.raises(RuntimeError, match='All matching strategies failed'):
        find_transform(src, dst, min_matches=8)


def test_coincident_quad_backbone(monkeypatch):
    from astropop.astrometry.matchers import quadhash_matcher

    # A repeated catalog row cannot define a scale. Reject this candidate
    # even if its code matches the other catalog exactly.
    def repeated(*args, **kwargs):
        return np.array([[0, 0, 2, 3]]), np.ones((1, 4))

    monkeypatch.setattr(quadhash_matcher, 'extract_quads', repeated)
    xy = np.arange(8.).reshape(4, 2)
    with pytest.raises(RuntimeError, match='only 0 consensus'):
        QuadHashMatcher(use_c=False).match(xy, xy)
