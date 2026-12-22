"""Tuned SciPy radius, ownership, cache and nearest-neighbor regressions."""

import gc
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from astropop.astrometry import QuadHashSolver
from astropop.astrometry.quadhash import CatalogIndex
from astropop.astrometry.core import backend
from astropop.astrometry.core.kdtree import RadiusKDTree, load_radius_tree


@pytest.mark.parametrize('dims', [2, 3, 4])
def test_exact_radius_semantics(dims):
    rng = np.random.default_rng(42)
    data = np.vstack([np.zeros((100, dims)), np.eye(dims), -np.eye(dims), rng.normal(size=(300, dims))])
    queries = np.vstack([np.zeros(dims), np.eye(dims), rng.normal(size=(20, dims))])
    for points, q in [(data, queries), (data[:, ::-1], queries[:, ::-1]), (data.astype('>f8'), queries.astype('>f8')),
                      (np.empty((0, dims)), queries)]:
        tree = RadiusKDTree(points)
        for radius in [0.0, np.nextafter(1.0, 0.0), 1.0, np.nextafter(1.0, np.inf), 2.0]:
            expected = [np.flatnonzero(np.sum((points - row)**2, axis=1) <= radius**2).tolist() for row in q]
            for workers in [1, 2, -1]:
                assert tree.query_ball_point(q, radius, workers=workers) == expected
                assert tree.query_ball_point(q, radius, workers=workers,
                                             return_length=True).tolist() == [len(row) for row in expected]
            assert tree.query_ball_point(q[0], radius) == expected[0]
            assert tree.query_ball_point(q[0], radius, return_length=True) == len(expected[0])
        assert tree.query_ball_point(np.empty((0, dims)), 0.0) == []
        assert tree.query_ball_point(np.empty((0, dims)), 0.0, return_length=True).shape == (0,)


def test_invalid_inputs():
    for data in [np.zeros(3), np.zeros((2, 1)), np.zeros((2, 5)), [[0.0, np.nan]], [[0.0, np.inf]]]:
        with pytest.raises(ValueError):
            RadiusKDTree(data)
    for kwargs in [{'leafsize': 0}]:
        with pytest.raises(ValueError):
            RadiusKDTree(np.zeros((1, 2)), **kwargs)
    tree = RadiusKDTree(np.zeros((3, 2)))
    for q in [[], [0], [[0.0, np.nan]], np.zeros((1, 1, 2))]:
        with pytest.raises(ValueError):
            tree.query_ball_point(q, 1.0)
    for r in [-1.0, np.nan, np.inf]:
        with pytest.raises(ValueError):
            tree.query_ball_point([0.0, 0.0], r)
    for workers in [0, -2]:
        with pytest.raises(ValueError):
            tree.query_ball_point([0.0, 0.0], 1.0, workers=workers)


def test_scipy_is_the_only_tree_backend(monkeypatch):
    monkeypatch.setattr(backend, 'HAS_C_EXT', False)
    tree = RadiusKDTree(np.zeros((1, 2)))
    assert tree.backend == 'scipy'
    assert tree.query_ball_point([0, 0], 0) == [0]


@pytest.mark.parametrize('dims', [2, 3, 4])
def test_nearest_matches_brute_force(dims):
    rng = np.random.default_rng(921)
    points = rng.normal(size=(193, dims))
    queries = rng.normal(size=(71, dims))
    squared = np.sum((queries[:, None] - points[None])**2, axis=2)
    expected_ids = np.argmin(squared, axis=1)
    expected_dist = np.sqrt(squared[np.arange(len(queries)), expected_ids])
    for data, q in [(points, queries), (points[:, ::-1], queries[:, ::-1]),
                    (points.astype('>f8'), queries.astype('>f8'))]:
        tree = RadiusKDTree(data)
        for bound in [0.0, 0.2, 1.0, np.inf]:
            keep = expected_dist < bound
            for workers in [1, 2, -1]:
                distance, ids = tree.query(q, distance_upper_bound=bound, workers=workers)
                np.testing.assert_array_equal(ids, np.where(keep, expected_ids, tree.n))
                np.testing.assert_allclose(distance, np.where(keep, expected_dist, np.inf), rtol=1e-14)
            scalar = tree.query(q[0], distance_upper_bound=bound)
            assert scalar[1] == ids[0]
            assert scalar[0] == distance[0]
        assert tree.query(np.empty((0, dims)))[0].shape == (0,)
        distance, ids = RadiusKDTree(np.empty((0, dims))).query(q)
        assert np.isinf(distance).all()
        assert (ids == 0).all()


def test_nearest_ties_bounds_and_concurrent_queries():
    # Duplicates span many leaves: all equal distances must pick the lowest ID.
    data = np.tile([[1.0, 0.0], [-1.0, 0.0]], (100, 1))
    tree = RadiusKDTree(data, leafsize=2)
    assert tree.query([0.0, 0.0]) == (1.0, 0)
    assert tree.query([1.0, 0.0]) == (0.0, 0)
    assert tree.query([0.0, 0.0], distance_upper_bound=1.0) == (np.inf, len(data))
    assert tree.query([0.0, 0.0], distance_upper_bound=np.nextafter(1.0, np.inf)) == (1.0, 0)
    assert tree.query([1.0, 0.0], distance_upper_bound=0.0) == (np.inf, len(data))
    with ThreadPoolExecutor(max_workers=4) as executor:
        for value in executor.map(lambda _: tree.query([[0.0, 0.0]], workers=2), range(20)):
            assert value[0].tolist() == [1.0]
            assert value[1].tolist() == [0]


def test_query_pairs_matches_brute_force():
    data = np.random.default_rng(33).normal(size=(1100, 2))
    data[1] = data[0]
    tree = RadiusKDTree(data)
    for radius in [0.0, 0.1]:
        squared = np.sum((data[:, None] - data[None])**2, axis=2)
        i, j = np.nonzero(np.triu(squared <= radius**2, k=1))
        assert tree.query_pairs(radius) == set(zip(i.tolist(), j.tolist()))
    assert RadiusKDTree(np.empty((0, 2))).query_pairs(1.0) == set()


def test_invalid_nearest_and_pair_queries():
    tree = RadiusKDTree(np.zeros((3, 2)))
    for q in [[], [0], [[0.0, np.nan]], np.zeros((1, 1, 2))]:
        with pytest.raises(ValueError):
            tree.query(q)
    for k in [0, 2]:
        with pytest.raises(ValueError):
            tree.query([0.0, 0.0], k=k)
    for bound in [-1.0, np.nan]:
        with pytest.raises(ValueError):
            tree.query([0.0, 0.0], distance_upper_bound=bound)
    for workers in [0, -2]:
        with pytest.raises(ValueError):
            tree.query([0.0, 0.0], workers=workers)
    for radius in [-1.0, np.nan, np.inf]:
        with pytest.raises(ValueError):
            tree.query_pairs(radius)


def test_tree_retains_coordinates():
    data = np.zeros((100, 4))
    owner = weakref.ref(data)
    tree = RadiusKDTree(data)
    del data
    gc.collect()
    assert owner() is not None
    assert tree.query_ball_point(np.zeros(4), 0) == list(range(100))
    del tree
    gc.collect()
    assert owner() is None


def test_disk_cache_reuses_nodes_without_building(tmp_path, monkeypatch):
    source = tmp_path / 'index.fits'
    source.touch()
    data = np.random.default_rng(2).normal(size=(200, 4))
    cache = tmp_path / 'cache'
    first = load_radius_tree(data, 'codes', source, cache)
    assert len(list(cache.glob('*.kdt'))) == 1
    # SciPy construction must not run on a cache hit.
    with monkeypatch.context() as patch:
        patch.setattr(RadiusKDTree, '_build', lambda self: pytest.fail('cache hit rebuilt tree'))
        second = load_radius_tree(data, 'codes', source, cache)
    assert second.query_ball_point(data[:10], 1.0) == first.query_ball_point(data[:10], 1.0)
    assert np.shares_memory(second.data, data)
    assert second.cache_reused


def test_cache_invalidates_changed_data_and_source(tmp_path):
    source = tmp_path / 'index.fits'
    source.touch()
    cache = tmp_path / 'cache'
    a = np.zeros((10, 3))
    load_radius_tree(a, 'stars', source, cache)
    b = np.ones_like(a)
    changed = load_radius_tree(b, 'stars', source, cache)
    assert changed.query_ball_point([0.0, 0.0, 0.0], 0.0) == []
    assert changed.query_ball_point([1.0, 1.0, 1.0], 0.0) == list(range(10))
    source.write_bytes(b'new content')
    load_radius_tree(b, 'stars', source, cache)
    assert len(list(cache.glob('*.kdt'))) == 2


def test_corrupt_or_unwritable_cache_rebuilds(tmp_path):
    source = tmp_path / 'index.fits'
    source.touch()
    data = np.zeros((10, 2))
    cache = tmp_path / 'cache'
    load_radius_tree(data, 'codes', source, cache)
    path = next(cache.glob('*.kdt'))
    path.write_bytes(b'truncated tree')
    assert load_radius_tree(data, 'codes', source, cache).query_ball_point([0.0, 0.0], 0.0) == list(range(10))
    # Damage one node byte without changing the file length.
    payload = bytearray(path.read_bytes())
    payload[-33] ^= 1
    path.write_bytes(payload)
    assert load_radius_tree(data, 'codes', source, cache).query_ball_point([0.0, 0.0], 0.0) == list(range(10))
    blocked = tmp_path / 'blocked'
    blocked.touch()
    assert load_radius_tree(data, 'codes', source, blocked).n == 10
    assert (load_radius_tree(np.empty((0, 3)), 'empty', source, cache).query_ball_point([0.0, 0.0, 0.0], 0.0) == [])
    assert not list(cache.glob('*.tmp'))


def test_solver_cache_forwarding(tmp_path, monkeypatch):
    from .test_index_astrometrynet import _write_test_fits_index

    index = CatalogIndex(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
                         np.array([[0, 1, 2]], dtype=np.int32), np.array([[0.0, 0.0]]), dimquads=3)
    path = _write_test_fits_index(index, tmp_path / 'index-test.fits')
    for solver in [
            QuadHashSolver.from_paths([path], cache=tmp_path / 'trees'),
            QuadHashSolver.from_directory(tmp_path, cache=tmp_path / 'trees')]:
        assert solver.indexes[0].tree_cache_dir == tmp_path / 'trees'
        assert solver.indexes[0].code_tree.query_ball_point([0.0, 0.0], 0.0) == [0]


def test_tree_cache_missing_source_and_cleanup_failure(tmp_path, monkeypatch):
    from pathlib import Path

    data = np.eye(3)
    source = tmp_path / 'catalog'
    tree = load_radius_tree(data, 'stars', source, tmp_path)
    np.testing.assert_allclose(tree.query(data)[0], 0)
    source.touch()

    def denied(*args, **kwargs):
        raise PermissionError

    with monkeypatch.context() as patch:
        patch.setattr(Path, 'unlink', denied)
        built = load_radius_tree(data, 'stars', source, tmp_path)
    np.testing.assert_allclose(built.query(data)[0], 0)


def test_numpy_hit_offsets(monkeypatch):
    monkeypatch.setattr(backend, 'HAS_C_EXT', False)
    assert backend.flatten_hit_pairs([[], []]).shape == (0, 2)
    np.testing.assert_array_equal(backend.flatten_hit_pairs([[4, 9], [], [3]], 7), [[7, 4], [7, 9], [9, 3]])


@pytest.mark.skipif(not backend.HAS_C_EXT, reason='Requires native scoring')
def test_empty_hypothesis_batches():
    xy, quads = np.eye(4, 2), np.arange(4, dtype=np.int32)[None]
    common = dict(hits=[[]], allow_reflection=True, use_c=True, py_fallback=lambda: pytest.fail('Unexpected fallback'))
    assert backend.score_quad_hypotheses_dispatch(src=xy, dst=xy, q_idx=quads, d_quads=quads, scale_bounds=(.9, 1.1),
                                                  pixel_tol=1., min_matches=4, **common) == (True, None)
    assert backend.evaluate_astrometry_hypotheses_dispatch(
        pts_quad=xy, pts_all=xy, q_indices=quads, stars_xyz=np.eye(4, 3), r_quads=quads, ny=20, nx=20, crpix0=(10, 10),
        s_lo_rad=1e-6, s_hi_rad=1e-5, pixel_error=1., distractor_frac=.1, max_match_sigma=3., log_odds_threshold=5.,
        max_ref_verify=100, hint_xyz=None, cos_hint=-1., magnitudes=None, min_req_matches=4, **common) == (True, None)
