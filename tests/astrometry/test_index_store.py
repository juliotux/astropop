"""Resident payload limits, leases, immutable ownership and concurrent reuse."""

import gc
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from astropop.astrometry import QuadHashSolver
from astropop.astrometry.quadhash import CatalogIndex, IndexStore
from astropop.astrometry.core.kdtree import RadiusKDTree

from .test_index_astrometrynet import _write_test_fits_index


@pytest.fixture
def paths(tmp_path):
    rng = np.random.default_rng(33)
    xyz = rng.normal(size=(40, 3))
    xyz /= np.linalg.norm(xyz, axis=1)[:, None]
    index = CatalogIndex(xyz, np.arange(80).reshape(20, 4) % 40, rng.random((20, 4)))
    return [_write_test_fits_index(index, tmp_path / f'index-{i}.fits') for i in range(3)]


def test_repeated_solver_acquisition_does_not_decode_or_build(paths, monkeypatch):
    with IndexStore(10_000_000) as store:
        with QuadHashSolver.from_paths(paths, index_store=store) as first:
            initial = first.indexes[0]
            codes, stars = initial.code_tree, initial.star_tree
            expected = codes.query_ball_point(initial.codes[:3], 0.1)
        assert store.stats()['leases'] == 0
        with monkeypatch.context() as patch:
            patch.setattr(CatalogIndex, 'from_fits', lambda *a, **kw: pytest.fail('decoded a resident index'))
            patch.setattr(RadiusKDTree, '_build', lambda *a: pytest.fail('rebuilt a resident tree'))
            with QuadHashSolver(paths, index_store=store) as second:
                assert second.indexes[0] is initial
                assert second.indexes[0].code_tree is codes
                assert second.indexes[0].star_tree is stars
                assert (second.indexes[0].code_tree.query_ball_point(initial.codes[:3], 0.1) == expected)
        assert store.stats()['loads'] == 3
        assert store.stats()['hits'] == 3
        assert store.stats()['tree_builds'] == 2
        assert store.stats()['payload_bytes'] <= store.max_bytes
    assert store.stats()['payload_bytes'] == 0


def test_pooled_arrays_cannot_be_mutated_or_replaced(paths):
    with IndexStore(1_000_000) as store, store.acquire(paths[0]) as index:
        for name in ['codes', 'quads', 'stars_xyz']:
            array = getattr(index, name)
            with pytest.raises(ValueError):
                array.flat[0] = 1
            with pytest.raises(ValueError):
                array.setflags(write=True)
            with pytest.raises(AttributeError, match='immutable'):
                setattr(index, name, array.copy())
        with pytest.raises(AttributeError):
            index.tree_cache_dir = None
        assert not index.code_tree.data.flags.writeable
        before = store.stats()['payload_bytes']
        center, _ = index.bounding_cap
        with pytest.raises(ValueError):
            center[0] = 0.0
        with pytest.raises(ValueError):
            center.setflags(write=True)
        assert store.stats()['payload_bytes'] == before


def test_lru_evicts_only_unleased_entries(paths):
    with IndexStore(1_000_000, max_entries=2) as store:
        first = store.acquire(paths[0])
        with store.acquire(paths[1]):
            pass
        with store.acquire(paths[2]):
            pass
        assert store.stats()['evictions'] == 1
        # The oldest entry was leased and must survive eviction.
        with store.acquire(paths[0]) as again:
            assert again is first.index
        first.close()
        with store.acquire(paths[1]):
            pass
        assert store.stats()['loads'] == 4


def test_active_budget_and_oversized_inputs_fail_without_leaking(paths):
    with IndexStore(1) as tiny:
        with pytest.raises(MemoryError):
            tiny.acquire(paths[0])
        assert tiny.stats()['payload_bytes'] == 0
    with IndexStore(1_000_000, max_entries=1) as store:
        lease = store.acquire(paths[0])
        with pytest.raises(MemoryError):
            store.acquire(paths[1])
        assert store.stats()['leases'] == 1
        lease.close()
        with store.acquire(paths[1]):
            pass


def test_budget_reserves_lazy_tree_payload_before_build(paths):
    # Decode fits, but the remaining budget cannot admit the worst-case tree.
    with IndexStore(3000) as store, store.acquire(paths[0]) as index:
        before = store.stats()['payload_bytes']
        with pytest.raises(MemoryError):
            _ = index.code_tree
        assert index._code_tree is None
        assert store.stats()['payload_bytes'] == before


def test_gc_release_close_and_invalid_access(paths):
    store = IndexStore(1_000_000)
    solver = QuadHashSolver(paths, index_store=store)
    assert store.stats()['leases'] == 3
    del solver
    gc.collect()
    assert store.stats()['leases'] == 0
    lease = store.acquire(paths[0])
    store.close()
    # Closing a store prevents acquisition but existing leases remain valid.
    assert lease.index.code_tree.n == 20
    with pytest.raises(RuntimeError, match='closed'):
        store.acquire(paths[0])
    lease.close()
    lease.close()
    assert store.stats()['payload_bytes'] == 0
    with pytest.raises(RuntimeError, match='closed'):
        _ = lease.index


def test_source_version_changes_and_failed_loads(paths, monkeypatch):
    with IndexStore(1_000_000) as store:
        with store.acquire(paths[0]) as old:
            pass
        # Rewrite a valid source, changing ctime/mtime rather than trusting a path.
        paths[0].write_bytes(paths[0].read_bytes())
        with store.acquire(paths[0]) as new:
            assert new is not old
        assert store.stats()['loads'] == 2
        with monkeypatch.context() as patch:
            patch.setattr(CatalogIndex, 'from_fits', lambda *a, **kw:
                          (_ for _ in ()).throw(ValueError('decode failed')))
            with pytest.raises(ValueError, match='decode failed'):
                store.acquire(paths[1])
        assert store.stats()['leases'] == 0
        with store.acquire(paths[1]):
            pass


def test_concurrent_acquire_and_lazy_trees_build_once(paths, monkeypatch):
    with IndexStore(1_000_000) as store:
        barrier = threading.Barrier(8, timeout=10)
        build = store._tree

        def concurrent_tree(entry, kind):
            # All workers must see the unbuilt tree before any one of them
            # takes the store lock. The others must reuse the first result.
            barrier.wait()
            return build(entry, kind)

        monkeypatch.setattr(store, '_tree', concurrent_tree)

        def worker(_):
            barrier.wait()
            with store.acquire(paths[0]) as index:
                codes, stars = index.code_tree, index.star_tree
                return (id(index), id(codes), id(stars), codes.query_ball_point(index.codes[0], 0.0))

        with ThreadPoolExecutor(max_workers=8) as executor:
            results = list(executor.map(worker, range(8)))
        assert len({row[:3] for row in results}) == 1
        assert all(row[3] == [0] for row in results)
        assert store.stats()['loads'] == 1
        assert store.stats()['tree_builds'] == 2
        assert store.stats()['leases'] == 0


def test_filtered_directory_releases_discarded_leases(paths):
    with IndexStore(1_000_000) as store:
        with QuadHashSolver.from_directory(paths[0].parent, index_store=store) as solver:
            assert len(solver.indexes) == 3
        assert store.stats()['leases'] == 0
        solver.close()
        with pytest.raises(RuntimeError, match='closed'):
            solver.solve_field(np.zeros((8, 2)), (100, 100))


def test_actual_scipy_storage_fits_conservative_bound():
    rng = np.random.default_rng(5)
    for n in [0, 1, 30, 1000]:
        tree = RadiusKDTree(rng.random((n, 4)))
        added = (tree.node_bytes + tree._tree.indices.nbytes + tree._tree.mins.nbytes + tree._tree.maxes.nbytes)
        assert added <= tree.storage_bound(n, 4)


def test_closed_store_and_released_trees(paths, monkeypatch, tmp_path):
    with pytest.raises(ValueError, match='positive'):
        IndexStore(0)
    monkeypatch.setenv('ASTROPOP_ASTROMETRY_CACHE_DIR', str(tmp_path))
    with IndexStore(10_000_000) as store:
        with store.acquire(paths[0], cache=True) as idx:
            assert idx.tree_cache_dir == tmp_path / 'kdtrees'
        with pytest.raises(RuntimeError, match='lease open'):
            _ = idx.star_tree
    with pytest.raises(RuntimeError, match='no longer resident'):
        _ = idx.code_tree
    with pytest.raises(RuntimeError, match='closed'), store:
        pytest.fail('Closed store was reopened')


def test_index_changed_during_acquisition(paths, monkeypatch):
    from astropop.astrometry.quadhash import store

    version = iter([('before',), ('after',)])
    monkeypatch.setattr(store, '_source', lambda path: next(version))
    with IndexStore(10_000_000) as owner:
        with pytest.raises(RuntimeError, match='changed'):
            owner.acquire(paths[0])
        assert owner.stats()['entries'] == 0


@pytest.mark.parametrize('problem', ['schema', 'missing', 'layout', 'changed'])
def test_invalid_decoded_cache(paths, tmp_path, monkeypatch, problem):
    import hashlib
    import json
    from astropop.astrometry.quadhash import decoded_cache

    path = paths[0]
    idx = CatalogIndex.from_fits(path, cache=tmp_path)
    manifest_path = next(tmp_path.rglob('manifest.json'))
    manifest = json.loads(manifest_path.read_text())
    if problem == 'schema':
        manifest['schema'] = -1
    elif problem == 'missing':
        manifest['arrays']['codes'] = None
    elif problem == 'layout':
        file = manifest_path.with_name('codes.npy')
        np.save(file, np.asfortranarray(idx.codes))
        manifest['arrays']['codes']['sha256'] = hashlib.sha256(file.read_bytes()).hexdigest()
    else:
        version = iter([manifest['source'], []])
        monkeypatch.setattr(decoded_cache, 'source_identity', lambda p: next(version))
    manifest_path.write_text(json.dumps(manifest))
    assert decoded_cache.load(path, tmp_path, idx.metadata) is None


def test_cache_publication_failure(paths, tmp_path):
    from astropop.astrometry.quadhash import decoded_cache

    path = paths[0]
    idx = CatalogIndex.from_fits(path)
    decoded_cache.save(path, tmp_path, idx, [])
    assert not (tmp_path / 'decoded-v1').exists()
    # A file occupying the cache path must not prevent normal FITS reads.
    loaded = CatalogIndex.from_fits(path, cache=paths[1])
    np.testing.assert_array_equal(idx.codes, loaded.codes)
    assert decoded_cache.overlaps(path, tmp_path, np.ones(3), .1)


@pytest.mark.parametrize('center, radius', [([1., 0.], .1), ([1., 0., 0.], -1.), ([2., 0., 0.], .1)])
def test_invalid_cached_footprint_cannot_exclude_index(paths, tmp_path, center, radius):
    from astropop.astrometry.quadhash import decoded_cache

    path = paths[0]
    index = CatalogIndex.from_fits(path)
    index._bounding_cap = (np.array(center), radius)
    decoded_cache.save(path, tmp_path, index, decoded_cache.source_identity(path))
    assert decoded_cache.overlaps(path, tmp_path, np.array([-1., 0., 0.]), .01)
