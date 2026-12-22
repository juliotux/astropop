"""Scientific parity, cache integrity, source invalidation and reduced copying."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from astropop.astrometry import QuadHashSolver
from astropop.astrometry.core.profiling import PerformanceProfile
from astropop.astrometry.quadhash import CatalogIndex
from astropop.astrometry.core import backend
from astropop.astrometry.core.geometry import radec_to_xyz
from astropop.astrometry.logpolar.matcher import LogPolarMatcher
from astropop.astrometry.quadhash import decoded_cache

from .test_index_astrometrynet import _write_test_fits_index


def make_index(path, ra=359.9, dec=0.0):
    stars = radec_to_xyz(np.array([ra, ra + 0.01, ra - 0.01, ra]), np.array([dec, dec + 0.01, dec - 0.01, dec]))
    index = CatalogIndex(stars, np.array([[0, 1, 2, 3]], dtype='i4'), np.array([[0.2, 0.3, 0.4, 0.5]]))
    return _write_test_fits_index(index, path)


def test_decoded_hit_skips_decode_and_preserves_ids(tmp_path, monkeypatch):
    path = make_index(tmp_path / 'index.fits')
    cache = tmp_path / 'cache'
    expected = CatalogIndex.from_fits(path)
    CatalogIndex.from_fits(path, cache=cache)
    import astropop.astrometry.quadhash.index as module

    monkeypatch.setattr(module, '_decode_fits_tables', lambda *a: pytest.fail('decoded a cache hit'))
    with PerformanceProfile() as profile:
        actual = CatalogIndex.from_fits(path, cache=cache)
    assert profile.report()['counters']['index.decoded_cache_hits'] == 1
    for name in ['stars_xyz', 'quads', 'codes']:
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))
        assert not getattr(actual, name).flags.writeable
    assert actual.query_codes(expected.codes, 0.01) == expected.query_codes(expected.codes, 0.01)


@pytest.mark.parametrize('corruption', ['truncate', 'checksum', 'shape', 'metadata'])
def test_unusable_sidecar_falls_back_to_exact_fits(tmp_path, corruption):
    path = make_index(tmp_path / 'index.fits')
    cache = tmp_path / 'cache'
    expected = CatalogIndex.from_fits(path, cache=cache)
    folder = next((cache / 'decoded-v1').iterdir())
    manifest = folder / 'manifest.json'
    if corruption == 'truncate':
        (folder / 'codes.npy').write_bytes(b'partial')
    elif corruption == 'checksum':
        p = folder / 'codes.npy'
        content = bytearray(p.read_bytes())
        content[-1] ^= 1
        p.write_bytes(content)
    elif corruption == 'shape':
        np.save(folder / 'codes.npy', np.zeros((2, 4)))
        value = json.loads(manifest.read_text())
        value['arrays']['codes']['sha256'] = decoded_cache._digest(folder / 'codes.npy')
        manifest.write_text(json.dumps(value))
    else:
        manifest.write_text('{')
    actual = CatalogIndex.from_fits(path, cache=cache)
    np.testing.assert_array_equal(actual.codes, expected.codes)


def test_source_change_invalidates_cache(tmp_path):
    path = make_index(tmp_path / 'index.fits')
    cache = tmp_path / 'cache'
    first = CatalogIndex.from_fits(path, cache=cache)
    stat = path.stat()
    # A one-nanosecond change can round back to the original time on NTFS.
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
    assert path.stat().st_mtime_ns != stat.st_mtime_ns
    second = CatalogIndex.from_fits(path, cache=cache)
    np.testing.assert_array_equal(first.stars_xyz, second.stars_xyz)
    assert len(list((cache / 'decoded-v1').glob('*'))) == 2


def test_uncached_directory_does_not_add_a_metadata_pass(tmp_path, monkeypatch):
    make_index(tmp_path / 'index-test.fits')
    import astropop.astrometry.quadhash.solver as module

    monkeypatch.setattr(module, 'read_index_metadata', lambda *args: pytest.fail('redundant metadata pass'))
    with QuadHashSolver.from_directory(tmp_path, center_hint_deg=(0, 0), radius_deg=1) as solver:
        assert len(solver.indexes) == 1


@pytest.mark.parametrize('big_endian', [False, True])
def test_decoded_cache_retains_permutations_and_magnitudes(tmp_path, monkeypatch, big_endian):
    from astropy.io import fits

    rng = np.random.default_rng(99)
    stars = rng.normal(size=(6, 3))
    stars /= np.linalg.norm(stars, axis=1)[:, None]
    index = CatalogIndex(stars, np.array([[0, 1, 2, 3], [1, 2, 4, 5], [0, 2, 3, 5]], dtype='i4'), rng.random((3, 4)),
                         magnitudes=np.array([10.0, 11.0, np.nan, 13.0, 14.0, 15.0]))
    path = _write_test_fits_index(index, tmp_path / 'index.fits')
    with fits.open(path, memmap=False) as source:
        hdus = fits.HDUList([h.copy() for h in source])
    for name, permutation in [('codes', [2, 0, 1]), ('stars', [3, 5, 1, 0, 2, 4])]:
        raw = np.asarray(permutation, dtype='<u4').view('u1').reshape(-1, 4)
        hdus.append(fits.BinTableHDU.from_columns([fits.Column(name='kdtree_perm_' + name, format='4B', array=raw)]))
    if big_endian:
        for hdu in hdus[1:]:
            name = str(hdu.header.get('TTYPE1', ''))
            if name.startswith('kdtree_header_'):
                hdu.header['ENDIAN'] = '01:02:03:04'
            dtype = ('<f8' if name.startswith('kdtree_range_') else '<u2' if name == 'kdtree_data_codes' else '<u4')
            if name == 'quads' or name.startswith(('kdtree_range_', 'kdtree_data_', 'kdtree_perm_')):
                raw = np.asarray(hdu.data.field(0)).copy()
                swapped = (np.frombuffer(raw.tobytes(), dtype=dtype).byteswap().view('u1').reshape(raw.shape))
                hdu.data.field(0)[:] = swapped
    hdus.writeto(path, overwrite=True)
    expected = CatalogIndex.from_fits(path)
    cache = tmp_path / 'cache'
    CatalogIndex.from_fits(path, cache=cache)
    import astropop.astrometry.quadhash.index as module

    monkeypatch.setattr(module, '_decode_fits_tables', lambda *a: pytest.fail('decoded a populated cache'))
    actual = CatalogIndex.from_fits(path, cache=cache)
    for name in ['stars_xyz', 'quads', 'codes', 'magnitudes']:
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))
    np.testing.assert_array_equal(actual.quads, index.quads[[2, 0, 1]])


@pytest.mark.parametrize('solver', [False, True])
def test_cached_coverage_rejects_before_loading_and_unknown_fails_open(tmp_path, monkeypatch, solver):
    directory = tmp_path / 'indexes'
    directory.mkdir()
    cache = tmp_path / 'cache'
    near = make_index(directory / 'index-near.fits')
    far = make_index(directory / 'index-far.fits', ra=180)
    for path in [near, far]:
        CatalogIndex.from_fits(path, cache=cache)
    original = CatalogIndex.from_fits.__func__
    loaded = []

    def record(cls, path, **kwargs):
        loaded.append(Path(path).name)
        return original(cls, path, **kwargs)

    monkeypatch.setattr(CatalogIndex, 'from_fits', classmethod(record))
    factory = QuadHashSolver if solver else CatalogIndex
    result = factory.from_directory(directory, cache=cache, center_hint_deg=(0, 0), radius_deg=1)
    assert loaded == ['index-near.fits']
    if solver:
        result.close()
    assert decoded_cache.overlaps(far, None, radec_to_xyz(0, 0), 0.01)
    assert decoded_cache.overlaps(far, cache, radec_to_xyz(0, 0), 0.01, allsky=True)


@pytest.mark.parametrize('ra,dec', [(359.99, 0), (0, 89.98), (180, -89.98)])
def test_coverage_cap_wrap_poles_and_tangent_admission(tmp_path, ra, dec):
    path = make_index(tmp_path / 'index.fits', ra, dec)
    cache = tmp_path / 'cache'
    index = CatalogIndex.from_fits(path, cache=cache)
    for star in index.stars_xyz:
        assert decoded_cache.overlaps(path, cache, star, 0)
    assert decoded_cache.overlaps(path, cache, radec_to_xyz(ra, dec), np.pi)
    folder = next((cache / 'decoded-v1').iterdir())
    p = folder / 'manifest.json'
    value = json.loads(p.read_text())
    value['cap_radius'] = 0
    p.write_text(json.dumps(value))
    # A modified summary checksum must admit, not silently discard the source.
    assert decoded_cache.overlaps(path, cache, radec_to_xyz(ra + 180, -dec), 0)


def test_pairwise_descriptors_are_exact_without_quadratic_coordinate_cube():
    rng = np.random.default_rng(73)
    points = rng.normal(size=(117, 2)) * 100
    points[4] = points[3]
    diff = points[None, :, :] - points[:, None, :]
    ii, jj = np.triu_indices(len(points), 1)
    dx, dy = diff[ii, jj, 0], diff[ii, jj, 1]
    distance = np.hypot(dx, dy)
    span = max(float(np.ptp(points[:, 0])), float(np.ptp(points[:, 1])), 10.0)
    keep = distance > max(4.0, 0.015 * span)
    expected = (np.log(distance[keep]), np.arctan2(dy[keep], dx[keep]) % np.pi)
    actual = LogPolarMatcher._pairwise_log_polar(points)
    for a, b in zip(expected, actual, strict=True):
        np.testing.assert_array_equal(a, b)


def test_logpolar_count_histogram_retains_exact_smoothing():
    matcher = LogPolarMatcher()
    rng = np.random.default_rng(74)
    radii = rng.uniform(-2, 7, 13131)
    angles = rng.uniform(-5, 10, 13131)
    dr = 0.1
    dt = np.pi / matcher.n_theta_bins
    grid = np.zeros((matcher.n_r_bins, matcher.n_theta_bins))
    ri = np.clip(np.floor((radii + 2) / dr).astype(int), 0, matcher.n_r_bins - 1)
    ti = np.floor((angles % np.pi) / dt).astype(int) % matcher.n_theta_bins
    np.add.at(grid, (ri, ti), 1.0)
    expected = gaussian_filter(grid, 1.5, mode=('constant', 'wrap')) - gaussian_filter(
        grid, 6.0, mode=('constant', 'wrap'))
    np.testing.assert_array_equal(matcher._build_log_polar_dog_hist(radii, angles, -2, dr, dt), expected)


@pytest.mark.parametrize('rows',
                         [[], [[], []], [[2, 1, 1], [], [0]], [[np.int64(7), np.int32(2)]],
                          [np.array([3, 1], dtype='>i4'), np.array([], dtype='i4')]])
def test_native_pack_preserves_order_duplicates_empty_rows_and_endian(rows):
    actual = backend.flatten_hit_pairs(rows, start_offset=9)
    expected = np.asarray([(9 + i, int(j)) for i, row in enumerate(rows) for j in row], dtype='i4').reshape(-1, 2)
    np.testing.assert_array_equal(actual, expected)
    assert actual.flags.c_contiguous


def test_native_pack_snapshots_rows_during_user_conversion():
    row = []

    class Mutator:

        def __int__(self):
            row.extend([4] * 100)
            return 3

    row.append(Mutator())
    np.testing.assert_array_equal(backend.flatten_hit_pairs([row]), [[0, 3]])


def test_native_pack_errors_and_recovery():
    for rows, offset in [([[2**40]], 0), ([[1]], 2**40), ([[object()]], 0)]:
        with pytest.raises((TypeError, OverflowError)):
            backend.flatten_hit_pairs(rows, offset)
    np.testing.assert_array_equal(backend.flatten_hit_pairs([[2]]), [[0, 2]])
