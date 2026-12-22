"""Unit tests for astropop.astrometry.quadhash.index (reader, builder, writer, real FITS)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astropop.astrometry.core.geometry import gnomonic_deproject, gnomonic_project, radec_to_xyz, xyz_to_radec
from astropop.astrometry.quadhash import (HAS_C_EXT, AstrometryNetIndex, IndexMetadata, build_index, compute_quad_code,
                                          read_index_metadata)


def _write_test_fits_index(index: AstrometryNetIndex, path: Path) -> Path:
    """Write synthetic Astrometry.net FITS HDUs for FITS reader round-trip tests."""
    meta = index.metadata or IndexMetadata(
        index_id=0, healpix=-1, nside=1, allsky=False, n_quads=index.n_quads, n_stars=index.n_stars,
        dimquads=index.dimquads, scale_l_rad=index.scale_l_rad, scale_u_rad=index.scale_u_rad, circle=True, path=None)

    def _raw_hdu(name: str, raw: bytes, row_bytes: int, n_rows: int) -> fits.BinTableHDU:
        arr = np.frombuffer(raw, dtype=np.uint8, count=n_rows * row_bytes).reshape(n_rows, row_bytes)
        return fits.BinTableHDU.from_columns([fits.Column(name=name, format=f'{row_bytes}B', array=arr)])

    def _kdt_hdus(data: np.ndarray, name: str, an_file: str, dtype: str, max_int: float,
                  extra: dict[str, object] | None = None) -> list[fits.BinTableHDU]:
        n_rows, ndim = data.shape
        v_min = data.min(axis=0) if n_rows else np.zeros(ndim)
        span = float(np.max(data.max(axis=0) - v_min)) if n_rows else 0.0
        invscale = max_int / max(span, 1e-12)
        quant = (np.clip(np.round((data - v_min) * invscale), 0, max_int).astype(dtype) if n_rows else np.empty(
            (0, ndim), dtype=dtype))
        v_range = np.concatenate([v_min, v_min + max_int / invscale, [invscale]]).astype('<f8')
        hdr = fits.BinTableHDU.from_columns(
            [fits.Column(name=f'kdtree_header_{name}', format='0A', array=np.empty(0, dtype='S1'))])
        hdr.header.update({
            'AN_FILE': an_file,
            'ENDIAN': '04:03:02:01',
            'HEALPIX': meta.healpix,
            'HPNSIDE': meta.nside,
            'ALLSKY': bool(meta.allsky),
            'KDT_NAME': name,
            'KDT_NDAT': n_rows,
            'KDT_NDIM': ndim,
            'KDT_DATA': 'u16' if dtype == '<u2' else 'u32',
            **(extra or {})})
        item = 2 if dtype == '<u2' else 4
        return [
            hdr,
            _raw_hdu(f'kdtree_range_{name}', v_range.tobytes(), 8, len(v_range)),
            _raw_hdu(f'kdtree_data_{name}', quant.tobytes(), item * ndim, n_rows)]

    phdu = fits.PrimaryHDU()
    phdu.header.update({
        'INDEXID': meta.index_id,
        'HEALPIX': meta.healpix,
        'HPNSIDE': meta.nside,
        'ALLSKY': bool(meta.allsky),
        'NQUADS': len(index.quads),
        'NSTARS': len(index.stars_xyz),
        'DIMQUADS': meta.dimquads,
        'SCALE_U': meta.scale_u_rad,
        'SCALE_L': meta.scale_l_rad})
    hdus = [
        phdu,
        _raw_hdu('quads',
                 index.quads.astype('<u4').tobytes(), 4 * meta.dimquads, len(index.quads)),
        *_kdt_hdus(index.codes, 'codes', 'CKDT', '<u2', 65535.0, {'CIRCLE': bool(meta.circle)}),
        *_kdt_hdus(index.stars_xyz, 'stars', 'SKDT', '<u4', 4294967295.0)]
    if index.magnitudes is not None:
        mag_hdu = fits.BinTableHDU.from_columns(
            [fits.Column(name='MAG', format='1E', array=index.magnitudes.astype(np.float32))])
        mag_hdu.header['AN_FILE'] = 'TAGALONG'
        hdus.append(mag_hdu)
    fits.HDUList(hdus).writeto(path, overwrite=True)
    return path


REAL_4119 = (Path(os.environ.get('ASTROPOP_ASTROMETRY_INDEX_DIR',
                                 Path(__file__).parent / 'data' / 'indexes')) / 'index-4119.fits')
REAL_4207 = (Path(os.environ.get('ASTROPOP_ASTROMETRY_INDEX_DIR',
                                 Path(__file__).parent / 'data' / 'indexes')) / 'index-4207-00.fits')


@pytest.mark.parametrize('dimquads', [3, 4])
def test_build_index_and_fits_roundtrip(tmp_path, dimquads):
    rng = np.random.default_rng(12 + dimquads)
    # Generate 90 stars inside a ~1.5 deg field near RA=50, Dec=-60
    ra = 50.0 + rng.uniform(-0.75, 0.75, size=90) / np.cos(np.radians(-60.0))
    dec = -60.0 + rng.uniform(-0.75, 0.75, size=90)
    mags = np.linspace(8.0, 14.0, 90)

    idx = build_index(ra, dec, scale_l_arcmin=8.0, scale_u_arcmin=30.0, magnitudes=mags, dimquads=dimquads,
                      max_quads_per_star=6, index_id=8801)
    assert idx.metadata.n_stars == 90
    assert idx.metadata.dimquads == dimquads
    assert idx.metadata.n_quads > 20
    assert idx.codes.shape == (idx.metadata.n_quads, 2 if dimquads == 3 else 4)

    # Check cone search & scale compatibility
    c_xyz = radec_to_xyz(50.0, -60.0)
    s_ids, _s_xyz = idx.cone_search(c_xyz, np.radians(0.5))
    assert len(s_ids) > 10
    assert idx.scale_compatible(np.radians(0.05), np.radians(1.0))

    # Serialize and reload via AstrometryNetIndex.from_fits
    fits_path = tmp_path / f'test_idx_{dimquads}.fits'
    _write_test_fits_index(idx, fits_path)
    loaded = AstrometryNetIndex.from_fits(fits_path)

    assert loaded.metadata.index_id == 8801
    assert loaded.metadata.dimquads == dimquads
    assert loaded.metadata.n_quads == idx.metadata.n_quads
    assert loaded.metadata.n_stars == idx.metadata.n_stars
    np.testing.assert_array_equal(loaded.quads, idx.quads)
    np.testing.assert_allclose(loaded.stars_xyz, idx.stars_xyz, atol=1e-8)
    # Quantized u16 codes have LSB ~ 1.5 / 65535 ~= 2.3e-5
    np.testing.assert_allclose(loaded.codes, idx.codes, atol=5e-5)
    assert loaded.magnitudes is not None
    np.testing.assert_allclose(loaded.magnitudes, mags, atol=1e-5)


@pytest.mark.skipif(not REAL_4119.exists(), reason='index-4119.fits not present in ASTROPOP_ASTROMETRY_INDEX_DIR')
def test_read_real_index_4119():
    idx = AstrometryNetIndex.from_fits(REAL_4119)
    assert idx.metadata.index_id == 4119
    assert idx.metadata.dimquads == 3
    assert idx.metadata.allsky is True
    assert idx.metadata.n_quads == 1728
    assert idx.metadata.n_stars == 1080
    assert idx.magnitudes is not None
    np.testing.assert_allclose(np.linalg.norm(idx.stars_xyz, axis=1), 1.0, atol=1e-7)

    # Verify stored quad hash codes match gnomonic tangent projection within 1 u16 LSB
    rng = np.random.default_rng(0)
    sample = rng.choice(idx.metadata.n_quads, size=40, replace=False)
    for qi in sample:
        ia, ib, ic = idx.quads[qi]
        a, b, c = idx.stars_xyz[ia], idx.stars_xyz[ib], idx.stars_xyz[ic]
        mid = (a + b) / np.linalg.norm(a + b)
        proj = gnomonic_project(np.vstack([a, b, c]), mid)
        recomp, _ = compute_quad_code(proj[0], proj[1], proj[2], canonicalize=False)
        np.testing.assert_allclose(recomp, idx.codes[qi], atol=3e-5)


@pytest.mark.skipif(not REAL_4207.exists(), reason='index-4207-00.fits not present in ASTROPOP_ASTROMETRY_INDEX_DIR')
def test_read_real_index_4207():
    idx = AstrometryNetIndex.from_fits(REAL_4207)
    assert idx.metadata.index_id == 4207
    assert idx.metadata.dimquads == 4
    assert idx.metadata.healpix == 0
    assert idx.metadata.n_quads == 389376
    assert idx.metadata.n_stars == 243360
    assert idx.magnitudes is not None

    # Verify random 4-star quad hash codes match gnomonic tangent projection
    rng = np.random.default_rng(1)
    sample = rng.choice(idx.metadata.n_quads, size=40, replace=False)
    for qi in sample:
        ia, ib, ic, id_ = idx.quads[qi]
        stars = idx.stars_xyz[[ia, ib, ic, id_]]
        mid = (stars[0] + stars[1]) / np.linalg.norm(stars[0] + stars[1])
        proj = gnomonic_project(stars, mid)
        recomp, _ = compute_quad_code(proj[0], proj[1], proj[2:], canonicalize=False)
        np.testing.assert_allclose(recomp, idx.codes[qi], atol=3e-5)

    # Verify cone search returns valid stars near first quad center
    ra0, dec0 = xyz_to_radec(idx.stars_xyz[0])
    ids, _xyz = idx.cone_search(radec_to_xyz(ra0, dec0), np.radians(0.25))
    assert len(ids) > 0


@pytest.mark.parametrize('dimquads', [3, 4])
def test_build_index_c_vs_python_parity(dimquads):
    rng = np.random.default_rng(90 + dimquads)
    # Near South Celestial Pole (Dec = -88.5 deg) to stress polar tangent basis
    xyz_pole = gnomonic_deproject(np.radians(rng.uniform(-0.4, 0.4, size=(45, 2))), radec_to_xyz(125.0, -88.5))
    ra, dec = xyz_to_radec(xyz_pole)
    mags = np.linspace(9.0, 14.0, len(ra))

    idx_py = build_index(ra, dec, scale_l_arcmin=4.0, scale_u_arcmin=22.0, magnitudes=mags, dimquads=dimquads,
                         max_quads_per_star=5000, max_quads=50_000, use_c=False)
    assert idx_py.metadata.n_quads > 10

    if HAS_C_EXT:
        idx_c = build_index(ra, dec, scale_l_arcmin=4.0, scale_u_arcmin=22.0, magnitudes=mags, dimquads=dimquads,
                            max_quads_per_star=5000, max_quads=50_000, use_c=True)
        assert idx_c.metadata.n_quads == idx_py.metadata.n_quads
        ord_c = np.lexsort(idx_c.quads.T)
        ord_py = np.lexsort(idx_py.quads.T)
        np.testing.assert_array_equal(idx_c.quads[ord_c], idx_py.quads[ord_py])
        np.testing.assert_allclose(idx_c.codes[ord_c], idx_py.codes[ord_py], atol=1e-12)

    # Batch KD-tree query parity across workers=1 vs workers=-1 (>= 1000 queries)
    q_batch = np.tile(idx_py.codes, (max(1, 1200 // len(idx_py.codes) + 1), 1))[:1200]
    hits_1 = idx_py.query_codes(q_batch, radius=0.01, workers=1)
    hits_auto = idx_py.query_codes(q_batch, radius=0.01)
    assert [sorted(h) for h in hits_1] == [sorted(h) for h in hits_auto]


def test_read_index_metadata_and_bounding_cap(tmp_path):
    rng = np.random.default_rng(77)
    ra = 50.0 + rng.uniform(-0.3, 0.3, size=40)
    dec = -20.0 + rng.uniform(-0.3, 0.3, size=40)
    idx = build_index(ra, dec, scale_l_arcmin=4.0, scale_u_arcmin=15.0, allsky=False, index_id=777)
    fpath = tmp_path / 'cap_test.fits'
    _write_test_fits_index(idx, fpath)

    meta = read_index_metadata(fpath)
    assert meta.index_id == 777
    assert meta.n_quads == idx.metadata.n_quads
    assert meta.n_stars == 40
    assert meta.allsky is False

    loaded = AstrometryNetIndex.from_fits(fpath)
    assert loaded.covers_region(radec_to_xyz(50.0, -20.0), np.radians(0.2))
    assert not loaded.covers_region(radec_to_xyz(230.0, 20.0), np.radians(5.0))


@pytest.mark.parametrize('dim', [3, 4])
@pytest.mark.parametrize('limit', [0, 50])
def test_sky_index_default_quota_backend_parity(dim, limit):
    """Raw per-primary quotas and global capping use the same deterministic policy."""
    if not HAS_C_EXT:
        pytest.skip('native extension unavailable')
    rng = np.random.default_rng(929)
    ra = 120 + rng.uniform(-0.2, 0.2, 35)
    dec = -30 + rng.uniform(-0.2, 0.2, 35)
    python = build_index(ra, dec, 1, 15, dimquads=dim, max_quads=limit, use_c=False)
    native = build_index(ra, dec, 1, 15, dimquads=dim, max_quads=limit, use_c=True)
    np.testing.assert_array_equal(native.quads, python.quads)
    np.testing.assert_allclose(native.codes, python.codes, atol=1e-12)


def test_native_capped_outputs_independent_of_thread_count():
    if not HAS_C_EXT:
        pytest.skip('native extension unavailable')
    import json
    import subprocess
    import sys

    program = """import hashlib, json, numpy as np
from astropop.astrometry.quadhash import build_index, extract_quads
rng = np.random.default_rng(11)
xy = rng.uniform(0,1000,(40,2))
idx, codes = extract_quads(xy, max_quads=300)
sky = build_index(120+xy[:,0]/4000, -30+xy[:,1]/4000, 1, 15, max_quads=100)
print(json.dumps([hashlib.sha256(x.tobytes()).hexdigest() for x in (idx,codes,sky.quads,sky.codes)]))
"""
    runs = []
    for threads in ('1', '2', '4'):
        env = dict(os.environ, OMP_NUM_THREADS=threads)
        result = subprocess.run([sys.executable, '-c', program], env=env, text=True, capture_output=True, check=True,
                                timeout=30)
        runs.append(json.loads(result.stdout))
    assert runs[0] == runs[1] == runs[2]


def test_index_caps_and_queries():
    empty = np.empty((0, 4))
    for stars in (np.empty((0, 3)), np.array([[1., 0, 0], [-1., 0, 0]])):
        idx = AstrometryNetIndex(stars, empty, empty)
        assert idx.bounding_cap[1] == pytest.approx(np.pi)
        assert idx.covers_region([0, 1, 0], .01)
        assert idx.query_codes(np.zeros(4), .1) == [[]]
    idx = AstrometryNetIndex(np.eye(4, 3), np.arange(4)[None], np.ones((1, 4)))
    assert idx.query_codes(empty, .1) == []


def test_directory_footprint_and_scale_filters(tmp_path):
    with pytest.raises(FileNotFoundError):
        AstrometryNetIndex.from_directory(tmp_path)
    rng = np.random.default_rng(5)
    ra, dec = rng.uniform(-.1, .1, (2, 25))
    index = build_index(ra, dec, 2., 12., allsky=False)
    path = _write_test_fits_index(index, tmp_path / 'index-1.fits')
    meta = read_index_metadata(path)
    np.testing.assert_allclose([meta.scale_l_arcmin, meta.scale_u_arcmin, meta.scale_l_arcsec, meta.scale_u_arcsec],
                               [2, 12, 120, 720])
    for criteria in (dict(scale_bounds_arcmin=(20, 25)), dict(center_hint_deg=(180., 0.))):
        with pytest.raises(RuntimeError, match='matched requested'):
            AstrometryNetIndex.from_directory(tmp_path, **criteria)


def test_unquantized_tree_and_optional_magnitudes():
    from astropop.astrometry.quadhash.index import _decode_kdtree_table, _read_tagalong_magnitudes

    data = np.array([[1., 2.], [3., 4.]], dtype='>f4')
    header = fits.BinTableHDU()
    header.header.update(KDT_NDIM=2, KDT_DATA='float')
    tables = {'kdtree_header_codes': header, 'kdtree_data_codes': fits.ImageHDU(data)}
    result = _decode_kdtree_table(tables, 'codes', len(data), '>')
    np.testing.assert_array_equal(result, data)
    assert result.dtype == np.float64 and not np.shares_memory(data, result)
    for name in ('custom_mag', 'object_id'):
        hdu = fits.BinTableHDU.from_columns([fits.Column(name=name, format='E', array=[12., 13.])])
        values = _read_tagalong_magnitudes(hdu)
        if name == 'custom_mag':
            np.testing.assert_array_equal(values, [12., 13.])
        else:
            assert values is None


def test_invalid_sky_index_limits():
    from astropop.astrometry.quadhash.index_builder import _build_sky_quads_python

    for ra, dec, lo, hi, options, reason in [
            ([[0]], [1], 1, 5, {}, 'one-dimensional'), ([0], [91], 1, 5, {}, 'Declination'),
            ([0], [1], 2, 1, {}, 'scale'), ([0], [1], 1, 5, {'dimquads': 2}, 'dimquads'),
            ([0], [1], 1, 5, {'max_quads': -1}, 'nonnegative')]:
        with pytest.raises(ValueError, match=reason):
            build_index(ra, dec, lo, hi, **options)
    # Antipodal stars cannot define a common tangent plane.
    stars = np.vstack((np.eye(3), -np.eye(3)))
    quads, _ = _build_sky_quads_python(stars, 1.99, 2., 4, 10, 10)
    assert not len(quads)
