"""Unit and end-to-end tests for QuadHashSolver and TemplateWCSSolver."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS

from astropop.astrometry import TemplateWCSSolver
from astropop.astrometry.core.catalogs import query_astropop_catalog
from astropop.astrometry.core.geometry import gnomonic_deproject, radec_to_xyz, xyz_to_radec
from astropop.astrometry.quadhash import (AstrometryNetIndex, CatalogIndex, IndexMetadata, QuadHashSolver,
                                          build_catalog_quads, build_index, build_index_from_sources,
                                          iter_catalog_quad_steps)


def _write_test_fits_index(index: CatalogIndex, path: Path) -> Path:
    """Write synthetic Astrometry.net FITS HDUs for loader path/directory tests."""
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
    fits.HDUList([
        phdu,
        _raw_hdu('quads',
                 index.quads.astype('<u4').tobytes(), 4 * meta.dimquads, len(index.quads)),
        *_kdt_hdus(index.codes, 'codes', 'CKDT', '<u2', 65535.0, {'CIRCLE': bool(meta.circle)}),
        *_kdt_hdus(index.stars_xyz, 'stars', 'SKDT', '<u4', 4294967295.0)]).writeto(path, overwrite=True)
    return path


REAL_4207 = (Path(os.environ.get('ASTROPOP_ASTROMETRY_INDEX_DIR',
                                 Path(__file__).parent / 'data' / 'indexes')) / 'index-4207-00.fits')


def _simulate_exposure(
    ra_cat: np.ndarray, dec_cat: np.ndarray, crval_ra: float, crval_dec: float, *,
    shape: tuple[int, int] = (1024, 1024), scale_arcsec: float = 1.5, rot_deg: float = 35.0, parity: int = -1,
    noise_px: float = 0.25, n_outliers: int = 8, barrel_k: float = 0.0, seed: int = 42) -> tuple[np.ndarray, WCS]:
    rng = np.random.default_rng(seed)
    ny, nx = shape
    w = WCS(naxis=2)
    w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    w.wcs.crval = [crval_ra, crval_dec]
    w.wcs.crpix = [0.5 * (nx + 1), 0.5 * (ny + 1)]
    s = scale_arcsec / 3600.0
    th = np.radians(rot_deg)
    cd = s * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    if parity < 0:
        cd[:, 0] *= -1.0
    w.wcs.cd = cd

    px, py = w.world_to_pixel_values(ra_cat, dec_cat)
    in_fov = (np.isfinite(px) & np.isfinite(py) & (px > 10) & (px < nx - 10) & (py > 10) & (py < ny - 10))
    pts = np.column_stack([px[in_fov], py[in_fov]])
    if barrel_k != 0.0:
        u = pts[:, 0] - 0.5 * (nx - 1)
        v = pts[:, 1] - 0.5 * (ny - 1)
        r2 = u**2 + v**2
        pts[:, 0] -= barrel_k * u * r2
        pts[:, 1] -= barrel_k * v * r2

    pts += rng.normal(0.0, noise_px, size=pts.shape)
    if n_outliers > 0:
        outliers = np.column_stack([rng.uniform(15, nx - 15, n_outliers), rng.uniform(15, ny - 15, n_outliers)])
        pts = np.vstack([pts, outliers])
    return pts, w


@pytest.mark.parametrize(
    'ra0,dec0,parity,dimquads,barrel_k',
    [
        (14.9833, -72.1647, -1, 4, 0.0),  # HD 5980 high southern Dec
        (14.9833, -72.1647, 1, 4, 0.0),  # Parity flipped (+1)
        (210.0, -88.2, -1, 4, 0.0),  # Right near South Celestial Pole
        (14.9833, -72.1647, -1, 3, 0.0),  # DIMQUADS=3 triangle quads
        (14.9833, -72.1647, -1, 4, 2.0e-8),  # Nonlinear optical barrel distortion + SIP
    ])
def test_quadhash_solver_blind_and_sip(ra0, dec0, parity, dimquads, barrel_k):
    rng = np.random.default_rng(500 + dimquads + (0 if parity < 0 else 10))
    # Build dense sky catalog covering 1.0 x 1.0 deg around (ra0, dec0) (~45 stars inside FOV)
    offsets = rng.uniform(-0.5, 0.5, size=(240, 2))
    # Use small gnomonic spread from center so catalog covers pole cleanly
    xyz_c = radec_to_xyz(ra0, dec0)
    from astropop.astrometry.core.geometry import gnomonic_deproject

    cat_xyz = gnomonic_deproject(np.radians(offsets), xyz_c)
    ra_cat, dec_cat = xyz_to_radec(cat_xyz)
    mags = np.linspace(9.0, 14.5, len(ra_cat))

    idx = build_index(ra_cat, dec_cat, scale_l_arcmin=4.0, scale_u_arcmin=22.0, magnitudes=mags, dimquads=dimquads,
                      max_quads_per_star=10, max_quads=20_000)

    pts, _w_true = _simulate_exposure(ra_cat, dec_cat, crval_ra=ra0, crval_dec=dec0, scale_arcsec=1.6, rot_deg=41.0,
                                      parity=parity, noise_px=0.2, n_outliers=10, barrel_k=barrel_k, seed=99)

    solver = QuadHashSolver([idx], pixel_error=2.0, log_odds_threshold=20.0)
    sol = solver.solve_field(pts, (1024, 1024), scale_hint_arcsec=(1.0, 2.5), parity='both',
                             sip_order=3 if barrel_k != 0.0 else 2)

    assert sol.log_odds >= 20.0
    assert sol.n_matched >= 15
    assert sol.parity == parity
    np.testing.assert_allclose(sol.pixel_scale_arcsec, 1.6, rtol=0.02)
    sep_arcsec = (np.degrees(
        np.arccos(
            np.clip(np.dot(radec_to_xyz(sol.center_ra_deg, sol.center_dec_deg), radec_to_xyz(ra0, dec0)), -1.0, 1.0))) * 3600.0)
    assert sep_arcsec < 2.0
    if barrel_k != 0.0:
        assert sol.wcs.sip is not None
        assert sol.rms_px < 0.35


@pytest.mark.skipif(not REAL_4207.exists(), reason='index-4207-00.fits not present in ASTROPOP_ASTROMETRY_INDEX_DIR')
def test_quadhash_solver_real_index_4207():
    idx = AstrometryNetIndex.from_fits(REAL_4207)
    # Pick a region inside healpix 0 using quad 5000 center
    q_center = idx.stars_xyz[idx.quads[5000]].mean(axis=0)
    q_center /= np.linalg.norm(q_center)
    ra0, dec0 = xyz_to_radec(q_center)

    # Extract brightest 80 stars within 0.45 deg of q_center
    _ids, s_xyz = idx.cone_search(q_center, np.radians(0.45))
    ra_sub, dec_sub = xyz_to_radec(s_xyz[:80])

    # Build a synthetic rotated CCD field (1536x1536 @ 1.5 arcsec/px -> 0.64 deg FOV)
    pts, _ = _simulate_exposure(ra_sub, dec_sub, crval_ra=float(ra0), crval_dec=float(dec0), shape=(1536, 1536),
                                scale_arcsec=1.5, rot_deg=-62.0, parity=-1, noise_px=0.25, n_outliers=12, seed=2026)

    solver = QuadHashSolver([idx], pixel_error=2.0, log_odds_threshold=25.0)
    # Blind solve with only pixel scale hint (no center hint!)
    sol = solver.solve_field(pts, (1536, 1536), scale_hint_arcsec=(1.0, 2.2), parity='both', sip_order=None)
    assert sol.log_odds >= 25.0
    assert sol.n_matched >= 18
    assert sol.rms_px < 1.0
    sep_arcsec = (np.degrees(
        np.arccos(np.clip(np.dot(radec_to_xyz(sol.center_ra_deg, sol.center_dec_deg), q_center), -1.0, 1.0))) * 3600.0)
    assert sep_arcsec < 2.0
    np.testing.assert_allclose(sol.pixel_scale_arcsec, 1.5, rtol=0.01)


def _make_mock_sources_catalog(ra0: float, dec0: float, *, n_stars: int = 120, seed: int = 777):
    from astropop.catalogs import SourcesCatalog
    from astropop.math import QFloat

    rng = np.random.default_rng(seed)
    cat_xyz = gnomonic_deproject(np.radians(rng.uniform(-0.35, 0.35, size=(n_stars, 2))), radec_to_xyz(ra0, dec0))
    ra_cat, dec_cat = xyz_to_radec(cat_xyz)
    # Give bright stars proper motions and some NaN PM entries to test safe masking
    pm_ra = np.where(np.arange(n_stars) < 20, 120.0, np.nan)
    pm_dec = np.where(np.arange(n_stars) < 20, -60.0, np.nan)
    sk = SkyCoord(ra=ra_cat * u.deg, dec=dec_cat * u.deg, pm_ra_cosdec=pm_ra * (u.mas / u.yr),
                  pm_dec=pm_dec * (u.mas / u.yr), obstime=Time('J2016.0'))
    mags = np.linspace(9.0, 15.0, n_stars)
    ids = np.array([f'S{i}' for i in range(n_stars)])
    return SourcesCatalog(sk, ids=ids, mag={'G': QFloat(mags, np.full(n_stars, 0.02), unit='mag')})


@pytest.mark.parametrize(
    'ra0,dec0,parity',
    [
        (14.9833, -72.1647, -1),  # HD 5980 high southern Dec
        (14.9833, -72.1647, 1),  # Parity-flipped high southern Dec
        (210.0, -88.2, -1),  # Right near South Celestial Pole
    ])
def test_quadhash_onthefly_from_astropop_catalog(ra0, dec0, parity):
    sources = _make_mock_sources_catalog(ra0, dec0, n_stars=120, seed=777 + (0 if parity < 0 else 10))
    obs_time = Time('J2026.0')

    # Simulate observation at obstime=J2026.0 so proper-motion propagation matters
    from astropop.astrometry.core.geometry import propagate_proper_motion

    coords_2026 = propagate_proper_motion(sources.skycoord(), obs_time)
    pts, _ = _simulate_exposure(coords_2026.ra.deg, coords_2026.dec.deg, crval_ra=ra0, crval_dec=dec0, scale_arcsec=1.2,
                                rot_deg=118.0, parity=parity, noise_px=0.2, n_outliers=6, seed=88)

    solver = QuadHashSolver.from_catalog(center=(ra0, dec0), radius_deg=0.45, catalog=sources, obstime=obs_time,
                                         max_mag=14.8, pixel_error=2.0, log_odds_threshold=20.0)
    sol = solver.solve_field(pts, (1024, 1024), scale_hint_arcsec=(0.8, 1.8), parity='both')
    assert len(solver.indexes) == 1
    assert isinstance(solver.indexes[0], CatalogIndex)
    assert solver.indexes[0].metadata is None
    assert solver.indexes[0].catalog is sources
    assert sol.index_id is None
    assert sol.n_matched >= 15
    assert sol.parity == parity
    assert sol.rms_px < 0.6

    # Also verify incremental bright-first solving from constructor catalog config
    direct_solver = QuadHashSolver(catalog=sources, pixel_error=2.0, log_odds_threshold=20.0)
    direct_sol = direct_solver.solve_field(pts, (1024, 1024), center=(ra0, dec0), radius_deg=0.45, obstime=obs_time,
                                           max_mag=14.8, scale_hint_arcsec=(0.8, 1.8), parity='both')
    assert direct_sol.index_id is None
    assert direct_sol.n_matched >= 15
    assert direct_sol.parity == parity
    assert direct_sol.rms_px < 0.6


def test_catalog_quads_bright_steps_and_original_row_map():
    """Bright-first stepped quad extraction preserves original catalog indices."""
    from astropop.catalogs import SourcesCatalog
    from astropop.math import QFloat

    ra0, dec0 = 32.0, -40.0
    base_sources = _make_mock_sources_catalog(ra0, dec0, n_stars=140, seed=412)
    coords = base_sources.skycoord()
    mags = base_sources.magnitude('G').nominal
    # Reverse catalog row order (dimmest first) so sorting must remap indices back.
    rev = np.arange(len(mags) - 1, -1, -1)
    shuffled = SourcesCatalog(coords[rev], ids=np.asarray(base_sources.sources_id())[rev],
                              mag={'G': QFloat(mags[rev], np.full(len(mags), 0.02), unit='mag')})

    steps = list(
        iter_catalog_quad_steps(center=(ra0, dec0), radius_deg=0.45, catalog=shuffled, brightness_steps=(45, 95, 140),
                                max_stars=140, max_quads=30_000))
    assert len(steps) >= 2
    assert steps[0].n_quads > 0
    # Shared original star geometry and lazy tree avoid duplicating memory across steps.
    assert steps[1].stars_xyz is steps[0].stars_xyz
    assert steps[1]._star_tree is steps[0]._star_tree
    assert steps[0].star_row_map is not None

    pts, _ = _simulate_exposure(coords.ra.deg, coords.dec.deg, crval_ra=ra0, crval_dec=dec0, scale_arcsec=1.3,
                                rot_deg=17.0, parity=-1, noise_px=0.2, n_outliers=5, seed=33)
    cq = build_catalog_quads(center=(ra0, dec0), radius_deg=0.45, catalog=shuffled, max_stars=140)
    sol = QuadHashSolver([cq], pixel_error=2.0,
                         log_odds_threshold=20.0).solve_field(pts, (1024, 1024), scale_hint_arcsec=(0.9, 1.8),
                                                              parity='both')
    assert sol.index_id is None
    assert sol.n_matched >= 15
    # Verify matched_ref_idx indexes directly into the unsorted `shuffled` catalog rows.
    shuf_coords = shuffled.skycoord()
    matched_px = sol.wcs.all_world2pix(shuf_coords.ra.deg[sol.matched_ref_idx],
                                       shuf_coords.dec.deg[sol.matched_ref_idx], 0)
    residuals = np.hypot(pts[sol.matched_field_idx, 0] - matched_px[0], pts[sol.matched_field_idx, 1] - matched_px[1])
    assert np.max(residuals) < 2.5


def test_build_index_from_sources_and_from_paths(tmp_path):
    sources = _make_mock_sources_catalog(120.0, -45.0, n_stars=80, seed=55)
    idx = build_index_from_sources(sources, scale_l_arcmin=4.0, scale_u_arcmin=18.0, max_mag=14.0, max_stars=60,
                                   dimquads=4)
    assert idx.metadata.n_stars <= 60
    assert idx.metadata.n_quads > 0

    fpath = tmp_path / 'onthefly.fits'
    _write_test_fits_index(idx, fpath)
    direct_loaded = CatalogIndex.from_fits(fpath)
    assert direct_loaded.n_quads == idx.metadata.n_quads
    solver = QuadHashSolver.from_paths([fpath])
    assert len(solver.indexes) == 1
    assert solver.indexes[0].n_quads == idx.metadata.n_quads


def test_query_astropop_catalog_dispatch_offline():
    sources = _make_mock_sources_catalog(10.0, 20.0, n_stars=30, seed=1)

    # Pass-through SourcesCatalog
    assert query_astropop_catalog((10.0, 20.0), 0.3, catalog=sources) is sources

    # Callable factory
    seen = {}

    def _factory(center, radius, **kw):
        seen['args'] = (center, radius, kw)
        return sources

    assert (query_astropop_catalog((10.0, 20.0), 0.3, catalog=_factory, custom=1) is sources)
    assert seen['args'][2] == {'custom': 1}

    # Exercise the registered catalog classes without contacting their servers.
    from astropop.catalogs import CATALOGS

    for name in ('gaiadr3', 'simbad', 'ucac4'):
        with patch.dict(CATALOGS, {name: _factory}):
            res = query_astropop_catalog((10.0, 20.0), 0.3, catalog=name, max_mag=15.0)
            assert res is sources
            expected = {'band': 'G', 'max_g_mag': 15.0} if name == 'gaiadr3' else {'band': None}
            assert seen['args'][2] == expected

    with pytest.raises(ValueError, match='Unknown astropop catalog'):
        query_astropop_catalog((10.0, 20.0), 0.3, catalog='nonexistent_cat_xyz')


def test_template_wcs_solver_with_pointing_offset_and_sip():
    ra0, dec0 = 14.9833, -72.1647
    sources = _make_mock_sources_catalog(ra0, dec0, n_stars=130, seed=901)
    obs_time = Time('J2026.0')

    from astropop.astrometry.core.geometry import propagate_proper_motion

    coords_2026 = propagate_proper_motion(sources.skycoord(), obs_time)
    pts, _ = _simulate_exposure(coords_2026.ra.deg, coords_2026.dec.deg, crval_ra=ra0, crval_dec=dec0, scale_arcsec=1.2,
                                rot_deg=24.0, parity=-1, noise_px=0.2, n_outliers=8, barrel_k=1.8e-8, seed=404)

    # Simulate a SPARC4-like template WCS (rebased to an inaccurate TCS pointing off by ~90 arcsec
    # and ~0.7 deg rotation)
    base_wcs = TemplateWCSSolver.wcs_from_hint((0.0, 0.0), (1024, 1024), pixel_scale_arcsec=1.2, rotation_deg=23.3,
                                               parity=-1)
    tcs_ra = ra0 + (90.0 / 3600.0) / np.cos(np.radians(dec0))
    tcs_dec = dec0 - (65.0 / 3600.0)
    init_wcs = TemplateWCSSolver.rebase_template_wcs(base_wcs, (tcs_ra, tcs_dec))

    solver = TemplateWCSSolver(catalog=sources, pixel_error=2.0, log_odds_threshold=20.0)
    sol = solver.solve_field(pts, (1024, 1024), initial_wcs=init_wcs, obstime=obs_time, sip_order=3)

    assert sol.solver_name == 'TemplateWCSSolver'
    assert sol.log_odds >= 20.0
    assert sol.n_matched >= 20
    assert sol.wcs.sip is not None
    assert sol.rms_px < 0.35
    sep_arcsec = (np.degrees(
        np.arccos(
            np.clip(np.dot(radec_to_xyz(sol.center_ra_deg, sol.center_dec_deg), radec_to_xyz(ra0, dec0)), -1.0, 1.0))) * 3600.0)
    assert sep_arcsec < 1.5


def test_template_wcs_solver_rejects_wrong_field():
    ra0, dec0 = 14.9833, -72.1647
    sources = _make_mock_sources_catalog(ra0, dec0, n_stars=80, seed=12)
    rng = np.random.default_rng(77)
    random_pts = rng.uniform(20, 1000, size=(30, 2))
    init_wcs = TemplateWCSSolver.wcs_from_hint((ra0, dec0), (1024, 1024), pixel_scale_arcsec=1.2)

    solver = TemplateWCSSolver(catalog=sources, log_odds_threshold=20.0)
    with pytest.raises(RuntimeError):
        solver.solve_field(random_pts, (1024, 1024), initial_wcs=init_wcs)

    # Also test TemplateWCSSolver.check_wcs on valid vs invalid WCS headers.
    rng_good = np.random.default_rng(78)
    cat_coords = sources.skycoord()
    px, py = init_wcs.all_world2pix(cat_coords.ra.deg, cat_coords.dec.deg, 0)
    in_fov = (px > 15) & (px < 1009) & (py > 15) & (py < 1009)
    good_pts = np.column_stack([px[in_fov], py[in_fov]])
    good_pts += rng_good.normal(0.0, 0.1, size=good_pts.shape)
    chk = solver.check_wcs(good_pts, (1024, 1024), init_wcs, sip_order=2)
    assert chk.n_matched == len(good_pts)
    assert chk.n_matched >= 10
    assert chk.rms_px < 0.3

    wrong_wcs = TemplateWCSSolver.wcs_from_hint((ra0 + 1.5, dec0 + 1.5), (1024, 1024), pixel_scale_arcsec=1.2)
    with pytest.raises(RuntimeError):
        solver.check_wcs(good_pts, (1024, 1024), wrong_wcs)


def test_quadhash_from_directory_depths_fluxes_weights_and_timeout(tmp_path):
    rng = np.random.default_rng(606)
    ra0, dec0 = 110.0, -55.0
    cat_xyz = gnomonic_deproject(np.radians(rng.uniform(-0.45, 0.45, size=(180, 2))), radec_to_xyz(ra0, dec0))
    ra_cat, dec_cat = xyz_to_radec(cat_xyz)
    mags = np.linspace(9.0, 14.5, len(ra_cat))

    idx_fit = build_index(ra_cat, dec_cat, 4.0, 20.0, magnitudes=mags, max_quads_per_star=16, index_id=6061,
                          allsky=False)
    idx_wrong = build_index(ra_cat, dec_cat, 45.0, 90.0, magnitudes=mags, max_quads_per_star=8, index_id=6062,
                            allsky=False)
    _write_test_fits_index(idx_fit, tmp_path / 'index-6061.fits')
    _write_test_fits_index(idx_wrong, tmp_path / 'index-6062.fits')

    # Directory filter loads only the matching scale index into solver CatalogIndex.
    solver = QuadHashSolver.from_directory(tmp_path, scale_bounds_arcmin=(3.0, 25.0), center_hint_deg=(ra0, dec0),
                                           radius_deg=1.0, pixel_error=2.0, log_odds_threshold=20.0)
    assert len(solver.indexes) == 1
    assert solver.indexes[0].n_quads == idx_fit.metadata.n_quads
    assert solver.indexes[0].metadata.index_id == 6061

    pts_true, _ = _simulate_exposure(ra_cat, dec_cat, crval_ra=ra0, crval_dec=dec0, scale_arcsec=1.5, rot_deg=29.0,
                                     noise_px=0.2, n_outliers=0, seed=11)
    # Shuffle row order & inject 25 fake bright cosmic rays so depth=15 fails and depth=60 succeeds
    n_cr = 25
    cr_pts = rng.uniform(20, 1000, size=(n_cr, 2))
    all_pts = np.vstack([pts_true, cr_pts])
    all_fluxes = np.concatenate([np.linspace(1e4, 1e3, len(pts_true)), np.full(n_cr, 1e5)])
    all_errs = np.concatenate([np.full(len(pts_true), 0.15), np.full(n_cr, 2.0)])
    perm = rng.permutation(len(all_pts))

    sol = solver.solve_field(all_pts[perm], (1024, 1024), fluxes=all_fluxes[perm], pos_err_px=all_errs[perm],
                             scale_hint_arcsec=(1.0, 2.2), depths=(15, 70))
    assert sol.n_matched >= 15
    assert sol.rms_px < 0.5
    # Matched field indices must point into the unsorted caller array, i.e., real star rows
    perm_inv = np.argsort(perm)
    real_original_positions = set(perm_inv[:len(pts_true)].tolist())
    assert len(set(sol.matched_field_idx.tolist()) & real_original_positions) >= 15

    # Immediate timeout test
    with pytest.raises(TimeoutError):
        solver.solve_field(all_pts[perm], (1024, 1024), fluxes=all_fluxes[perm], timeout_s=0.0)


def test_quadhash_c_vs_python_parity():
    """Verify evaluate_astrometry_hypotheses_c matches pure-Python hypothesis evaluation."""
    rng = np.random.default_rng(707)
    ra0, dec0 = 45.0, -30.0
    cat_xyz = gnomonic_deproject(np.radians(rng.uniform(-0.4, 0.4, size=(180, 2))), radec_to_xyz(ra0, dec0))
    ra_cat, dec_cat = xyz_to_radec(cat_xyz)
    mags = np.linspace(9.0, 14.0, len(ra_cat))
    idx = build_index(ra_cat, dec_cat, 3.0, 15.0, magnitudes=mags, max_quads_per_star=20)

    pts, _ = _simulate_exposure(ra_cat, dec_cat, crval_ra=ra0, crval_dec=dec0, scale_arcsec=1.5, rot_deg=63.0, parity=1,
                                noise_px=0.15, n_outliers=6, seed=88)

    sol_py = QuadHashSolver([idx], code_tol=0.025, use_c=False).solve_field(pts, (1024, 1024),
                                                                            scale_hint_arcsec=(1.0, 2.2), sip_order=2)
    sol_c = QuadHashSolver([idx], code_tol=0.025, use_c=True).solve_field(pts, (1024, 1024),
                                                                          scale_hint_arcsec=(1.0, 2.2), sip_order=2)

    assert sol_c.n_matched == sol_py.n_matched
    assert abs(sol_c.center_ra_deg - sol_py.center_ra_deg) < 1e-4
    assert abs(sol_c.center_dec_deg - sol_py.center_dec_deg) < 1e-4
    assert abs(sol_c.rms_arcsec - sol_py.rms_arcsec) < 0.05


def test_quadhash_check_wcs_index_and_catalog():
    """Verify check_wcs refines slightly perturbed WCS and rejects wrong ones."""
    ra0, dec0 = 65.0, -25.0
    sources = _make_mock_sources_catalog(ra0, dec0, n_stars=150, seed=91)
    coords = sources.skycoord()
    pts, w_true = _simulate_exposure(coords.ra.deg, coords.dec.deg, crval_ra=ra0, crval_dec=dec0, scale_arcsec=1.35,
                                     rot_deg=18.0, parity=-1, noise_px=0.12, n_outliers=4, barrel_k=1.5e-8, seed=92)
    perturbed = w_true.deepcopy()
    perturbed.wcs.crval = [ra0 + (3.0 / 3600.0) / np.cos(np.radians(dec0)), dec0 - 2.5 / 3600.0]
    wrong = w_true.deepcopy()
    wrong.wcs.crval = [ra0 + 2.0, dec0 - 2.0]

    # Index-backed verification & refinement
    idx = build_index_from_sources(sources, scale_l_arcmin=2.0, scale_u_arcmin=20.0, max_stars=150)
    idx_solver = QuadHashSolver([idx], pixel_error=2.0, log_odds_threshold=20.0)
    idx_chk = idx_solver.check_wcs(pts, (1024, 1024), perturbed, sip_order=3)
    assert idx_chk.n_matched >= 20
    assert idx_chk.rms_px < 0.35
    assert idx_chk.wcs.sip is not None
    with pytest.raises(RuntimeError):
        idx_solver.check_wcs(pts, (1024, 1024), wrong)

    # Catalog-backed verification & refinement without quad building
    cat_solver = QuadHashSolver(catalog=sources, pixel_error=2.0, log_odds_threshold=20.0)
    cat_chk = cat_solver.check_wcs(pts, (1024, 1024), perturbed, sip_order=3)
    assert cat_chk.n_matched >= 20
    assert cat_chk.rms_px < 0.35
    assert cat_chk.wcs.sip is not None
    with pytest.raises(RuntimeError):
        cat_solver.check_wcs(pts, (1024, 1024), wrong)


def test_template_input_contract(monkeypatch):
    from types import SimpleNamespace

    xy = np.random.default_rng(76).uniform(20., 480., (20, 2))
    shape = (512, 512)
    wcs = TemplateWCSSolver.wcs_from_hint((10., 20.), shape, 1.)
    sky = SkyCoord(wcs.all_pix2world(xy, 0), unit='deg')
    with pytest.raises(ValueError, match='Supply both'):
        TemplateWCSSolver(ref_ra_deg=[0])
    with pytest.raises(ValueError, match='only one'):
        TemplateWCSSolver(catalog='x', ref_skycoord=sky)
    with pytest.raises(RuntimeError, match='No reference'):
        TemplateWCSSolver().solve_field(xy, shape, initial_wcs=wcs)
    for ra, dec, reason in [([[0]], [[0]], '1D'), ([0], [91], 'declination'), ([0], [0], 'finite reference')]:
        with pytest.raises(ValueError, match=reason):
            TemplateWCSSolver(ref_ra_deg=ra, ref_dec_deg=dec).solve_field(xy, shape, initial_wcs=wcs)
    solver = TemplateWCSSolver(ref_skycoord=sky)
    assert solver.check_wcs(xy, shape, wcs).n_matched == len(xy)
    with pytest.raises(ValueError, match='celestial'):
        solver.check_wcs(xy, shape, WCS(naxis=2))
    with pytest.raises(ValueError, match='stars to verify'):
        solver.check_wcs(xy[:2], shape, wcs)
    with pytest.raises(ValueError, match='initial_wcs'):
        solver.solve_field(xy, shape)
    with pytest.raises(ValueError, match='shape'):
        solver.solve_field(xy[:, 0], shape, initial_wcs=wcs)
    with pytest.raises(ValueError, match='stars to solve'):
        solver.solve_field(xy[:2], shape, initial_wcs=wcs)
    other = TemplateWCSSolver.wcs_from_hint((15., 20.), shape, 1.)
    with pytest.raises(RuntimeError, match='footprint'):
        solver.solve_field(xy, shape, initial_wcs=other)
    monkeypatch.setattr(solver.matcher, 'match', lambda *args: SimpleNamespace(n_matched=2))
    with pytest.raises(RuntimeError, match='only 2 pairs'):
        solver.solve_field(xy, shape, initial_wcs=wcs)


@pytest.mark.parametrize('upper, expected', [(2., 1), (4., 2), (8., 3), (20., 4)])
def test_scale_bands(upper, expected):
    from astropop.astrometry.quadhash.index_builder import _plan_scale_bands

    low, high, bands = _plan_scale_bands((1., upper), .5)
    assert len(bands) == expected and bands[0][0] == low and bands[-1][1] == high
    for left, right in zip(bands, bands[1:]):
        assert left[1] < right[0] and left[1] == pytest.approx(right[0])


def test_brightness_tiers_and_limits():
    from astropop.astrometry.quadhash.index_builder import _plan_brightness_steps

    cat = _make_mock_sources_catalog(10, 20, n_stars=60)
    with pytest.raises(ValueError, match='only'):
        build_index_from_sources(cat, scale_l_arcmin=1, scale_u_arcmin=20, max_stars=3)
    assert _plan_brightness_steps(3, 10, [5], 4) == []
    opts = dict(center=(10, 20), radius_deg=.5, catalog=cat, n_scales=1)
    with pytest.raises(ValueError, match='dimquads'):
        build_catalog_quads(**opts, dimquads=5)
    with pytest.raises(ValueError, match='only'):
        build_catalog_quads(**opts, max_mag=5)
    with pytest.raises(ValueError, match='s_min'):
        build_catalog_quads(**opts, scale_bounds_arcmin=(2, 1))
    with pytest.raises(RuntimeError, match='0 quads'):
        build_catalog_quads(**opts, scale_bounds_arcmin=(100, 200))
    one = build_catalog_quads(**opts, band='G', brightness_steps=[], max_quads=8)
    assert one.n_quads == 8
    # The limit also applies to the concatenation of several cohorts.
    tiers = list(iter_catalog_quad_steps(**opts, band=['G'], brightness_steps=[20], max_quads=60))
    assert len(tiers) == 2
    merged = build_catalog_quads(**opts, brightness_steps=[20], max_quads=60)
    assert merged.n_quads == 60
    np.testing.assert_array_equal(merged.quads, np.vstack([t.quads for t in tiers])[:60])


def test_duplicate_tier():
    from astropop.astrometry.quadhash.index_builder import _extract_step_quads

    cat = _make_mock_sources_catalog(10., 20., n_stars=20).skycoord()
    xyz = radec_to_xyz(cat.ra.deg, cat.dec.deg)
    assert _extract_step_quads(xyz, len(xyz), [(0., .02)], 4, 10, 100, False) is None


def test_index_loading_and_retirement(tmp_path):
    from astropop.astrometry.quadhash import IndexStore

    with pytest.raises(FileNotFoundError):
        QuadHashSolver(tmp_path)
    with pytest.raises(FileNotFoundError):
        QuadHashSolver.from_directory(tmp_path)
    ra, dec = np.random.default_rng(2).uniform(-.1, .1, (2, 30))
    idx = build_index(ra, dec, 1., 10., allsky=False)
    path = _write_test_fits_index(idx, tmp_path / 'index-1.fits')
    for source in (tmp_path, path, idx):
        with QuadHashSolver(source) as solver:
            assert len(solver.indexes) == 1
            assert solver.indexes[0].n_quads == idx.n_quads
    with pytest.raises(RuntimeError, match='closed'):
        solver.add_index(idx)
    with pytest.raises(RuntimeError, match='closed'), solver:
        pytest.fail('Closed solver was reopened')
    with pytest.raises(RuntimeError, match='closed'):
        solver.check_wcs([], (128, 128), WCS(naxis=2))
    with IndexStore(10_000_000) as store:
        with pytest.raises(RuntimeError, match='No indexes'):
            QuadHashSolver.from_directory(tmp_path, center_hint_deg=(180., 0.), index_store=store)
        assert store.stats()['leases'] == 0


def test_quadhash_missing_inputs(monkeypatch):
    xy = np.eye(5, 2)
    shape = (512, 512)
    wcs = TemplateWCSSolver.wcs_from_hint((10., 20.), shape, 1.)
    with pytest.raises(RuntimeError, match='No CatalogIndex'):
        QuadHashSolver().check_wcs(xy, shape, wcs)
    with pytest.raises(RuntimeError, match='No CatalogIndex'):
        QuadHashSolver().solve_field(xy, shape)
    solver = QuadHashSolver(catalog=_make_mock_sources_catalog(10., 20.))
    for options, reason in [({'depths': []}, 'depths'), ({'parity': 'west'}, 'parity'),
                            ({'fluxes': [1]}, 'fluxes'), ({}, 'requires center')]:
        with pytest.raises(ValueError, match=reason):
            solver.solve_field(xy, shape, **options)
    with pytest.raises(ValueError, match='celestial'):
        solver.check_wcs(xy, shape, WCS(naxis=2))
    with pytest.raises(RuntimeError, match='zero valid'):
        solver.check_wcs(xy, shape, wcs, max_mag=1.)
    monkeypatch.setattr(wcs, 'all_pix2world', lambda *args: (np.nan, 0.))
    with pytest.raises(ValueError, match='non-finite center'):
        solver.check_wcs(xy, shape, wcs)


@pytest.mark.parametrize('hint, expected', [(None, 1.), (1., .75 * np.hypot(512, 512) * 2 / 3600)])
def test_quadhash_auto_radius(hint, expected):
    cat = _make_mock_sources_catalog(10., 20.)
    calls = []

    def query(center, radius, **kwargs):
        calls.append((center, radius))
        return cat

    solver = QuadHashSolver(catalog=query)
    with pytest.raises(RuntimeError, match='failed to solve'):
        solver.solve_field(np.eye(5, 2), (512, 512), center=(10., 20.), scale_hint_arcsec=hint)
    assert calls == [((10., 20.), pytest.approx(expected))]


def test_field_quad_selection():
    from astropop.astrometry.core.profiling import PerformanceProfile

    solver = QuadHashSolver()
    xy = np.array([[0, 0], [80, 80], [10, 15], [20, 30]], dtype=float)
    idx = CatalogIndex(np.eye(4, 3), np.arange(4)[None], np.ones((1, 4)), scale_l_rad=.01, scale_u_rad=.02)
    cache = {}
    for pts, diag, scale in [(xy[:3], 150., .0001), (xy, 150., 1.), (xy, 2., .01)]:
        assert solver._get_field_quads(idx, pts, diag, scale, scale, None, cache) is None
    with PerformanceProfile() as profile:
        for _ in range(2):
            result = solver._get_field_quads(idx, xy, 150., .0001, .0001, None, cache)
            assert len(result[0]) == 1
    assert profile.report()['counters']['quads.cache_hits'] == 1


def test_quadhash_python_candidate_filters():
    xy = np.array([[10., 10.], [90., 90.], [40., 30.], [60., 55.]])
    scale = np.radians(1. / 3600)
    xyz = gnomonic_deproject((xy - 50) * scale, radec_to_xyz(10, 20))
    idx = CatalogIndex(xyz, np.arange(4)[None], np.ones((1, 4)))
    solver = QuadHashSolver(idx, use_c=False)
    common = dict(cq=idx, image_shape=(100, 100), crpix0=(50., 50.), s_lo_rad=scale / 2, s_hi_rad=scale * 2,
                  cos_hint=.99, max_ref_verify=1)
    # Reject a quad outside the sky cone, then limit the reference list
    # to too few stars for verification or to no usable stars at all.
    for center, limit in [(radec_to_xyz(190, -20), 4), (radec_to_xyz(10, 20), 1), (radec_to_xyz(10, 20), 0)]:
        common['max_ref_verify'] = limit
        result = solver._evaluate_quad_hypothesis(f_pts_q=xy, ab_px=np.linalg.norm(xy[0] - xy[1]),
                                                  rq_stars=idx.quads[0], p_mode='normal', pts_all=xy,
                                                  hint_xyz=center, **common)
        assert result is None
    # Never attempt to infer a scale from a coincident pair.
    batch = solver._evaluate_parity_batch(pts_quad=xy, pts_all=xy, q_indices=np.array([[0, 0, 2, 3]]),
                                          hits=[np.array([0])], batch_start=0, hint_xyz=None, p_mode='normal',
                                          min_req_matches=4, deadline=None, best_cand=None, best_log_odds=-np.inf,
                                          **common)
    assert batch == (None, -np.inf, False)


def test_quadhash_tweak_failure(monkeypatch):
    from astropop.astrometry.quadhash import solver as module

    def singular_fit(*args, **kwargs):
        raise ValueError('singular')

    xy = np.random.default_rng(7).uniform(10, 500, (30, 2))
    shape = (512, 512)
    wcs = TemplateWCSSolver.wcs_from_hint((10., 20.), shape, 1.)
    ra, dec = wcs.all_pix2world(xy, 0).T
    solver = QuadHashSolver(build_index(ra, dec, 1, 10))
    monkeypatch.setattr(module, 'tweak_wcs', singular_fit)
    # Verification can keep the supplied WCS when refinement fails.
    assert solver.check_wcs(xy, shape, wcs).n_matched == len(xy)
    with pytest.raises(ValueError, match='singular'):
        solver.solve_field(xy, shape, scale_hint_arcsec=1.)
