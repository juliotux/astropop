"""Benchmark a single Gaia DR3 exposure. See algorithms_benchmark.rst."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator
import csv
from functools import partial
from itertools import chain
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.parse import urlencode

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table
from astropy.utils.data import download_file
from astropy.wcs import Sip, WCS

from astropop.astrometry import LogPolarSolver, QuadHashSolver, TemplateWCSSolver
from astropop.astrometry.astrometrynet import solve_astrometry_xy
from astropop.astrometry.quadhash import HAS_C_EXT, build_index
from astropop.photometry import daofind

SHAPE = (1024, 1024)
CENTER = (269.45, 4.72)
SCALE = 0.339
QUERY = ("SELECT source_id,ra,dec,pmra,pmdec,phot_g_mean_mag FROM gaiadr3.gaia_source "
         "WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',269.45,4.72,0.09)) "
         "AND pmra IS NOT NULL AND phot_g_mean_mag < 20 ORDER BY phot_g_mean_mag")


def _catalog(path: Path) -> tuple[SkyCoord, SkyCoord, np.ndarray]:
    """Keep the original Gaia rows for the stale-epoch control."""
    if not path.exists():
        url = 'https://gea.esac.esa.int/tap-server/tap/sync?' + urlencode(
            dict(REQUEST='doQuery', LANG='ADQL', FORMAT='csv', QUERY=QUERY))
        shutil.copyfile(download_file(url, cache=True, timeout=90), path)
    rows = Table.read(path, format='ascii.csv')
    rows.sort(['phot_g_mean_mag', 'source_id'])
    # Gaia pmra already includes cos(dec). Move along the tangent vector
    # without assuming a distance or radial velocity.
    sky = SkyCoord(rows['ra'], rows['dec'], unit='deg')
    east, north = np.asarray(rows['pmra']), np.asarray(rows['pmdec'])
    motion = np.hypot(east, north)
    moved = sky.directional_offset_by(np.arctan2(east, north) * u.rad, 8 * motion * u.mas)
    fast = np.argmax(motion)
    shift = np.asarray(sky.separation(moved).arcsec)[fast]
    print(f'{len(rows)} Gaia sources, fastest {rows["source_id"][fast]} moved {shift:.3f} arcsec')
    return sky, moved, np.asarray(rows['phot_g_mean_mag'])


def _plate() -> WCS:
    """Add a radial cubic in detector-to-tangent-plane pixels."""
    wcs = TemplateWCSSolver.wcs_from_hint(CENTER, SHAPE, SCALE)
    a = np.zeros((4, 4))
    radius = np.hypot(*((np.array(SHAPE) - 1) / 2))
    a[3, 0] = a[1, 2] = 5 / (SCALE * radius**3)
    wcs.sip = Sip(a, a.T.copy(), None, None, wcs.wcs.crpix)
    wcs.wcs.ctype = ['RA---TAN-SIP', 'DEC--TAN-SIP']
    return wcs


def _expose(wcs: WCS, sky: SkyCoord, mag: np.ndarray) -> np.ndarray:
    """Render normalized Moffat stamps with Poisson and read noise."""
    rng = np.random.default_rng(52)
    image = np.full(SHAPE, 100.)
    power = 2.5
    width = 4 / (2 * np.sqrt(2**(1 / power) - 1))
    x, y = np.asarray(wcs.world_to_pixel(sky))
    inside = (x >= 0) & (x < SHAPE[1]) & (y >= 0) & (y < SHAPE[0])
    print(f'{inside.sum()} injected, brightest at ({x[0]:.1f}, {y[0]:.1f})')
    for xi, yi, m in zip(x[inside], y[inside], mag[inside]):
        ys = slice(max(0, int(yi) - 20), min(SHAPE[0], int(yi) + 21))
        xs = slice(max(0, int(xi) - 20), min(SHAPE[1], int(xi) + 21))
        yy, xx = np.mgrid[ys, xs]
        r2 = ((xx - xi)**2 + (yy - yi)**2) / width**2
        flux = 10**(0.4 * (27 - m))
        image[ys, xs] += flux * (power - 1) / (np.pi * width**2) * (1 + r2)**(-power)
    return rng.poisson(image) + rng.normal(0, 4, SHAPE)


def _radec(sky: SkyCoord) -> tuple[np.ndarray, np.ndarray]:
    """Extract numeric ICRS columns for the index and reference tables."""
    return np.asarray(sky.ra), np.asarray(sky.dec)


def _cases(xy: np.ndarray, flux: np.ndarray, sky: SkyCoord, mag: np.ndarray,
           stale: SkyCoord) -> Iterator[tuple[str, Callable]]:
    """Reuse prepared references and the same approximate pointing."""
    hint = TemplateWCSSolver.wcs_from_hint((269.451, 4.719), SHAPE, 0.34)
    for epoch, coords in [('2024', sky), ('2016', stale)]:
        ra, dec = _radec(coords)
        # Limit quad construction to the brightest reference sources.
        start = perf_counter()
        index = build_index(ra[:180], dec[:180], 1., 4., magnitudes=mag[:180])
        print(f'QuadHash {epoch} index: {perf_counter() - start:.3f} s')
        for native in ([True, False] if HAS_C_EXT else [False]):
            solver = QuadHashSolver([index], use_c=native)
            for order in ([None, 2, 3] if epoch == '2024' and (native or not HAS_C_EXT) else [3]):
                label = 'native' if native else 'Python'
                yield (f'QuadHash {epoch} {label}',
                       partial(solver.solve_field, xy, SHAPE, fluxes=flux, scale_hint_arcsec=(.31, .37),
                               sip_order=order, timeout_s=20))

    ra, dec = _radec(sky)
    for native in ([True, False] if HAS_C_EXT else [False]):
        template = TemplateWCSSolver(ref_ra_deg=ra, ref_dec_deg=dec, use_c=native)
        label = 'native' if native else 'Python'
        for order in ([None, 2, 3] if native or not HAS_C_EXT else [3]):
            yield f'Template {label}', partial(template.solve_field, xy, SHAPE, initial_wcs=hint, sip_order=order)

    modes = [('guided', 3, 'sip'), ('auto', 2, 'sip'), ('auto', 3, 'sip'), ('auto', 3, 'tpv'), ('dense', 3, 'sip')]
    for mode, order, output in modes:
        polar = LogPolarSolver(ref_ra_deg=ra, ref_dec_deg=dec, ref_mags=mag,
                               distort_order=order, match_coarse=mode != 'guided', dense_search=mode == 'dense',
                               output_wcs=output, solve_photometry=False)
        yield (f'LogPolar {mode}',
               partial(polar.solve_field, xy, SHAPE, fluxes=flux, initial_wcs=hint))


def _external(directory: Path, xy: np.ndarray, flux: np.ndarray, sky: SkyCoord, mag: np.ndarray) -> Iterator:
    """Build a local index from the same Gaia field for solve-field."""
    stars = directory / 'stars.fits'
    ra, dec = _radec(sky)
    Table(dict(RA=ra, DEC=dec, MAG=mag)).write(stars)
    indexes = directory / 'indexes'
    indexes.mkdir()
    start = perf_counter()
    subprocess.run(['build-astrometry-index', '-i', stars, '-o', indexes / 'index-0000.fits', '-P', '0',
                    '-S', 'MAG', '-E', '-M', '-j', '.25', '-n', '30', '-p', '30'],
                   check=True, stdout=subprocess.DEVNULL)
    print(f'External index: {perf_counter() - start:.3f} s')
    for order in [2, 3]:
        options = {'scale-low': .31, 'scale-high': .37, 'scale-units': 'arcsecperpix',
                   'index-dir': str(indexes), 'cpulimit': 15, 'crpix-center': None, 'tweak-order': order}
        yield ('Astrometry.net', partial(solve_astrometry_xy, xy[:, 0] + 1, xy[:, 1] + 1, flux,
                                         SHAPE[1], SHAPE[0], options=options, stdout_loglevel='WARNING'))


def _measure(solve: Callable, truth: WCS, repeats: int) -> list[str]:
    """Score a fixed grid independent of source detection and matching."""
    grid = np.linspace(0, SHAPE[0] - 1, 33)
    x, y = np.meshgrid(grid, grid)
    expected = SkyCoord.from_pixel(x, y, truth)
    times, errors = [], []
    result = solve()  # Warm up imports, trees and filesystem caches.
    for _ in range(repeats):
        start = perf_counter()
        result = solve()
        times.append((perf_counter() - start) * 1000)
        if hasattr(result, 'frames'):
            result = result.frames[0]
            if not result.calibrated:
                raise RuntimeError(result.rejection_reason)

        error = np.asarray(expected.separation(result.wcs.pixel_to_world(x, y)).arcsec, dtype=float)
        if not np.isfinite(error).all():
            raise RuntimeError('Non-finite WCS predictions')
        errors.append([np.median(error), np.percentile(error, 95), error[np.ix_([0, -1], [0, -1])].max()])

    # wcslib can report TAN internally even for TPV headers.
    model = result.wcs.to_header(relax=True)['CTYPE1'].split('---')[-1]
    if result.wcs.sip is not None:
        model = f'SIP{result.wcs.sip.a_order}'
    return [model, f'{np.median(times):.2f}', *(f'{v:.4f}' for v in np.median(errors, axis=0))]


def main() -> None:
    """Measure solve times after one untimed warm-up."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path, default=Path('barnard.csv'))
    parser.add_argument('--output', type=Path, help='Write the measured table as CSV')
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    stale, sky, mag = _catalog(args.catalog)
    truth = _plate()
    image = _expose(truth, sky, mag)
    stars = daofind(image, threshold=5, background=100., noise=np.sqrt(116.), fwhm=4.)
    xy = np.column_stack((np.asarray(stars['x']), np.asarray(stars['y'])))
    flux = np.asarray(stars['flux'])
    print(f'{len(xy)} detections, native kernels: {HAS_C_EXT}')
    rows = [['Solver', 'Plate', 'ms', 'Median', 'P95', 'Corner']]
    with TemporaryDirectory() as tmp:
        cases = _cases(xy, flux, sky, mag, stale)
        if shutil.which('solve-field') and shutil.which('build-astrometry-index'):
            cases = chain(cases, _external(Path(tmp), xy, flux, sky, mag))
        else:
            print('Astrometry.net skipped (solve-field and build-astrometry-index required)')
        print(*rows[0], sep=' | ')
        for name, solve in cases:
            row = [name, *_measure(solve, truth, args.repeats)]
            print(*row, sep=' | ')
            rows.append(row)

    if args.output:
        with args.output.open('w', newline='') as stream:
            csv.writer(stream, lineterminator='\n').writerows(rows)


if __name__ == '__main__':
    main()
