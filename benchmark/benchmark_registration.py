"""Compare registration speed and geometric error on a Gaia stellar field."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.typing import NDArray
from skimage.transform import AffineTransform, SimilarityTransform

from astropop._typing import ImageLike
from astropop.image.register import AsterismRegister, CrossCorrelationRegister, SourceMatchingRegister
from astropop.logger import logger
from benchmark_astrometry import SHAPE, SCALE, _catalog, _plate


def _distort(xy: NDArray, enabled: bool) -> NDArray:
    """Apply a detector-fixed radial cubic with 5 arcsec corner displacement."""
    center = (np.array(SHAPE[::-1]) - 1) / 2
    uv = xy - center
    coefficient = 5 / (SCALE * np.linalg.norm(center)**3) if enabled else 0.
    return xy + coefficient * np.sum(uv**2, axis=1)[:, None] * uv


def _geometry(name: str, xy: NDArray) -> tuple[NDArray, NDArray]:
    """Move ideal star positions before applying detector distortion."""
    center = (np.array(SHAPE[::-1]) - 1) / 2
    rotation, scale = (np.deg2rad(1.5), 1.01) if name == 'rotation-scale' else (0., 1.)
    offset = [65., 65.] if name == 'bright-exit' else [7.25, -4.5]
    motion = SimilarityTransform(rotation=rotation, scale=scale)
    moved = motion(xy - center) + center + offset
    distorted = name in ('distorted-drift', 'bright-exit')
    return _distort(xy, distorted), _distort(moved, distorted)


def _render(xy: NDArray, mag: NDArray, rng: np.random.Generator, gradient: bool) -> NDArray:
    """Draw fresh noisy Moffat stars without resampling an existing exposure."""
    image = np.full(SHAPE, 100.)
    if gradient:
        image += np.linspace(0, 500, SHAPE[1])[None, :]
    power = 2.5
    width = 4 / (2 * np.sqrt(2**(1 / power) - 1))
    for (x, y), magnitude in zip(xy, mag):
        # Off-detector wings can still enter a stamp near a border.
        if not (-20 < x < SHAPE[1] + 20 and -20 < y < SHAPE[0] + 20):
            continue
        xs = slice(max(0, int(x) - 20), min(SHAPE[1], int(x) + 21))
        ys = slice(max(0, int(y) - 20), min(SHAPE[0], int(y) + 21))
        yy, xx = np.mgrid[ys, xs]
        r2 = ((xx - x)**2 + (yy - y)**2) / width**2
        flux = 10**(.4 * (27 - magnitude))
        image[ys, xs] += flux * (power - 1) / (np.pi * width**2) * (1 + r2)**(-power)
    return rng.poisson(image) + rng.normal(0, 4, SHAPE)


Registration = AsterismRegister | CrossCorrelationRegister | SourceMatchingRegister


def _methods(window: tuple[slice, slice] | None) -> list[tuple[str, Registration]]:
    """Exercise the public registration classes with their default detector."""
    methods: list[tuple[str, Registration]] = [(f'Correlation {n}', CrossCorrelationRegister(upsample_factor=n, window=window)) for n in (1, 10, 100)]
    return methods + [('Source matching', SourceMatchingRegister(window=window)),
                      ('QuadHash', AsterismRegister(window=window))]


def _error(model: AffineTransform | SimilarityTransform, name: str) -> list[float]:
    """Evaluate true reference-to-moving coordinates in their shared footprint."""
    grid = np.linspace(0, SHAPE[0] - 1, 33)
    xx, yy = np.meshgrid(grid, grid)
    ideal = np.column_stack((xx.ravel(), yy.ravel()))
    reference, moving = _geometry(name, ideal)
    shared = ((reference >= 0) & (reference <= np.array(SHAPE[::-1]) - 1)
              & (moving >= 0) & (moving <= np.array(SHAPE[::-1]) - 1)).all(axis=1)
    residual = np.linalg.norm(model(reference[shared]) - moving[shared], axis=1)
    ref_center, mov_center = _geometry(name, np.array([[(SHAPE[1] - 1) / 2, (SHAPE[0] - 1) / 2]]))
    center_error = np.linalg.norm(model(ref_center) - mov_center)
    if not np.isfinite(residual).all() or not np.isfinite(center_error):
        raise RuntimeError('Non-finite transform predictions')
    return [float(center_error), float(np.percentile(residual, 95)), float(np.max(residual))]


def _measure(register: Registration, images: list[tuple[ImageLike, ImageLike]], name: str) -> list[str]:
    """Time estimation separately from the complete image and mask resampling."""
    estimates, totals, errors, failures = [], [], [], []
    # Warm the same estimator on the first pair without counting its time.
    try:
        register.register_image(*images[0])
    except (RuntimeError, ValueError):
        pass
    for reference, moving in images:
        try:
            start = perf_counter()
            register.compute_transform(reference, moving)
            estimate_ms = (perf_counter() - start) * 1000
            start = perf_counter()
            _, _, model = register.register_image(reference, moving)
            total_ms = (perf_counter() - start) * 1000
            errors.append(_error(model, name))
            estimates.append(estimate_ms)
            totals.append(total_ms)
        except (RuntimeError, ValueError) as exc:
            failures.append(str(exc))
    accuracy = np.median(errors, axis=0) if errors else [np.nan] * 3
    timing = [np.median(estimates), np.median(totals)] if errors else [np.nan] * 2
    return [*(f'{v:.2f}' for v in timing), f'{len(errors)}/{len(images)}',
            *(f'{v:.4f}' for v in accuracy), ' | '.join(sorted(set(failures)))]


def main() -> None:
    """Build paired exposures once and pass identical pixels to every method."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path, default=Path('barnard.csv'))
    parser.add_argument('--repeats', type=int, default=5, help='Number of independent noise realizations')
    parser.add_argument('--output', type=Path, default=Path('registration.csv'))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    logger.setLevel('ERROR')
    _, sky, mag = _catalog(args.catalog)
    linear = _plate()
    linear.sip = None
    linear.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    xy = np.asarray(linear.world_to_pixel(sky)).T
    cases = ['translation', 'sky-gradient', 'rotation-scale', 'distorted-drift', 'bright-exit']
    header = ['Case', 'Method', 'Region', 'Estimate_ms', 'Register_ms', 'Returned', 'Center_px', 'P95_px', 'Max_px', 'Errors']
    with args.output.open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(header)
        for i, name in enumerate(cases):
            field = xy.copy()
            if name == 'bright-exit':
                # Relocate only the dominant star to expose loss at the border.
                field[0] = [970, 970]
            reference, moving = _geometry(name, field)
            images = []
            for repeat in range(args.repeats):
                rng = np.random.default_rng(5200 + i * 100 + repeat)
                images.append((_render(reference, mag, rng, False), _render(moving, mag, rng, name == 'sky-gradient')))
            for region, window in [('Full', None), ('512 square', (slice(256, 768), slice(256, 768)))]:
                for method, register in _methods(window):
                    row = [name, method, region, *_measure(register, images, name)]
                    writer.writerow(row)
                    stream.flush()
                    print(*row, sep=' | ', flush=True)


if __name__ == '__main__':
    main()
