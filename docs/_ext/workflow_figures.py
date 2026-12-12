"""Render the numerical workflows, reusing their RST source for Sphinx figures."""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Iterator

import matplotlib.pyplot as plt
import numpy as np

if TYPE_CHECKING:
    from astropy import units as u
    from astropy.table import Table
    from astropy.wcs import WCS
    from astropop.framedata import FrameData
    from astropop._typing import ImageLike
    from astropop.polarimetry import StokesParameters
    from matplotlib.figure import Figure
    from matplotlib.animation import FuncAnimation
    from sphinx.application import Sphinx

# Notebook figures use the live results of preceding cells. Sphinx wrappers
# replay those same examples in an isolated directory, without testing helpers.
NOTEBOOK_PLOTS = {
    'plot_observations': 'draw_observations(frame)',
    'plot_beam_image': 'draw_beam_image(first_image, detections, pair)',
    'plot_polarimetry': 'draw_polarimetry(psi, result)',
    'plot_quarterwave': 'draw_polarimetry(quarter_psi, quarter_result)',
    'plot_bias': 'draw_bias(master_bias, first_bias)',
    'plot_flat': 'draw_flat(master_flat)',
    'plot_flat_normalization': 'draw_flat_normalization(normalized_flats, levels, master_flat)',
    'plot_flat_validation': 'draw_flat_validation(validation_residual)',
    'plot_science': 'draw_science(calibrated[0], combined, science_files[0])',
    'plot_calibration_stages': 'draw_calibration_stages(frame, bias_subtracted, corrected)',
    'plot_photometry_image': 'draw_photometry_image(image)',
    'plot_photometry_sky_and_sources': 'draw_photometry_sky_and_sources(image, sky, rms, sources)',
    'plot_photometry_annulus_zoom': 'draw_photometry_annulus_zoom(image, sources[0])',
    'plot_photometry': 'draw_photometry(image, sky, selected, truth)',
    'plot_beam_fluxes': 'draw_beam_fluxes(beams)',
    'plot_light_curve_field': 'draw_light_curve_field(frames[0], x0, y0, finder)',
    'plot_light_curve': 'draw_light_curve(curve, truth)',
    'plot_comparison_curves': 'draw_comparison_curves(curve, comparisons, finder["id"][1:])',
    'plot_astrometry_matches': ('draw_astrometry_matches(inputs / "combined.fits", measured, '
                                'x_guess, y_guess, nearest, usable)'),
    'plot_astrometry': 'draw_astrometry(x, y, east, north, fit_rows, check_rows)',
    'plot_photometric_calibration': ('draw_photometric_calibration(standards, offsets, '
                                   'offset_error, zero_point, zero_point_error, calibrated, '
                                   'calibrated_error, calibrators, check)'),
}


@contextmanager
def example(page: str) -> Iterator[dict[str, object]]:
    """Prepare a temporary dataset and evaluate only the guide's visible examples."""
    from tutorial_data import generate_dataset
    from tutorial_notebooks import execute_workflow

    with TemporaryDirectory() as temporary:
        data = Path(temporary) / 'data'
        generate_dataset(data, include_extras=page in {
            'light_curve', 'astrometric_calibration', 'photometric_calibration', 'polarimetry', 'quarterwave'})
        yield execute_workflow(page, data)


def draw_beam_image(image: FrameData, detections: Table, pair: np.void) -> Figure:
    """Show the actual detected beam positions and photometry apertures."""
    from matplotlib.patches import Circle

    fig, ax = plt.subplots(figsize=(5.5, 4.5), layout='constrained')
    shown = ax.imshow(image.data, origin='lower', cmap='gray')
    fig.colorbar(shown, ax=ax, label='Pixel value (electron)')
    for key, name, color in [('o', 'Ordinary', 'C0'), ('e', 'Extraordinary', 'C1')]:
        row = detections[pair[key]]
        position = row['x'], row['y']
        for radius in [6, 9, 12]:
            ax.add_patch(Circle(position, radius, fill=False, color=color,
                                linestyle='-' if radius == 6 else '--'))
        ax.annotate(name, position, xytext=(0, 16), textcoords='offset points',
                    ha='center', color=color)
    ax.set(xlabel='Column x (pixel)', ylabel='Row y (pixel)')
    return fig


def plot_beam_image() -> Figure:
    """Render image-to-beam measurement from the maintained tutorial source."""
    with example('polarimetry') as ns:
        return draw_beam_image(ns['first_image'], ns['detections'], ns['pair'])


def draw_polarimetry(psi: np.ndarray, result: StokesParameters) -> Figure:
    """Draw the recovered modulation from the currently loaded beam measurements."""
    from guide_figures import plot_polarimetry

    return plot_polarimetry(psi, result)


def plot_polarimetry() -> Figure:
    """Render image-extracted beam modulation using the published calculations."""
    with example('polarimetry') as ns:
        return draw_polarimetry(ns['psi'], ns['result'])


def plot_quarterwave() -> Figure:
    """Replay the noisy quarter-wave workflow through the shared plot function."""
    with example('quarterwave') as ns:
        return draw_polarimetry(ns['quarter_psi'], ns['quarter_result'])


def draw_beam_fluxes(beams: Table) -> Figure:
    """Inspect the measured beams before applying normalization and a Stokes fit."""
    angle = np.asarray(beams['angle_deg'])
    ordinary = np.asarray(beams['ordinary'])
    extraordinary = np.asarray(beams['extraordinary'])
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 5), sharex=True, layout='constrained')
    for values, error, name in [(ordinary, beams['ordinary_error'], 'Ordinary'),
                                 (extraordinary, beams['extraordinary_error'], 'Extraordinary')]:
        axes[0].errorbar(angle, values, yerr=error, fmt='o-', capsize=3, label=name)
    axes[0].set(ylabel='Sky-subtracted beam flux (electron)', title='Measured beam fluxes')
    axes[0].legend()
    axes[1].plot(angle, (ordinary - extraordinary) / (ordinary + extraordinary), 'o-')
    axes[1].axhline(0, color='black', lw=0.8)
    axes[1].set(xlabel='Retarder angle (degree)', ylabel='Raw (O − E) / (O + E)',
                title='Before beam-normalization correction or model fitting')
    return fig


def plot_beam_fluxes() -> Figure:
    """Replay the image-extracted half-wave beam measurements."""
    with example('polarimetry') as ns:
        return draw_beam_fluxes(ns['beams'])


def draw_observations(frame: FrameData) -> Figure:
    """Show a raw field and its large-scale column profile."""
    from astropy.visualization import simple_norm

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout='constrained')
    axes[0].imshow(frame.data, origin='lower', cmap='gray',
                    norm=simple_norm(frame.data, 'asinh', percent=99.5))
    axes[0].set(title='Raw science exposure', xlabel='x (pixel)', ylabel='y (pixel)')
    axes[1].plot(np.median(frame.data, axis=0))
    axes[1].set(title='Median over image rows', xlabel='Column x (pixel)', ylabel='Signal (ADU)')
    return fig


def plot_observations() -> Figure:
    """Render observation inspection using the published calculations."""
    with example('observations') as ns:
        return draw_observations(ns['frame'])


def draw_bias(master: FrameData, raw: FrameData) -> Figure:
    """Show detector structure, column profiles and single-input residuals."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout='constrained')
    fig.get_layout_engine().set(wspace=0.20)
    image = axes[0].imshow(master.data, origin='lower', cmap='viridis')
    fig.colorbar(image, ax=axes[0], label='Bias (ADU)', shrink=0.8)
    axes[0].set(title='Master bias', xlabel='x (pixel)', ylabel='y (pixel)')
    axes[1].plot(np.median(raw.data, axis=0), alpha=0.6, label='One exposure')
    axes[1].plot(np.median(master.data, axis=0), label='Master bias')
    axes[1].set(title='Median over image rows', xlabel='Column x (pixel)', ylabel='Bias (ADU)')
    axes[1].legend()
    residual = raw.data - master.data
    axes[2].hist(residual.ravel(), bins=60, histtype='step', color='C0')
    axes[2].axvline(0, color='black', lw=0.8)
    axes[2].set(title=f'Input − master: std = {np.std(residual):.2f} ADU',
                xlabel='Residual (ADU)', ylabel='Pixel count')
    return fig


def plot_bias() -> Figure:
    """Render master-bias construction using the published calculations."""
    with example('master_bias') as ns:
        return draw_bias(ns['master_bias'], ns['first_bias'])


def draw_flat(master: FrameData) -> Figure:
    """Separate the broad response gradient from localized detector structure."""
    from matplotlib.patches import Rectangle

    pixels = master.data
    # A column-median division is a display diagnostic, not a new calibration.
    column_profile = np.median(pixels, axis=0)
    local_structure = 100 * (pixels / column_profile - 1)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout='constrained')
    span = np.max(np.abs(np.percentile(pixels, [1, 99]) - 1))
    shown = axes[0].imshow(pixels, origin='lower', cmap='RdBu_r', vmin=1-span, vmax=1+span)
    fig.colorbar(shown, ax=axes[0], label='Relative response', shrink=0.8)
    axes[0].add_patch(Rectangle((109.5, 39.5), 120, 100, fill=False, ec='black', lw=1.5))
    axes[0].set(title='Master flat: full response', xlabel='Column x (pixel)', ylabel='Row y (pixel)')

    # Keep the cutout in full-detector coordinates; its edges are half-integers.
    cutout = local_structure[40:140, 110:230]
    shown = axes[1].imshow(cutout, origin='lower', cmap='RdBu_r', vmin=-9, vmax=9,
                           extent=(109.5, 229.5, 39.5, 139.5))
    fig.colorbar(shown, ax=axes[1], label='Departure from column median (%)', shrink=0.8)
    axes[1].set(title='Dust region: gradient divided out',
                xlabel='Column x (pixel)', ylabel='Row y (pixel)')

    axes[2].hist(pixels.ravel(), bins=60, histtype='step', color='C0')
    axes[2].axvline(1, color='black', ls='--', label='Unit response')
    axes[2].set(title='Response distribution', xlabel='Relative response', ylabel='Pixel count')
    axes[2].legend(fontsize='small')
    return fig


def plot_flat() -> Figure:
    """Render flat normalization using the published calculations."""
    with example('master_flat') as ns:
        return draw_flat(ns['master_flat'])


def draw_flat_normalization(flats: list[FrameData], levels: list[float],
                             master: FrameData) -> Figure:
    """Show illumination differences before normalization and residuals after it."""
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, layout='constrained')
    rows = slice(80, 101)
    residual_profiles = []
    for index, flat in enumerate(flats):
        # Recover the bias-subtracted ADU scale from the stored normalization.
        profile = np.median(flat.data[rows], axis=0)
        axes[0].plot(profile * levels[index], label=f'Flat {index}: {levels[index]:.0f} ADU')
        residual = 100 * (flat.data[rows] / master.data[rows] - 1)
        # Summarize 21 rows by eight columns per tile, retaining exposure identity.
        residual_profiles.append(np.median(residual.reshape(21, -1, 8), axis=(0, 2)))
    axes[0].set(ylabel='Median signal (ADU)', title='Before normalization: rows 80–100')
    axes[0].legend(ncol=2, fontsize='small')
    residual_profiles = np.asarray(residual_profiles)
    limit = np.max(np.abs(residual_profiles))
    width = master.shape[1]
    shown = axes[1].imshow(residual_profiles, origin='lower', aspect='auto',
                           interpolation='nearest', cmap='RdBu_r', vmin=-limit, vmax=limit,
                           extent=(-0.5, width - 0.5, -0.5, len(flats) - 0.5))
    fig.colorbar(shown, ax=axes[1], label='Normalized input / master − 1 (%)', shrink=0.85)
    axes[1].set(xlabel='Column x (pixel)', ylabel='Flat exposure index',
                yticks=range(len(flats)), xlim=(-0.5, width - 0.5),
                title='After normalization: residuals in eight-column bins')
    return fig


def plot_flat_normalization() -> Figure:
    """Replay the measured flat levels and normalized inputs from the tutorial."""
    with example('master_flat') as ns:
        return draw_flat_normalization(ns['normalized_flats'], ns['levels'], ns['master_flat'])


def draw_flat_validation(residual: ImageLike) -> Figure:
    """Inspect a withheld flat divided by a master made from the other inputs."""
    residual = np.asarray(residual)
    # Symmetric percentile limits emphasize structure without hiding histogram tails.
    limit = np.percentile(np.abs(residual[np.isfinite(residual)]), 99)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout='constrained')
    shown = axes[0].imshow(residual, origin='lower', cmap='RdBu_r', vmin=-limit, vmax=limit)
    fig.colorbar(shown, ax=axes[0], label='Flat 0 / other-five master − 1 (%)', shrink=0.8)
    axes[0].set(title='Withheld flat: residual map', xlabel='Column x (pixel)', ylabel='Row y (pixel)')
    axes[1].hist(residual[np.isfinite(residual)], bins=70, histtype='step', color='C0')
    axes[1].axvline(0, color='black', ls='--')
    axes[1].set(title=f'Withheld residual: std = {np.nanstd(residual):.2f}%',
                xlabel='Residual (%)', ylabel='Pixel count')
    return fig


def plot_flat_validation() -> Figure:
    """Replay the tutorial's withheld-exposure consistency check."""
    with example('master_flat') as ns:
        return draw_flat_validation(ns['validation_residual'])


def draw_calibration_stages(raw: FrameData, subtracted: FrameData,
                             corrected: FrameData) -> Figure:
    """Inspect additive subtraction before multiplicative flat correction."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), layout='constrained')
    for label, frame in [('Raw', raw), ('Bias subtracted', subtracted),
                          ('Flat corrected', corrected)]:
        axes[0].plot(np.median(frame.data, axis=0), label=label)
        axes[1].plot(np.median(frame.uncertainty, axis=0), label=label)
    axes[0].set(ylabel='Median signal (ADU)', title='Nominal calibration stages')
    axes[1].set(ylabel='Median standard uncertainty (ADU)', title='Propagated errors')
    for ax in axes:
        ax.set_xlabel('Column x (pixel)')
        ax.legend(fontsize='small')
    return fig


def plot_calibration_stages() -> Figure:
    """Replay the last science exposure's individual calibration steps."""
    with example('science_reduction') as ns:
        return draw_calibration_stages(ns['frame'], ns['bias_subtracted'], ns['corrected'])


def draw_science(first: FrameData, combined: FrameData, path: Path) -> Figure:
    """Compare one exposure before/after calibration and the registered stack."""
    from astropy.io import fits
    from astropy.visualization import simple_norm

    raw = fits.getdata(path, memmap=False)
    norm = simple_norm(combined.data, 'asinh', percent=99.5)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout='constrained')
    for ax, pixels, title in zip(axes, [raw, first.data, combined.data],
                                 ['Raw exposure', 'Bias/flat corrected', 'Registered clipped mean']):
        ax.imshow(pixels, origin='lower', cmap='gray', norm=norm)
        ax.set(title=title, xlabel='x (pixel)', ylabel='y (pixel)')
    return fig


def plot_science() -> Figure:
    """Render science calibration using the published calculations."""
    with example('science_reduction') as ns:
        return draw_science(ns['calibrated'][0], ns['combined'], ns['science_files'][0])


def registration_animation(calibrated: list[FrameData],
                             aligned: list[FrameData]) -> FuncAnimation:
    """Animate one measured star before and after the tutorial's registration."""
    from astropy.visualization import simple_norm
    from matplotlib.animation import FuncAnimation
    from matplotlib.patches import FancyArrowPatch
    from photutils.centroids import centroid_2dg, centroid_sources
    from astropop.photometry import background, daofind

    reference = calibrated[0]
    sky, noise = background(reference.data, box_size=32)
    sources = daofind(reference.data, threshold=5, background=sky, noise=noise, fwhm=4.24)
    central = sources[(sources['x'] > 32) & (sources['x'] < 224)
                       & (sources['y'] > 32) & (sources['y'] < 224)]
    star = central[np.argmax(central['flux'])]
    x0, y0 = float(star['x']), float(star['y'])
    shifts = np.array([[frame.meta['astropop registration_shift_x'],
                        frame.meta['astropop registration_shift_y']] for frame in aligned])

    # Measure the star in each image; do not draw an assumed stationary centroid.
    def positions(frames: list[FrameData], offsets: np.ndarray) -> np.ndarray:
        """Refine the same star near its predicted position in each exposure."""
        found = []
        for frame, (dx, dy) in zip(frames, offsets):
            x, y = centroid_sources(frame.data, [x0 + dx], [y0 + dy], box_size=11,
                                     mask=frame.mask, centroid_func=centroid_2dg)
            found.append([float(x[0]), float(y[0])])
        return np.asarray(found)

    before = positions(calibrated, shifts)
    after = positions(aligned, np.zeros_like(shifts))
    center = before[0]
    xc, yc = np.rint(center).astype(int)
    section = (slice(yc - 7, yc + 8), slice(xc - 7, xc + 8))
    extent = (xc - 7.5, xc + 7.5, yc - 7.5, yc + 7.5)
    norm = simple_norm(reference.data[section], 'asinh', percent=100)
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.3), layout='constrained')
    images, markers, labels = [], [], []
    for ax, title in zip(axes, ['Before registration', 'After registration']):
        images.append(ax.imshow(reference.data[section], origin='lower', extent=extent,
                                 cmap='gray', norm=norm, interpolation='nearest'))
        ax.plot(*center, '+', color='cyan', ms=14, mew=1.5, label='Frame 0 position')
        markers.append(ax.plot([], [], 'o', mfc='none', mec='orange', ms=12,
                                label='Measured centroid')[0])
        labels.append(ax.text(0.03, 0.97, '', transform=ax.transAxes, va='top',
                               color='white', fontsize=9,
                               bbox={'facecolor': 'black', 'alpha': 0.7, 'edgecolor': 'none'}))
        ax.set(title=title, xlabel='Column x (pixel)', ylabel='Row y (pixel)')
    arrow = FancyArrowPatch(center, center, arrowstyle='-|>', mutation_scale=14,
                            color='orange', lw=2, shrinkA=0, shrinkB=0)
    axes[0].add_patch(arrow)
    fig.colorbar(images[0], ax=list(axes), label='Signal (ADU)', shrink=0.8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncol=2)
    title = fig.suptitle('')

    def update(index: int) -> None:
        """Show each exposure without changing its pixel data or display scale."""
        for image, marker, label, frames, measured in zip(
                images, markers, labels, [calibrated, aligned], [before, after]):
            image.set_data(frames[index].data[section])
            marker.set_data([measured[index, 0]], [measured[index, 1]])
            dx, dy = measured[index] - center
            label.set_text(f'Centroid offset from frame 0\nΔx={dx:+.2f}, Δy={dy:+.2f} px')
        arrow.set_positions(center, before[index])
        arrow.set_visible(index != 0)
        title.set_text(f'Exposure {index + 1} / {len(calibrated)}: same star, fixed detector coordinates')

    return FuncAnimation(fig, update, frames=len(calibrated), interval=850, repeat=True)


def save_registration_gif(calibrated: list[FrameData], aligned: list[FrameData],
                           filename: Path) -> Path:
    """Save the measured drift comparison with Pillow, closing its figure afterward."""
    from matplotlib.animation import PillowWriter

    animation = registration_animation(calibrated, aligned)
    try:
        animation.save(filename, writer=PillowWriter(fps=1.2), dpi=100)
    finally:
        plt.close(animation._fig)
    return filename


def draw_photometry_image(image: FrameData) -> Figure:
    """Display the loaded combined image before background estimation."""
    from astropy.visualization import simple_norm

    fig, ax = plt.subplots(figsize=(5.6, 4.4), layout='constrained')
    shown = ax.imshow(image.data, origin='lower', cmap='gray',
                      norm=simple_norm(image.data, 'asinh', percent=99.5))
    fig.colorbar(shown, ax=ax, label='Signal (ADU)', shrink=0.85)
    ax.set(title='Loaded combined image', xlabel='x (pixel)', ylabel='y (pixel)')
    return fig


def plot_photometry_image() -> Figure:
    """Render the input combined image from the photometry tutorial."""
    with example('photometry') as ns:
        return draw_photometry_image(ns['image'])


def draw_photometry_sky_and_sources(image: FrameData, sky: ImageLike, rms: ImageLike,
                                    sources: Table) -> Figure:
    """Inspect sky and noise maps before interpreting source detections."""
    from astropy.visualization import simple_norm
    from matplotlib.patches import Circle

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout='constrained')
    sky_shown = axes[0].imshow(sky, origin='lower', cmap='viridis')
    fig.colorbar(sky_shown, ax=axes[0], label='Sky (ADU)', shrink=0.85)
    axes[0].set(title='Estimated sky background', xlabel='x (pixel)', ylabel='y (pixel)')
    shown = axes[1].imshow(rms, origin='lower', cmap='magma')
    fig.colorbar(shown, ax=axes[1], label='RMS (ADU)', shrink=0.85)
    axes[1].set(title='Estimated background RMS', xlabel='x (pixel)', ylabel='y (pixel)')

    subtracted = image.data - sky
    axes[2].imshow(subtracted, origin='lower', cmap='gray',
                   norm=simple_norm(subtracted, 'asinh', percent=99.5))
    for index, row in enumerate(sources):
        axes[2].add_patch(Circle((row['x'], row['y']), 8, fill=False,
                                 color='cyan', lw=1.0))
        axes[2].annotate(str(index), (row['x'], row['y']),
                         xytext=(7, 7), textcoords='offset points',
                         color='cyan', fontsize=8)
    axes[2].set(title=f'Detected sources ({len(sources)})',
                xlabel='x (pixel)', ylabel='y (pixel)')
    return fig


def plot_photometry_sky_and_sources() -> Figure:
    """Render sky map and source detections from the photometry tutorial."""
    with example('photometry') as ns:
        return draw_photometry_sky_and_sources(ns['image'], ns['sky'], ns['rms'], ns['sources'])


def draw_photometry_annulus_zoom(image: FrameData, source: np.void,
                                 half_size: int=18) -> Figure:
    """Show a zoomed, annotated view of one star with aperture and sky annulus."""
    from astropy.visualization import simple_norm
    from matplotlib.patches import Circle

    xc, yc = float(source['x']), float(source['y'])
    x0 = max(int(round(xc)) - half_size, 0)
    x1 = min(int(round(xc)) + half_size + 1, image.shape[1])
    y0 = max(int(round(yc)) - half_size, 0)
    y1 = min(int(round(yc)) + half_size + 1, image.shape[0])
    cutout = image.data[y0:y1, x0:x1]

    fig, ax = plt.subplots(figsize=(5.0, 4.4), layout='constrained')
    shown = ax.imshow(cutout, origin='lower', cmap='viridis',
                      extent=(x0 - 0.5, x1 - 0.5, y0 - 0.5, y1 - 0.5),
                      norm=simple_norm(cutout, 'asinh', percent=99.5))
    fig.colorbar(shown, ax=ax, label='Signal (ADU)', shrink=0.85)

    ax.plot(xc, yc, '+', color='white', ms=10, mew=1.5)
    ax.add_patch(Circle((xc, yc), 6.0, fill=False, ec='cyan', lw=2.0,
                        label='Aperture (r = 6 px)'))
    ax.add_patch(Circle((xc, yc), 9.0, fill=False, ec='#ff7f0e', lw=1.8,
                        ls='--', label='Sky annulus (9–13 px)'))
    ax.add_patch(Circle((xc, yc), 13.0, fill=False, ec='#ff7f0e', lw=1.8, ls='--'))

    # Annotate aperture and annulus radii directly on the cutout.
    ax.annotate('r = 6 px', xy=(xc + 6.0, yc), xytext=(xc + 7.5, yc - 10.5),
                color='cyan', fontsize=8.5, fontweight='bold',
                arrowprops={'arrowstyle': '->', 'color': 'cyan', 'lw': 1.2})
    ax.annotate('sky: 9–13 px', xy=(xc - 11.0, yc), xytext=(xc - 16.5, yc + 13.5),
                color='#ffbe76', fontsize=8.5, fontweight='bold',
                arrowprops={'arrowstyle': '->', 'color': '#ff7f0e', 'lw': 1.2})

    ax.set(title='Single-star aperture and sky annulus',
           xlabel='x (pixel)', ylabel='y (pixel)')
    ax.legend(loc='lower right', fontsize='x-small', framealpha=0.85)
    return fig


def plot_photometry_annulus_zoom() -> Figure:
    """Render an annotated zoom of the first star from the photometry tutorial."""
    with example('photometry') as ns:
        return draw_photometry_annulus_zoom(ns['image'], ns['sources'][0])


def draw_photometry(image: FrameData, sky: np.ndarray, measured: Table, truth: Table) -> Figure:
    """Show apertures, background and recovery against unused injected source truth."""
    from astropy.visualization import simple_norm
    from matplotlib.patches import Circle

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout='constrained')
    axes[0].imshow(image.data, origin='lower', cmap='gray',
                    norm=simple_norm(image.data, 'asinh', percent=99.5))
    for row in measured:
        for radius, color in [(6, 'cyan'), (9, 'orange'), (13, 'orange')]:
            axes[0].add_patch(Circle((row['x'], row['y']), radius, fill=False, color=color, lw=0.7))
    axes[0].set_title('Apertures and sky annuli')
    sky_image = axes[1].imshow(sky, origin='lower', cmap='viridis')
    axes[1].set_title('Estimated sky')
    fig.colorbar(sky_image, ax=axes[1], label='ADU', shrink=0.8)
    d2 = (np.asarray(measured['x'])[:, None] - truth['x'])**2
    d2 += (np.asarray(measured['y'])[:, None] - truth['y'])**2
    injected = truth['flux'][np.argmin(d2, axis=1)]
    axes[2].errorbar(injected, 100 * (measured['flux'] / injected - 1),
                     yerr=100 * measured['flux_error'] / injected, fmt='o')
    axes[2].axhline(0, color='0.5', linestyle='--')
    axes[2].set(title='Simulation recovery', xlabel='Injected flux (ADU)', ylabel='Flux residual (%)')
    for ax in axes[:2]:
        ax.set(xlabel='x (pixel)', ylabel='y (pixel)')
    return fig


def plot_photometry() -> Figure:
    """Render aperture measurements using the published calculations."""
    with example('photometry') as ns:
        return draw_photometry(ns['image'], ns['sky'], ns['selected'], ns['truth'])


def draw_light_curve_field(frame: FrameData, x0: np.ndarray, y0: np.ndarray,
                           finder: Table) -> Figure:
    """Display the first time-series frame with target and comparison stars labeled."""
    from astropy.visualization import simple_norm
    from matplotlib.patches import Circle

    fig, ax = plt.subplots(figsize=(5.6, 4.4), layout='constrained')
    shown = ax.imshow(frame.data, origin='lower', cmap='gray',
                      norm=simple_norm(frame.data, 'asinh', percent=99.5))
    fig.colorbar(shown, ax=ax, label='Signal (ADU)', shrink=0.85)
    for x, y, star_id, role in zip(x0, y0, finder['id'], finder['role']):
        is_target = role == 'target'
        color = 'cyan' if is_target else '#ff7f0e'
        ax.add_patch(Circle((x, y), 9, fill=False, ec=color, lw=1.6))
        ax.annotate(f'{star_id} ({role})', (x, y),
                    xytext=(9, 8), textcoords='offset points',
                    color=color, fontsize=8, fontweight='bold' if is_target else 'normal')
    ax.set(title='First time-series exposure: target and comparisons',
           xlabel='x (pixel)', ylabel='y (pixel)')
    return fig


def plot_light_curve_field() -> Figure:
    """Render the identified target and comparison stars from the light-curve tutorial."""
    with example('light_curve') as ns:
        return draw_light_curve_field(ns['frames'][0], ns['x0'], ns['y0'], ns['finder'])


def draw_light_curve(curve: Table, truth: Table) -> Figure:
    """Compare shared throughput and the recovered differential variability."""
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 5.4), sharex=True, layout='constrained')
    axes[0].plot(curve['elapsed_min'], curve['target_relative'], 'o-', label='Target')
    axes[0].plot(curve['elapsed_min'], curve['ensemble'], 's--', label='Comparison ensemble')
    axes[0].set(ylabel='Normalized flux', title='Individual-exposure photometry')
    axes[0].legend(fontsize='small')
    axes[1].errorbar(curve['elapsed_min'], curve['relative_flux'],
                     yerr=curve['flux_error'], fmt='o', label='Differential target')
    axes[1].plot(truth['elapsed_minutes'], truth['relative_flux'], '--', label='Injected variability')
    axes[1].set(xlabel='Elapsed mid-exposure time (min, UTC)', ylabel='Differential flux')
    axes[1].legend(fontsize='small')
    for ax in axes:
        ax.grid(alpha=0.2)
    return fig


def plot_light_curve() -> Figure:
    """Render the time series using the published calculations."""
    with example('light_curve') as ns:
        return draw_light_curve(ns['curve'], ns['truth'])


def draw_comparison_curves(curve: Table, comparisons: np.ndarray,
                            identifiers: np.ndarray) -> Figure:
    """Inspect each comparison against an ensemble that excludes that star."""
    count = comparisons.shape[1]
    if count < 2:
        raise ValueError('At least two comparison stars are needed for this diagnostic.')
    others = (comparisons.sum(axis=1)[:, None] - comparisons) / (count - 1)
    ratios = comparisons / others
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(7.5, 5.4),
                             layout='constrained')
    for index, identifier in enumerate(identifiers):
        axes[0].plot(curve['elapsed_min'], comparisons[:, index], 'o-', label=str(identifier))
        axes[1].plot(curve['elapsed_min'], ratios[:, index], 'o-', label=str(identifier))
    axes[0].set(ylabel='Flux / own median', title='Individual comparison measurements')
    axes[1].axhline(1, color='0.4', linestyle='--', linewidth=1)
    axes[1].set(xlabel='Elapsed mid-exposure time (min, UTC)',
                ylabel='Star / other comparisons', title='Exclude each star from its reference')
    for ax in axes:
        ax.legend(fontsize='small')
        ax.grid(alpha=0.2)
    return fig


def plot_comparison_curves() -> Figure:
    """Replay the tutorial and call the same helper used by notebook cells."""
    with example('light_curve') as ns:
        return draw_comparison_curves(ns['curve'], ns['comparisons'], ns['finder']['id'][1:])


def draw_astrometry_matches(image_path: Path, measured: Table, x_guess: np.ndarray,
                            y_guess: np.ndarray, nearest: np.ndarray,
                            usable: np.ndarray) -> Figure:
    """Overlay rough-WCS predictions and matched detections before fitting."""
    from astropy.visualization import simple_norm
    from astropop.framedata import read_framedata

    image = read_framedata(image_path)
    fig, ax = plt.subplots(figsize=(5.6, 4.4), layout='constrained')
    ax.imshow(image.data, origin='lower', cmap='gray',
              norm=simple_norm(image.data, 'asinh', percent=99.5))
    ax.scatter(x_guess, y_guess, s=65, facecolors='none', edgecolors='#ff7f0e',
               linewidths=1.4, label='Rough WCS prediction')
    ax.scatter(measured['x'][nearest[usable]], measured['y'][nearest[usable]],
               s=35, marker='x', color='cyan', linewidths=1.4,
               label='Matched detection')
    for gx, gy, dx, dy in zip(x_guess[usable], y_guess[usable],
                              measured['x'][nearest[usable]],
                              measured['y'][nearest[usable]]):
        ax.plot([gx, dx], [gy, dy], color='white', lw=0.8, alpha=0.8)
    ax.set(title='Initial association before TAN WCS fit',
           xlabel='x (pixel)', ylabel='y (pixel)')
    ax.legend(loc='upper right', fontsize='x-small', framealpha=0.85)
    return fig


def plot_astrometry_matches() -> Figure:
    """Render initial rough-WCS matching from the astrometry tutorial."""
    with example('astrometric_calibration') as ns:
        return draw_astrometry_matches(ns['inputs'] / 'combined.fits', ns['measured'],
                                       ns['x_guess'], ns['y_guess'],
                                       ns['nearest'], ns['usable'])


def draw_astrometry(x: np.ndarray, y: np.ndarray, east: u.Quantity, north: u.Quantity,
                    fit: np.ndarray, check: np.ndarray) -> Figure:
    """Locate fit/check stars and display their angular WCS residuals."""
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), layout='constrained')
    fig.get_layout_engine().set(wspace=0.25)
    axes[1].xaxis.set_major_locator(MaxNLocator(5))
    axes[1].yaxis.set_major_locator(MaxNLocator(5))
    radial = np.hypot(east.arcsec, north.arcsec)
    for rows, marker, label in [(fit, 'o', 'Fit stars'), (check, '*', 'Check stars')]:
        image = axes[0].scatter(x[rows], y[rows], c=radial[rows], cmap='viridis',
                                 vmin=0, vmax=radial.max(), marker=marker, s=85, label=label)
        axes[1].scatter(east.arcsec[rows], north.arcsec[rows], marker=marker, s=65, label=label)
    fig.colorbar(image, ax=axes[0], label='Angular residual (arcsec)', shrink=0.8)
    axes[0].set(xlabel='x (pixel)', ylabel='y (pixel)', title='References across the field',
                xlim=(0, 256), ylim=(0, 256))
    axes[1].set(xlabel='East residual (arcsec)', ylabel='North residual (arcsec)',
                title='Fitted WCS residuals')
    axes[1].axhline(0, color='0.5', linestyle='--')
    axes[1].axvline(0, color='0.5', linestyle='--')
    axes[1].legend(fontsize='small')
    return fig


def plot_astrometry() -> Figure:
    """Render offline WCS fitting using the published calculations."""
    with example('astrometric_calibration') as ns:
        return draw_astrometry(ns['x'], ns['y'], ns['east'], ns['north'],
                                ns['fit_rows'], ns['check_rows'])


def draw_photometric_calibration(standards: Table, offsets: np.ndarray,
                                 offset_error: np.ndarray, zero: float, zero_error: float,
                                 calibrated: np.ndarray, calibrated_error: np.ndarray,
                                 fit: np.ndarray, check: np.ndarray) -> Figure:
    """Display per-standard offsets, fitted zero point and a held-out check star."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout='constrained')
    for rows, marker, label in [(fit, 'o', 'Standards'), (check, '*', 'Check star')]:
        axes[0].errorbar(standards['R'][rows], offsets[rows], yerr=offset_error[rows],
                         fmt=marker, label=label)
        error = np.hypot(calibrated_error[rows], standards['R_error'][rows])
        axes[1].errorbar(standards['R'][rows], (calibrated - standards['R'])[rows],
                         yerr=error, fmt=marker, label=label)
    axes[0].axhline(zero, color='C2', label='Fitted zero point')
    axes[0].axhspan(zero - zero_error, zero + zero_error, color='C2', alpha=0.15)
    axes[0].axhline(25, color='0.4', linestyle='--', label='Injected zero point')
    axes[0].set(xlabel='Reference R (mag)', ylabel='Zero-point estimate (mag)', title='Local calibration')
    axes[1].axhline(0, color='0.4', linestyle='--')
    axes[1].set(xlabel='Reference R (mag)', ylabel='Calibrated minus reference (mag)',
                title='Calibration residuals')
    for ax in axes:
        ax.legend(fontsize='small')
        ax.grid(alpha=0.2)
    return fig


def plot_photometric_calibration() -> Figure:
    """Render zero-point fitting using the published calculations."""
    with example('photometric_calibration') as ns:
        return draw_photometric_calibration(ns['standards'], ns['offsets'], ns['offset_error'],
                                            ns['zero_point'], ns['zero_point_error'],
                                            ns['calibrated'], ns['calibrated_error'],
                                            ns['calibrators'], ns['check'])


def load_real_data(name: str) -> dict[str, np.ndarray]:
    """Download and reduce a real tutorial dataset once for its inline plots."""
    from real_data_workflows import real_data

    return real_data(name)


def north_up_east_right(pixels: ImageLike, wcs: WCS) -> tuple[np.ndarray, WCS]:
    """Regrid a celestial image onto a north-up, east-right TAN display.

    Retain the input reference frame and nominal pixel area, enclosing its
    curved footprint. Bilinear interpolation is for display, not photometry;
    pixels outside the original detector are NaN. The input WCS is unchanged.
    """
    from astropy.wcs import WCS
    from scipy.ndimage import map_coordinates

    pixels = np.asarray(pixels, dtype=float)
    height, width = pixels.shape
    display_wcs = WCS(naxis=2)
    display_wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    display_wcs.wcs.crval = wcs.wcs.crval
    display_wcs.wcs.radesys = wcs.wcs.radesys
    display_wcs.wcs.equinox = wcs.wcs.equinox
    display_wcs.wcs.crpix = [1, 1]

    # Positive scales put east to the right and north up at the tangent point.
    scale = np.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix)))
    display_wcs.wcs.cdelt = [scale, scale]

    # Sample every edge to enclose the footprint, including its SIP curvature.
    edge_x = np.linspace(-0.5, width - 0.5, 100)
    edge_y = np.linspace(-0.5, height - 0.5, 100)
    border_x = np.concatenate([edge_x, edge_x, np.full(100, -0.5),
                               np.full(100, width - 0.5)])
    border_y = np.concatenate([np.full(100, -0.5), np.full(100, height - 0.5),
                               edge_y, edge_y])
    projected = np.array(display_wcs.world_to_pixel(wcs.pixel_to_world(border_x, border_y)))
    lower = np.floor(projected.min(axis=1)).astype(int)
    upper = np.ceil(projected.max(axis=1)).astype(int)
    display_wcs.wcs.crpix -= lower

    # Inverse-map display centers to detector centers; keep unobserved areas blank.
    yy, xx = np.indices(tuple((upper - lower + 1)[::-1]))
    input_x, input_y = wcs.world_to_pixel(display_wcs.pixel_to_world(xx, yy))
    image = map_coordinates(pixels, [input_y, input_x], order=1,
                            mode='constant', cval=np.nan)
    return image, display_wcs


def setup(app: Sphinx) -> dict[str, bool]:
    """Track the shared source used by the workflow figures."""
    from docutils.parsers.rst.directives.images import Figure as FigureDirective

    class RegistrationAnimation(FigureDirective):
        """Generate the GIF from the maintained science recipe during Sphinx reading."""

        required_arguments = 0

        def run(self) -> list:
            """Build the asset and delegate image, alternative text and caption handling."""
            source = Path(self.state.document.current_source)
            destination = Path(app.doctreedir) / 'animations' / 'science_registration.gif'
            dependencies = [source, Path(__file__)] + [Path(__file__).with_name(name) for name in
                            ['tutorial_notebooks.py', 'tutorial_data.py', 'workflow_data.py']]
            for dependency in dependencies:
                app.env.note_dependency(str(dependency))
            if not destination.exists() or any(path.stat().st_mtime > destination.stat().st_mtime
                                                for path in dependencies):
                destination.parent.mkdir(parents=True, exist_ok=True)
                with example('science_reduction') as ns:
                    save_registration_gif(ns['calibrated'], ns['aligned'], destination)
            self.arguments = [os.path.relpath(destination, source.parent)]
            return super().run()

    app.add_directive('registration-animation', RegistrationAnimation)

    def track_source(app: Sphinx, docname: str, source: list[str]) -> None:
        """Invalidate pages when either plotting or example-replay code changes."""
        if 'load_real_data(' in source[0]:
            app.env.note_dependency(__file__)
            app.env.note_dependency(str(Path(__file__).with_name('real_data_workflows.py')))
            app.env.note_dependency(str(Path(__file__).with_name('guide_figures.py')))
            app.env.note_dependency(str(Path(__file__).with_name('tutorial_notebooks.py')))
        if 'hd5980_gaia_dr3_v.ecsv' in source[0]:
            app.env.note_dependency(str(Path(__file__).resolve().parents[1]
                                       / '_static' / 'hd5980_gaia_dr3_v.ecsv'))
        if 'hilt781_ps1_g.ecsv' in source[0]:
            app.env.note_dependency(str(Path(__file__).resolve().parents[1]
                                       / '_static' / 'hilt781_ps1_g.ecsv'))
        if 'plot:: _ext/workflow_figures.py' in source[0]:
            app.env.note_dependency(__file__)
            app.env.note_dependency(str(Path(__file__).with_name('guide_figures.py')))
            app.env.note_dependency(str(Path(__file__).with_name('tutorial_notebooks.py')))
            app.env.note_dependency(str(Path(__file__).with_name('tutorial_data.py')))
            app.env.note_dependency(str(Path(__file__).with_name('workflow_data.py')))

    app.connect('source-read', track_source)
    return {'parallel_read_safe': True, 'parallel_write_safe': True}
