# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Estimate and apply sequence registration relative to a chosen exposure."""

from __future__ import annotations

from copy import copy
from itertools import islice
import typing as _t
import warnings

import numpy as np
import numpy.typing as _npt
from skimage import transform

from ..._typing import Window as _Window
from ...framedata import FrameData, PixelMaskFlags, check_framedata
from ...logger import logger
from ..processing import trim_image
from . import resampling, transforms as _maps
from .resampling import Interpolation as _Interpolation
from .asterism import AsterismRegister
from .base import _BaseRegister, _keywords
from .cross_correlation import CrossCorrelationRegister
from .delaunay import DelaunayRegister
from .small_offset import SmallOffsetRegister
from .source_matching import SourceMatchingRegister
from .sources import _SourceRegister
from .transforms import Transform as _Transform


_Algorithm = _t.Literal['cross-correlation', 'asterism-matching', 'source-matching', 'delaunay', 'small-offset']
_ALGORITHMS: dict[_Algorithm, type[_BaseRegister]] = {
    'cross-correlation': CrossCorrelationRegister,
    'asterism-matching': AsterismRegister,
    'source-matching': SourceMatchingRegister,
    'delaunay': DelaunayRegister,
    'small-offset': SmallOffsetRegister,
}


def _algorithm_check(algorithm: _Algorithm, kwargs: dict[str, _t.Any]) -> _BaseRegister:
    """Instantiate the selected registration method."""
    try:
        register = _ALGORITHMS[algorithm]
    except KeyError as exc:
        raise ValueError(f'Algorithm {algorithm} unknown.') from exc
    return register(**kwargs)


def _check_compatible_list(frame_list: _t.Sequence[FrameData]) -> None:
    """Validate frame types and common dimensions before matching."""
    for i in frame_list:
        if not isinstance(i, FrameData):
            raise TypeError('Only a list of FrameData instances is allowed.')
        if i.shape != frame_list[0].shape:
            raise ValueError('Images with incompatible shapes '
                             f'{frame_list[0].shape} and {i.shape}.'
                             'Only frames with same shape allowed.')


def _get_clip_slices(shifts: _npt.NDArray, imshape: tuple[int, int]) -> tuple[slice, slice]:
    """Trim incomplete pixels at the edges of translated images."""
    # Shifts map output coordinates to input coordinates. Negative extrema
    # exclude leading output pixels; positive extrema exclude trailing pixels.
    # Round inward so the retained region contains only full pixels.
    xmin, xmax = np.nanmin(shifts[:, 0]), np.nanmax(shifts[:, 0])
    ymin, ymax = np.nanmin(shifts[:, 1]), np.nanmax(shifts[:, 1])

    xstart = int(np.ceil(-xmin)) if xmin < 0 else 0
    xstop = int(np.floor(-xmax)) if xmax > 0 else imshape[1]

    ystart = int(np.ceil(-ymin)) if ymin < 0 else 0
    ystop = int(np.floor(-ymax)) if ymax > 0 else imshape[0]

    return slice(xstart, xstop), slice(ystart, ystop)


_Bundle = bool | _t.Literal['shared']


def _check_bundle(reg: _BaseRegister, bundle: _Bundle) -> None:
    if bundle is False:
        return
    if not isinstance(reg, _SourceRegister) or (bundle is not True and bundle != 'shared'):
        raise ValueError("bundle_adjustment requires a source matcher and True or 'shared'.")
    if reg._family == 'auto':
        raise ValueError('Bundle adjustment requires a fixed transform family.')
    if reg._family == 'euclidean':
        raise ValueError("Use transform='similarity' for bundle adjustment with rotation.")
    if bundle == 'shared' and (reg._sip is not None or reg._family not in ('translation', 'similarity')):
        raise ValueError('Shared distortion requires translation or similarity without a supplied calibration.')


def _predict(models: dict[int, _Transform], anchor: int, previous: int, current: int,
             initial: _npt.NDArray) -> _npt.NDArray:
    """Predict the link from the median of up to five successful velocities."""
    gap = current - previous
    if previous == anchor:
        return initial * gap
    # Insertion order follows the walk. Exclude the opposite direction
    # and divide each displacement by its actual gap, including skips.
    direction = np.sign(gap)
    recent = (i for i in reversed(models) if (i - anchor) * direction > 0)
    indices = [*islice(recent, 6)]
    if len(indices) < 6:
        indices.append(anchor)
    steps = np.diff([models[i].translation for i in indices], axis=0)
    return np.median(steps / np.diff(indices)[:, None], axis=0) * gap


_Measure = _t.Callable[[int, int, _npt.NDArray | None], _Transform]


def _pairwise(frames: _t.Sequence[FrameData], anchor: int, measure: _Measure, progressive: bool,
              skip_failure: bool, skip_identical: bool, initial: _npt.NDArray | None) -> dict[int, _Transform]:
    """Store one reference-to-input map per successful exposure."""
    models: dict[int, _Transform] = {anchor: transform.AffineTransform()}
    n = len(frames)
    # Walk independently from the chosen reference in both directions.
    # A skipped frame never becomes the anchor for a subsequent exposure.
    for indices in (range(anchor + 1, n), range(anchor - 1, -1, -1)):
        previous = anchor
        for i in indices:
            try:
                if skip_identical and np.array_equal(frames[previous].data, frames[i].data, equal_nan=True):
                    models[i] = models[previous]
                else:
                    prediction = None if initial is None else _predict(models, anchor, previous, i, initial)
                    step = measure(previous, i, prediction)
                    models[i] = step if previous == anchor else _maps.compose(models[previous], step)
                if progressive:
                    previous = i
            except Exception as exc:
                if not skip_failure:
                    raise
                logger.warning('Failed to match image %i: %s', i + 1, exc)
    return models


def _measure_links(reg: _BaseRegister, frames: _t.Sequence[FrameData], center: _npt.NDArray,
                   correction: _maps.PixelMap | None, catalogs: dict[int, _npt.NDArray]) -> _Measure:
    """Share detections by depth and keep successful catalogs for joint fits."""
    cache: dict[tuple[int, float], _npt.NDArray] = {}

    def measure(previous: int, current: int, prediction: _npt.NDArray | None) -> _Transform:
        # Never change the configured prediction after an attempted link.
        method = reg
        if prediction is not None and isinstance(reg, (SmallOffsetRegister, CrossCorrelationRegister)):
            method = copy(reg)
            method._initial = prediction
        if not isinstance(method, _SourceRegister):
            ref, mov = frames[previous], frames[current]
            return method.compute_transform(ref.data, mov.data, ref.mask, mov.mask)

        def load(index: int, threshold: float) -> _npt.NDArray:
            i = (previous, current)[index]
            key = (i, threshold)
            if key not in cache:
                xy = method._catalog(frames[i].data, frames[i].mask, threshold)
                cache[key] = xy if correction is None else correction(xy)
            return cache[key]

        fit, threshold = method._solve(load, center)
        for i in (previous, current):
            xy = cache[i, threshold]
            if i not in catalogs or len(xy) > len(catalogs[i]):
                catalogs[i] = xy
        return fit.model

    return measure


def _sequence(reg: _BaseRegister, frames: _t.Sequence[FrameData], ref_image: int, progressive: bool,
              skip_failure: bool, bundle: _Bundle, *, align: bool, predict_motion: bool) -> dict[int, _Transform]:
    """Estimate all sampling transforms before modifying any input pixels."""
    _check_compatible_list(frames)
    _check_bundle(reg, bundle)
    initial = None
    if predict_motion:
        if (not progressive or not isinstance(reg, (SmallOffsetRegister, CrossCorrelationRegister))
                or reg._limit is None):
            raise ValueError('predict_motion requires progressive=True and a bounded translation search.')
        initial = reg._initial
    n = len(frames)
    if not n:
        return {}
    anchor = ref_image + n if ref_image < 0 else ref_image
    if not 0 <= anchor < n:
        raise IndexError(f'ref_image {ref_image} out of range for {n} frames.')
    if progressive and isinstance(reg, CrossCorrelationRegister):
        warnings.warn('Progressive shift computation with cross-correlation can accumulate large propagated errors. '
                      'Consider source matching or a higher upsample_factor.', UserWarning, stacklevel=3)

    center = (np.array(frames[anchor].shape[::-1]) - 1) / 2
    catalogs: dict[int, _npt.NDArray] = {}

    correction = _maps.sip_map(reg._sip, center) if isinstance(reg, _SourceRegister) and reg._sip is not None else None

    measure = _measure_links(reg, frames, center, correction, catalogs)
    models = _pairwise(frames, anchor, measure, progressive, skip_failure, align and not bundle, initial)
    if bundle and isinstance(reg, _SourceRegister) and len(models) > 1:
        models = _refine(reg, catalogs, models, anchor, center, bundle, skip_failure)
    if correction is not None:
        # Consecutive detector corrections cancel in the intermediate
        # frames. Convert just once at the ends of the composed mapping.
        identity = models[anchor]
        return {i: model if model is identity else _maps.calibrated(model, correction)
                for i, model in models.items()}
    return models


def _refine(reg: _SourceRegister, catalogs: dict[int, _npt.NDArray], models: dict[int, _Transform],
            anchor: int, center: _npt.NDArray, bundle: _Bundle, skip_failure: bool) -> dict[int, _Transform]:
    """Only successful pair fits can contribute to the joint solution."""
    from .bundle import adjust

    successful = {i: catalogs[i] for i in models}
    try:
        return adjust(successful, models, anchor, reg._family, center, reg._order, bundle == 'shared')
    except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
        if not skip_failure:
            raise
        logger.warning('Joint fit failed, retaining pairwise transforms: %s', exc)
        return models


def compute_shift_list(frame_list: _t.Sequence[FrameData],
                       algorithm: _Algorithm = 'cross-correlation',
                       ref_image: int = 0, skip_failure: bool = False, window: _Window = None,
                       progressive: bool = False, *, bundle_adjustment: _Bundle = False, predict_motion: bool = False,
                       **kwargs: _t.Any) -> list[list[float]]:
    """Compute the shift between a list of frames.

    Parameters
    ----------
    frame_list
        A list containing `~astropop.framedata.FrameData` images to be
        registered. All images must have the same shape.
    algorithm
        ``'cross-correlation'`` measures translation from pixel intensities
        (default). ``'source-matching'`` measures translation from stellar
        centroids. ``'asterism-matching'`` uses QuadHash to estimate rotation,
        uniform scale and translation. ``'delaunay'`` fits a similarity
        from local triangles. ``'small-offset'`` finds the most one-to-one
        matches near ``initial_offset`` and fits translation only. All
        stellar matchers accept ``distortion``. The other stellar methods
        also accept ``transform`` and ``order`` to change the fitted geometry.
    ref_image
        Reference image index to compute the registration.
        Default: 0
    skip_failure
        If True, failed images retain their list positions and their
        shifts will be set to nan. In progressive mode, subsequent frames
        are registered against the last valid frame.
        Default: False
    window
        Region used to estimate the transform, in NumPy (rows, columns) order.
        For example, ``(slice(100, 300), slice(200, 400))``. The same region
        is selected in both images; only its pixels are used for registration.
        Slices follow NumPy bounds and must have unit steps and select a
        non-empty region. Shifts are reported in full-image coordinates.
        Default: `None` (use the full image).
    progressive
        If True, compute shifts progressively between consecutive images
        outward from ``ref_image`` and compose their full mappings
        to obtain each frame's shift relative to ``ref_image``. This helps
        long sequences with large cumulative drift where later images share
        little overlap with ``ref_image``. A warning is emitted when used
        with ``algorithm='cross-correlation'`` because low per-step precision
        can accumulate large propagated errors.
        Default: False
    bundle_adjustment
        ``False`` keeps the pair fits. ``True`` fits common stars and
        motions jointly. ``'shared'`` also fits a common detector
        polynomial for translation or similarity without an existing
        SIP. Joint fitting requires a stellar matcher and excludes
        ``'euclidean'`` and ``'auto'``. With ``skip_failure=True``, a failed joint solve
        retains the initial pair fits.
    predict_motion
        With progressive small-offset or bounded cross-correlation, use
        ``initial_offset`` per forward exposure, then predict each link
        from recent successful motion. Default is False.
    **kwargs
        Options for `CrossCorrelationRegister`, `SourceMatchingRegister`,
        `AsterismRegister`, `SmallOffsetRegister` or `DelaunayRegister`
        according to ``algorithm``.

    Returns
    -------
    shifts
        One ``[dx, dy]`` translation in pixels per input frame, in input order.
        The reference entry is ``[0, 0]``. Transforms map reference coordinates
        to moving-image coordinates, so alignment moves features in the
        opposite direction. For nonlinear maps the shift is measured at
        the detector center. Rotation and scale are not returned.

    Examples
    --------
    >>> import numpy as np
    >>> from astropop.framedata import FrameData
    >>> reference = np.zeros((24, 24))
    >>> reference[8:12, 10:14] = [[1, 2, 1, 0], [2, 5, 2, 1],
    ...                         [1, 3, 2, 0], [0, 1, 0, 0]]

    >>> # NumPy roll takes (dy, dx); reported registration shifts use (dx, dy).
    >>> moving = np.roll(reference, (2, -3), axis=(0, 1))

    >>> from astropop.image.register import compute_shift_list
    >>> shifts = compute_shift_list([FrameData(reference), FrameData(moving)])
    >>> print(np.round(shifts, 2).tolist())
    [[0.0, 0.0], [-3.0, 2.0]]
    """
    reg = _algorithm_check(algorithm, dict(kwargs, window=window))
    models = _sequence(reg, frame_list, ref_image, progressive, skip_failure, bundle_adjustment, align=False,
                       predict_motion=predict_motion)
    return [models[i].translation.tolist() if i in models else [np.nan, np.nan] for i in range(len(frame_list))]


def _failed_frame(frame: FrameData, cval: float | _t.Literal['median', 'mean'], inplace: bool) -> FrameData:
    """Keep a failed exposure in its original list slot."""
    result = check_framedata(frame, copy=not inplace)
    invalid = resampling.invalid_pixels(result.data, result.mask)
    fill = resampling.fill_value(result.data, invalid, cval)
    result.data = np.full(result.shape, fill, dtype=np.result_type(result.dtype, np.float32))
    if result.uncertainty is not None:
        result.uncertainty = np.full(result.shape, np.nan)
    result.add_flags(PixelMaskFlags.MASKED | PixelMaskFlags.OUT_OF_BOUNDS, np.ones_like(result.data, dtype=bool))
    result.meta[_keywords['method']] = 'failed'
    for key in ('shift_x', 'shift_y', 'rotation'):
        result.meta[_keywords[key]] = None
    return result


def register_framedata_list(frame_list: list[FrameData],
                            algorithm: _Algorithm = 'cross-correlation',
                            ref_image: int = 0, clip_output: bool = False,
                            cval: float | _t.Literal['median', 'mean'] = 'median',
                            inplace: bool = False, skip_failure: bool = False,
                            window: _Window = None, *, progressive: bool = False,
                            bundle_adjustment: _Bundle = False, predict_motion: bool = False,
                            interpolation: _Interpolation = 'cubic', conserve_flux: bool = True,
                            **kwargs: _t.Any) -> list[FrameData]:
    """Resample exposures on the pixel grid of a reference frame.

    Parameters
    ----------
    frame_list
        A list containing `~astropop.framedata.FrameData` images to be
        registered. All images must have the same shape.
    algorithm
        ``'cross-correlation'`` measures translation from pixel intensities
        (default). ``'source-matching'`` measures translation from stellar
        centroids. ``'asterism-matching'`` uses QuadHash to estimate rotation,
        uniform scale and translation. ``'delaunay'`` fits a similarity
        from local triangles. ``'small-offset'`` finds the most one-to-one
        matches near ``initial_offset`` and fits translation only. All
        stellar matchers accept ``distortion``. The other stellar methods
        also accept ``transform`` and ``order`` to change the fitted geometry.
    ref_image
        Reference image index to compute the registration.
        Default: 0
    clip_output
        If True, trim the outputs using their measured translations.
        Rotation, scale and nonlinear terms are ignored when cropping.
    cval
        Fill value for the empty pixels in the transformed image. If 'mean' or
        'median', use valid pixels in the full moving exposure.
        Default: 'median'
    skip_failure
        If True, failed images retain their list positions. Their data
        will be filled with cval and all pixels will be masked.
        If False, the error will be raised.
        Default: False
    inplace
        Perform the operation inplace, modifying the original FrameData
        container. If `False`, a new container will be created.
        Default: `False`
    window
        Region used to estimate the transform, in NumPy (rows, columns) order.
        For example, ``(slice(100, 300), slice(200, 400))``. The same region
        is selected in both images; only its pixels are used for registration.
        Slices follow NumPy bounds and must have unit steps and select a
        non-empty region. The transform is applied to the full image.
        Default: `None` (use the full image).
    progressive
        Match outward from the reference using the last successful
        neighbor. Compose the mappings before resampling each original
        exposure once. By default match directly to the reference.
    bundle_adjustment
        ``False`` keeps the pair fits. ``True`` fits common stars and
        motions jointly. ``'shared'`` also fits a common detector
        polynomial for translation or similarity without an existing
        SIP. Joint fitting requires a stellar matcher and excludes
        ``'euclidean'`` and ``'auto'``. With ``skip_failure=True``, a failed joint solve
        retains the initial pair fits.
    predict_motion
        With progressive small-offset or bounded cross-correlation, use
        ``initial_offset`` per forward exposure, then predict each link
        from recent successful motion. Default is False.
    interpolation
        ``nearest`` copies a sample, ``bilinear`` mixes four pixels,
        ``cubic`` uses cubic convolution (default), ``lanczos3`` a
        windowed sinc, ``adaptive`` a Gaussian matched to local scale
        and ``overlap`` the areas of intersecting pixels.
    conserve_flux
        For counts per pixel (default True), integrate overlap areas or
        scale interpolated values by local pixel area. Use False for
        surface brightness. Only overlap integrates pixel footprints.
    **kwargs
        Options for `CrossCorrelationRegister`, `SourceMatchingRegister`,
        `AsterismRegister`, `SmallOffsetRegister` or `DelaunayRegister`
        according to ``algorithm``.

    Returns
    -------
    registered
        Registered frames in input order, including the reference and any
        failed frames retained by ``skip_failure=True``.

    Examples
    --------
    >>> import numpy as np
    >>> from astropop.framedata import FrameData
    >>> reference = np.zeros((24, 24))
    >>> reference[8:12, 10:14] = [[1, 2, 1, 0], [2, 5, 2, 1],
    ...                         [1, 3, 2, 0], [0, 1, 0, 0]]

    >>> # NumPy roll takes (dy, dx); reported registration shifts use (dx, dy).
    >>> moving = np.roll(reference, (2, -3), axis=(0, 1))

    >>> from astropop.image.register import register_framedata_list
    >>> aligned = register_framedata_list(
    ...     [FrameData(reference), FrameData(moving)], cval=0,
    ...     window=(slice(4, 18), slice(4, 18)))

    >>> # The window estimates the transform; the full image is returned.
    >>> print(aligned[1].shape)
    (24, 24)
    >>> print(float(np.max(np.abs(aligned[1].data - reference))))
    0.0
    """
    resampling.validate(interpolation, conserve_flux)
    reg = _algorithm_check(algorithm, dict(kwargs, window=window))
    models = _sequence(reg, frame_list, ref_image, progressive, skip_failure, bundle_adjustment, align=True,
                       predict_motion=predict_motion)
    if not models:
        return []
    identity = models[ref_image % len(frame_list)]
    reg_list: list[FrameData] = []
    for i, frame in enumerate(frame_list):
        if i not in models:
            reg_list.append(_failed_frame(frame, cval, inplace))
            continue
        try:
            model = None if models[i] is identity else models[i]
            result = reg._registered_frame(frame, model, cval, inplace, interpolation, conserve_flux)
        except Exception as exc:
            if not skip_failure:
                raise
            logger.warning('Failed to register image %i: %s', i + 1, exc)
            result = _failed_frame(frame, cval, inplace)
        reg_list.append(result)

    if clip_output:
        shifts = [(i.meta[_keywords['shift_x']], i.meta[_keywords['shift_y']])
                  if i.meta[_keywords['method']] != 'failed'
                  else (np.nan, np.nan)
                  for i in reg_list]
        shifts = np.array(shifts)
        xslice, yslice = _get_clip_slices(shifts, reg_list[0].shape)
        logger.info('Clipping output images to section: x=%s:%s, y=%s:%s',
                    xslice.start, xslice.stop, yslice.start, yslice.stop)
        for frame in reg_list:
            trim_image(frame, xslice, yslice, inplace=True)

    return reg_list
