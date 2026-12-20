"""High-level point-source and image registration API for Astropop."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.ndimage import affine_transform

from ..._typing import ImageLike as _ImageLike
from ..core.geometry import Transform2D, validate_transform_type
from ..core.types import RegistrationResult
from ..core.validation import points
from ..logpolar.matcher import LogPolarMatcher
from .fft_matcher import PairHistogramMatcher
from .quadhash_matcher import QuadHashMatcher

__all__ = ['find_transform', 'register_image', 'register_sources']


def find_transform(src_xy: ArrayLike, dst_xy: ArrayLike, *, method: str = 'auto', transform_type: str = 'similarity',
                   allow_reflection: bool = False, pixel_tol: float = 3.0, min_matches: int | None = None,
                   use_c: bool = True) -> RegistrationResult:
    """Find the geometric transform aligning ``src_xy`` onto ``dst_xy``.

    Parameters
    ----------
    src_xy, dst_xy
        Source and destination ``(N, 2)`` pixel coordinate tables.
    method
        Registration strategy. ``"auto"`` cascades from 4-star quads to
        3-star triangles and finally 2D FFT pair histograms.
    transform_type
        Geometric family fitted to the final matched stars.
    allow_reflection
        Whether mirror flips are permitted during matching and refinement.
    pixel_tol
        Spatial matching tolerance in destination pixels.
    min_matches
        Minimum consensus star pairs required to accept a solution.
    use_c
        Whether quad-based strategies enable the compiled ``_core`` backend.

    Returns
    -------
    RegistrationResult
        Fitted transform, matched index arrays, and residual statistics.

    Raises
    ------
    ValueError
        If ``method`` or ``transform_type`` is invalid, or fewer than 3 stars
        are supplied.
    RuntimeError
        If the chosen strategy (or all ``"auto"`` strategies) fails to find a
        consensus match.
    """
    validate_transform_type(transform_type)
    src = points(src_xy, 'src_xy', min_count=3)
    dst = points(dst_xy, 'dst_xy', min_count=3)

    def make_quad(dimquads: int) -> QuadHashMatcher:
        return QuadHashMatcher(dimquads=dimquads, pixel_tol=pixel_tol, min_matches=min_matches,
                               allow_reflection=allow_reflection, transform_type=transform_type, use_c=use_c)

    def make_fft() -> PairHistogramMatcher:
        return PairHistogramMatcher(pixel_tol=pixel_tol, min_matches=3 if min_matches is None else int(min_matches),
                                    allow_reflection=allow_reflection, transform_type=transform_type)

    if method == 'quadhash':
        # Four-star quads reject false positives strongly, but small catalogs
        # with < 6 stars leave too few combinations so drop to triangles.
        dimquads = 4 if min(len(src), len(dst)) >= 6 else 3
        return make_quad(dimquads).match(src, dst)

    if method == 'logpolar':
        return LogPolarMatcher(pixel_tol=pixel_tol, min_matches=4 if min_matches is None else int(min_matches),
                               allow_reflection=allow_reflection, transform_type=transform_type).match(src, dst)

    if method == 'fft':
        return make_fft().match(src, dst)

    if method != 'auto':
        raise ValueError(f'Unknown registration method: {method!r}')

    dims = (4, 3) if min(len(src), len(dst)) >= 6 else (3,)
    strategies = [lambda d=d: make_quad(d).match(src, dst) for d in dims]
    strategies.append(lambda: make_fft().match(src, dst))

    errors: list[Exception] = []
    for run in strategies:
        try:
            return run()
        except RuntimeError as exc:
            errors.append(exc)
    raise RuntimeError(f"All registration strategies failed ({'; '.join(map(str, errors))}).")


def register_sources(src_xy: ArrayLike, dst_xy: ArrayLike, **kwargs: Any) -> RegistrationResult:
    """Align two point-source tables via :func:`find_transform`.

    Parameters
    ----------
    src_xy, dst_xy
        Source and destination ``(N, 2)`` pixel coordinate arrays.
    **kwargs
        Forwarded keyword arguments accepted by :func:`find_transform`.

    Returns
    -------
    RegistrationResult
        Estimated transform and matched star indices.
    """
    return find_transform(src_xy, dst_xy, **kwargs)


def register_image(
        image: _ImageLike, transform: Transform2D | RegistrationResult | NDArray[np.float64], *,
        output_shape: tuple[int, int] | None = None, order: int = 3, mode: str = 'constant', cval: float = 0.0,
        return_footprint: bool = False) -> NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Warp a 2D ``image`` into the destination frame using SciPy splines.

    Parameters
    ----------
    image
        2D scalar image in ``(ny, nx)`` array order.
    transform
        Forward coordinate mapping from ``image`` ``(x, y)`` coordinates into
        the destination frame.
    output_shape
        Output ``(ny, nx)`` array dimensions; defaults to ``image.shape``.
    order
        Spline interpolation order passed to ``scipy.ndimage.affine_transform``.
    mode
        Boundary extension mode passed to ``scipy.ndimage.affine_transform``.
    cval
        Constant fill value when ``mode="constant"``.
    return_footprint
        If ``True``, also return a boolean mask marking pixels covered by the
        input image domain.

    Returns
    -------
    ndarray or tuple[ndarray, ndarray]
        Warped image array, or ``(warped, footprint)`` when
        ``return_footprint=True``.

    Raises
    ------
    ValueError
        If ``image`` is not 2-dimensional.
    """
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError('register_image expects a 2D image.')

    if isinstance(transform, RegistrationResult):
        tf = transform.transform
    elif isinstance(transform, Transform2D):
        tf = transform
    else:
        tf = Transform2D(np.asarray(transform, dtype=np.float64), kind='affine')

    out_shape = (img.shape if output_shape is None else (int(output_shape[0]), int(output_shape[1])))

    # scipy.ndimage.affine_transform pulls values using an inverse map in
    # (row, col) = (y, x) array order, whereas Transform2D maps forward in (x, y).
    swap = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    m_inv_yx = swap @ tf.inverse().matrix @ swap

    warped = affine_transform(img, matrix=m_inv_yx[:2, :2], offset=m_inv_yx[:2, 2], output_shape=out_shape, order=order,
                              mode=mode, cval=cval)
    if not return_footprint:
        return warped

    # Sample the footprint mask with nearest-neighbor (order=0) to avoid spline
    # ringing along image boundaries.
    footprint_float = affine_transform(np.ones_like(img, dtype=np.float64), matrix=m_inv_yx[:2, :2], offset=m_inv_yx[:2,
                                                                                                                     2],
                                       output_shape=out_shape, order=0, mode='constant', cval=0.0)
    return warped, footprint_float > 0.5
