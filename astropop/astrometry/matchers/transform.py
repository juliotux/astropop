"""Find a geometric mapping between two lists of centroids."""

from __future__ import annotations

from collections.abc import Callable

from numpy.typing import ArrayLike

from ..core.geometry import validate_transform_type
from ..core.types import PointMatchResult
from ..core.validation import points
from ..logpolar.matcher import LogPolarMatcher
from .fft_matcher import PairHistogramMatcher
from .quadhash_matcher import QuadHashMatcher

__all__ = ['find_transform']


def find_transform(src_xy: ArrayLike, dst_xy: ArrayLike, *, method: str = 'auto', transform_type: str = 'similarity',
                   allow_reflection: bool = False, pixel_tol: float = 3.0, min_matches: int | None = None,
                   use_c: bool = True) -> PointMatchResult:
    """Find the geometric transform aligning ``src_xy`` onto ``dst_xy``.

    Parameters
    ----------
    src_xy, dst_xy
        Source and destination ``(N, 2)`` pixel coordinate tables.
    method
        ``'auto'`` tries quads, triangles and then a translation search.
        ``'quadhash'`` uses quads or, for fewer than six points, triangles.
        ``'logpolar'`` estimates rotation and scale from star pairs.
        ``'fft'`` looks for a common offset in the centroid lists.
    transform_type
        ``'translation'`` fits an offset, ``'similarity'`` also fits a rotation
        and uniform scale, and ``'affine'`` allows shear.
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
    PointMatchResult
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
        raise ValueError(f'Unknown matching method: {method!r}')

    dims = (4, 3) if min(len(src), len(dst)) >= 6 else (3,)
    strategies: list[Callable[[], PointMatchResult]] = [lambda d=d: make_quad(d).match(src, dst) for d in dims]
    strategies.append(lambda: make_fft().match(src, dst))

    errors: list[Exception] = []
    for run in strategies:
        try:
            return run()
        except RuntimeError as exc:
            errors.append(exc)
    raise RuntimeError(f"All matching strategies failed ({'; '.join(map(str, errors))}).")
