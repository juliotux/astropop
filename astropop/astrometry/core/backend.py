"""Centralized C++17/OpenMP vs. pure-Python backend routing and normalization.

All ``use_c`` checks and native-endian array conversions live here so domain
modules remain focused on astrometric and registration logic while supporting
the optional ``astropop.astrometry._core`` extension. ``use_c=False`` selects Python
numerical kernels while spatial indexes always use tuned SciPy.
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .deadline import remaining_time
from .profiling import counter, measured, phase, profiling_enabled

try:
    from .. import _core as _c_ext

    HAS_C_EXT = True
except ImportError:
    _c_ext = None
    HAS_C_EXT = False

__all__ = [
    'HAS_C_EXT', 'as_native_float64', 'as_native_int32', 'build_sky_quads_dispatch',
    'evaluate_astrometry_hypotheses_dispatch', 'extract_quads_dispatch', 'flatten_hit_pairs', 'has_kernel',
    'score_quad_hypotheses_dispatch', 'verify_matches_dispatch']


def has_kernel(name: str, use_c: bool = True) -> bool:
    """Return ``True`` if C++ extension ``astropop.astrometry._core`` exposes ``name`` and is enabled.

    Parameters
    ----------
    name
        Attribute name on ``astropop.astrometry._core``.
    use_c
        Caller opt-in flag allowing callers to force the pure-Python fallback
        for testing or debugging.

    Returns
    -------
    bool
        Whether the compiled kernel should be invoked.
    """
    return bool(use_c and HAS_C_EXT and _c_ext is not None and hasattr(_c_ext, name))


def as_native_float64(arr: ArrayLike) -> NDArray[np.float64]:
    """Ensure a C-contiguous, native-endian ``float64`` NumPy array.

    Parameters
    ----------
    arr
        Input numeric array (may be non-contiguous or big-endian, such as
        FITS-backed memory).

    Returns
    -------
    ndarray of float64
        Native-byte-order C-contiguous ``float64`` array.
    """
    # Force native float64 before entering C++ buffers as a fast pre-normalization;
    # the C layer also sets NPY_ARRAY_NOTSWAPPED for defense in depth.
    return np.ascontiguousarray(np.asarray(arr, dtype=np.float64))


def as_native_int32(arr: ArrayLike) -> NDArray[np.int32]:
    """Ensure a C-contiguous, native-endian ``int32`` NumPy array.

    Parameters
    ----------
    arr
        Input integer index array.

    Returns
    -------
    ndarray of int32
        Native-byte-order C-contiguous ``int32`` array.
    """
    return np.ascontiguousarray(np.asarray(arr, dtype=np.int32))


@measured('solver.pack_hits')
def flatten_hit_pairs(hits: Sequence[Sequence[int]], start_offset: int = 0) -> NDArray[np.int32]:
    """Flatten ragged KD-tree neighbor lists into an ``(M, 2) int32`` pair array.

    Parameters
    ----------
    hits
        Ragged list/array where ``hits[i]`` contains matching target indices for
        source item ``start_offset + i``.
    start_offset
        Global batch starting index added to source row indices.

    Returns
    -------
    ndarray of int32, shape (M, 2)
        Flat array of ``(source_idx, target_idx)`` pairs.
    """
    start_offset = operator.index(start_offset)
    if has_kernel('flatten_hit_pairs_c'):
        return _c_ext.flatten_hit_pairs_c(hits, start_offset)
    counts = np.fromiter((len(h) for h in hits), dtype=np.int32, count=len(hits))
    if int(counts.sum()) == 0:
        return np.empty((0, 2), dtype=np.int32)

    src_idx = np.repeat(np.arange(start_offset, start_offset + len(hits), dtype=np.int32), counts)
    dst_idx = np.concatenate([np.asarray(h, dtype=np.int32) for h in hits if len(h)])
    return np.column_stack([src_idx, dst_idx])


def extract_quads_dispatch(
    pts_arr: NDArray[np.float64], min_diam: float, hi_diam: float, *, dimquads: int, max_quads: int, circle_cut: bool,
    deadline: float | None, use_c: bool, py_fallback: Callable[..., tuple[NDArray[np.int32], NDArray[np.float64]]]
) -> tuple[NDArray[np.int32], NDArray[np.float64]]:
    """Dispatch 2D quad extraction to ``_core.extract_quads_c`` or Python fallback.

    Parameters
    ----------
    pts_arr
        Star pixel coordinates ordered bright-to-faint.
    min_diam, hi_diam
        Backbone separation bounds in pixels.
    dimquads
        Asterism vertex count (``3`` or ``4``).
    max_quads
        Maximum quads retained (``0`` = unbounded).
    circle_cut
        Restrict interior stars to the circumcircle around backbone AB.
    deadline
        Absolute monotonic deadline timestamp.
    use_c
        Enable compiled C++/OpenMP acceleration when available.
    py_fallback
        Pure-NumPy extraction implementation.

    Returns
    -------
    idx : ndarray of int32, shape (M, dimquads)
        Extracted asterism star indices.
    codes : ndarray of float64, shape (M, 2 or 4)
        Normalized quad hash coordinates.
    """
    if has_kernel('extract_quads_c', use_c):
        return _c_ext.extract_quads_c(as_native_float64(pts_arr), float(min_diam), float(hi_diam), int(dimquads),
                                      int(max_quads), int(bool(circle_cut)), remaining_time(deadline))
    return py_fallback(pts_arr, float(min_diam), float(hi_diam), dimquads=dimquads, max_quads=max_quads,
                       circle_cut=circle_cut, deadline=deadline)


def build_sky_quads_dispatch(
    xyz: NDArray[np.float64], chord_l: float, chord_u: float, *, dimquads: int, max_quads_per_star: int, max_quads: int,
    use_c: bool, py_fallback: Callable[..., tuple[NDArray[np.int32], NDArray[np.float64]]]
) -> tuple[NDArray[np.int32], NDArray[np.float64]]:
    """Dispatch spherical sky quad indexing to ``_core.build_sky_quads_c`` or Python.

    Parameters
    ----------
    xyz
        Catalog ICRS unit direction vectors ordered bright-to-faint.
    chord_l, chord_u
        3D Euclidean chord bounds between backbone stars.
    dimquads
        Asterism vertex count (``3`` or ``4``).
    max_quads_per_star
        Per-star backbone emission quota.
    max_quads
        Maximum total quads in the built index.
    use_c
        Enable compiled C++/OpenMP acceleration when available.
    py_fallback
        Pure-Python/SciPy index construction implementation.

    Returns
    -------
    idx : ndarray of int32, shape (M, dimquads)
        Catalog star indices for unique index asterisms.
    codes : ndarray of float64, shape (M, 2 or 4)
        Canonical gnomonic hash coordinates.
    """
    if has_kernel('build_sky_quads_c', use_c):
        return _c_ext.build_sky_quads_c(as_native_float64(xyz), float(chord_l), float(chord_u), int(dimquads),
                                        int(max_quads_per_star), int(max_quads))
    return py_fallback(xyz, chord_l, chord_u, dimquads, max_quads_per_star, max_quads)


def verify_matches_dispatch(ref: NDArray[np.float64], fld: NDArray[np.float64], *, tol: float, area: float,
                            pixel_error: float, distractor_frac: float, n_ref: int, use_c: bool,
                            c_pack: Callable[..., Any], py_fallback: Callable[..., Any]) -> Any:
    """Dispatch Bayesian verification to ``_core.verify_matches_c`` or Python.

    Parameters
    ----------
    ref, fld
        Projected reference stars and brightness-sorted field detections.
    tol
        Match radius threshold in pixels.
    area
        Detector area in square pixels.
    pixel_error
        1-sigma astrometric uncertainty in pixels.
    distractor_frac
        Prior distractor fraction strictly in ``(0, 1)``.
    n_ref
        Reference count expected inside the field footprint.
    use_c
        Enable compiled C++/OpenMP kernel when available.
    c_pack
        Converter wrapping raw C return values into a ``VerificationResult``.
    py_fallback
        Pure-Python/SciPy verification fallback.

    Returns
    -------
    VerificationResult
        Verification score and matched indices.
    """
    if has_kernel('verify_matches_c', use_c):
        best_lo, n_dist, n_conf, f_idx, r_idx, res = _c_ext.verify_matches_c(as_native_float64(ref),
                                                                             as_native_float64(fld), float(tol * tol),
                                                                             float(area), float(pixel_error),
                                                                             float(distractor_frac), int(n_ref))
        return c_pack(best_lo, n_dist, n_conf, f_idx, r_idx, res, len(fld))
    return py_fallback(ref, fld, tol, area, n_ref)


def evaluate_astrometry_hypotheses_dispatch(*, pts_quad: NDArray[np.float64], pts_all: NDArray[np.float64],
                                            q_indices: NDArray[np.int32], stars_xyz: NDArray[np.float64],
                                            r_quads: NDArray[np.int32], pairs: NDArray[np.int32] | None = None,
                                            hits: Sequence[Sequence[int]] | None = None, batch_start: int = 0, ny: int,
                                            nx: int, crpix0: tuple[float, float], s_lo_rad: float, s_hi_rad: float,
                                            pixel_error: float, distractor_frac: float, max_match_sigma: float,
                                            log_odds_threshold: float, max_ref_verify: int,
                                            hint_xyz: NDArray[np.float64] | None, cos_hint: float,
                                            magnitudes: NDArray[np.float64] | None, allow_reflection: bool,
                                            min_req_matches: int, use_c: bool,
                                            py_fallback: Callable[[], Any]) -> tuple[bool, Any]:
    """Run batch Astrometry.net hypothesis scoring in C++ or Python fallback.

    Flattens ``hits`` into ``pairs`` lazily only when the C++ kernel runs so
    pure-Python evaluation avoids unnecessary pair-array allocations.

    Parameters
    ----------
    pts_quad, pts_all
        Quad vertex pixel coordinates and full field stars for verification.
    q_indices, r_quads
        Field and reference quad index tables.
    stars_xyz
        Catalog sky unit vectors.
    pairs
        Pre-flattened hypothesis pairs of shape ``(P, 2)``.
    hits
        Ragged KD-tree hit lists used when ``pairs`` is not provided.
    batch_start
        Global field-quad offset applied when flattening ``hits``.
    ny, nx
        Detector image height and width in pixels.
    crpix0
        0-based reference pixel coordinate.
    s_lo_rad, s_hi_rad
        Pixel scale bounds in radians per pixel.
    pixel_error, distractor_frac, max_match_sigma, log_odds_threshold
        Bayesian verification model parameters and early-exit threshold.
    max_ref_verify
        Maximum reference stars projected inside each trial box.
    hint_xyz
        Optional pointing center prior unit vector.
    cos_hint
        Minimum cosine similarity against ``hint_xyz``.
    magnitudes
        Optional reference magnitudes used for bright-first truncation.
    allow_reflection
        Permit reflected similarity residuals.
    min_req_matches
        Minimum matched pairs required for acceptance.
    use_c
        Enable compiled C++/OpenMP batch evaluation when available.
    py_fallback
        Zero-argument callable returning early-stop boolean in Python mode.

    Returns
    -------
    used_c : bool
        ``True`` if the C++ kernel executed, ``False`` if ``py_fallback`` ran.
    result : Any
        Raw C++ 9-tuple (or ``None``), or the return value of ``py_fallback()``.
    """
    if has_kernel('evaluate_astrometry_hypotheses_c', use_c):
        pair_arr = (as_native_int32(pairs) if pairs is not None else flatten_hit_pairs(
            () if hits is None else hits, batch_start))
        if len(pair_arr) == 0:
            return True, None

        mags_native = None if magnitudes is None else as_native_float64(magnitudes)
        hint_native = None if hint_xyz is None else as_native_float64(hint_xyz)
        enabled = profiling_enabled()
        stats = {} if enabled else None
        extra = (stats,) if enabled else ()
        if enabled:
            counter('native.input_pairs', len(pair_arr))
            counter('native.magnitude_bytes_borrowed', 0 if mags_native is None else mags_native.nbytes)
        with phase('solver.native_evaluation'):
            res = _c_ext.evaluate_astrometry_hypotheses_c(as_native_float64(pts_quad), as_native_float64(pts_all),
                                                          as_native_int32(q_indices), as_native_float64(stars_xyz),
                                                          as_native_int32(r_quads), pair_arr, int(ny), int(nx),
                                                          float(crpix0[0]), float(crpix0[1]), float(s_lo_rad),
                                                          float(s_hi_rad), float(pixel_error), float(distractor_frac),
                                                          float(max_match_sigma), float(log_odds_threshold),
                                                          int(max_ref_verify), hint_native,
                                                          float(cos_hint), mags_native, 1 if allow_reflection else 0,
                                                          int(min_req_matches), *extra)
        if stats is not None:
            for key, value in stats.items():
                counter(f'native.{key}', value)
        return True, res
    return False, py_fallback()


def score_quad_hypotheses_dispatch(*, src: NDArray[np.float64], dst: NDArray[np.float64], q_idx: NDArray[np.int32],
                                   d_quads: NDArray[np.int32], pairs: NDArray[np.int32] | None = None,
                                   hits: Sequence[Sequence[int]] | None = None, scale_bounds: tuple[float, float],
                                   pixel_tol: float, allow_reflection: bool, min_matches: int, use_c: bool,
                                   py_fallback: Callable[[], Any]) -> tuple[bool, Any]:
    """Run batch 2D quad registration scoring in C++ or Python fallback.

    Parameters
    ----------
    src, dst
        Source and destination 2D pixel coordinates.
    q_idx, d_quads
        Source and destination quad index tables.
    pairs
        Pre-flattened hypothesis pairs of shape ``(P, 2)``.
    hits
        Ragged KD-tree hit lists converted lazily only in C++ mode.
    scale_bounds
        Allowed relative scale window.
    pixel_tol
        Inlier distance tolerance in pixels.
    allow_reflection
        Permit reflected similarity fits.
    min_matches
        Minimum unique 1-to-1 consensus matches required.
    use_c
        Enable compiled C++/OpenMP batch scoring when available.
    py_fallback
        Zero-argument Python scoring fallback updating caller state.

    Returns
    -------
    used_c : bool
        ``True`` if the C++ kernel executed, ``False`` if ``py_fallback`` ran.
    result : Any
        Raw C++ 6-tuple (or ``None``), or ``None`` after ``py_fallback()``.
    """
    if has_kernel('score_quad_hypotheses_c', use_c):
        pair_arr = (as_native_int32(pairs) if pairs is not None else flatten_hit_pairs(() if hits is None else hits))
        if len(pair_arr) == 0:
            return True, None

        res = _c_ext.score_quad_hypotheses_c(as_native_float64(src), as_native_float64(dst), as_native_int32(q_idx),
                                             as_native_int32(d_quads), pair_arr, float(scale_bounds[0]),
                                             float(scale_bounds[1]), float(pixel_tol), 1 if allow_reflection else 0,
                                             int(min_matches))
        return True, res
    return False, py_fallback()
