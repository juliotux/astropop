"""Astrometry.net geometric quad extraction and similarity-invariant hashing."""

from __future__ import annotations

import heapq

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..core.backend import HAS_C_EXT, extract_quads_dispatch
from ..core.deadline import check_deadline
from ..core.validation import points, positive_scalar

__all__ = ['HAS_C_EXT', 'compute_quad_code', 'extract_quads', 'flip_quad_codes']


def compute_quad_code(backbone_a: ArrayLike, backbone_b: ArrayLike, interior_pts: ArrayLike, *,
                      canonicalize: bool = True) -> tuple[NDArray[np.float64], bool]:
    """Compute Astrometry.net normalized quad coordinates for interior stars.

    Constructs the scale-, rotation-, and translation-invariant frame sending
    ``backbone_a`` to ``(0, 0)`` and ``backbone_b`` to ``(1, 1)``, then maps
    the remaining vertices into that coordinate system.

    Parameters
    ----------
    backbone_a, backbone_b
        Pixel coordinates of the two backbone anchor stars.
    interior_pts
        One interior star (for 3-star triangles) or two interior stars (for
        4-star quads) expressed in pixel or tangent-plane coordinates.
    canonicalize
        Enforce Astrometry.net canonical symmetry rules (``cx <= 0.5`` for
        triangles; ``cx <= dx`` and ``cx + dx <= 1`` for quads), swapping
        endpoints when needed.

    Returns
    -------
    code : ndarray of float64, shape (2 * K,)
        Flattened hash vector ``[cx, cy]`` or ``[cx, cy, dx, dy]``.
    swapped : bool
        ``True`` if canonicalization swapped backbone ``A <-> B``.

    Raises
    ------
    ValueError
        If ``backbone_a`` and ``backbone_b`` coincide.
    """
    pt_a = np.asarray(backbone_a, dtype=np.float64)
    pt_b = np.asarray(backbone_b, dtype=np.float64)
    pts = np.asarray(interior_pts, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts[np.newaxis, :]

    ab = pt_b - pt_a
    d2 = float(np.dot(ab, ab))
    if d2 <= 0.0:
        raise ValueError('Backbone stars A and B must be distinct.')

    # Compute the similarity transform mapping A -> (0, 0) and B -> (1, 1)
    # via complex multiplication: (z * (1 + i)) / (dx + i*dy).
    dx = float(ab[0])
    dy = float(ab[1])
    cos_t = (dx + dy) / d2
    sin_t = (dy - dx) / d2

    # Translate interior vertices relative to A and rotate/scale them into [u, v].
    rel = pts - pt_a
    ux = rel[:, 0] * cos_t + rel[:, 1] * sin_t
    uy = -rel[:, 0] * sin_t + rel[:, 1] * cos_t
    uv = np.column_stack([ux, uy])

    # Apply Astrometry.net canonical symmetry rules to obtain a unique ordering:
    # - Sort interior stars C and D by increasing u coordinate (cx <= dx).
    # - Swap backbone A <-> B if needed so the centroid satisfies sum(u) <= 1.
    swapped = False
    if canonicalize:
        if uv.shape[0] == 2:
            if uv[0, 0] > uv[1, 0]:
                uv = uv[[1, 0]]
            if uv[0, 0] + uv[1, 0] > 1.0:
                uv = 1.0 - uv[[1, 0]]
                swapped = True
        elif uv.shape[0] == 1 and uv[0, 0] > 0.5:
            uv = 1.0 - uv
            swapped = True

    return uv.ravel(), swapped


def flip_quad_codes(codes: ArrayLike, dimquads: int = 4) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Transform geometric hash codes under an axis reflection ``(x, y) -> (y, x)``.

    Swapping pixel axes reverses image parity without re-extracting quads; this
    helper restores canonical Astrometry.net ordering after the flip.

    Parameters
    ----------
    codes
        Original canonical quad hash codes.
    dimquads
        Asterism vertex count (``3`` for triangles, ``4`` for quads).

    Returns
    -------
    flipped : ndarray of float64
        Re-canonicalized parity-flipped hash codes.
    swap_ab : ndarray of bool, shape (N,)
        Mask indicating rows whose backbone vertices ``A <-> B`` swapped
        to maintain ``cx <= 0.5`` (triangles) or ``cx + dx <= 1`` (quads).

    Raises
    ------
    ValueError
        If ``dimquads`` is not 3 or 4, or column count does not match.
    """
    arr = np.asarray(codes, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]

    if dimquads == 3:
        if arr.shape[1] != 2:
            raise ValueError('Expected shape (N, 2) for dimquads=3.')
        # Reflection (x, y) -> (y, x) swaps (cx, cy) -> (cy, cx) in code space;
        # swap A <-> B via (1 - u, 1 - v) whenever cy > 0.5 to stay canonical.
        out = arr[:, [1, 0]].copy()
        swap_ab = out[:, 0] > 0.5
        out[swap_ab] = 1.0 - out[swap_ab]
        return out, swap_ab

    if dimquads == 4:
        if arr.shape[1] != 4:
            raise ValueError('Expected shape (N, 4) for dimquads=4.')
        # Start by exchanging x <-> y coordinates of vertices C and D.
        out = arr[:, [1, 0, 3, 2]].copy()
        # Re-sort interior pair C and D so reflected cx <= dx holds.
        swap_cd = out[:, 0] > out[:, 2]
        if np.any(swap_cd):
            c_part = out[swap_cd, :2].copy()
            out[swap_cd, :2] = out[swap_cd, 2:]
            out[swap_cd, 2:] = c_part

        # Flip backbone A <-> B and swap C <-> D via (1 - d, 1 - c) when cx + dx > 1.
        swap_ab = (out[:, 0] + out[:, 2]) > 1.0
        if np.any(swap_ab):
            new_c = 1.0 - out[swap_ab, 2:]
            new_d = 1.0 - out[swap_ab, :2]
            out[swap_ab, :2] = new_c
            out[swap_ab, 2:] = new_d
        return out, swap_ab

    raise ValueError(f'dimquads must be 3 or 4, got {dimquads}')


def extract_quads(pts: ArrayLike, min_diam: float = 0.0, max_diam: float = np.inf, *, dimquads: int = 4,
                  max_quads: int = 50_000, circle_cut: bool = True, use_c: bool = True,
                  deadline: float | None = None) -> tuple[NDArray[np.int32], NDArray[np.float64]]:
    """Extract canonical geometric hash asterisms from 2D points.

    Parameters
    ----------
    pts
        Star pixel coordinates ordered by descending brightness.
    min_diam
        Minimum Euclidean separation between backbone stars in pixels.
    max_diam
        Maximum Euclidean separation between backbone stars in pixels.
    dimquads
        Number of stars per asterism (``3`` for triangles, ``4`` for quads).
    max_quads
        Maximum top-priority asterisms to retain (``0`` retains all).
    circle_cut
        Restrict interior stars to the circumscribed circle around AB (required
        for rotational invariance); if ``False``, restrict to ``[0, 1]^2``.
    use_c
        Use compiled C++17/OpenMP kernel when available.
    deadline
        Absolute ``time.monotonic()`` wall-clock timeout.

    Returns
    -------
    quad_indices : ndarray of int32, shape (M, dimquads)
        Indices into ``pts`` sorted by deterministic brightness priority.
    codes : ndarray of float64, shape (M, 2 or 4)
        Normalized hash vectors matching ``quad_indices``.

    Raises
    ------
    ValueError
        If coordinates, asterism size, diameter bounds, or ``max_quads`` are invalid.
    TimeoutError
        If ``deadline`` expires during extraction.
    """
    pts_arr = points(pts, 'pts')
    if dimquads not in (3, 4):
        raise ValueError('dimquads must be 3 or 4')

    min_diam = positive_scalar(min_diam, 'min_diam', allow_zero=True)
    hi_diam = 1e18 if max_diam == np.inf else positive_scalar(max_diam, 'max_diam')
    if hi_diam < min_diam or int(max_quads) != max_quads or max_quads < 0:
        raise ValueError('Invalid diameter bounds or max_quads.')

    check_deadline(deadline)
    return extract_quads_dispatch(pts_arr, float(min_diam), hi_diam, dimquads=dimquads, max_quads=max_quads,
                                  circle_cut=circle_cut, deadline=deadline, use_c=use_c,
                                  py_fallback=_extract_quads_numpy)


def _emit_pair_quads(i: int, j: int, cand_idx: NDArray[np.intp], cand_ux: NDArray[np.float64],
                     cand_uy: NDArray[np.float64], dimquads: int, accumulator: _BoundedQuads) -> bool:
    """Append canonicalized triangles or quads generated around backbone ``(i, j)``."""
    n_inner = len(cand_idx)
    if dimquads == 3:
        for k_pos in range(n_inner):
            i0 = i
            i1 = j
            cx = float(cand_ux[k_pos])
            cy = float(cand_uy[k_pos])
            if cx > 0.5:
                i0, i1 = i1, i0
                cx = 1.0 - cx
                cy = 1.0 - cy
            if accumulator.add((i0, i1, int(cand_idx[k_pos])), (cx, cy)):
                return True
        return False

    for a in range(n_inner):
        for b in range(a + 1, n_inner):
            i0 = i
            i1 = j
            i2 = int(cand_idx[a])
            i3 = int(cand_idx[b])
            cx = float(cand_ux[a])
            cy = float(cand_uy[a])
            dx_c = float(cand_ux[b])
            dy_c = float(cand_uy[b])

            if cx > dx_c:
                i2, i3 = i3, i2
                cx, dx_c = dx_c, cx
                cy, dy_c = dy_c, cy

            if cx + dx_c > 1.0:
                i0, i1 = i1, i0
                i2, i3 = i3, i2
                cx, dx_c = 1.0 - dx_c, 1.0 - cx
                cy, dy_c = 1.0 - dy_c, 1.0 - cy

            if accumulator.add((i0, i1, i2, i3), (cx, cy, dx_c, dy_c)):
                return True
    return False


class _BoundedQuads:
    """Bounded min-heap (over negated priority keys) retaining the top-K quads.

    Attributes
    ----------
    limit : int
        Maximum quads to retain (``0`` disables the cap).
    deadline : float or None
        Wall-clock deadline checked every 256 insertions.
    heap : list
        Heap storing ``(negated_key, indices, code)`` tuples.
    count : int
        Total pushed candidate count.
    """

    def __init__(self, limit: int, deadline: float | None = None) -> None:
        self.limit = limit
        self.deadline = deadline
        self.heap: list[tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]] = []
        self.count = 0

    def add(self, indices: tuple[int, ...], code: tuple[float, ...]) -> bool:
        """Push one candidate into the bounded priority heap."""
        self.count += 1
        if self.count % 256 == 0:
            check_deadline(self.deadline)

        # Negate priority tuple so Python's min-heap evicts the worst candidate first.
        key = (sum(indices), max(indices), *indices)
        entry = (tuple(-value for value in key), indices, code)
        if not self.limit or len(self.heap) < self.limit:
            heapq.heappush(self.heap, entry)
        elif entry[0] > self.heap[0][0]:
            heapq.heapreplace(self.heap, entry)
        return False

    def arrays(self, dim: int) -> tuple[NDArray[np.int32], NDArray[np.float64]]:
        """Materialize retained candidates sorted by ascending brightness priority."""
        rows = sorted(self.heap, key=lambda entry: tuple(-v for v in entry[0]))
        idx_arr = np.array([row[1] for row in rows], dtype=np.int32).reshape(-1, dim)
        code_cols = 2 * (dim - 2)
        code_arr = np.array([row[2] for row in rows], dtype=np.float64).reshape(-1, code_cols)
        return idx_arr, code_arr


def _extract_quads_numpy(pts: NDArray[np.float64], min_diam: float, max_diam: float, *, dimquads: int, max_quads: int,
                         circle_cut: bool,
                         deadline: float | None = None) -> tuple[NDArray[np.int32], NDArray[np.float64]]:
    """Pure-NumPy fallback implementation matching ``_core.extract_quads_c``."""
    n = pts.shape[0]
    code_dim = 2 if dimquads == 3 else 4
    if n < dimquads:
        return (np.empty((0, dimquads), dtype=np.int32), np.empty((0, code_dim), dtype=np.float64))

    min_d2 = min_diam * min_diam
    max_d2 = max_diam * max_diam
    accumulator = _BoundedQuads(max_quads, deadline)
    all_idx = np.arange(n)

    for i in range(n):
        ax = pts[i, 0]
        ay = pts[i, 1]
        for j in range(i + 1, n):
            check_deadline(deadline)
            dx = pts[j, 0] - ax
            dy = pts[j, 1] - ay
            d2 = dx * dx + dy * dy
            # Filter candidate backbone pairs by squared pixel diameter limits.
            if d2 < min_d2 or d2 > max_d2 or d2 <= 0.0:
                continue

            # Map every point into the normalized backbone frame A=(0,0), B=(1,1).
            cos_t = (dx + dy) / d2
            sin_t = (dy - dx) / d2
            rx = pts[:, 0] - ax
            ry = pts[:, 1] - ay
            ux = rx * cos_t + ry * sin_t
            uy = -rx * sin_t + ry * cos_t

            # Keep interior vertices inside either the circumcircle centered at
            # (0.5, 0.5) with radius sqrt(0.5) or the normalized unit square.
            if circle_cut:
                mask = ((ux - 0.5)**2 + (uy - 0.5)**2) <= (0.5 + 1e-12)
            else:
                mask = (ux >= 0.0) & (ux <= 1.0) & (uy >= 0.0) & (uy <= 1.0)
            mask[i] = False
            mask[j] = False

            # Enumerate interior combinations and push canonical codes to the heap.
            _emit_pair_quads(i, j, all_idx[mask], ux[mask], uy[mask], dimquads, accumulator)

    check_deadline(deadline)
    return accumulator.arrays(dimquads)


def flip_quads_with_indices(quad_indices: ArrayLike, codes: ArrayLike,
                            dimquads: int = 4) -> tuple[NDArray[np.int32], NDArray[np.float64]]:
    """Apply parity reflection ``(x, y) -> (y, x)`` to both quad indices and codes.

    Parameters
    ----------
    quad_indices
        Original star index rows aligned with ``codes``.
    codes
        Original geometric hash coordinates.
    dimquads
        Asterism vertex count.

    Returns
    -------
    flipped_indices : ndarray of int32, shape (M, dimquads)
        Star indices reordered symmetrically with ``flipped_codes``.
    flipped_codes : ndarray of float64, shape (M, 2 or 4)
        Canonical parity-flipped hash coordinates.
    """
    flipped_codes, swapped_ab = flip_quad_codes(codes, dimquads=dimquads)
    flipped_idx = np.asarray(quad_indices, dtype=np.int32).copy()

    if dimquads == 3:
        flipped_idx[swapped_ab, 0], flipped_idx[swapped_ab, 1] = (flipped_idx[swapped_ab, 1], flipped_idx[swapped_ab,
                                                                                                          0])
        return flipped_idx, flipped_codes

    # Track the same two-stage permutation applied inside `flip_quad_codes` so
    # each quad vertex index continues to correspond to its vertex position.
    arr = np.asarray(codes, dtype=np.float64)
    swap_cd = arr[:, 1] > arr[:, 3]
    if np.any(swap_cd):
        flipped_idx[swap_cd, 2], flipped_idx[swap_cd, 3] = (flipped_idx[swap_cd, 3], flipped_idx[swap_cd, 2])
    if np.any(swapped_ab):
        flipped_idx[swapped_ab] = flipped_idx[swapped_ab][:, [1, 0, 3, 2]]
    return flipped_idx, flipped_codes
