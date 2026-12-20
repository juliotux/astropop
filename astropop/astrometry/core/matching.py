"""Deterministic nearest-neighbor and bounding-ball overlap utilities."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .kdtree import RadiusKDTree


def unique_nearest(points: ArrayLike, target_tree: RadiusKDTree,
                   radius: float) -> tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.float64]]:
    """Assign each point to its nearest unclaimed target within ``radius``.

    Pairs are resolved greedily in ascending residual distance (broken ties by
    target then source index) for geometric consensus matching. Catalog position
    + magnitude matching intentionally uses exact global bipartite assignment
    in :mod:`astropop.astrometry.core.catalog_match` instead.

    Parameters
    ----------
    points
        Query coordinates in pixel or 3D unit-vector space.
    target_tree
        Pre-built spatial index over destination points of shape ``(M, D)``.
    radius
        Maximum distance cutoff in the metric of ``target_tree``.

    Returns
    -------
    src_idx : ndarray of int32
        Matched indices into ``points`` ordered by ascending distance.
    dst_idx : ndarray of int32
        Unique matched indices into ``target_tree``.
    residuals : ndarray of float64
        Pairwise distances for the accepted 1-to-1 matches.
    """
    pts = np.asarray(points, dtype=np.float64)
    distances, neighbors = target_tree.query(pts, distance_upper_bound=radius)
    valid = np.isfinite(distances) & (neighbors < target_tree.n)

    source = np.flatnonzero(valid)
    target = neighbors[valid]
    residual = distances[valid]

    # Sort edges primarily by distance and secondarily by (target, source) so
    # equidistant ties remain strictly deterministic across platforms.
    order = np.lexsort((source, target, residual))
    used_targets: set[int] = set()
    kept_positions: list[int] = []
    for pos in order:
        tgt_id = int(target[pos])
        if tgt_id not in used_targets:
            used_targets.add(tgt_id)
            kept_positions.append(int(pos))

    keep = np.asarray(kept_positions, dtype=np.intp)
    return (source[keep].astype(np.int32), target[keep].astype(np.int32), residual[keep])


def overlapping_pairs(point_sets: Sequence[NDArray[np.float64]], radius: float) -> list[tuple[int, int]]:
    """Find frame index pairs ``(i, j)`` with ``i < j`` whose clouds can overlap.

    Uses minimal enclosing Cartesian bounding spheres centered at each cloud's
    centroid as a conservative prefilter before pairwise matching.

    Parameters
    ----------
    point_sets
        Coordinate arrays (for example sky unit vectors) for each frame.
    radius
        Cross-matching tolerance distance in the same metric as ``point_sets``.

    Returns
    -------
    list of tuple of (int, int)
        Sorted index pairs ``(i, j)`` with ``i < j`` whose bounding spheres are
        within ``radius`` of each other.
    """
    active_ids = [idx for idx, pts in enumerate(point_sets) if len(pts) > 0]
    if len(active_ids) < 2:
        return []

    centers = np.array([np.mean(point_sets[idx], axis=0) for idx in active_ids])
    radii = np.array(
        [float(np.max(np.linalg.norm(point_sets[idx] - centers[pos], axis=1))) for pos, idx in enumerate(active_ids)])

    max_reach = 2.0 * float(radii.max()) + radius
    candidates = RadiusKDTree(centers).query_pairs(max_reach)

    pairs: list[tuple[int, int]] = []
    for pos_a, pos_b in candidates:
        dist = float(np.linalg.norm(centers[pos_a] - centers[pos_b]))
        if dist <= radii[pos_a] + radii[pos_b] + radius:
            pairs.append((active_ids[pos_a], active_ids[pos_b]))
    return sorted(pairs)
