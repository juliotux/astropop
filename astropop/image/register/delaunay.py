# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Match local stellar triangles using an extended Delaunay mesh."""

from __future__ import annotations

from itertools import combinations

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import Delaunay, QhullError

from ...astrometry.core.geometry import fit_similarity
from ...astrometry.core.kdtree import RadiusKDTree
from ...astrometry.core.matching import unique_nearest
from ...astrometry.logpolar.bundle import mutual_pairs
from .sources import _SourceRegister


def _triangles(xy: NDArray) -> tuple[NDArray, NDArray]:
    """Encode triangles by sorted side ratios and winding."""
    if len(xy) < 3:
        raise ValueError('Delaunay matching requires at least three stars.')
    try:
        offsets, neighbors = Delaunay(xy).vertex_neighbor_vertices
    except QhullError as exc:
        raise ValueError('Cannot triangulate degenerate star positions.') from exc

    # Extend each vertex to its one-ring neighborhood (Pál & Bakos 2006).
    # Extra triangles survive edge flips when a faint star disappears.
    triangles = set()
    for i, (start, end) in enumerate(zip(offsets, offsets[1:])):
        group = sorted([i, *neighbors[start:end]])
        triangles.update(combinations(group, 3))
    indices = np.array(sorted(triangles))
    vertices = xy[indices]
    sides = np.linalg.norm(vertices[:, [1, 2, 0]] - vertices[:, [2, 0, 1]], axis=2)
    # Ordering by the opposite side gives corresponding vertex labels.
    indices = np.take_along_axis(indices, sides.argsort(axis=1), axis=1)
    a, b, c = xy[indices].transpose(1, 0, 2)
    u, v = b - a, c - a
    area = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    sides.sort(axis=1)
    keep = np.abs(area) > 0.05 * sides[:, 2]**2
    ratios = sides[keep, :2] / sides[keep, 2:]
    return indices[keep], np.column_stack((ratios, np.sign(area[keep])))


def delaunay_pairs(source: NDArray, target: NDArray, minimum: int, radius: float) -> tuple[NDArray, NDArray]:
    """Vote for likely star pairs and verify against the entire field."""
    src, code1 = _triangles(source)
    dst, code2 = _triangles(target)
    first, second = mutual_pairs(code1, code2, 0.02)
    # Count only observed candidates, avoiding a dense N by M vote matrix.
    pairs = np.column_stack((src[first].ravel(), dst[second].ravel()))
    candidates, votes = np.unique(pairs, axis=0, return_counts=True)
    ranked = candidates[np.argsort(-votes, kind='stable')[:16]]
    tree = RadiusKDTree(target)
    best = (0, -np.inf)
    result = None
    # Two correspondences seed a similarity. Require independent support
    # elsewhere in the field before accepting a triangle coincidence.
    for (i, j), (k, m) in combinations(ranked, 2):
        if i == k or j == m:
            continue
        model = fit_similarity(source[[i, k]], target[[j, m]])
        if not 0.5 <= model.scale <= 2:
            continue
        left, right, residuals = unique_nearest(model.apply(source), tree, radius)
        if len(left) < minimum:
            continue
        score = (len(left), -float(np.mean(residuals**2)))
        if score > best:
            result = left, right
            best = score
            if len(left) == min(len(source), len(target)):
                break
    if result is None:
        raise RuntimeError('Insufficient consistent Delaunay matches.')
    return result


class DelaunayRegister(_SourceRegister):
    """Match triangles in overlapping stellar neighborhoods.

    Extend the Delaunay mesh by one ring of neighbors. Compare side
    ratios and winding, then verify candidate pairs across the field.
    By default fit a similarity.
    Use this for well-populated fields with rotation or scale changes.

    Parameters
    ----------
    max_control_points
        Maximum number of bright stars used per image (default 50).
    detection_threshold
        Detection threshold in units of background RMS (default 5).
        A sequence retries failed fits in the given order.
    detection_function
        Use ``'segfind'`` for segmentation, ``'daofind'`` for peaks with
        known FWHM, ``'starfind'`` to estimate FWHM or a custom detector
        returning ``x``, ``y`` and ``flux`` columns.
    window
        Optional pair of row and column slices for detection.
    transform
        ``'translation'`` fits an offset, ``'euclidean'`` adds rotation,
        ``'similarity'`` also fits uniform scale, ``'affine'`` allows shear
        and ``'polynomial'`` fits spatially varying offsets.
        ``'auto'`` compares these models on held-out stars. By default
        use the motion described above.
    order
        Total degree for ``'polynomial'`` (2, 3 or 4, default 2).
    distortion
        Shared detector SIP calibration or WCS containing it. Match
        corrected positions and return a map in original pixels.
    **detection_kwargs
        Options passed to the detector.

    Examples
    --------
    >>> from astropop.image.register import DelaunayRegister
    >>> register = DelaunayRegister(max_control_points=80)
    """

    _name = 'delaunay'

    def _pairs(self, reference: NDArray, moving: NDArray,
               minimum: int) -> tuple[NDArray, NDArray]:
        radius = 4.0 if self._family in ('affine', 'polynomial', 'auto') else 1.0
        return delaunay_pairs(reference, moving, max(4, minimum), radius)
