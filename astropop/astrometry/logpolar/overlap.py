"""Initialization of a group of exposures from one trusted plate."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
from numpy.typing import ArrayLike

from ..core.geometry import radec_to_xyz
from ..core.validation import points
from ..core.wcs import fit_tan_wcs
from .matcher import LogPolarMatcher
from .types import LogPolarFrameInput


def _validated_pairs(pairs: ArrayLike, n_source: int, n_target: int) -> tuple[np.ndarray, np.ndarray]:
    links = np.asarray(pairs)
    if (links.ndim != 2 or links.shape[1] != 2 or links.dtype.kind not in 'iu' or len(links) < 3):
        raise ValueError('Expected at least three integer (source, anchor) pairs')
    src, dst = links.T
    if any(
            len(np.unique(ids)) != len(ids) or ids.min() < 0 or ids.max() >= limit
            for ids, limit in [(src, n_source), (dst, n_target)]):
        raise ValueError('Invalid or repeated overlap indices')
    return src, dst


def _validate_geometry(source: np.ndarray, target: np.ndarray, allow_reflection: bool,
                       scale_bounds: tuple[float, float]) -> None:
    centered = source - source.mean(axis=0)
    if np.linalg.matrix_rank(centered) < 2:
        raise ValueError('Collinear overlap positions')
    mapping = np.linalg.lstsq(centered, target - target.mean(axis=0), rcond=None)[0]
    determinant = np.linalg.det(mapping)
    scale = np.sqrt(abs(determinant))
    lo, hi = scale_bounds
    if (determinant < 0 and not allow_reflection) or not lo - 1e-10 <= scale <= hi + 1e-10:
        raise ValueError('Invalid overlap parity or scale')


def seed_overlaps(frames: Sequence[LogPolarFrameInput], anchor: int, pairs: dict[int, ArrayLike],
                  allow_reflection: bool, scale_bounds: tuple[float,
                                                              float]) -> tuple[list[LogPolarFrameInput], list[int]]:
    """Map overlap sources into the anchor tangent plane before joint fitting."""
    if (len(frames) < 2 or not isinstance(anchor, (int, np.integer)) or not 0 <= anchor < len(frames)):
        raise ValueError('Need two or more frames and a valid anchor index')
    if set(pairs) - (set(range(len(frames))) - {anchor}):
        raise ValueError('Unexpected frame in pairs')
    base = frames[anchor]
    if base.initial_wcs is None:
        raise ValueError('Anchor requires a calibrated initial_wcs')
    target = points(base.xy, min_count=5)
    out = list(frames)
    support = [0] * len(frames)
    for i, frame in enumerate(frames):
        if i == anchor:
            continue
        xy = points(frame.xy, min_count=3)
        if i in pairs:
            src, dst = _validated_pairs(pairs[i], len(xy), len(target))
        else:
            match = LogPolarMatcher(min_matches=max(6, int(0.25 * min(len(xy), len(target)))),
                                    allow_reflection=allow_reflection, scale_bounds=scale_bounds).match(xy, target)
            src, dst = match.matched_src_idx, match.matched_dst_idx
            if match.rms_px > 1.0:
                raise ValueError('Unreliable overlap match')
        _validate_geometry(xy[src], target[dst], allow_reflection, scale_bounds)
        xyz = radec_to_xyz(*base.initial_wcs.all_pix2world(target[dst], 0).T)
        seed = fit_tan_wcs(xy[src], xyz, crpix0=tuple((np.array(frame.image_shape[::-1]) - 1) / 2), allow_shear=False)
        # Check the actual supplied links as well as the nearest neighbours
        # used later in the bundle. A wrong sky seed can still look precise.
        projected = base.initial_wcs.all_world2pix(seed.all_pix2world(xy[src], 0), 0)
        residual = np.linalg.norm(projected - target[dst], axis=1)
        if not np.isfinite(residual).all() or np.sqrt(np.mean(residual**2)) > 2:
            raise ValueError('Overlap links disagree with a similarity plate')
        out[i] = replace(frame, initial_wcs=seed)
        support[i] = len(src)
    return out, support
