"""Robust photometric zero-points on the graph of usable frame overlaps."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from astropy.stats import mad_std
from numpy.typing import NDArray
from scipy import sparse

from ..core.least_squares import checked_lstsq, graph_components
from .types import LogPolarFrameInput

__all__ = ['solve_relative_photometry']


def solve_relative_photometry(frames: Sequence[LogPolarFrameInput], ext_f_indices: list[NDArray[np.int32]],
                              ext_r_indices: list[NDArray[np.int32]],
                              int_pairs_by_pair: list[tuple[int, int, NDArray[np.int32],
                                                            NDArray[np.int32]]], ref_mags: NDArray[np.float64] | None,
                              ref_mag_err: NDArray[np.float64] | None = None) -> NDArray[np.float64]:
    """Solve per-frame photometric zero-points over external and overlap ties.

    Each connected component with external magnitude anchors solves for absolute
    zero-points; purely internal components fix their lowest frame index to
    ``0.0`` to remove additive gauge freedom. Components without usable
    photometry remain ``NaN``.

    Parameters
    ----------
    frames
        Input frames optionally providing instrumental ``mags`` and ``mag_err``.
    ext_f_indices
        Matched source indices into each frame's ``mags``.
    ext_r_indices
        Corresponding matched indices into ``ref_mags``.
    int_pairs_by_pair
        Overlapping star pairs ``(m, n, idx_m, idx_n)`` linking frames ``m < n``.
    ref_mags
        Reference catalog magnitudes; when ``None``, only relative overlap ties
        are solved.
    ref_mag_err
        Reference magnitude uncertainties in mag (defaults to 0.03 mag).

    Returns
    -------
    ndarray of shape (F,)
        Solved magnitude zero-point offset per frame, with unconstrained frames
        set to ``NaN``.
    """
    count = len(frames)
    offsets = np.full(count, np.nan)
    mags = [None if f.mags is None else np.asarray(f.mags, dtype=float) for f in frames]
    errors = [np.full(len(f.xy), 0.03) if f.mag_err is None else np.asarray(f.mag_err, dtype=float) for f in frames]

    rows: list[int] = []
    cols: list[int] = []
    values: list[float] = []
    rhs: list[float] = []
    edges: list[tuple[int, int]] = []
    anchors: set[int] = set()

    def add_differences(m: int, n: int | None, differences: NDArray[np.float64], variance: NDArray[np.float64]) -> bool:
        differences = np.asarray(differences)
        finite = np.isfinite(differences) & np.isfinite(variance)
        differences = differences[finite]
        variance = variance[finite]
        if not len(differences):
            return False

        # Floor MAD scatter at 0.03 mag so identical synthetic magnitudes cannot
        # collapse the 3.5-sigma gate to zero and reject valid measurements.
        median = float(np.median(differences))
        scatter = max(float(mad_std(differences)), 0.03)
        keep = np.abs(differences - median) <= 3.5 * np.sqrt(scatter**2 + variance)
        differences = differences[keep]
        variance = variance[keep]
        for difference, var in zip(differences, variance, strict=True):
            # Cap inverse variance to avoid singular weights when errors are tiny.
            weight = 1.0 / np.sqrt(max(float(var), 0.001**2))
            row = len(rhs)
            rows.append(row)
            cols.append(m)
            values.append(weight)
            if n is not None:
                rows.append(row)
                cols.append(n)
                values.append(-weight)
            rhs.append(float(difference) * weight)
        return bool(len(differences))

    if ref_mags is not None:
        for m in range(count):
            if mags[m] is None:
                continue
            f_ids = ext_f_indices[m]
            r_ids = ext_r_indices[m]
            ref_var = 0.03**2 if ref_mag_err is None else ref_mag_err[r_ids]**2
            if add_differences(m, None, ref_mags[r_ids] - mags[m][f_ids], errors[m][f_ids]**2 + ref_var):
                anchors.add(m)

    for m, n, im, jn in int_pairs_by_pair:
        if (mags[m] is not None and mags[n] is not None
                and add_differences(m, n, mags[n][jn] - mags[m][im], errors[m][im]**2 + errors[n][jn]**2)):
            edges.append((m, n))

    for component in graph_components(count, edges):
        if not any(m in cols for m in component):
            continue
        # Pin the arbitrary global zero-point gauge on purely relative clusters.
        if not anchors.intersection(component):
            rows.append(len(rhs))
            cols.append(component[0])
            values.append(1.0)
            rhs.append(0.0)
        matrix = sparse.coo_matrix((values, (rows, cols)), shape=(len(rhs), count)).tocsr()
        sub = matrix[:, component]
        relevant = np.asarray(sub.getnnz(axis=1)).ravel() > 0
        offsets[component] = checked_lstsq(sub[relevant], np.asarray(rhs)[relevant])[:, 0]

    return offsets
