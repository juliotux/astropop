"""WCS hypothesis verification helpers retaining matched star bookkeeping."""

from __future__ import annotations

from typing import Any

import numpy as np
from astropy.wcs import WCS
from numpy.typing import ArrayLike, NDArray

from ..geometry import xyz_to_radec

__all__ = ['score_wcs']


def score_wcs(wcs: WCS, field_xy: ArrayLike, reference_xyz: ArrayLike, shape: tuple[int, int], verifier: Any, *,
              margin: float = 5.0) -> tuple[Any, NDArray[np.int32]]:
    """Evaluate Bayesian verification score for ``wcs`` over visible reference stars.

    Parameters
    ----------
    wcs
        Candidate astrometric solution mapping sky coordinates to pixels.
    field_xy
        Brightness-ordered field star pixel coordinates.
    reference_xyz
        Catalog ICRS unit direction vectors.
    shape
        Image dimensions ``(ny, nx)`` in pixels.
    verifier
        Verifier instance exposing ``score(ref_xy, field_xy, ...)``.
    margin
        Guard band in pixels around the image border to keep near-edge stars
        that may shift slightly inside/outside during refinement.

    Returns
    -------
    result : VerificationResult
        Log-odds score and matched pairs indexed into the filtered reference subset.
    ref_ids : ndarray of int32
        Indices into ``reference_xyz`` corresponding to the projected stars kept
        inside the guard box.
    """
    ny, nx = shape
    rx, ry = wcs.all_world2pix(*xyz_to_radec(reference_xyz), 0)
    valid = (np.isfinite(rx)
             & np.isfinite(ry)
             & (rx >= -margin)
             & (rx <= nx + margin)
             & (ry >= -margin)
             & (ry <= ny + margin))
    ids = np.flatnonzero(valid).astype(np.int32)
    ref_xy = np.column_stack([rx[valid], ry[valid]])
    result = verifier.score(ref_xy, field_xy, image_area=float(ny * nx), n_ref_in_field=max(len(ids), 1))
    return result, ids
