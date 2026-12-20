"""FITS linear transformations and celestial TAN/TAN-SIP WCS builders."""

from __future__ import annotations

import numpy as np
from astropy.wcs import WCS, Sip
from numpy.typing import ArrayLike, NDArray

from ..geometry import xyz_to_radec

__all__ = ['linear_matrix', 'make_tan_wcs']


def linear_matrix(wcs: WCS) -> NDArray[np.float64]:
    """Extract the effective 2x2 pixel-to-sky linear matrix in degrees.

    Works uniformly regardless of whether the FITS header encodes scale and
    rotation via ``CDi_j`` keywords or ``PCi_j`` + ``CDELTi``.

    Parameters
    ----------
    wcs
        Input two-dimensional celestial WCS object.

    Returns
    -------
    ndarray of float64, shape (2, 2)
        Non-singular transformation matrix mapping pixel offset to degrees.

    Raises
    ------
    ValueError
        If ``wcs`` is not 2D celestial, contains non-finite entries, or is singular.
    """
    matrix = np.asarray(wcs.pixel_scale_matrix, dtype=np.float64)
    if matrix.shape != (2, 2) or not np.all(np.isfinite(matrix)):
        raise ValueError('A finite two-dimensional celestial WCS is required.')
    if np.linalg.matrix_rank(matrix) < 2:
        raise ValueError('The WCS linear transformation is singular.')
    return matrix.copy()


def make_tan_wcs(crpix0: tuple[float, float], crval: ArrayLike, cd_deg: ArrayLike, *, sip: Sip | None = None) -> WCS:
    """Construct a FITS celestial ``RA---TAN`` (or ``TAN-SIP``) WCS object.

    Parameters
    ----------
    crpix0
        Zero-based reference pixel coordinate ``(x0, y0)`` (converted internally
        to 1-based FITS ``CRPIX``).
    crval
        Tangent point given either as ``(ra_deg, dec_deg)`` or a 3D unit vector.
    cd_deg
        Linear transformation matrix in degrees per pixel.
    sip
        Optional SIP distortion tables; sets ``CTYPE`` to ``TAN-SIP`` when present.

    Returns
    -------
    astropy.wcs.WCS
        Initialized FITS celestial WCS object.

    Raises
    ------
    ValueError
        If ``crval`` does not have length 2 or 3.
    """
    crval_arr = np.asarray(crval, dtype=np.float64)
    if crval_arr.shape == (3,):
        ra_deg, dec_deg = xyz_to_radec(crval_arr)
    elif crval_arr.shape == (2,):
        ra_deg = float(crval_arr[0])
        dec_deg = float(crval_arr[1])
    else:
        raise ValueError('crval must be a 2-element (ra, dec) or 3-element unit vector.')

    w = WCS(naxis=2)
    suffix = '-SIP' if sip is not None else ''
    w.wcs.ctype = [f'RA---TAN{suffix}', f'DEC--TAN{suffix}']
    w.wcs.cunit = ['deg', 'deg']
    # Astropop indexes pixels from 0, whereas FITS CRPIX defines pixel center 1.0.
    w.wcs.crpix = [float(crpix0[0]) + 1.0, float(crpix0[1]) + 1.0]
    w.wcs.crval = [float(ra_deg), float(dec_deg)]
    w.wcs.cd = np.asarray(cd_deg, dtype=np.float64)
    if sip is not None:
        w.sip = sip
    return w
