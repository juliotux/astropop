"""Bidirectional FITS ``TAN-SIP`` <-> ``TPV`` (``PV1_*`` / ``PV2_*``) conversion."""

from __future__ import annotations

import warnings

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from numpy.typing import NDArray

from ..geometry import radec_to_xyz, world_plane_project
from ..polynomial import design_matrix as _eval_design
from .sip import fit_sip_distortion
from .tan import fit_tan_wcs
from .utils import linear_matrix

__all__ = ['sip_to_tpv', 'tpv_to_sip']

# WCSLIB TPV monomial exponents (p_x, p_y) for PV1_k and PV2_k up to degree 4.
# Odd radial terms k=3 (r) and k=11 (r^3) are non-analytic at the origin and
# omitted in pure polynomial exports.
_TPV_PV1_TERMS: dict[int, tuple[int, int]] = {
    0: (0, 0),
    1: (1, 0),
    2: (0, 1),
    4: (2, 0),
    5: (1, 1),
    6: (0, 2),
    7: (3, 0),
    8: (2, 1),
    9: (1, 2),
    10: (0, 3),
    12: (4, 0),
    13: (3, 1),
    14: (2, 2),
    15: (1, 3),
    16: (0, 4)}
_TPV_PV2_TERMS: dict[int, tuple[int, int]] = {k: (py, px) for k, (px, py) in _TPV_PV1_TERMS.items()}
_TPV_ORDER_MAX_K = {1: 2, 2: 6, 3: 10, 4: 16}


def _sample_grid_points(image_shape: tuple[int, int] | None, crpix0: tuple[float, float]) -> NDArray[np.float64]:
    """Build a uniform 25x25 pixel sampling grid covering the detector area."""
    if image_shape is not None:
        ny = int(image_shape[0])
        nx = int(image_shape[1])
        gx = np.linspace(0.0, max(nx - 1.0, 1.0), 25)
        gy = np.linspace(0.0, max(ny - 1.0, 1.0), 25)
    else:
        nx = round(max(2.0 * crpix0[0], 512.0))
        ny = round(max(2.0 * crpix0[1], 512.0))
        gx = np.linspace(0.0, nx, 25)
        gy = np.linspace(0.0, ny, 25)

    px_x, px_y = np.meshgrid(gx, gy)
    return np.column_stack([px_x.ravel(), px_y.ravel()])


def _fit_tpv_axis_terms(x_val: NDArray[np.float64], y_val: NDArray[np.float64], target_deg: NDArray[np.float64],
                        terms_map: dict[int, tuple[int, int]], max_k: int, sx: float, sy: float) -> dict[int, float]:
    """Fit unnormalized ``PVi_k`` polynomial coefficients for one TPV axis."""
    k_list = sorted(k for k in terms_map if k <= max_k)
    exps = [terms_map[k] for k in k_list]
    design = _eval_design(x_val, y_val, exps, scale_u=sx, scale_v=sy)
    coef_norm, _, _, _ = np.linalg.lstsq(design, target_deg, rcond=None)
    return {
        k: float(val_n / ((sx**terms_map[k][0]) * (sy**terms_map[k][1])))
        for k, val_n in zip(k_list, coef_norm, strict=True)
    }


def sip_to_tpv(wcs: WCS, image_shape: tuple[int, int] | None = None, *, order: int | None = None) -> WCS:
    """Convert a ``RA---TAN`` or ``RA---TAN-SIP`` WCS into FITS ``TPV``.

    Samples the input WCS on a uniform detector grid and fits WCSLIB ``PV1_k``
    and ``PV2_k`` distortion polynomials in intermediate degree space.

    Parameters
    ----------
    wcs
        Input ``TAN`` or ``TAN-SIP`` WCS object.
    image_shape
        Image dimensions ``(ny, nx)`` spanning the sampling grid. When omitted,
        a domain inferred from ``2 * CRPIX`` is used.
    order
        Polynomial degree in ``{1, 2, 3, 4}``. Defaults to ``max(a_order, b_order)``
        when ``wcs.sip`` is present, otherwise ``2``.

    Returns
    -------
    astropy.wcs.WCS
        Equivalent ``RA---TPV`` / ``DEC--TPV`` WCS.

    Raises
    ------
    ValueError
        If ``order`` is not an integer in ``{1, 2, 3, 4}``.
    """
    if order is None:
        order = (max(int(wcs.sip.a_order), int(wcs.sip.b_order)) if wcs.sip is not None else 2)
    if int(order) != order or order not in (1, 2, 3, 4):
        raise ValueError('TPV polynomial export supports orders 1 through 4.')
    order = int(order)

    crpix0 = (float(wcs.wcs.crpix[0]) - 1.0, float(wcs.wcs.crpix[1]) - 1.0)
    px_flat = _sample_grid_points(image_shape, crpix0)
    ra_deg, dec_deg = wcs.all_pix2world(px_flat[:, 0], px_flat[:, 1], 0)
    sky = radec_to_xyz(ra_deg, dec_deg)

    crval_xyz = radec_to_xyz(wcs.wcs.crval[0], wcs.wcs.crval[1])
    world_deg = world_plane_project(sky, crval_xyz, scale=180.0 / np.pi)
    xi_deg = world_deg[:, 0]
    eta_deg = world_deg[:, 1]

    cd_deg = linear_matrix(wcs)
    xy_deg = (px_flat - np.asarray(crpix0, dtype=np.float64)) @ cd_deg.T
    x_val = xy_deg[:, 0]
    y_val = xy_deg[:, 1]

    # Normalize degree coordinates before least squares for well-scaled powers.
    sx = max(float(np.max(np.abs(x_val))), 1e-6)
    sy = max(float(np.max(np.abs(y_val))), 1e-6)

    max_k = _TPV_ORDER_MAX_K[order]
    pv1 = _fit_tpv_axis_terms(x_val, y_val, xi_deg, _TPV_PV1_TERMS, max_k, sx, sy)
    pv2 = _fit_tpv_axis_terms(x_val, y_val, eta_deg, _TPV_PV2_TERMS, max_k, sx, sy)

    hdr = fits.Header()
    hdr['NAXIS'] = 2
    hdr['CTYPE1'] = 'RA---TPV'
    hdr['CTYPE2'] = 'DEC--TPV'
    hdr['CUNIT1'] = 'deg'
    hdr['CUNIT2'] = 'deg'
    hdr['CRPIX1'] = float(wcs.wcs.crpix[0])
    hdr['CRPIX2'] = float(wcs.wcs.crpix[1])
    hdr['CRVAL1'] = float(wcs.wcs.crval[0])
    hdr['CRVAL2'] = float(wcs.wcs.crval[1])
    hdr['CD1_1'] = float(cd_deg[0, 0])
    hdr['CD1_2'] = float(cd_deg[0, 1])
    hdr['CD2_1'] = float(cd_deg[1, 0])
    hdr['CD2_2'] = float(cd_deg[1, 1])
    for k, val in pv1.items():
        hdr[f'PV1_{k}'] = val
    for k, val in pv2.items():
        hdr[f'PV2_{k}'] = val
    return WCS(hdr)


def tpv_to_sip(wcs: WCS, image_shape: tuple[int, int], *, order: int | None = None,
               inv_order: int | None = None) -> WCS:
    """Convert a ``RA---TPV`` / ``DEC--TPV`` WCS into ``RA---TAN-SIP``.

    Parameters
    ----------
    wcs
        Input ``TPV`` WCS object containing ``PV1_*`` / ``PV2_*`` distortion terms.
    image_shape
        Image dimensions ``(ny, nx)`` spanning the conversion grid.
    order
        Target SIP degree (``>= 2``). Inferred automatically from nonzero
        TPV keyword indices when omitted.
    inv_order
        Inverse SIP degree (defaults to ``order + 1``).

    Returns
    -------
    astropy.wcs.WCS
        Fitted ``RA---TAN-SIP`` / ``DEC--TAN-SIP`` approximation.

    Raises
    ------
    ValueError
        If inferred TPV terms exceed polynomial degree 4 without an explicit
        ``order``, or if ``order < 2``.
    """
    source_header = wcs.to_header(relax=True)
    has_radial_terms = any(source_header.get(f'PV{axis}_{k}', 0.0) != 0.0 for axis in (1, 2) for k in (3, 11))
    if has_radial_terms:
        warnings.warn('Radial TPV terms are approximated by a SIP polynomial on the image grid.', UserWarning,
                      stacklevel=2)

    if order is None:
        pv_terms = [
            int(key.split('_')[1]) for key in source_header
            if key.startswith(('PV1_', 'PV2_')) and source_header[key] != 0
        ]
        max_k = max(pv_terms, default=6)
        if max_k > 16:
            raise ValueError('TPV terms above degree 4 require an explicit SIP approximation order.')
        if max_k >= 12:
            order = 4
        elif max_k >= 7:
            order = 3
        else:
            order = 2

    if int(order) != order or order < 2:
        raise ValueError('SIP order must be an integer >= 2.')
    order = int(order)

    crpix0 = (float(wcs.wcs.crpix[0]) - 1.0, float(wcs.wcs.crpix[1]) - 1.0)
    px_flat = _sample_grid_points(image_shape, crpix0)
    ra_deg, dec_deg = wcs.all_pix2world(px_flat[:, 0], px_flat[:, 1], 0)
    sky = radec_to_xyz(ra_deg, dec_deg)

    crval_xyz = radec_to_xyz(wcs.wcs.crval[0], wcs.wcs.crval[1])
    w_lin = fit_tan_wcs(px_flat, sky, crpix0=crpix0, crval_xyz=crval_xyz, n_iter=3)
    return fit_sip_distortion(w_lin, px_flat, sky, order=order,
                              inv_order=(order + 1) if inv_order is None else int(inv_order), image_shape=image_shape)
