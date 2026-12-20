"""Spherical projections, proper-motion propagation, and 2D geometric transforms."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy.coordinates import SkyCoord, frame_transform_graph
from astropy.time import Time
from numpy.typing import ArrayLike, NDArray

from .validation import points, vector

__all__ = [
    'Transform2D', 'angular_separation', 'arcsec_to_chord', 'center_to_radec_deg', 'center_to_xyz', 'fit_affine',
    'fit_similarity', 'fit_transform', 'gnomonic_deproject', 'gnomonic_project', 'project_radec',
    'propagate_proper_motion', 'radec_to_xyz', 'tangent_basis', 'validate_transform_type', 'world_plane_project',
    'xyz_to_radec']


def arcsec_to_chord(arcsec: float | NDArray[np.float64]) -> float | NDArray[np.float64]:
    """Convert an angular separation in arcseconds to unit-sphere 3D chord length.

    Parameters
    ----------
    arcsec
        Angular separation on the sky in arcseconds.

    Returns
    -------
    float or ndarray of float64
        Straight-line Euclidean distance between two unit vectors separated by
        ``arcsec``, computed as ``2 * sin(theta / 2)``.
    """
    half_rad = 0.5 * np.radians(np.asarray(arcsec, dtype=np.float64) / 3600.0)
    chord = 2.0 * np.sin(half_rad)
    if np.ndim(arcsec) == 0:
        return float(chord)
    return chord


def angular_separation(a: ArrayLike, b: ArrayLike) -> NDArray[np.float64]:
    """Compute great-circle separation between 3D direction vectors in radians.

    Uses ``arctan2(||a x b||, a . b)`` rather than ``arccos(a . b)`` so small
    sub-arcsecond angles near zero and antipodal points near ``pi`` remain
    numerically well-conditioned.

    Parameters
    ----------
    a, b
        Cartesian direction vectors on (or scaled proportionally to) the unit sphere.

    Returns
    -------
    ndarray of float64
        Angular separation in radians over the last axis.
    """
    vec_a = np.asarray(a, dtype=float)
    vec_b = np.asarray(b, dtype=float)
    cross_norm = np.linalg.norm(np.cross(vec_a, vec_b), axis=-1)
    dot_prod = np.sum(vec_a * vec_b, axis=-1)
    return np.arctan2(cross_norm, dot_prod)


def radec_to_xyz(ra_deg: ArrayLike, dec_deg: ArrayLike) -> NDArray[np.float64]:
    """Convert celestial ``(RA, Dec)`` in degrees to 3D ICRS Cartesian unit vectors.

    Parameters
    ----------
    ra_deg
        Right ascension in degrees.
    dec_deg
        Declination in degrees.

    Returns
    -------
    ndarray of float64, shape (..., 3)
        Unit vectors ordered ``(x, y, z)`` along the trailing axis.
    """
    ra_rad = np.deg2rad(np.asarray(ra_deg, dtype=np.float64))
    dec_rad = np.deg2rad(np.asarray(dec_deg, dtype=np.float64))
    cos_dec = np.cos(dec_rad)
    x = cos_dec * np.cos(ra_rad)
    y = cos_dec * np.sin(ra_rad)
    z = np.sin(dec_rad)
    return np.stack([x, y, z], axis=-1)


def xyz_to_radec(xyz: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Convert 3D Cartesian direction vectors to ``(ra_deg, dec_deg)``.

    Parameters
    ----------
    xyz
        3D Cartesian direction vectors (normalized internally before extraction).

    Returns
    -------
    ra_deg : ndarray of float64
        Right ascension wrapped into ``[0, 360)`` degrees.
    dec_deg : ndarray of float64
        Declination in ``[-90, 90]`` degrees.
    """
    vec = np.asarray(xyz, dtype=np.float64)
    norm = np.linalg.norm(vec, axis=-1, keepdims=True)
    # Guard zero vectors against 0/0 division cleanly instead of raising.
    safe_norm = np.where(norm > 0.0, norm, 1.0)
    unit = vec / safe_norm

    ra_deg = np.rad2deg(np.arctan2(unit[..., 1], unit[..., 0])) % 360.0
    dec_deg = np.rad2deg(np.arcsin(np.clip(unit[..., 2], -1.0, 1.0)))
    return ra_deg, dec_deg


def center_to_xyz(
        center: (SkyCoord | str | bytes | tuple[float | str, float | str] | NDArray[np.float64]),
) -> NDArray[np.float64]:
    """Convert any supported pointing center specification to a 3D unit vector.

    Parameters
    ----------
    center
        Sky pointing given as an Astropy ``SkyCoord``, sexagesimal string,
        ``(ra_deg, dec_deg)`` pair, or 3D unit vector.

    Returns
    -------
    ndarray of float64, shape (3,)
        Unit direction vector in ICRS Cartesian coordinates.
    """
    if isinstance(center, SkyCoord):
        icrs = center.icrs
        return radec_to_xyz(float(icrs.ra.deg), float(icrs.dec.deg))
    if isinstance(center, np.ndarray):
        arr = np.asarray(center, dtype=np.float64).ravel()
        if arr.size == 3:
            norm = float(np.linalg.norm(arr))
            if norm > 0.0:
                return arr / norm
        if arr.size == 2:
            return radec_to_xyz(float(arr[0]), float(arr[1]))
    if isinstance(center, (tuple, list)) and len(center) == 2:
        ra_v, dec_v = center
        if isinstance(ra_v, (int, float, np.number)) and isinstance(dec_v, (int, float, np.number)):
            return radec_to_xyz(float(ra_v), float(dec_v))
    sc = SkyCoord(center) if isinstance(center, (str, bytes)) else SkyCoord(*center)
    icrs = sc.icrs
    return radec_to_xyz(float(icrs.ra.deg), float(icrs.dec.deg))


def center_to_radec_deg(
        center: (SkyCoord | str | bytes | tuple[float | str, float | str] | NDArray[np.float64]),
) -> tuple[float, float]:
    """Convert any supported pointing center specification to ``(ra_deg, dec_deg)``.

    Parameters
    ----------
    center
        Sky pointing accepted by :func:`center_to_xyz`.

    Returns
    -------
    ra_deg, dec_deg : float
        ICRS right ascension in ``[0, 360)`` deg and declination in ``[-90, 90]`` deg.
    """
    ra_deg, dec_deg = xyz_to_radec(center_to_xyz(center))
    return float(ra_deg), float(dec_deg)


def tangent_basis(center_xyz: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Construct an orthonormal sky tangent triad ``(center, e_west, e_north)``.

    Follows Astrometry.net's West/North tangent-plane basis convention where
    ``+xi_west`` points West (decreasing RA) and ``+eta_north`` points North.

    Parameters
    ----------
    center_xyz
        Tangent-point direction vector.

    Returns
    -------
    center : ndarray of float64, shape (3,)
        Normalized tangent-point unit vector.
    e_west : ndarray of float64, shape (3,)
        Unit tangent axis pointing locally West.
    e_north : ndarray of float64, shape (3,)
        Unit tangent axis pointing locally North.
    """
    center = np.asarray(center_xyz, dtype=np.float64).reshape(3)
    center = center / np.linalg.norm(center)

    rho = np.hypot(center[0], center[1])
    if rho > 1e-12:
        cos_a = center[0] / rho
        sin_a = center[1] / rho
    else:
        # Exactly at +Z or -Z pole: align reference meridian with +X (RA = 0)
        # so the basis varies smoothly without a 0/0 azimuth singularity.
        cos_a = 1.0
        sin_a = 0.0

    # Increasing RA points East; astronomical tangent frames set +xi westward.
    e_east = np.array([-sin_a, cos_a, 0.0], dtype=np.float64)
    e_west = -e_east
    e_north = np.cross(center, e_east)
    e_north = e_north / np.linalg.norm(e_north)
    return center, e_west, e_north


def gnomonic_project(xyz: ArrayLike, center_xyz: ArrayLike) -> NDArray[np.float64]:
    """Project 3D unit vectors onto the gnomonic tangent plane at ``center_xyz``.

    Parameters
    ----------
    xyz
        Target direction vectors.
    center_xyz
        Tangent-point center direction.

    Returns
    -------
    ndarray of float64, shape (..., 2)
        Tangent offsets ``(xi_west, eta_north)`` in radians. Points in the
        back hemisphere (``dot(xyz, center) <= 1e-12``) are masked as ``NaN``.
    """
    pts = np.asarray(xyz, dtype=np.float64)
    center, e_west, e_north = tangent_basis(center_xyz)

    denom = np.einsum('...i,i->...', pts, center)
    valid = denom > 1e-12
    safe_denom = np.where(valid, denom, 1.0)
    delta = pts / safe_denom[..., None] - center

    xi = np.einsum('...i,i->...', delta, e_west)
    eta = np.einsum('...i,i->...', delta, e_north)
    out = np.stack([xi, eta], axis=-1)
    out[~valid] = np.nan
    return out


def world_plane_project(xyz: ArrayLike, center_xyz: ArrayLike, scale: float = 1.0) -> NDArray[np.float64]:
    """Project 3D unit vectors onto the standard FITS East-left IWC plane.

    Negates the horizontal axis relative to :func:`gnomonic_project` so the
    returned coordinates follow standard FITS World Coordinate System IWC
    orientation ``(x_east, y_north) = (-xi_west, eta_north) * scale``.

    Parameters
    ----------
    xyz
        Target sky unit vectors.
    center_xyz
        Tangent-point CRVAL unit vector.
    scale
        Unit conversion factor (e.g., ``180 / pi`` for FITS degrees).

    Returns
    -------
    ndarray of float64, shape (N, 2)
        Intermediate world coordinates ``(x_east, y_north)`` scaled by ``scale``.
    """
    proj_wn = gnomonic_project(xyz, center_xyz) * scale
    return np.column_stack([-proj_wn[..., 0], proj_wn[..., 1]])


def gnomonic_deproject(xy_rad: ArrayLike, center_xyz: ArrayLike) -> NDArray[np.float64]:
    """Deproject tangent-plane offsets ``(xi_west, eta_north)`` onto the sphere.

    Parameters
    ----------
    xy_rad
        Tangent offsets ``(xi_west, eta_north)`` in radians around ``center_xyz``.
    center_xyz
        Tangent-point center direction.

    Returns
    -------
    ndarray of float64, shape (..., 3)
        Normalized 3D unit direction vectors on the sky.
    """
    xy = np.asarray(xy_rad, dtype=np.float64)
    center, e_west, e_north = tangent_basis(center_xyz)
    vec = center + xy[..., 0:1] * e_west + xy[..., 1:2] * e_north
    norm = np.linalg.norm(vec, axis=-1, keepdims=True)
    return vec / norm


def project_radec(ra_deg: ArrayLike, dec_deg: ArrayLike, center_ra_deg: float, center_dec_deg: float,
                  unit: str = 'arcsec') -> NDArray[np.float64]:
    """Project celestial ``(RA, Dec)`` around a field center onto a gnomonic plane.

    Parameters
    ----------
    ra_deg, dec_deg
        Target sky coordinates in degrees.
    center_ra_deg, center_dec_deg
        Tangent-point field center in degrees.
    unit
        Output angular unit for tangent offsets ``(xi_west, eta_north)``.

    Returns
    -------
    ndarray of float64, shape (..., 2)
        Projected West/North tangent offsets in ``unit``.

    Raises
    ------
    ValueError
        If ``unit`` is not one of the supported unit names.
    """
    pts_xyz = radec_to_xyz(ra_deg, dec_deg)
    ctr_xyz = radec_to_xyz(center_ra_deg, center_dec_deg)
    proj = gnomonic_project(pts_xyz, ctr_xyz)

    factors = {'rad': 1.0, 'deg': 180.0 / np.pi, 'arcmin': (180.0 / np.pi) * 60.0, 'arcsec': (180.0 / np.pi) * 3600.0}
    if unit not in factors:
        raise ValueError(f'Unsupported unit {unit!r}; choose from {tuple(factors)}.')
    return proj * factors[unit]


def propagate_proper_motion(coords: SkyCoord, obstime: Time | str | None) -> SkyCoord:
    """Propagate catalog coordinates to ``obstime`` when proper motions exist.

    Stars lacking finite proper-motion components (such as faint entries in
    Gaia DR3) have their missing proper-motion fields zeroed rather than letting
    ``NaN`` corrupt space-motion propagation across valid catalog rows.

    Parameters
    ----------
    coords
        Input catalog sky coordinates.
    obstime
        Target observation epoch. When ``None``, or when ``coords`` carries no
        velocity differentials, ``coords`` is returned unchanged.

    Returns
    -------
    astropy.coordinates.SkyCoord
        Coordinates propagated to ``obstime`` in the original frame.

    Raises
    ------
    ValueError
        If velocity differentials exist on ``coords`` without an ``obstime``.
    """
    if obstime is None:
        return coords
    if not isinstance(obstime, Time):
        obstime = Time(obstime)
    if 's' not in coords.data.differentials:
        return coords
    if coords.obstime is None:
        raise ValueError('Proper-motion propagation requires a catalog obstime.')

    rep = coords.spherical
    differential = rep.differentials['s']
    components = {name: getattr(differential, name) for name in differential.components}
    changed = False
    for name in ('d_lon_coslat', 'd_lon', 'd_lat'):
        if name in components:
            val = components[name]
            if np.any(~np.isfinite(val)):
                components[name] = np.where(np.isfinite(val), val, 0 * val.unit)
                changed = True

    if not changed:
        return coords.apply_space_motion(new_obstime=obstime)

    # Rebuild the full frame representation so distance, radial velocity,
    # equinox, observer location, and non-frame SkyCoord attributes survive.
    clean_rep = rep.without_differentials().with_differentials(type(differential)(**components))
    frame = coords.frame.realize_frame(clean_rep)
    extra = {
        name: getattr(coords, name)
        for name in frame_transform_graph.frame_attributes
        if name not in frame.frame_attributes and getattr(coords, name, None) is not None
    }
    clean = SkyCoord(frame, **extra)
    return clean.apply_space_motion(new_obstime=obstime)


@dataclass
class Transform2D:
    """Homogeneous 2D linear transformation (translation, similarity, or affine).

    Attributes
    ----------
    matrix : ndarray of float64, shape (3, 3)
        Homogeneous projective matrix acting on column vectors ``[x, y, 1]^T``.
    kind : str, default="similarity"
        Transform family (``"translation"``, ``"similarity"``, or ``"affine"``).
    """

    matrix: NDArray[np.float64]
    kind: str = 'similarity'

    def __post_init__(self) -> None:
        self.matrix = np.asarray(self.matrix, dtype=np.float64).reshape(3, 3)

    def apply(self, xy: ArrayLike) -> NDArray[np.float64]:
        """Apply the affine transformation to ``(N, 2)`` or single ``(2,)`` coords.

        Parameters
        ----------
        xy
            Input 2D coordinates.

        Returns
        -------
        ndarray of float64, shape (N, 2) or (2,)
            Transformed coordinates matching input dimensionality.
        """
        pts = np.asarray(xy, dtype=np.float64)
        single = pts.ndim == 1
        if single:
            pts = pts[None, :]

        lin = self.matrix[:2, :2]
        trans = self.matrix[:2, 2]
        out = pts @ lin.T + trans
        return out[0] if single else out

    @property
    def translation(self) -> tuple[float, float]:
        """Translation offset ``(tx, ty)`` in output units."""
        return float(self.matrix[0, 2]), float(self.matrix[1, 2])

    @property
    def parity(self) -> int:
        """Orientation sign: ``+1`` for proper rotation, ``-1`` if reflected."""
        det = np.linalg.det(self.matrix[:2, :2])
        return -1 if det < 0 else 1

    @property
    def scale(self) -> float:
        """Characteristic uniform scale ``sqrt(|det(A)|)``."""
        return float(np.sqrt(abs(np.linalg.det(self.matrix[:2, :2]))))

    @property
    def rotation_deg(self) -> float:
        """In-plane rotation angle in degrees after stripping mirror sign on x."""
        lin = self.matrix[:2, :2].copy()
        if np.linalg.det(lin) < 0:
            lin[:, 0] = -lin[:, 0]
        return float(np.rad2deg(np.arctan2(lin[1, 0], lin[0, 0])))

    def inverse(self) -> Transform2D:
        """Return the analytical inverse 2D transformation."""
        return Transform2D(matrix=np.linalg.inv(self.matrix), kind=self.kind)


def fit_similarity(src_xy: ArrayLike, dst_xy: ArrayLike, allow_reflection: bool = False,
                   weights: ArrayLike | None = None) -> Transform2D:
    """Fit weighted 2D similarity ``src_xy -> dst_xy`` via Umeyama (1991) SVD.

    Parameters
    ----------
    src_xy, dst_xy
        Corresponding source and destination coordinates with ``N >= 2``.
    allow_reflection
        If ``True``, permit improper rotations (determinant ``-1``).
    weights
        Positive per-point weights. Defaults to equal weights.

    Returns
    -------
    Transform2D
        Optimal least-squares similarity transform.

    Raises
    ------
    ValueError
        If input shapes differ or source points have zero variance.
    """
    src = points(src_xy, 'src_xy', min_count=2)
    dst = points(dst_xy, 'dst_xy', min_count=2)
    if src.shape != dst.shape:
        raise ValueError('fit_similarity requires matching (N, 2) arrays with N >= 2.')

    weight = (np.ones(len(src), dtype=np.float64)
              if weights is None else vector(weights, len(src), 'weights', positive=True))
    weight = weight / weight.max()
    weight /= weight.sum()

    mu_s = np.sum(src * weight[:, None], axis=0)
    mu_d = np.sum(dst * weight[:, None], axis=0)
    src_centered = src - mu_s
    dst_centered = dst - mu_d

    var_s = float(np.sum(weight * np.sum(src_centered * src_centered, axis=1)))
    if var_s <= 0.0:
        raise ValueError('Degenerate source configuration with zero variance.')

    cov = (dst_centered.T * weight) @ src_centered
    u_mat, singular, vt_mat = np.linalg.svd(cov)

    # Flip the smallest singular mode sign if SVD selected a reflection while
    # improper rotations are disallowed.
    d_vec = np.ones(2, dtype=np.float64)
    det_uv = np.linalg.det(u_mat) * np.linalg.det(vt_mat)
    if not allow_reflection and det_uv < 0:
        d_vec[-1] = -1.0

    rot = u_mat @ np.diag(d_vec) @ vt_mat
    scale = float(np.sum(singular * d_vec) / var_s)
    trans = mu_d - scale * (rot @ mu_s)

    mat = np.eye(3, dtype=np.float64)
    mat[:2, :2] = scale * rot
    mat[:2, 2] = trans
    return Transform2D(matrix=mat, kind='similarity')


def fit_affine(src_xy: ArrayLike, dst_xy: ArrayLike) -> Transform2D:
    """Fit full 6-DOF 2D affine transform ``src_xy -> dst_xy`` via least squares.

    Parameters
    ----------
    src_xy, dst_xy
        Corresponding source and destination points with ``N >= 3``.

    Returns
    -------
    Transform2D
        Best-fit 6-DOF affine transform.

    Raises
    ------
    ValueError
        If shapes disagree or points are collinear (rank < 3).
    """
    src = points(src_xy, 'src_xy', min_count=3)
    dst = points(dst_xy, 'dst_xy', min_count=3)
    if src.shape != dst.shape:
        raise ValueError('fit_affine requires matching (N, 2) arrays with N >= 3.')

    design = np.column_stack([src, np.ones(src.shape[0], dtype=np.float64)])
    coef, _, rank, _ = np.linalg.lstsq(design, dst, rcond=None)
    if rank < 3:
        raise ValueError('Affine fitting requires three noncollinear source points.')

    mat = np.eye(3, dtype=np.float64)
    mat[:2, :] = coef.T
    return Transform2D(matrix=mat, kind='affine')


def validate_transform_type(kind: str) -> str:
    """Validate a transform family name shared by registration matchers.

    Parameters
    ----------
    kind
        Transform family name.

    Returns
    -------
    str
        Validated family name (``"translation"``, ``"similarity"``, or ``"affine"``).

    Raises
    ------
    ValueError
        If ``kind`` is not a supported transform family.
    """
    if kind not in ('translation', 'similarity', 'affine'):
        raise ValueError("transform_type must be 'translation', 'similarity', or 'affine'.")
    return kind


def fit_transform(src_xy: ArrayLike, dst_xy: ArrayLike, kind: str = 'similarity',
                  allow_reflection: bool = False) -> Transform2D:
    """Fit a transform of the requested family to established correspondences.

    Parameters
    ----------
    src_xy, dst_xy
        Corresponding source and destination point coordinates.
    kind
        Transform parameterization to fit.
    allow_reflection
        Whether to permit parity flips when ``kind == "similarity"``.

    Returns
    -------
    Transform2D
        Fitted transformation matrix wrapped in :class:`Transform2D`.

    Raises
    ------
    ValueError
        If ``kind`` is invalid or point arrays are incompatible.
    """
    validate_transform_type(kind)
    if kind == 'affine':
        return fit_affine(src_xy, dst_xy)
    if kind == 'similarity':
        return fit_similarity(src_xy, dst_xy, allow_reflection=allow_reflection)

    src = points(src_xy, 'src_xy', min_count=1)
    dst = points(dst_xy, 'dst_xy', min_count=1)
    if src.shape != dst.shape:
        raise ValueError('Source and destination shapes must match.')

    matrix = np.eye(3, dtype=np.float64)
    matrix[:2, 2] = np.mean(dst - src, axis=0)
    return Transform2D(matrix, kind='translation')
