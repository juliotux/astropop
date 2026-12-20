"""Conditional plate covariance using the last weighted bundle design."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from astropy.wcs import WCS
from numpy.typing import ArrayLike
from scipy import sparse

from ..core.geometry import radec_to_xyz, tangent_basis
from ..core.polynomial import design_matrix, monomial_exponents
from .bundle import _accumulate_shared_external_blocks, _accumulate_shared_internal_blocks, norm_coords
from .types import LogPolarFrameInput


def select_order(observations: list[tuple], maximum: int) -> int:
    """Conservative BIC on fixed external training ties, common degree per bundle."""
    scores = np.zeros(maximum)
    if not observations:
        return 1
    for _, design, target, weights in observations:
        good = weights > 0
        x = design[good]
        y = target[good]
        inv_sigma = np.sqrt(weights[good, None])
        n = len(x)
        for degree in range(1, maximum + 1):
            p = (degree + 1) * (degree + 2) // 2
            if n < 2 * p:
                scores[degree - 1:] = np.inf
                break
            a = x[:, :p] * inv_sigma
            b = y * inv_sigma
            coeff, _, rank, _ = np.linalg.lstsq(a, b, rcond=1e-10)
            if rank != p:
                scores[degree - 1:] = np.inf
                break
            # Estimate excess variance only above the supplied noise floor.
            chi = float(np.sum((b - a @ coeff)**2))
            scale = max(1.0, chi / (2 * n))
            scores[degree - 1] += (chi / scale + 2 * n * np.log(scale) + 2 * p * np.log(2 * n))
    return int(np.argmin(scores)) + 1


def _covariance(a: sparse.csr_matrix) -> np.ndarray | None:
    # Bound working memory for large mosaics. Never report a zero error for
    # unidentifiable modes. Column scaling handles mixed px and degree units.
    m, n = a.shape
    if not n or m < n or n > 1024 or n * m > 4_000_000:
        return None
    a = a.toarray()
    norms = np.linalg.norm(a, axis=0)
    if np.any(norms == 0):
        return None
    _, s, v = np.linalg.svd(a / norms, full_matrices=False)
    if s[-1] <= 1e-10 * s[0]:
        return None
    root = v.T / s / norms[:, None]
    return root @ root.T


@dataclass
class PlateErrors:
    """Marginal covariance and local design for one calibrated frame."""

    covariance: np.ndarray
    center: np.ndarray
    shape: tuple
    order: int
    shared: tuple | None = None

    def design(self, xy: np.ndarray) -> np.ndarray:
        x, y = norm_coords(xy, self.shape)
        a = design_matrix(x, y, monomial_exponents(self.order))
        j = np.zeros((len(xy), 2, len(self.covariance)))
        if self.shared is None:
            j[:, 0, :a.shape[1]] = a
            j[:, 1, a.shape[1]:] = a
        else:
            cd, cf, cg = self.shared
            d = a[:, 3:]
            uv = (xy - (np.array(self.shape[::-1]) - 1) / 2 + np.column_stack([d @ cf, d @ cg]))
            pose = np.column_stack([np.ones(len(xy)), uv])
            j[:, 0, :3] = pose
            j[:, 1, 3:6] = pose
            j[:, :, 6:6 + len(cf)] = cd[None, :, 0, None] * d[:, None, :]
            j[:, :, 6 + len(cf):] = cd[None, :, 1, None] * d[:, None, :]
        return j

    def project(self, wcs: WCS, x: ArrayLike, y: ArrayLike, x_err: ArrayLike,
                y_err: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Propagate to the local east/north plane in square arcseconds."""
        x, y, sx, sy = np.broadcast_arrays(*[np.asarray(v, float) for v in (x, y, x_err, y_err)])
        if (not all(np.isfinite(v).all() for v in (x, y, sx, sy)) or np.any(sx < 0) or np.any(sy < 0)):
            raise ValueError('Require finite coordinates and nonnegative pixel errors')
        xy = np.column_stack([x.ravel(), y.ravel()])
        world = np.asarray(wcs.all_pix2world(xy, 0))
        if not np.isfinite(world).all():
            raise ValueError('Invalid WCS projection')
        ra, dec = np.deg2rad(world.T)
        v = radec_to_xyz(*world.T)
        east = np.column_stack([-np.sin(ra), np.cos(ra), np.zeros_like(dec)])
        axes = np.stack([east, np.cross(v, east)], axis=1)
        center, west, north = tangent_basis(self.center)
        # Derivative of inverse gnomonic projection, projected on the
        # destination tangent axes. The radial component cancels.
        rotation = (axes @ np.column_stack([-west, north])) * (v @ center)[:, None, None]
        j = 3600 * rotation @ self.design(xy)
        cov = j @ self.covariance @ j.transpose(0, 2, 1)
        # Unit vectors keep the finite differences continuous across RA=0.
        for delta, sigma in zip(np.eye(2) * 0.001, (sx, sy), strict=True):
            pair = [radec_to_xyz(*np.asarray(wcs.all_pix2world(xy + sign * delta, 0)).T) for sign in (1, -1)]
            dp = np.einsum('ijk,ik->ij', axes, pair[0] - pair[1])
            shift = np.rad2deg(dp) * 3600 / 0.002 * sigma.reshape(-1, 1)
            cov += shift[:, :, None] * shift[:, None, :]
        return (world[:, 0].reshape(x.shape), world[:, 1].reshape(x.shape), cov.reshape(x.shape + (2, 2)))


def plate_errors(frames: Sequence[LogPolarFrameInput], valid: np.ndarray, order: int, center: np.ndarray,
                 external: list[tuple], internal: list[tuple], ew: float, iw: float,
                 shared: tuple | None = None) -> dict[int, PlateErrors]:
    """Marginalize linked frames in the joint weighted linearization."""
    ids = np.flatnonzero(valid)
    if not len(ids):
        return {}
    n = len(frames)
    p = (order + 1) * (order + 2) // 2
    external = [r for r in external if valid[r[0]]]
    internal = [r for r in internal if valid[r[0]] and valid[r[1]]]
    blocks = []
    if shared is None:
        if len(ids) * p > 1024:
            return {}
        for m, d, _, w in external:
            blocks.append(_block(n, p, [(m, d)], w * ew))
        for m, k, d, g, w in internal:
            blocks.append(_block(n, p, [(m, d), (k, -g)], w * iw))
        if not blocks:
            return {}
        col = np.concatenate([np.arange(m * p, (m + 1) * p) for m in ids])
        cov = _covariance(sparse.vstack(blocks, format='csr')[:, col])
        if cov is None:
            return {}
        result = {}
        for i, m in enumerate(ids):
            sub = cov[i * p:(i + 1) * p, i * p:(i + 1) * p]
            result[m] = PlateErrors(np.kron(np.eye(2), sub), center, frames[m].image_shape, order)
        return result
    t, cd, cf, cg = shared
    h = len(cf)
    if len(ids) * 6 + 2 * h > 1024:
        return {}
    rhs, weights = [], []
    for accumulate, data, scale in [(_accumulate_shared_external_blocks, external, ew),
                                    (_accumulate_shared_internal_blocks, internal, iw)]:
        accumulate(data, t, cd, cf, cg, 6 * n, h, 6 * n + 2 * h, scale, blocks, rhs, weights)
    if not blocks:
        return {}
    mat = sparse.diags(np.concatenate(weights)) @ sparse.vstack(blocks, format='csr')
    col = np.r_[np.concatenate([np.arange(m * 6, (m + 1) * 6) for m in ids]), np.arange(n * 6, n * 6 + 2 * h)]
    cov = _covariance(mat[:, col])
    if cov is None:
        return {}
    result = {}
    for i, m in enumerate(ids):
        idx = np.r_[np.arange(i * 6, (i + 1) * 6), np.arange(len(ids) * 6, len(col))]
        result[m] = PlateErrors(cov[np.ix_(idx, idx)], center, frames[m].image_shape, order, (cd[m], cf, cg))
    return result


def _block(n: int, p: int, terms: list[tuple], w: np.ndarray) -> sparse.csr_matrix:
    mats = [None] * n
    for m, d in terms:
        mats[m] = sparse.csr_matrix(d * np.sqrt(w)[:, None])
    zero = sparse.csr_matrix((len(w), p))
    return sparse.hstack([zero if a is None else a for a in mats], format='csr')
