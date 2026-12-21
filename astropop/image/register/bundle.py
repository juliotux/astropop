# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Joint relative astrometry in pixels, with a fixed reference exposure."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from skimage.transform import AffineTransform

from ...astrometry.core.least_squares import checked_lstsq
from ...astrometry.core.polynomial import design_matrix, monomial_exponents
from ...astrometry.core.statistics import radial_clip_scale
from ...astrometry.logpolar.bundle import mutual_pairs
from .transforms import Family, PixelMap, Transform, calibrated, polynomial_map


def _tracks(catalogs: dict[int, NDArray], seeds: dict[int, Transform]) -> tuple[NDArray, NDArray, NDArray]:
    """Assign a common ID to stars across any number of overlapping frames."""
    positions = np.empty((0, 2))
    labels, frames = [], []
    for i, xy in catalogs.items():
        projected = seeds[i].inverse(xy)
        # A running master also admits stars outside the anchor footprint.
        src, dst = mutual_pairs(projected, positions, radius=1.5)
        fresh = np.ones(len(xy), dtype=bool)
        fresh[src] = False
        ids = np.empty(len(xy), dtype=int)
        ids[src] = dst
        ids[fresh] = np.arange(len(positions), len(positions) + fresh.sum())
        positions = np.vstack((positions, projected[fresh]))
        labels.append(ids)
        frames.append(np.full(len(xy), i))
    stars = np.concatenate(labels)
    keep = np.bincount(stars)[stars] > 1
    labels = np.unique(stars[keep], return_inverse=True)[1]
    return np.concatenate(frames)[keep], labels, np.vstack(list(catalogs.values()))[keep]


def _basis(xy: NDArray, family: Family, center: NDArray, order: int) -> NDArray:
    """Jacobian of each frame's map into the common detector plane."""
    if family == 'similarity':
        x, y = xy.T
        basis = np.zeros((len(xy), 2, 4))
        basis[:, :, :2] = np.eye(2)
        basis[:, 0, 2:] = np.column_stack((x, -y))
        basis[:, 1, 2:] = np.column_stack((y, x))
        return basis
    degree = {'translation': 0, 'affine': 1, 'polynomial': order}[family]
    uv = (xy - center) / (center + 0.5)
    terms = design_matrix(uv[:, 0], uv[:, 1], monomial_exponents(degree))
    return (terms[:, None, :, None] * np.eye(2)[None, :, None, :]).reshape(len(xy), 2, -1)


def _to_reference(params: NDArray, family: Family, center: NDArray, order: int) -> Transform:
    """Decode the fitted detector-to-reference displacements."""
    if family == 'polynomial':
        return polynomial_map(params.reshape(-1, 2), center, order)
    matrix = np.eye(3)
    matrix[:2, 2] = params[:2]
    if family == 'similarity':
        a, b = params[2:]
        matrix[:2, :2] += [[a, -b], [b, a]]
    elif family == 'affine':
        delta = params[2:].reshape(2, 2).T / (center + 0.5)
        matrix[:2, :2] += delta
        matrix[:2, 2] -= delta @ center
    return AffineTransform(matrix=matrix)


def _pose_matrix(frames: NDArray, basis: NDArray, indices: list[int]) -> sparse.csr_matrix:
    """Omit the anchor's columns to fix the coordinate system exactly."""
    width = basis.shape[-1]
    slots = {index: i for i, index in enumerate(indices)}
    block = np.array([slots.get(i, -1) for i in frames])
    rows = np.flatnonzero(np.repeat(block >= 0, 2))
    cols = np.repeat(block[block >= 0], 2)[:, None] * width + np.arange(width)
    return sparse.csr_matrix((basis[block >= 0].ravel(), (np.repeat(rows, width), cols.ravel())),
                             shape=(2 * len(frames), width * len(indices)))


def _solve(matrix: sparse.csr_matrix, xy: NDArray) -> NDArray:
    """Fit all common positions and frame motions with robust weights."""
    weights = np.ones(len(xy))
    iteration = 0
    while True:
        weighted = sparse.diags(np.repeat(np.sqrt(weights), 2))
        result = checked_lstsq(weighted @ matrix, weighted @ -xy.ravel())[:, 0]
        residuals = np.linalg.norm((matrix @ result).reshape(-1, 2) + xy, axis=1)
        limit = 3 * radial_clip_scale(residuals, floor=0.02)
        if iteration == 3 or np.all(residuals <= limit):
            return result
        weights = np.minimum(1, limit / np.maximum(residuals, 1e-10))**2
        iteration += 1


def adjust(catalogs: dict[int, NDArray], seeds: dict[int, Transform], anchor: int, family: Family, center: NDArray,
           order: int, shared: bool) -> dict[int, Transform]:
    """Jointly minimize all observed centroid offsets from latent star positions."""
    frames, stars, xy = _tracks(catalogs, seeds)
    indices = [i for i in catalogs if i != anchor]
    if set(frames) != set(catalogs):
        raise ValueError('Bundle adjustment requires common stars in each exposure.')
    # Solve P_i(D(x_ij)) - s_j = 0. Each observation contributes once,
    # even when the same star is present in hundreds of images.
    targets = sparse.csr_matrix((-np.ones(2 * len(xy)), (np.arange(2 * len(xy)), 2 * np.repeat(stars, 2)
                                                         + np.tile([0, 1], len(xy)))))
    terms = _basis(xy, 'polynomial', center, order)[:, :, 6:] if shared else None
    corrected = xy
    models: dict[int, Transform] = {anchor: AffineTransform()}
    correction = None
    coeff = np.zeros((len(monomial_exponents(order)), 2))
    for iteration in range(6 if shared else 1):
        basis = _basis(corrected, family, center, order)
        blocks = [_pose_matrix(frames, basis, indices), targets]
        if terms is not None:
            # Linearize shared optical offsets about the last frame poses.
            jac = np.empty((len(xy), 2, 2))
            for i in catalogs:
                pose = models.get(i)
                jac[frames == i] = pose.params[:2, :2] if isinstance(pose, AffineTransform) else np.eye(2)
            blocks.append(sparse.csr_matrix((jac @ terms).reshape(2 * len(xy), -1)))
        solution = _solve(sparse.csr_matrix(sparse.hstack(blocks)), corrected)
        poses = solution[:basis.shape[-1] * len(indices)].reshape(len(indices), -1)
        for i, params in zip(indices, poses):
            models[i] = _to_reference(params, family, center, order)
        if terms is not None:
            step = solution[-terms.shape[-1]:]
            coeff[3:] += step.reshape(-1, 2)
            correction = polynomial_map(coeff, center, order)
            corrected = correction(xy)
            if np.max(np.abs(step)) < 1e-6:
                break
            if iteration == 5:
                raise RuntimeError('Shared distortion fit did not converge.')

    return _sampling_maps(models, anchor, center, correction)


def _sampling_maps(models: dict[int, Transform], anchor: int, center: NDArray,
                   correction: PixelMap | None) -> dict[int, Transform]:
    """Invert the fitted motions to sample original pixels on the anchor grid."""
    output: dict[int, Transform] = {anchor: AffineTransform()}
    for i, model in models.items():
        if i == anchor:
            continue
        if isinstance(model, PixelMap):
            sampling = PixelMap(model.inverse, model, center)
        else:
            sampling = AffineTransform(matrix=np.linalg.inv(model.params))
        output[i] = sampling if correction is None else calibrated(sampling, correction)
    return output
