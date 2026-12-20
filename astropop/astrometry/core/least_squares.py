"""Rank-aware, column-conditioned sparse least squares and graph utilities."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import sparse
from scipy.sparse.linalg import lsmr, svds


def checked_lstsq(matrix: ArrayLike | sparse.spmatrix, rhs: ArrayLike, *, rcond: float = 1e-10) -> NDArray[np.float64]:
    """Solve a full-column-rank sparse linear system with explicit conditioning checks.

    Avoids forming normal equations (``A^T A`` squares the condition number) and
    validates rank after normalizing column norms.

    Parameters
    ----------
    matrix
        Sparse or dense astrometric/photometric design matrix.
    rhs
        Right-hand-side target vector or matrix with ``K`` columns.
    rcond
        Minimum allowed ratio ``sigma_min / sigma_max`` of the column-equilibrated
        design matrix before declaring rank deficiency.

    Returns
    -------
    ndarray of float64, shape (N, K)
        Least-squares parameter solution vectors stacked column-wise.

    Raises
    ------
    ValueError
        If constraints are underdetermined, non-finite, zero-column,
        ill-conditioned, or fail LSMR convergence.
    """
    mat = sparse.csr_matrix(matrix)
    rhs_arr = np.asarray(rhs, dtype=float)
    if rhs_arr.ndim == 1:
        rhs_arr = rhs_arr[:, None]

    # Normalize columns to unit L2 norm first so mixed units (e.g., frame
    # offsets vs. distortion terms) do not skew singular value diagnostics.
    norms = np.sqrt(np.asarray(mat.power(2).sum(axis=0)).ravel())
    has_invalid_shape = mat.shape[0] < mat.shape[1] or mat.shape[1] == 0
    if (has_invalid_shape or np.any(norms == 0) or not np.all(np.isfinite(mat.data))
            or not np.all(np.isfinite(rhs_arr))):
        raise ValueError('Insufficient or nonfinite astrometric constraints.')

    normalized = mat @ sparse.diags(1.0 / norms)

    # Use exact dense SVD for compact frames/subproblems and matrix-free Lanczos
    # (`svds`) for large mosaic Jacobians so peak memory remains bounded.
    if normalized.shape[1] <= 512 and np.prod(normalized.shape) <= 4_000_000:
        singular = np.linalg.svd(normalized.toarray(), compute_uv=False)
        smallest = singular[-1]
        largest = singular[0]
    else:
        smallest = svds(normalized, k=1, which='SM', return_singular_vectors=False)[0]
        largest = svds(normalized, k=1, which='LM', return_singular_vectors=False)[0]

    if smallest <= rcond * largest:
        raise ValueError('Astrometric constraints are rank deficient or ill-conditioned.')

    outputs: list[NDArray[np.float64]] = []
    max_iters = max(100, 5 * mat.shape[1])
    for axis in rhs_arr.T:
        solution = lsmr(normalized, axis, atol=1e-13, btol=1e-13, conlim=1.0 / rcond, maxiter=max_iters)
        # LSMR termination codes 3, 6, 7 indicate condition/iteration failure.
        stop_code = solution[1]
        if stop_code in (3, 6, 7) or not np.all(np.isfinite(solution[0])):
            raise ValueError('Astrometric least-squares solve did not converge.')
        outputs.append(solution[0] / norms)

    return np.column_stack(outputs)


def graph_components(count: int, edges: Sequence[tuple[int, int]]) -> Iterator[list[int]]:
    """Yield sorted connected components of an undirected graph ``0..count-1``.

    Isolated vertices are retained as single-element components so every frame
    or node appears in the partition.

    Parameters
    ----------
    count
        Total number of vertices indexed ``0`` through ``count - 1``.
    edges
        Undirected vertex index pairs defining adjacency.

    Yields
    ------
    list of int
        Sorted node indices for one connected component.
    """
    adjacency: list[set[int]] = [set() for _ in range(count)]
    for node_a, node_b in edges:
        adjacency[node_a].add(node_b)
        adjacency[node_b].add(node_a)

    unseen = set(range(count))
    while unseen:
        start = min(unseen)
        unseen.remove(start)
        group: list[int] = []
        todo = [start]

        while todo:
            node = todo.pop()
            group.append(node)
            for neighbor in sorted(adjacency[node] & unseen):
                unseen.remove(neighbor)
                todo.append(neighbor)

        yield sorted(group)
