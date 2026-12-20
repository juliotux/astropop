"""Conditioned 2D polynomial helpers shared by SIP, TPV, and log-polar engines."""

from __future__ import annotations

import numpy as np
from numpy.polynomial.polynomial import polyvander2d
from numpy.typing import ArrayLike, NDArray


def monomial_exponents(order: int, min_power: int = 0) -> list[tuple[int, int]]:
    """Enumerate 2D polynomial exponent pairs ``(p, q)`` by total degree.

    Parameters
    ----------
    order
        Maximum total polynomial degree (``p + q <= order``).
    min_power
        Minimum total polynomial degree (``p + q >= min_power``). For FITS
        SIP distortion terms, ``min_power=2`` selects pure nonlinear terms.

    Returns
    -------
    list of tuple of (int, int)
        Ordered ``(p, q)`` exponent pairs sorted by increasing total degree
        ``p + q``, with higher ``x`` power ``p`` ordered first at equal degree
        to match FITS SIP convention.
    """
    exponents: list[tuple[int, int]] = []
    for total_deg in range(min_power, order + 1):
        for p in range(total_deg, -1, -1):
            exponents.append((p, total_deg - p))
    return exponents


def design_matrix(u: ArrayLike, v: ArrayLike, exponents: list[tuple[int, int]], scale_u: float = 1.0,
                  scale_v: float = 1.0) -> NDArray[np.float64]:
    """Evaluate normalized 2D monomial columns for the given exponent list.

    Parameters
    ----------
    u, v
        Predictor coordinates of equal length ``N``.
    exponents
        Monomial powers ``(p, q)`` to include in the design matrix.
    scale_u, scale_v
        Coordinate normalization factors applied before computing powers so
        higher-order columns remain numerically well-conditioned.

    Returns
    -------
    ndarray of float64, shape (N, len(exponents))
        Design matrix whose column ``k`` equals ``(u / scale_u)**p * (v / scale_v)**q``.
    """
    u_norm = np.asarray(u, dtype=float) / scale_u
    v_norm = np.asarray(v, dtype=float) / scale_v
    if not exponents:
        return np.empty((len(u_norm), 0), dtype=float)

    # `polyvander2d` computes the full rectangular tensor grid in compiled C;
    # slice out just the requested triangular `(p, q)` indices to preserve
    # the caller's exact column ordering without Python power loops.
    max_p = max(p for p, _ in exponents)
    max_q = max(q for _, q in exponents)
    vander = polyvander2d(u_norm, v_norm, (max_p, max_q))
    cols = [p * (max_q + 1) + q for p, q in exponents]
    return vander[:, cols]
