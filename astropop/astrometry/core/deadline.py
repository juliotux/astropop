"""Cooperative wall-clock deadline helpers for solvers and extraction."""

from __future__ import annotations

import time


def check_deadline(deadline: float | None) -> None:
    """Raise ``TimeoutError`` if the monotonic wall-clock deadline has passed.

    Parameters
    ----------
    deadline
        Absolute ``time.monotonic()`` timestamp after which work must abort,
        or ``None`` to disable deadline enforcement.

    Raises
    ------
    TimeoutError
        If ``time.monotonic()`` has reached or exceeded ``deadline``.
    """
    # Check unconditionally so searches with zero candidate hits still honor
    # small timeouts instead of appearing to hang.
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError('QuadHashSolver exceeded timeout_s before solving.')


def remaining_time(deadline: float | None) -> float:
    """Return remaining wall-clock budget in seconds for the C++ backend.

    Parameters
    ----------
    deadline
        Absolute ``time.monotonic()`` deadline timestamp, or ``None``.

    Returns
    -------
    float
        Remaining nonnegative seconds, or ``-1.0`` as the sentinel value
        expected by ``astropop.astrometry._core`` to disable timeout checking.
    """
    check_deadline(deadline)
    if deadline is None:
        return -1.0
    return max(0.0, deadline - time.monotonic())
