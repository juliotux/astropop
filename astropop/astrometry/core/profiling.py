"""Opt-in phase timing and counters without instrumenting scientific results."""

from __future__ import annotations

import math
import time
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from functools import wraps
from threading import Event, Lock, Thread
from typing import Any

_active: ContextVar[PerformanceProfile | None] = ContextVar('astrometry_profile', default=None)
_parent: ContextVar[int | None] = ContextVar('astrometry_profile_parent', default=None)


def counter(name: str, value: int = 1) -> None:
    """Increment a diagnostic counter when a profile is active."""
    profile = _active.get()
    if profile is not None:
        with profile._lock:
            profile._counts[name] += int(value)


def profiling_enabled() -> bool:
    """Whether potentially expensive diagnostic counts should be collected."""
    return _active.get() is not None


def phase(name: str) -> AbstractContextManager:
    """Return an optional phase context for blocks that are not functions."""
    profile = _active.get()
    return nullcontext() if profile is None else profile.span(name)


def measured(name: str) -> Callable:
    """Time a function only when the caller activates a performance profile."""

    def decorate(function: Callable) -> Callable:

        @wraps(function)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            profile = _active.get()
            if profile is None:
                return function(*args, **kwargs)
            with profile.span(name):
                return function(*args, **kwargs)

        return wrapped

    return decorate


class PerformanceProfile:
    """Collect inclusive/exclusive wall times, CPU intervals and optional RSS.

    Profiles are caller-owned, single-use contexts. Nested phase spans are
    exclusive within a calling thread. CPU is process CPU during each span,
    so concurrent spans must not be added as exclusive CPU attribution.
    RSS is sampled process memory, including native arrays, not allocations
    exclusively owned by a stage. Install ``psutil`` for RSS samples.
    New threads need an explicitly copied context to contribute phase events.
    """

    def __init__(self, *, sample_interval: float = 0.02) -> None:
        if not math.isfinite(sample_interval) or sample_interval <= 0:
            raise ValueError('sample_interval must be positive')
        self.sample_interval = float(sample_interval)
        self._counts = Counter()
        self._events = []
        self._samples = []
        self._lock = Lock()
        self._stop = Event()
        self._used = False
        self._next_id = 0
        self._sampler = None

    def __enter__(self) -> PerformanceProfile:
        if self._used:
            raise RuntimeError('A performance profile can only be entered once')
        self._used = True
        self._start = time.perf_counter()
        self._cpu = time.process_time()
        self._token = _active.set(self)
        self._parent_token = _parent.set(None)
        try:
            import psutil
        except ImportError:
            self._rss_available = False
        else:
            self._rss_available = True
            process = psutil.Process()

            def sample() -> None:
                while True:
                    self._samples.append((time.perf_counter(), process.memory_info().rss))
                    if self._stop.wait(self.sample_interval):
                        break

            self._sampler = Thread(target=sample, name='astrometry-rss', daemon=True)
            self._sampler.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._end = time.perf_counter()
        self._cpu_end = time.process_time()
        self._stop.set()
        if self._sampler is not None:
            self._sampler.join()
        _parent.reset(self._parent_token)
        _active.reset(self._token)

    @contextmanager
    def span(self, name: str) -> Iterator[None]:
        """Time one phase, preserving the parent even when the phase fails."""
        with self._lock:
            identifier = self._next_id
            self._next_id += 1
        parent = _parent.get()
        token = _parent.set(identifier)
        started, cpu = time.perf_counter(), time.process_time()
        failed = False
        try:
            yield
        except BaseException:
            failed = True
            raise
        finally:
            event = {
                'id': identifier,
                'parent': parent,
                'phase': name,
                'start': started,
                'end': time.perf_counter(),
                'cpu_s': time.process_time() - cpu,
                'failed': failed}
            with self._lock:
                self._events.append(event)
            _parent.reset(token)

    def report(self) -> dict:
        """Return JSON-compatible timing, memory, counters and explicit residual."""
        if not hasattr(self, '_end'):
            raise RuntimeError('Exit the profile context before requesting a report')

        def coverage(intervals: list[tuple[float, float]]) -> float:
            total, end = 0.0, float('-inf')
            for low, high in sorted(intervals):
                total += max(0.0, high - max(low, end))
                end = max(end, high)
            return total

        children = defaultdict(list)
        for event in self._events:
            children[event['parent']].append((event['start'], event['end']))
        stamps = [stamp for stamp, _ in self._samples]
        rss_values = [rss for _, rss in self._samples]
        phases = {}
        for event in self._events:
            wall = event['end'] - event['start']
            row = phases.setdefault(
                event['phase'], {
                    'calls': 0,
                    'wall_s': 0.0,
                    'exclusive_wall_s': 0.0,
                    'cpu_s': 0.0,
                    'failed': 0,
                    'sampled_peak_rss_mib': None})
            row['calls'] += 1
            row['wall_s'] += wall
            row['exclusive_wall_s'] += max(0.0, wall - coverage(children[event['id']]))
            row['cpu_s'] += event['cpu_s']
            row['failed'] += int(event['failed'])
            samples = rss_values[bisect_left(stamps, event['start']):bisect_right(stamps, event['end'])]
            if samples:
                peak = max(samples) / 1024**2
                row['sampled_peak_rss_mib'] = max(row['sampled_peak_rss_mib'] or 0, peak)
        wall = self._end - self._start
        return {
            'schema': 1,
            'wall_s': wall,
            'cpu_s': self._cpu_end - self._cpu,
            'unprofiled_wall_s': max(0.0, wall - coverage(children[None])),
            'phases': phases,
            'counters': dict(self._counts),
            'rss_available': self._rss_available,
            'sampled_peak_rss_mib': max(
                (rss for _, rss in self._samples), default=0) / 1024**2 if self._rss_available else None,
            'events': sorted(self._events, key=lambda row: row['id'])}
