"""Profile accounting must remain separate from solver behavior."""

import pytest

from astropop.astrometry.core.profiling import PerformanceProfile
from astropop.astrometry.core.profiling import counter, measured, profiling_enabled


def test_nested_exclusive_timing_and_counters():

    @measured('inner')
    def inner():
        counter('rows', 4)
        return 37

    assert not profiling_enabled()
    assert inner() == 37
    with PerformanceProfile() as profile, profile.span('outer'):
        assert inner() == 37
    result = profile.report()
    assert result['counters'] == {'rows': 4}
    assert result['phases']['inner']['calls'] == 1
    outer, child = result['phases']['outer'], result['phases']['inner']
    assert outer['exclusive_wall_s'] + child['wall_s'] == pytest.approx(outer['wall_s'])
    assert result['unprofiled_wall_s'] >= 0
    assert not profiling_enabled()
    with pytest.raises(RuntimeError):
        profile.__enter__()


def test_failure_and_nested_profile_restore_context():
    with PerformanceProfile() as outer:
        counter('outer')
        with PerformanceProfile() as inner:
            with pytest.raises(ValueError), inner.span('failure'):
                raise ValueError('failure')
            counter('inner')
        counter('outer')
    assert outer.report()['counters'] == {'outer': 2}
    assert inner.report()['counters'] == {'inner': 1}
    assert inner.report()['phases']['failure']['failed'] == 1


def test_profile_lifetime():
    with pytest.raises(ValueError, match='sample_interval'):
        PerformanceProfile(sample_interval=0)
    with PerformanceProfile() as profile:
        with pytest.raises(RuntimeError, match='Exit'):
            profile.report()


def test_sampled_rss_and_optional_dependency(monkeypatch):
    import sys
    from threading import Event
    from types import SimpleNamespace

    # Hold the first reading until the phase has begun. A real sampler
    # runs concurrently, so a sleep cannot guarantee an in-phase sample.
    ready, sampled = Event(), Event()

    def memory_info():
        ready.wait(timeout=5)
        sampled.set()
        return SimpleNamespace(rss=3 * 1024**2)

    process = SimpleNamespace(memory_info=memory_info)
    monkeypatch.setitem(sys.modules, 'psutil', SimpleNamespace(Process=lambda: process))
    with PerformanceProfile(sample_interval=.001) as profile, profile.span('fit'):
        ready.set()
        assert sampled.wait(timeout=5)
        # The sampler timestamps before reading RSS. Wait for a second
        # reading so at least one timestamp falls inside the phase.
        sampled.clear()
        assert sampled.wait(timeout=5)
    report = profile.report()
    assert report['phases']['fit']['sampled_peak_rss_mib'] == report['sampled_peak_rss_mib'] == 3
    monkeypatch.setitem(sys.modules, 'psutil', None)
    with PerformanceProfile() as profile:
        assert profiling_enabled()
    assert profile.report()['sampled_peak_rss_mib'] is None
