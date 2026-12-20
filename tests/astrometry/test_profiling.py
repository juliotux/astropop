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
