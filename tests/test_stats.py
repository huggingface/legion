import pytest

from legion import stats


def test_summary_and_paired_are_deterministic():
    result = stats.summary([0, 1, 1], seed=42, draws=1000)
    assert result == stats.summary([0, 1, 1], seed=42, draws=1000)
    assert result['mean'] == pytest.approx(2 / 3)
    assert result['median'] == 1
    assert result['tasks'] == 3
    assert result['ci95'][0] <= result['mean'] <= result['ci95'][1]
    assert stats.summary([])['mean'] is None
    assert stats.paired([1, 1], draws=100)['delta'] == 1
    with pytest.raises(ValueError):
        stats.summary([float('nan')])
