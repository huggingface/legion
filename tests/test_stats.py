import pytest

from legion import stats
from legion.stats import paired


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


def test_paired_small_sample():
    assert paired([.01, .01])['p_one_sided'] == .25
    assert paired([.01] * 5)['p_one_sided'] == .03125
    assert paired([1.0])['ci95'] is None
    with pytest.raises(ValueError):
        paired([])
    # mean / SE = 2, df = 1
    assert paired([1, 3])['p_one_sided'] == pytest.approx(.1475836177)


def test_paired_roundoff_and_invalid_inputs():
    result = paired([2 / 3 - 1 / 3, 1 - 2 / 3])
    assert result['se'] == 0
    assert result['p_one_sided'] == .25
    for values, draws in [([1, float('nan')], 1), ([True], 1), ([1], 0), ([1], True)]:
        with pytest.raises(ValueError):
            paired(values, draws=draws)
    assert paired([1, 1 + 1e-10])['se'] > 0
