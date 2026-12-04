import pytest

from legion import latency


def test_straggler_and_selector_call_latency():
    assert latency.straggler([1, 2, 3], 2) == pytest.approx(8 / 3)
    assert latency.selector_call_latency([{'prompt_tokens': 100, 'completion_tokens': 10}], 100, 10) == 2
    assert latency.selector_call_latency([{'prompt_tokens': None, 'completion_tokens': 10}]) is None
    with pytest.raises(ValueError):
        latency.selector_call_latency([], 0, 1)


def test_validate_summary_requires_complete_replay():
    lines = [{'format': latency.FORMAT, 'agent': 'a', 'sources': {'session': 1}, 'skipped': 0},
             {'type': 'call', 'new': 17, 'out': 5}]
    assert latency.validate_summary({'latency_s': 1}, lines, {'a'}) == (True, 17)
    assert latency.validate_summary({'missing_sessions': ['b']}, lines, {'a', 'b'}) == (False, None)
    assert latency.validate_summary({'latency_s': 1}, lines + [lines[0]], {'a'}) == (False, None)
