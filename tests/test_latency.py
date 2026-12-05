import pytest
from typer.testing import CliRunner

from legion import latency
from legion.cli import app


def test_straggler_and_selector_call_latency():
    assert latency.straggler([1, 2, 3], 2) == pytest.approx(8 / 3)
    assert latency.selector_call_latency([{'prompt_tokens': 100, 'completion_tokens': 10}], 100, 10) == 2
    calls = [{'prompt_tokens': prompt, 'completion_tokens': 10, 'cached_prompt_tokens': cached}
             for prompt, cached in [(100, 40), (130, 0), (90, 70)]]
    assert latency.selector_call_latency(calls, 100, 10) == pytest.approx(5.2)
    assert latency.selector_call_latency([{'prompt_tokens': None, 'completion_tokens': 10}]) is None
    with pytest.raises(ValueError):
        latency.selector_call_latency([], 0, 1)


def test_validate_summary_requires_complete_replay():
    lines = [{'format': latency.FORMAT, 'agent': 'a', 'sources': {'session': 1}, 'skipped': 0},
             {'type': 'call', 'new': 17, 'out': 5}]
    assert latency.validate_summary({'latency_s': 1}, lines, {'a'}) == (True, 17)
    assert latency.validate_summary({'missing_sessions': ['b']}, lines, {'a', 'b'}) == (False, None)
    assert latency.validate_summary({'latency_s': 1}, lines + [lines[0]], {'a'}) == (False, None)


@pytest.mark.parametrize('bad', [None, True, 0, -1, float('inf'), float('nan')])
def test_invalid_rates_fail_consistently(bad):
    with pytest.raises(ValueError):
        latency.validate_rates(bad, 50)
    with pytest.raises(ValueError):
        latency.derive([], prefill_rate=bad)
    with pytest.raises(ValueError):
        latency.selector_call_latency([], bad, 50)


def test_summary_validation_rejects_malformed_and_unrelated_agents():
    head = {'format': latency.FORMAT, 'agent': 'a', 'sources': {'s': 1}}
    child = {'format': latency.FORMAT, 'agent': 'b', 'parent': 'a', 'sources': {'s': 1}}
    meta = {'latency_s': 1, 'board': True}
    assert latency.validate_summary(meta, [head, child], {'a'}) == (True, None)
    assert latency.validate_summary(meta, [head, {**child, 'parent': 'other'}], {'a'}) == (False, None)
    for invalid in [None, True, -1, float('inf'), float('nan')]:
        assert latency.validate_summary({'latency_s': invalid}, [head], {'a'}) == (False, None)
    for lines in [[None], [{'type': 'call'}, head], [head, {'format': 'other'}], []]:
        assert latency.validate_summary(meta, lines, {'a'}) == (False, None)
    assert latency.validate_summary([], [head], {'a'}) == (False, None)
    with pytest.raises(ValueError):
        latency.straggler([1], True)
    assert latency.straggler([1.0] * 2000, 1000) == pytest.approx(1)


def test_export_cli_rejects_bad_rates_before_reading_inputs(tmp_path):
    result = CliRunner().invoke(app, ['export', 'missing-run', '--out', str(tmp_path / 'out'), '--prefill-rate', 'inf'])
    assert result.exit_code != 0
    assert 'rates must be finite and positive' in result.output
