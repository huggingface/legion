"""Regression tests for token evidence whose log ordering and completeness matter."""

import json

from legion.token_accounting import TokenSummary, add, events, harbor


def test_events_deduplicate_replays_and_preserve_reset_deltas(tmp_path):
    def usage(n):
        return {'input': n, 'output': n, 'cache_read': 0, 'cache_write': 0, 'reasoning': 0}
    def turn(id, ts, delta, total):
        return {'id': id, 'timestamp': ts, 'customType': 'turn_ended', 'data': {
            'tokens': {'m': usage(delta)}, 'total_tokens': {'m': usage(total)}}}
    first = turn('a', '2026-01-01T00:00:01Z', 5, 5)
    second = turn('b', '2026-01-01T00:00:02Z', 2, 7)
    reset = turn('c', '2026-01-01T00:00:03Z', 3, 3)
    path = tmp_path / 'events.jsonl'
    path.write_bytes(('\n'.join(map(json.dumps, [first, second, first, reset])) + '\n').encode() + b'\xff\n')
    assert events(path).output == 10
    # Pre-snapshot logs use each unique per-turn delta once.
    for e in (first, second, reset):
        del e['data']['total_tokens']
    path.write_text('\n'.join(map(json.dumps, [second, first, reset, first])) + '\n')
    assert events(path).output == 10


def test_multistep_harbor_usage_requires_every_executed_step():
    good = {'n_input_tokens': 10, 'n_output_tokens': 4, 'n_cache_tokens': 2}
    zero = {'n_input_tokens': 0, 'n_output_tokens': 0, 'n_cache_tokens': 0}
    doc = {'agent_result': {}, 'step_results': [
        {'agent_result': good, 'agent_execution': {}},
        {'agent_result': good, 'agent_execution': {}},
        {'agent_result': None, 'agent_execution': None}]}
    assert harbor(doc).output == 8
    doc['step_results'][1]['agent_result'] = zero
    assert harbor(doc) is None
    doc['step_results'][1]['agent_result'] = None
    assert harbor(doc) is None
    assert add([TokenSummary(total_input=1), TokenSummary(output=1)]) is None


def test_snapshots_fill_gaps_and_count_counter_resets(tmp_path):
    def snapshot(id, ts, counts):
        return {'id': id, 'timestamp': ts, 'customType': 'turn_ended',
                'data': {'total_tokens': {m: {'input': n, 'output': n, 'cache_read': 0,
                                              'cache_write': 0, 'reasoning': 0}
                                          for m, n in counts.items()}}}
    first = snapshot('a', '2026-01-01T00:00:01Z', {'m': 5, 'n': 2})
    second = snapshot('b', '2026-01-01T00:00:02Z', {'m': 7, 'n': 4})
    reset = snapshot('c', '2026-01-01T00:00:03Z', {'m': 3, 'n': 1})
    path = tmp_path / 'events.jsonl'
    path.write_text('\n'.join(map(json.dumps, [second, first, reset, first])) + '\n')
    assert events(path).output == 15  # 7 + 4 before reset; 3 + 1 after
