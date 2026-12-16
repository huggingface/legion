import pytest

from legion import latency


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
    assert latency.validate_summary({'latency_s': 0}, lines[:1], {'a'}, output_tokens=5) == (False, None)


def stream(name, *steps):
    return [{'format': latency.FORMAT, 'agent': name, 'sources': {'session': 1}, 'skipped': 0}, *steps]


def call(ts, seconds):
    return {'type': 'call', 'ts': ts, 'new': 0, 'out': seconds}


@pytest.mark.parametrize('reason,expected', [
    ('quiet', 12), ('agents_done', 12), ('max_rounds', 12), ('agent_output_tokens', 12),
    ('agent_usd', 12), ('until', 7), ('manual', 7), (None, 7),
])
def test_final_barrier_joins_only_pre_final_participant_clocks(reason, expected):
    def final(ts):
        return {'type': 'prompt', 'ts': ts,
                'final': {'id': 'round', 'reason': reason, 'agents': ['a', 'b']}}
    a = stream('a', call(1, 3), final(2), call(3, 4))
    b = stream('b', call(19, 8), final(20), call(21, 20))
    outside = stream('outside', call(1, 70))
    assert latency.derive([outside, b, a], decode_rate=1)['agents'] == {
        'a': expected, 'b': 28, 'outside': 70}


@pytest.mark.parametrize('reason', sorted(latency.FINAL_BARRIER_REASONS))
def test_independent_final_does_not_join_workers_but_selector_does(reason):
    def final(ts):
        return {'type': 'prompt', 'ts': ts,
                'final': {'id': 'round', 'reason': reason, 'agents': ['a', 'b']}}
    a = stream('a', call(1, 3), final(2), call(3, 4))
    b = stream('b', call(4, 8), final(5), call(6, 20))
    selection = stream(latency.SELECTOR, call(7, 2))
    selection[0]['after'] = ['a', 'b']
    streams = [a, b, selection]
    result = latency.derive(streams, decode_rate=1, independent=True)
    assert result['agents'] == {'a': 7, 'b': 28, '_selector': 30}
    assert result['latency_s'] == 30
    assert latency.summarize_at([3, 6, 7], streams, decode_rate=1, independent=True) == [
        {'derived_lat_s': 7, 'prefix_output_tokens': 7},
        {'derived_lat_s': 28, 'prefix_output_tokens': 35},
        {'derived_lat_s': 30, 'prefix_output_tokens': 37},
    ]
    assert latency.derive(streams, decode_rate=1)['agents']['a'] == 12
    assert latency.summarize_at([3], streams, decode_rate=1)[0]['derived_lat_s'] == 7


def test_exact_post_anchors_ignore_host_skew_and_later_sender_work(tmp_path):
    board_file = tmp_path / 'board.jsonl'
    board_file.write_text('{"message":{"id":7,"sender":{"external_id":"a"},"created_at":1}}\n'
                          '{"message":{"id":8,"sender":{"external_id":"b"},"created_at":1}}\n'
                          '{"message":{"id":9,"sender":{"external_id":"a"},"created_at":2}}\n')
    a = stream('a', call(10, 8), {'type': 'posted', 'ts': 11, 'ids': [7]},
               call(12, 90), {'type': 'posted', 'ts': 13, 'ids': [9]})
    b = stream('b', {'type': 'prompt', 'ts': 4, 'message_ids': [7], 'notice': 'a in thread 9'},
               call(5, 6), {'type': 'posted', 'ts': 6, 'ids': [8]})
    c = stream('c', {'type': 'seen', 'ts': 1, 'ids': [], 'refs': [[8, 'b']]}, call(2, 3))
    first = latency.derive([a, b, c], latency.Board(board_file), decode_rate=1)
    assert first['agents'] == {'a': 98, 'b': 14, 'c': 17}
    assert latency.derive([c, b, a], latency.Board(board_file), decode_rate=1) == first


@pytest.mark.parametrize('ids,refs', [([7], [[7, 'done']]), ([], [[7, 'a'], [7, 'done']])])
def test_read_ids_and_each_compact_ref_are_independent(ids, refs):
    a = stream('a', call(10, 8), {'type': 'posted', 'ts': 11, 'ids': [7]})
    b = stream('b', {'type': 'seen', 'ts': 2, 'ids': ids, 'refs': refs}, call(3, 1))
    assert latency.derive([b, a], decode_rate=1)['agents']['b'] == 9


@pytest.mark.parametrize('legacy_gap', ['partial', 'missing', 'skipped', 'empty-source', 'zero-output'])
def test_legacy_team_requires_all_worker_evidence(legacy_gap):
    one, two = stream('a', call(1, 1)), stream('b', call(2, 2))
    meta = {'latency_s': 2, 'board': True, 'agents': {'a': 1, 'b': 2}}
    assert latency.complete_agent_clocks(meta, [one, two], communicating=True) == {'a', 'b'}
    if legacy_gap == 'missing':
        meta['missing_sessions'] = ['b']
    if legacy_gap == 'skipped':
        meta['skipped'] = {'b': 1}
    if legacy_gap == 'empty-source':
        two[0]['sources'] = {}
    if legacy_gap == 'zero-output':
        two = stream('b')
        meta['agents']['b'] = 0
    assert not latency.complete_agent_clocks(meta, [one, two], {'a': 1, 'b': 2},
                                             communicating=True, partial_cohort=legacy_gap == 'partial')


def test_rounded_zero_replay_requires_positive_calls_when_output_was_reported():
    meta = {'latency_s': 0.0}
    assert not latency.replay_evidence(meta, [stream('a')], {'a'}, output={'a': 1})['latency_complete']
    worker = stream('a', call(1, 1))
    meta = latency.derive([worker], decode_rate=10_000)
    assert meta['latency_s'] == 0
    assert latency.replay_evidence(meta, [worker], {'a'}, output={'a': 1})['latency_complete']
    assert latency.complete_agent_clocks(meta, [worker], {'a': 1}) == {'a'}


def test_causal_cycle_break_is_deterministic():
    a = stream('a', {'type': 'prompt', 'ts': 1, 'message_ids': [2]}, call(2, 3),
               {'type': 'posted', 'ts': 3, 'ids': [1]})
    b = stream('b', {'type': 'prompt', 'ts': 1, 'message_ids': [1]}, call(2, 5),
               {'type': 'posted', 'ts': 3, 'ids': [2]})
    result = latency.derive([b, a], decode_rate=1)
    assert result['agents'] == {'a': 3, 'b': 8}
    assert result['incomplete_agents'] == ['a', 'b']
    assert latency.derive([a, b], decode_rate=1) == result


def test_prompt_delivery_uses_worker_evidence_and_never_deferred_wakes(tmp_path):
    events = tmp_path / 'events.jsonl'
    events.write_text(
        '{"type":"loop_wake","ts":"1970-01-01T00:00:01Z","data":{"prompt_id":"ok","message_ids":[77]}}\n'
        '{"type":"custom","customType":"loop_prompt","timestamp":"1970-01-01T00:00:03Z",'
        '"data":{"prompt_id":"ok","message_ids":[7,8]}}\n'
        '{"type":"custom","customType":"loop_prompt","timestamp":"1970-01-01T00:00:02Z",'
        '"data":{"prompt_id":"lost","message_ids":[99]}}\n'
        '{"type":"custom","customType":"prompt_deferred","timestamp":"1970-01-01T00:00:02Z",'
        '"data":{"prompt_id":"lost"}}\n'
    )
    summary = stream('a', {'type': 'prompt', 'ts': 2}, {'type': 'prompt', 'ts': 4})
    latency.annotate_prompts(summary, events)
    assert summary[1] == {'type': 'prompt', 'ts': 2}
    assert summary[2]['message_ids'] == [7, 8]
    assert summary[2]['prompt_ids'] == ['ok']


def test_empty_wake_ids_keep_legacy_notice_and_dropped_prompt_never_attaches(tmp_path):
    events = tmp_path / 'events.jsonl'
    events.write_text(
        '{"type":"loop_wake","ts":"1970-01-01T00:00:01Z","data":{"prompt_id":"empty","message_ids":[]}}\n'
        '{"type":"loop_wake","ts":"1970-01-01T00:00:01Z","data":{"prompt_id":"lost","message_ids":[7]}}\n'
        '{"type":"prompt_deferred","ts":"1970-01-01T00:00:02Z","data":{"prompt_id":"lost","reason":"dropped"}}\n'
    )
    prompt = {'type': 'prompt', 'ts': 3, 'notice': 'a in thread 7'}
    latency.annotate_prompts(stream('b', prompt), events)
    assert prompt == {'type': 'prompt', 'ts': 3, 'notice': 'a in thread 7'}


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


def test_snapshot_prefixes_replay_board_edges_and_match_full_latency(tmp_path):
    path = tmp_path / "board.jsonl"
    path.write_text('{"message":{"id":7,"sender":{"external_id":"a"},"created_at":4}}\n')
    a = stream("a", call(2, 50), call(8, 50))
    b = stream("b", {"type": "seen", "ts": 3, "ids": [7]}, call(3.5, 100), call(5, 50))
    board = latency.Board(path)
    cutoffs = [1, 2, 3.5, 4, 5, 5, 8]
    prefixes = latency.summarize_at(cutoffs, iter([a, b]), board)
    # The receiver already did work when the sender's message becomes visible.
    assert [p["derived_lat_s"] for p in prefixes] == [0, 1, 2, 3, 4, 4, 4]
    assert [p["prefix_output_tokens"] for p in prefixes] == [0, 50, 150, 150, 200, 200, 250]
    full = latency.derive([a, b], board)
    assert prefixes[-1] == {"derived_lat_s": full["latency_s"],
                            "prefix_output_tokens": sum(full["call_output_tokens"].values())}
    assert latency.summarize_at([5], [a, b], decode_rate=25)[0]["derived_lat_s"] == 6


def test_snapshot_prefixes_respect_explicit_post_and_selector_order():
    a = stream("a", call(2, 50), {"type": "posted", "ts": 5, "ids": [7]})
    b = stream("b", {"type": "seen", "ts": 3, "ids": [7]}, call(4, 50))
    selection = stream(latency.SELECTOR, call(8, 50))
    selection[0]["after"] = ["a", "b"]
    args = ([b, selection, a],)
    assert latency.summarize_at([4, 5, 8], *args) == [
        {"derived_lat_s": 1, "prefix_output_tokens": 100},
        {"derived_lat_s": 2, "prefix_output_tokens": 100},
        {"derived_lat_s": latency.derive(*args)["latency_s"], "prefix_output_tokens": 150},
    ]
    with pytest.raises(ValueError, match="finite and sorted"):
        latency.summarize_at([5, 4], *args)


def test_notice_does_not_replace_an_explicit_future_sender(tmp_path):
    board = tmp_path / "board.jsonl"
    board.write_text(
        '{"message":{"id":11,"thread_id":10,"sender":{"external_id":"c"},"created_at":1}}\n'
        '{"message":{"id":12,"thread_id":10,"sender":{"external_id":"b"},"created_at":3}}\n')
    assert list(latency.Board(board).notice("@b in thread 10", 2, "a")) == []
