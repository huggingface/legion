import json
import re
import threading
from pathlib import Path

import httpx
import pytest
import respx
import yaml
from typer.testing import CliRunner

from legion import comparison, evidence, export, results
from legion.cli import app
from legion.evidence import load_paths
from legion.harbor.results import safe_error
from legion.models import DEFAULT_PI_MAX_TOKENS, Inference
from legion.selector import _prompt_budget, cache_config, choose, extract, select, select_cohorts
from legion.selector_config import from_run, from_spec, selector_timeout
from tests.conftest import make_spec
from tests.evidence_helpers import row
from tests.test_export import trial_result, write


@respx.mock
def test_sizes_use_replay_rates_and_end_to_end_tokens(tmp_path):
    records = [row('a', 'task', 'right', 1, 10, 1), row('b', 'task', 'wrong', 0, 20, 2)]
    for record in records:
        record['_candidate'] = (record['answer'], None)
    runs = evidence.runs(records, 1.0, selection=True)
    route = respx.post('http://test/v1/chat/completions').mock(return_value=httpx.Response(200, json={
        'choices': [{'message': {'content': '1'}}],
        'usage': {'prompt_tokens': 100, 'completion_tokens': 20}}))
    cache = tmp_path / 'selector.jsonl'
    result = select(runs, sizes=[1, 2, 3], seed=4, model='model', url='http://test/v1',
                    cache=cache, draws=2, prefill_rate=100, decode_rate=10)
    assert result['sizes'][2]['latency_s']['mean'] == pytest.approx(5)
    assert result['sizes'][2]['output_tokens'] == 50
    assert result['sizes'][3]['insufficient_pool_tasks'] == 1
    assert route.call_count == 2
    again = select(runs, sizes=[1, 2, 3], seed=4, cache=cache, draws=2,
                   prefill_rate=100, decode_rate=10, offline=True)
    assert again == result
    rerated = select(runs, sizes=[2], seed=4, cache=cache, draws=2,
                     prefill_rate=200, decode_rate=20, offline=True)
    assert rerated['sizes'][2]['latency_s']['mean'] == pytest.approx(3.5)
    assert route.call_count == 2


def test_sizes_reject_invalid_values():
    with pytest.raises(ValueError, match='positive integers'):
        select([], sizes=[0])


def test_extraction(tmp_path):
    (tmp_path / 'artifacts/app').mkdir(parents=True)
    (tmp_path / 'artifacts/app/proof.md').write_text('proof')
    (tmp_path / 'agent').mkdir()
    (tmp_path / 'agent/trajectory.json').write_text(json.dumps({'steps': [
        {'source': 'user', 'message': 'problem'}, {'source': 'agent', 'message': 'first'},
        {'source': 'agent', 'message': 'last'}]}))
    assert extract(tmp_path, None, ['/app/proof.md']) == ('proof', 'problem')
    assert extract(tmp_path, None, []) == ('first\n\nlast', 'problem')
    assert extract(tmp_path, 'answer', []) == ('first\n\nlast\n\nFinal answer: answer', 'problem')
    (tmp_path / 'agent/trajectory.json').unlink()
    sessions = tmp_path / 'sessions'
    sessions.mkdir()
    (sessions / 's.jsonl').write_text('\n'.join(json.dumps({'message': {'role': role, 'content': [{'type': 'text', 'text': value}]}}) for role, value in [('user', 'question'), ('assistant', 'old'), ('assistant', 'new')]))
    assert extract(tmp_path, None, [], sessions=sessions) == ('old\n\nnew', 'question')


def test_local_and_exported_proof_without_answer(tmp_path):
    root = tmp_path / 'run'
    root.mkdir()
    (root / 'run.json').write_text(json.dumps({
        'swarm': 'run', 'started_at': '2026-11-27T10:00:00+00:00',
        'ended_at': '2026-11-27T11:00:00+00:00', 'stop_reason': 'idle',
        'spec': {'inference': {'urls': ['http://test/v1']}, 'types': {'agent': {'model': 'm', 'replicas': 1, 'harbor': {'config': {'task': {}}}}}},
        'agents': [{'name': 'a', 'type': 'agent', 'worker': 'w0'}], 'workers': [{'id': 'w0', 'crashes': 0}]}))
    trial = root / 'agents/_harbor/a/trials/t1'
    trial.mkdir(parents=True)
    (trial / 'result.json').write_text(json.dumps({'task_name': 'task',
        'verifier_result': {'rewards': {'reward': 1}},
        'agent_result': {'n_input_tokens': 5, 'n_output_tokens': 10}}))
    write(trial / 'artifacts/app/proof.md', 'local proof')
    rows = load_paths([root], selector_artifacts=['/app/proof.md'])
    assert rows[0]['_candidate'][0] == 'local proof'
    assert rows[0]['_selector_config'][0] == 'm'
    trial_result(trial, 't1', reward=1)
    local_out = tmp_path / 'local-out'
    export.export([export.Source('run', run_dir=root)], local_out, export.Secrets(shell=False))
    exported = load_paths([local_out], selector_artifacts=['/app/proof.md'])
    assert exported[0]['_candidate'][0] == 'local proof'
    assert exported[0]['_selector_config'][0] == 'm'

    bucket = tmp_path / 'bucket'
    trial = bucket / 'agent/a/harness/results/t1'
    trial_result(trial, 't1', reward=1)
    write(trial / 'artifacts/app/proof.md', 'exported proof')
    out = tmp_path / 'out'
    export.export([export.Source('run', bucket=bucket)], out, export.Secrets(shell=False))
    rows = load_paths([out], selector_artifacts=['/app/proof.md'])
    assert rows[0]['_candidate'][0] == 'exported proof'


def test_extraction_multistep_and_containment(tmp_path):
    write(tmp_path / 'result.json', 'metadata')
    write(tmp_path / 'artifacts/result.json', 'submission')
    write(tmp_path / 'steps/1/artifacts/app/proof.md', 'old')
    write(tmp_path / 'steps/2/artifacts/app/proof.md', 'new')
    assert extract(tmp_path, None, ['/result.json'])[0] == 'submission'
    assert extract(tmp_path, None, ['/app/proof.md'])[0] == 'new'
    write(tmp_path / 'steps/1/agent/trajectory.json', json.dumps({'steps': [{'source': 'agent', 'message': 'old'}]}))
    write(tmp_path / 'steps/2/agent/trajectory.json', json.dumps({'steps': [None, {'source': 'user', 'message': [{'type': 'text', 'text': 'question'}]}, {'source': 'agent', 'message': [{'type': 'text', 'text': None}, {'type': 'text', 'text': 'latest'}]}]}))
    assert extract(tmp_path, '  ', []) == ('latest', 'question')
    outside = tmp_path / 'outside'
    write(outside / 'pi/sessions/s.jsonl', json.dumps({'message': {'role': 'assistant', 'content': 'secret'}}))
    isolated = tmp_path / 'isolated'
    isolated.mkdir()
    (isolated / 'agent').symlink_to(outside, target_is_directory=True)
    assert extract(isolated, None, []) == (None, None)


def test_whitespace_api_key_error_is_readable(monkeypatch):
    monkeypatch.setenv('OTHER_API_KEY', '        ')
    assert '[redacted]' not in safe_error(ValueError('selector key is invalid'))


def test_full_trajectory_precedes_answer(tmp_path):
    write(tmp_path / 'artifacts/app/answer.txt', '42')
    write(tmp_path / 'agent/trajectory.json', json.dumps({'steps': [
        {'source': 'user', 'message': 'What is x?'},
        {'source': 'agent', 'message': 'I solve the equation and obtain x = 42.'}]}))
    candidate, prompt = extract(tmp_path, None, [])
    assert 'solve the equation' in candidate
    assert candidate.endswith('Final answer: 42')
    assert prompt == 'What is x?'
    write(tmp_path / 'agent/trajectory.json', json.dumps({'steps': [
        {'source': 'agent', 'message': 'reason ' * 20000}]}))
    candidate, _ = extract(tmp_path, None, [])
    assert len(candidate) > 64000 and candidate.endswith('Final answer: 42')


def test_atif_extracts_calls_and_bounded_observations_without_agent_prose(tmp_path):
    write(tmp_path / 'artifacts/app/answer.txt', 'done')
    write(tmp_path / 'agent/trajectory.json', json.dumps({'steps': [
        {'source': 'user', 'message': 'Try a command'},
        {'source': 'agent', 'message': '', 'tool_calls': [
            {'tool_call_id': 'c1', 'function_name': 'maze_move', 'arguments': {'room': 'red'}}],
         'observation': {'results': [{'source_call_id': 'c1', 'content': [
             {'type': 'text', 'text': 'FIRST' + 'X' * 8000 + 'LAST'}]}]}},
        {'source': 'agent', 'message': 'Next step', 'tool_calls': [
            {'tool_call_id': 'c2', 'function_name': 'maze_look', 'arguments': {}}],
         'observation': {'results': [{'source_call_id': 'c2', 'content': 'Exit spotted'}]}},
    ]}))
    candidate, problem = extract(tmp_path, None, [])
    assert problem == 'Try a command'
    assert candidate.startswith('Tool call maze_move: {"room": "red"}\n\nTool observation maze_move: FIRST')
    assert '[truncated]' in candidate and 'LAST' in candidate
    assert candidate.count('X') < 4000
    assert 'Next step\n\nTool call maze_look: {}\n\nTool observation maze_look: Exit spotted' in candidate
    assert candidate.endswith('Final answer: done')


def test_atif_caps_large_tool_arguments(tmp_path):
    write(tmp_path / 'agent/trajectory.json', json.dumps({'steps': [
        {'source': 'agent', 'tool_calls': [
            {'function_name': 'write', 'arguments': {'data': 'BEGIN' + 'x' * 20000 + 'END'}}]},
        {'source': 'agent', 'message': 'Continue', 'observation': 'File saved'},
    ]}))
    candidate, _ = extract(tmp_path, 'done', [])
    assert len(candidate.splitlines()[0]) < 4000
    assert candidate.startswith('Tool call write: {"data": "BEGIN')
    assert '[truncated]' in candidate and 'END"}' in candidate
    assert candidate.endswith('Continue\n\nTool observation: File saved\n\nFinal answer: done')


def test_selector_stops_opening_sessions_after_finding_the_missing_problem(tmp_path, monkeypatch):
    write(tmp_path / 'agent/trajectory.json', json.dumps({'steps': [{'source': 'agent', 'message': 'Candidate'}]}))
    sessions = tmp_path / 'sessions'
    first = sessions / 'a.jsonl'
    write(first, json.dumps({'message': {'role': 'user', 'content': 'The problem'}}))
    later = (sessions / 'b.jsonl', tmp_path / 'agent/pi/sessions/c.jsonl')
    for path in later:
        write(path, '')
    open_file = Path.open

    def watch_open(path, *args, **kwargs):
        assert path not in later
        return open_file(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', watch_open)
    assert extract(tmp_path, None, [], sessions=sessions) == ('Candidate', 'The problem')


def test_selector_pi_fallback_preserves_ordered_tool_calls_and_results(tmp_path):
    sessions = tmp_path / 'sessions'
    messages = [
        {'role': 'user', 'content': 'Identify the room'},
        {'role': 'assistant', 'content': [
            {'type': 'text', 'text': 'I will look'},
            {'type': 'toolCall', 'id': 'call1', 'name': 'look', 'arguments': {'room': 2}},
        ]},
        {'role': 'toolResult', 'toolCallId': 'call1', 'toolName': 'look', 'content': [
            {'type': 'text', 'text': 'red' + 'x' * 10000 + 'wall'},
        ]},
        {'role': 'assistant', 'content': 'The room is red'},
    ]
    write(sessions / 'pi.jsonl', '\n'.join(json.dumps({'message': m}) for m in messages))
    candidate, problem = extract(tmp_path, 'red', [], sessions=sessions)
    assert problem == 'Identify the room'
    assert candidate.startswith('I will look\n\nTool call look: {"room": 2}\n\nTool observation look: red')
    assert '[truncated]' in candidate and candidate.count('x') < 4000
    assert candidate.endswith('wall\n\nThe room is red\n\nFinal answer: red')


@respx.mock
def test_selector_budget_scales_past_legacy_cap():
    route = respx.post('http://test/v1/chat/completions').respond(200, json={
        'choices': [{'message': {'content': '<choice>1</choice>'}}]})
    text = 'x' * 70000 + 'DETAIL AT 70000' + 'y' * 90000 + '\nFinal answer: 42'
    candidates = [(text, 'Independent task')] * 4
    for window in (None, 262144):
        inference = Inference(urls=['http://test/v1'], max_tokens=32768, context_window=window)
        assert choose(candidates, model='m', inference=inference, usage=[]) == 0
    small, large = [json.loads(call.request.content)['messages'][1]['content'] for call in route.calls]
    assert 'DETAIL AT 70000' not in small and small.count('Final answer: 42') == 4
    assert large.count('DETAIL AT 70000') == large.count('Final answer: 42') == 4
    budget = (262144 - 32768 - 2048) * 2
    assert budget - 10 < len(large) < budget + 100


@respx.mock
def test_small_selector_context_leaves_room_for_candidate_text():
    route = respx.post('http://test/v1/chat/completions').respond(200, json={
        'choices': [{'message': {'content': '<choice>1</choice>'}}]})
    inference = Inference(urls=['http://test/v1'], reasoning_effort='off', context_window=4096)
    candidates = [('1234567890' * 800, 'problem')] * 2
    assert choose(candidates, model='m', inference=inference, usage=[]) == 0
    request = json.loads(route.calls[0].request.content)
    assert request['max_tokens'] == 2048
    assert 3500 < len(request['messages'][1]['content']) < 3650



@respx.mock
@pytest.mark.parametrize('effort,window,first,retry', [
    ('off', 16384, 8192, 8192),  # both attempts keep the resolved output budget
    (None, 16384, 8192, 8192),  # a thinking model keeps its full budget on the retry too
    (None, None, DEFAULT_PI_MAX_TOKENS, DEFAULT_PI_MAX_TOKENS),
])
def test_selector_sends_no_temperature_and_a_full_turn_budget(effort, window, first, retry):
    route = respx.post('http://test/v1/chat/completions').mock(side_effect=[
        httpx.Response(200, json={'choices': [{'message': {'content': 'Both look fine'}}]}),
        httpx.Response(200, json={'choices': [{'message': {'content': '<choice>1</choice>'}}]})])
    inference = Inference(urls=['http://test/v1'], reasoning_effort=effort, context_window=window)
    assert choose([('x' * 40000, 'problem')] * 2, model='m', inference=inference, usage=[]) == 0
    requests = [json.loads(call.request.content) for call in route.calls]
    assert [r['max_tokens'] for r in requests] == [first, retry]
    assert not any('temperature' in r for r in requests)
    if window:  # half the window stays for the candidates: (16384 - 8192 - 1024) * 2 characters
        assert _prompt_budget(inference) == 14336
        assert 14000 < len(requests[0]['messages'][1]['content']) < 14500


@respx.mock
def test_selector_sends_its_blocks_sampling():
    route = respx.post('http://test/v1/chat/completions').mock(return_value=httpx.Response(
        200, json={'choices': [{'message': {'content': '<choice>2</choice>'}}]}))
    inference = Inference(urls=['http://test/v1'], temperature=0.6, top_p=0.95, top_k=20)
    assert choose([('a', None), ('b', None)], model='m', inference=inference, usage=[]) == 1
    request = json.loads(route.calls[0].request.content)
    assert (request['temperature'], request['top_p'], request['top_k']) == (0.6, 0.95, 20)


def test_a_cache_from_before_server_sampling_is_refused(tmp_path):
    inference = Inference(urls=['http://test/v1'], max_tokens=64)
    cache = tmp_path / 'old.jsonl'  # an earlier legion's: it sent temperature 0
    cache.write_text(json.dumps({'format': 'legion-selector/1', 'model': 'm',
                                 'inference': inference.model_dump(mode='json')}) + '\n')
    with pytest.raises(ValueError, match='temperature 0'):
        cache_config(cache)
    with pytest.raises(ValueError, match='temperature 0'):
        select(_solo_pool(), sizes=[2], model='m', inference=inference, cache=cache, draws=1)
    fresh = tmp_path / 'new.jsonl'
    with respx.mock:
        respx.post('http://test/v1/chat/completions').respond(200, json={'choices': [{'message': {'content': '<choice>1</choice>'}}]})
        select(_solo_pool(), sizes=[2], model='m', inference=inference, cache=fresh, draws=1)
    assert json.loads(fresh.read_text().splitlines()[0])['sampling'] == 'server-default'
    assert cache_config(fresh)[0] == 'm'


@respx.mock
def test_selector_halves_context_without_spending_a_choice_attempt():
    route = respx.post('http://test/v1/chat/completions').mock(side_effect=[
        httpx.Response(400, json={'error': {'code': 'context_length_exceeded'}}),
        httpx.Response(400, text='This model has a maximum context length of 4096 tokens.'),
        httpx.Response(200, json={'choices': [{'message': {'content': 'Need to check'}}],
                                  'usage': {'prompt_tokens': 900, 'completion_tokens': 4}}),
        httpx.Response(400, json={'error': {'message': 'Prompt is longer than the maximum model length'}}),
        httpx.Response(200, json={'choices': [{'message': {'content': '<choice>2</choice>'}}],
                                  'usage': {'prompt_tokens': 460, 'completion_tokens': 8}}),
    ])
    inference = Inference(urls=['http://test/v1'], api_format='vllm_chat_completions',
                          context_window=4096, reasoning_effort='off')
    candidates = [('0123456789' * 2000 + f'\nFinal answer: {n}', 'problem') for n in (10, 20)]
    usage = []
    assert choose(candidates, model='m', inference=inference, usage=usage) == 1
    requests = [json.loads(call.request.content) for call in route.calls]
    assert [r['max_tokens'] for r in requests] == [2048, 2048, 2048, 2048, 2048]
    main = [r['messages'][1]['content'] for r in requests]
    assert all(2 * len(new) == pytest.approx(len(old), abs=50) for old, new in zip(
        main[:3], [*main[1:3], main[4]], strict=True))
    assert main[3] == main[2]
    assert all('Final answer: 10' in content and 'Final answer: 20' in content for content in main)
    assert requests[3]['messages'][2:] == requests[4]['messages'][2:]
    assert requests[4]['messages'][2]['content'] == 'Need to check'
    assert [call['completion_tokens'] for call in usage] == [4, 8]


@pytest.mark.parametrize('status,error', [
    (400, 'The prompt is longer than the context length of 4096 tokens.'),
    (413, 'The token count exceeds the configured context length.'),
    (422, 'Input validation error: `inputs` tokens + `max_new_tokens` must be <= 4096.'),
])
@respx.mock
def test_selector_recovers_from_provider_context_errors(status, error):
    route = respx.post('http://test/v1/chat/completions').mock(side_effect=[
        httpx.Response(status, json={'error': error}),
        httpx.Response(200, json={'choices': [{'message': {'content': '<choice>1</choice>'}}]}),
    ])
    inference = Inference(urls=['http://test/v1'], context_window=4096, reasoning_effort='off')
    candidates = [('0123456789' * 800, 'problem')] * 2
    assert choose(candidates, model='m', inference=inference, usage=[]) == 0
    original, resized = [json.loads(call.request.content)['messages'][1]['content'] for call in route.calls]
    assert len(resized) * 2 == pytest.approx(len(original), abs=50)


@pytest.mark.parametrize('status', [413, 422])
@respx.mock
def test_selector_does_not_resize_on_unrelated_request_errors(status):
    route = respx.post('http://test/v1/chat/completions').respond(status, json={'error': 'Invalid request'})
    inference = Inference(urls=['http://test/v1'])
    with pytest.raises(ValueError, match=fr'HTTP {status}.*Invalid request'):
        choose([('dense' * 8000, None)] * 2, model='m', inference=inference, usage=[])
    assert route.call_count == 1


@respx.mock
def test_selector_persists_resized_draw_for_offline_replay(tmp_path):
    route = respx.post('http://test/v1/chat/completions').mock(side_effect=[
        httpx.Response(400, text='Please reduce the length of the input prompt or max_tokens.'),
        httpx.Response(200, json={'choices': [{'message': {'content': '1'}}]}),
    ])
    pool = _solo_pool()
    for candidate in pool:
        candidate['candidate'] = (candidate['candidate'][0] * 10000, 'problem')
    cache = tmp_path / 'cache.jsonl'
    live = select(pool, sizes=[2], model='m', url='http://test/v1', draws=1, cache=cache)
    assert select(pool, sizes=[2], draws=1, cache=cache, offline=True) == live
    assert route.call_count == 2


@respx.mock
def test_context_rejection_without_shrinkable_text_remains_a_readable_error():
    route = respx.post('http://test/v1/chat/completions').respond(400, text='context_length_exceeded')
    with pytest.raises(ValueError, match='HTTP 400.*context_length_exceeded'):
        choose([('a', None), ('b', None)], model='m', inference=Inference(urls=['http://test/v1']), usage=[])
    assert route.call_count == 1


@respx.mock
def test_cache_identity_includes_tool_feedback(tmp_path):
    route = respx.post('http://test/v1/chat/completions').respond(200, json={
        'choices': [{'message': {'content': '<choice>1</choice>'}}]})
    cache, pool = tmp_path / 'cache.jsonl', _solo_pool()
    path = tmp_path / 'agent/trajectory.json'
    for feedback in ('first', 'first', 'changed'):
        write(path, json.dumps({'steps': [{'source': 'agent', 'message': 'Action', 'observation': {
            'results': [{'content': feedback}]}}]}))
        pool[0]['candidate'] = extract(tmp_path, None, [])
        select(pool, sizes=[2], model='m', url='http://test/v1', draws=1, cache=cache)
    assert route.call_count == 2
    keys = [json.loads(line).get('key') for line in cache.read_text().splitlines()[1:]]
    assert len(set(keys)) == 2


def test_slurm_selector_metadata_and_invalid_yaml(tmp_path):
    run = results.RunResult(run_id='run', attempt_id='run', swarm='run', root=tmp_path, compute='slurm', outcome=results.Outcome.UNKNOWN)
    (tmp_path / 'selector-inference.json').write_text(json.dumps({'model': 'm', 'inference': {'urls': ['http://a/v1']}}))
    assert from_run(run, 'agent')[0] == 'm'
    (tmp_path / 'selector-inference.json').write_text('{broken')
    assert from_run(run, 'agent') is None
    spec = tmp_path / 'bad.yaml'
    spec.write_text('a: [unterminated')
    with pytest.raises(ValueError, match='invalid YAML'):
        from_spec(spec)


def test_selector_spec_accepts_swarm_and_rejects_disagreeing_roles(tmp_path):
    spec = tmp_path / 'swarm.yaml'
    spec.write_text(yaml.safe_dump(make_spec(one={'model': 'm'}).model_dump(mode='json', exclude_none=True)))
    assert from_spec(spec)[0] == 'm'
    spec.write_text(yaml.safe_dump(make_spec(one={'model': 'm'}, two={'model': 'other'})
                                   .model_dump(mode='json', exclude_none=True)))
    with pytest.raises(ValueError, match='one model and inference'):
        from_spec(spec)


@pytest.mark.parametrize('worker_timeout,expected', [(None, 1800), ('30s', 120), ('20m', 1200)])
def test_selector_timeout_uses_worker_default_and_floor(worker_timeout, expected):
    assert selector_timeout(worker_timeout) == expected


def test_slurm_selector_reads_substituted_staged_spec(tmp_path):
    run = results.RunResult(run_id='run', attempt_id='run', swarm='run', root=tmp_path, compute='slurm', outcome=results.Outcome.UNKNOWN)
    (tmp_path / 'experiment').mkdir()
    (tmp_path / 'experiment/spec.yaml').write_text('''name: run
compute: slurm
bucket_id: example/sweep
task:
  repo: example/tasks
  selector: sample
  revision: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
model: ${SELECTOR_MODEL}
inference:
  urls: ["${SELECTOR_URL}"]
''')
    (tmp_path / 'cluster.env').write_text('SELECTOR_MODEL=test-model\n')
    (tmp_path / 'run.env').write_text('SELECTOR_URL=http://test/v1\n')
    model, inference = from_run(run, 'agent')
    assert model == 'test-model' and inference.urls == ['http://test/v1']



def _solo_pool():
    rows = [row('a', 'task', 'right', 1, 10, 1), row('b', 'task', 'wrong', 0, 20, 2)]
    for item in rows:
        item['_candidate'] = (item['answer'], 'problem')
    return evidence.runs(rows, 1.0, selection=True)


@respx.mock
def test_selector_retries_and_counts_both_calls(monkeypatch):
    monkeypatch.setattr('legion.selector.time.sleep', lambda _: None)
    route = respx.post('http://test/v1/chat/completions').mock(side_effect=[
        httpx.Response(429, headers={'Retry-After': '0'}),
        httpx.Response(200, json={'choices': [{'message': {'content': 'invalid'}}],
                                  'usage': {'prompt_tokens': 100, 'completion_tokens': 10,
                                            'prompt_tokens_details': {'cached_tokens': 40}}}),
        httpx.Response(200, json={'choices': [{'message': {'content': '1'}}],
                                  'usage': {'prompt_tokens': 130, 'completion_tokens': 10,
                                            'prompt_tokens_details': {'cached_tokens': 0}}})])
    result = select(_solo_pool(), sizes=[2], model='m', url='http://test/v1', draws=1,
                    prefill_rate=100, decode_rate=10, timeout=360)
    assert route.call_count == 3
    assert all(call.request.extensions['timeout']['read'] == 360 for call in route.calls)
    assert result['sizes'][2]['latency_s']['mean'] == pytest.approx(5.3)
    assert result['sizes'][2]['output_tokens'] == 50


@pytest.mark.parametrize('reply', ['0', '3', '١', '9' * 5000, '', None])
@respx.mock
def test_selector_invalid_choices_use_auditable_fallback(reply):
    route = respx.post('http://test/v1/chat/completions').mock(return_value=httpx.Response(200, json={
        'choices': [{'message': {'content': reply}}], 'usage': {}}))
    result = select(_solo_pool(), sizes=[2], model='m', url='http://test/v1', draws=1)
    assert result['sizes'][2]['accuracy']['tasks'] == 1
    assert result['sizes'][2]['unscored'] == 0
    assert result['sizes'][2]['fallback'] == 1
    assert route.call_count == 2


@pytest.mark.parametrize('payload', [[], {'error': 'bad'}, {'usage': {'prompt_tokens': -1}},
                                     {'usage': {'prompt_tokens': True}}, {'usage': []}])
@respx.mock
def test_selector_rejects_invalid_response_payload(payload):
    respx.post('http://test/v1/chat/completions').respond(200, json=payload)
    with pytest.raises(ValueError):
        select(_solo_pool(), sizes=[2], model='m', url='http://test/v1', draws=1)


@respx.mock
def test_selector_rejects_redirect_and_redacts_key(monkeypatch):
    monkeypatch.setenv('TEST_SELECTOR_KEY', 'secret-key-123456')
    respx.post('http://test/v1/chat/completions').respond(302)
    with pytest.raises(ValueError, match='HTTP 302') as error:
        select(_solo_pool(), sizes=[2], model='m', url='http://test/v1', draws=1,
               api_key_env='TEST_SELECTOR_KEY')
    assert 'secret-key-123456' not in str(error.value)


@respx.mock
def test_multiple_endpoints_and_tagged_reasoning():
    bodies = []
    def answer(request):
        bodies.append((str(request.url), json.loads(request.content)))
        return httpx.Response(200, json={'choices': [{'message': {'content': '<think>hidden</think><choice>1</choice>'}}]})
    respx.post('http://a/v1/chat/completions').mock(side_effect=answer)
    respx.post('http://b/v1/chat/completions').mock(side_effect=answer)
    inference = Inference(urls=['http://a/v1', 'http://b/v1'], api_format='vllm_chat_completions',
                          reasoning_effort='off', max_working=2)
    result = select(_solo_pool(), sizes=[2], model='Qwen/Qwen3.5-9B', inference=inference, draws=4)
    assert result['sizes'][2]['accuracy']['mean'] is not None
    assert {url for url, _ in bodies} == {'http://a/v1/chat/completions', 'http://b/v1/chat/completions'}
    assert all(body['chat_template_kwargs'] == {'enable_thinking': False} for _, body in bodies)
    # Replay without a max_tokens: a worker's single-turn default, and the server's own sampling.
    assert all(body['max_tokens'] == DEFAULT_PI_MAX_TOKENS and 'temperature' not in body for _, body in bodies)


@respx.mock
def test_selector_concurrency_is_bounded():
    lock = threading.Lock()
    barrier = threading.Barrier(2, timeout=2)
    active = peak = started = 0
    def answer(request):
        nonlocal active, peak, started
        with lock:
            active += 1
            peak = max(peak, active)
            started += 1
            first_pair = started <= 2
        if first_pair:
            barrier.wait()
        with lock:
            active -= 1
        return httpx.Response(200, json={'choices': [{'message': {'content': '1'}}]})
    respx.post('http://test/v1/chat/completions').mock(side_effect=answer)
    select(_solo_pool(), sizes=[2], model='m', inference=Inference(urls=['http://test/v1'], max_working=2), draws=4)
    assert peak == 2


@respx.mock
@pytest.mark.parametrize('change', [{'revision': 'checkpoint-200'}, {'temperature': 1.0}])
def test_a_cache_is_refused_for_another_revision_or_sampling(tmp_path, change):
    """The model's weights and its sampling are the selector's: a cache made on checkpoint-100
    never answers for checkpoint-200, nor one made at another temperature."""
    respx.post('http://a/v1/chat/completions').mock(return_value=httpx.Response(200, json={
        'choices': [{'message': {'content': '1'}}]}))
    path = tmp_path / 'cache.jsonl'
    block = Inference(urls=['http://a/v1'], revision='checkpoint-100', temperature=0.6)
    select(_solo_pool(), sizes=[2], model='org/m', inference=block, draws=1, cache=path)
    with pytest.raises(ValueError, match='selector configuration differs from cache'):
        select(_solo_pool(), sizes=[2], model='org/m', inference=block.model_copy(update=change),
               draws=1, cache=path)


@respx.mock
def test_cache_equivalence_ignores_transport_settings(tmp_path):
    route = respx.post('http://a/v1/chat/completions').mock(return_value=httpx.Response(200, json={
        'choices': [{'message': {'content': '1'}}]}))
    path = tmp_path / 'cache.jsonl'
    options = {'model': 'm', 'draws': 1, 'cache': path,
               'inference': Inference(urls=['http://a/v1'], max_working=1)}
    first = select(_solo_pool(), sizes=[2], **options)
    options['inference'] = Inference(urls=['http://b/v1'], max_working=9)
    assert select(_solo_pool(), sizes=[2], **options) == first
    assert route.call_count == 1
    options['inference'] = Inference(urls=['http://b/v1'], reasoning_effort='off')
    with pytest.raises(ValueError, match='mismatched selector metadata'):
        select(_solo_pool(), sizes=[2], **options)


@respx.mock
def test_selector_cancels_queued_draws_after_fatal_error():
    def fail(request):
        threading.Event().wait(.01)
        return httpx.Response(400, text='invalid request')
    route = respx.post('http://test/v1/chat/completions').mock(side_effect=fail)
    with pytest.raises(ValueError, match='HTTP 400'):
        select(_solo_pool(), sizes=[2], model='m', draws=100,
               inference=Inference(urls=['http://test/v1'], max_working=1))
    assert route.call_count < 10


def test_results_redacts_selector_key_on_client_setup_failure(tmp_path, monkeypatch):
    sources = []
    for name in ('a', 'b'):
        bucket = tmp_path / name
        trial = bucket / 'agent/agent-001/harness/results' / f'{name}-agent-001-t1'
        trial_result(trial, trial.name)
        write(trial / 'artifacts/app/answer.txt', name)
        sources.append(export.Source(name, bucket=bucket))
    out = tmp_path / 'out'
    export.export(sources, out, export.Secrets(shell=False), workers=1)
    spec = tmp_path / 'selector.yaml'
    spec.write_text('''name: run
compute: slurm
bucket_id: example/sweep
task:
  repo: example/tasks
  selector: sample
  revision: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
model: test-model
workers:
  turn_timeout: 20m
inference:
  urls: [http://test/v1]
  api_key_env: UNUSUAL_SELECTOR_CREDENTIAL
''')
    secret = 'some-secret-credential-123'
    monkeypatch.setenv('UNUSUAL_SELECTOR_CREDENTIAL', secret)
    def fail(*args, **kwargs):
        assert kwargs['timeout'] == 1200
        raise ValueError(f'client setup failed: {secret}')
    monkeypatch.setattr('legion.selector.httpx.Client', fail)
    result = CliRunner().invoke(app, ['results', str(out), '--select', '2', '--selector-spec', str(spec)])
    assert result.exit_code != 0
    assert secret not in result.output
    assert '[redacted]' in result.output


@respx.mock
def test_partial_insufficient_pools_keep_eligible_token_mean():
    pool = _solo_pool()
    short = {**pool[0], 'task': 'short', 'identity': ('short',)}
    respx.post('http://test/v1/chat/completions').respond(200, json={
        'choices': [{'message': {'content': '1'}}],
        'usage': {'prompt_tokens': 10, 'completion_tokens': 2}})
    result = select([*pool, short], sizes=[2], model='m', url='http://test/v1', draws=1)
    assert result['sizes'][2]['insufficient_pool_tasks'] == 1
    assert result['sizes'][2]['accuracy']['tasks'] == 1
    assert result['sizes'][2]['output_tokens'] == 32


@respx.mock
def test_retry_rotates_endpoints_and_discards_thinking(monkeypatch):
    monkeypatch.setattr('legion.selector.time.sleep', lambda _: None)
    first = respx.post('http://a/v1/chat/completions').respond(503, text='busy')
    seen = []
    def reply(request):
        seen.append(json.loads(request.content))
        content = 'hidden</think><think>secret</think>bad' if len(seen) == 1 else '<think>x</think><choice>2</choice>'
        return httpx.Response(200, json={'choices': [{'message': {'content': content}}]})
    second = respx.post('http://b/v1/chat/completions').mock(side_effect=reply)
    inference = Inference(urls=['http://a/v1', 'http://b/v1'], api_format='vllm_chat_completions',
                          reasoning_effort='high')
    result = select(_solo_pool(), sizes=[2], model='m', inference=inference, draws=1)
    assert result['sizes'][2]['accuracy']['mean'] is not None
    assert first.call_count == second.call_count == 2
    assert seen[1]['messages'][-2]['content'] == 'bad'


@respx.mock
def test_cache_replays_from_local_to_export(tmp_path):
    def bundle(name, reward):
        root = tmp_path / name
        root.mkdir()
        (root / 'run.json').write_text(json.dumps({
            'swarm': name, 'started_at': '2026-11-27T10:00:00+00:00',
            'ended_at': '2026-11-27T11:00:00+00:00', 'stop_reason': 'idle',
            'spec': {'inference': {'urls': ['http://test/v1']}, 'types': {'agent': {
                'model': 'm', 'replicas': 1, 'harbor': {'config': {'task': {}}}}}},
            'agents': [{'name': 'a', 'type': 'agent', 'worker': 'w0'}],
            'workers': [{'id': 'w0', 'crashes': 0}]}))
        trial = root / 'agents/_harbor/a/trials/t1'
        trial_result(trial, 't1', reward=reward)
        write(trial / 'verifier/grade.json', json.dumps({'submission': name}))
        return root
    solos = [bundle('s1', 1), bundle('s2', 0)]
    local = evidence.runs(load_paths(solos, selector_artifacts=[]), 1.0, selection=True)
    cache = tmp_path / 'selection.jsonl'
    route = respx.post('http://test/v1/chat/completions').respond(200, json={
        'choices': [{'message': {'content': '1'}}], 'usage': {'prompt_tokens': 2, 'completion_tokens': 3}})
    live = select(local, sizes=[2], model='m', url='http://test/v1', cache=cache, draws=2)
    out = tmp_path / 'export'
    export.export([export.Source(path.name, run_dir=path) for path in solos], out, export.Secrets(shell=False))
    exported = evidence.runs(load_paths([out], selector_artifacts=[]), 1.0, selection=True)
    replay = select(exported, sizes=[2], cache=cache, draws=2, offline=True)
    assert replay['sizes'][2]['accuracy'] == live['sizes'][2]['accuracy']
    assert route.call_count == 2


@respx.mock
def test_reward_metric_scores_solo_selection_by_the_chosen_runs_reward(tmp_path):
    """`--metric reward --select K` on solo pools scores each draw by the chosen run's own
    reward: picking the better of two partial scores is not thresholded to zero."""
    rows = []
    for task, rewards in [('x', (.75, .25)), ('y', (.25, .5))]:
        rows += [{'job': f'{task}-{i}', 'task': task, 'trial': 't1', 'agent': 'a', 'reward': reward,
                  'answer': f'score {reward}', 'axes': {'arm': 'solo'}, 'new_prefill': 0,
                  'latency_complete': True, 'latency_s': 2, 'tokens': {'output': 10, 'total_input': 5}}
                 for i, reward in enumerate(rewards)]
    (tmp_path / 'index.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))

    def best(request):  # a selector that always picks the higher-scoring candidate
        prompt = json.loads(request.content)['messages'][1]['content']
        scores = [float(re.search(r'score ([0-9.]+)', part)[1]) for part in prompt.split('Candidate ')[1:]]
        return httpx.Response(200, json={
            'choices': [{'message': {'content': f'<choice>{scores.index(max(scores)) + 1}</choice>'}}],
            'usage': {'prompt_tokens': 20, 'completion_tokens': 2}})

    route = respx.post('http://test/v1/chat/completions').mock(side_effect=best)
    cache = tmp_path / 'selector.jsonl'
    pool = evidence.runs(load_paths([tmp_path], selector_artifacts=[]), 1.0, selection=True)
    live = select(pool, sizes=[1, 2], model='m', url='http://test/v1', cache=cache, draws=4, metric='reward')
    assert live['sizes'][1]['reward']['mean'] == pytest.approx(.4375)  # the mean run
    assert live['sizes'][2]['reward']['mean'] == pytest.approx(.625)  # each task's best run
    assert 'accuracy' not in live['sizes'][2]
    calls = route.call_count

    data = comparison.compare([tmp_path], metric='reward', select=[2], selector_cache=cache)
    arm = data['arms']['solo Select@2']
    assert data['metric'] == 'reward' and data['baseline'] == 'solo' and arm['kind'] == 'select'
    assert arm['reward']['mean'] == pytest.approx(.625) and arm['reward']['tasks'] == 2
    assert arm['reward']['ci95'] == pytest.approx([.5, .75])
    assert data['per_task'][0]['arms']['solo Select@2']['reward'] == pytest.approx(.75)
    pair, = data['pairwise']
    assert pair['arm'] == 'solo Select@2' and pair['reward']['delta'] == pytest.approx(.625 - .4375)
    accuracy = comparison.compare([tmp_path], select=[2], selector_cache=cache)
    assert accuracy['arms']['solo Select@2']['accuracy']['mean'] == 0  # no run reaches a reward of 1
    assert route.call_count == calls  # both comparisons replay the cache

    result = CliRunner().invoke(app, ['results', str(tmp_path), '--metric', 'reward', '--select', '2',
                                      '--selector-cache', str(cache)])
    assert result.exit_code == 0, result.output
    assert 'Reward (95% CI)' in result.output and 'solo Select@2' in result.output


@pytest.mark.parametrize('reply', [
    '<choice>2</choice>', '2', '<choice>2</choice><choice>2</choice>',
    'Format: <choice>k</choice>\n<choice>2</choice>',
    '<choice>all</choice><choice>Candidate 2</choice>', '<choice>Candidate 2</choice>', '<choice>#2</choice>',
    '<choice>2.</choice>', 'Candidate 2', 'I choose Candidate 2.', 'The best candidate is 2.',
    '<think>Candidate 1</think>Candidate 2',
])
@respx.mock
def test_selector_accepts_one_unambiguous_pick(reply):
    route = respx.post('http://test/v1/chat/completions').respond(200, json={
        'choices': [{'message': {'content': reply}}]})
    usage = []
    assert choose([('one', None), ('two', None)], model='m',
                  inference=Inference(urls=['http://test/v1']), usage=usage) == 1
    assert route.call_count == 1
    assert usage[0]['diagnostic']['index'] == 2
    assert usage[0]['diagnostic']['parse'] in ('exact', 'loose')
    assert 'fallback' not in usage[0]


@pytest.mark.parametrize('reply', [
    '<choice>k</choice>', '<choice>all</choice>', '<choice>0</choice>',
    '<choice>1, 2</choice>', '<choice>3</choice>', '<choice>1</choice><choice>2</choice>',
    'Candidate 1 or Candidate 2', 'Candidate 2 is wrong', '1.5', '-1', '2 candidates',
    '<choice>2', '<think>Candidate 2', 'I do not choose Candidate 2.',
    '<choice>1</choice> <choice>2', '<choice>2</choice><choice',
    '<choice>0</choice><choice>2</choice>', '<choice>3</choice><choice>2</choice>',
    '<choice>1, 2</choice><choice>2</choice>', '<choice>-1</choice><choice>2</choice>',
    '<choice>all</choice><choice>Candidate 2</choice><choice>0</choice>',
])
@respx.mock
def test_selector_rejects_ambiguous_or_invalid_picks(reply):
    route = respx.post('http://test/v1/chat/completions').respond(200, json={
        'choices': [{'message': {'content': reply}}]})
    usage = []
    assert choose([('one', None), ('two', None)], model='m',
                  inference=Inference(urls=['http://test/v1']), usage=usage) == 0
    assert route.call_count == 2
    assert all(u['diagnostic']['parse'] == 'invalid' and u['diagnostic']['index'] is None
               for u in usage)
    assert usage[-1]['fallback'] == 'first_candidate'


@pytest.mark.parametrize('secret', ['selector-secret-value-1234', 'short'])
@respx.mock
def test_selector_fallback_cache_and_reply_diagnostics_are_bounded_and_scrubbed(tmp_path, monkeypatch, secret):
    monkeypatch.setenv('SELECTOR_TEST_KEY', secret)
    other_secret = 'unrelated-service-credential-54321'
    monkeypatch.setenv('OTHER_SERVICE_TOKEN', other_secret)
    reply = secret + other_secret + 'x' * 10000 + other_secret + secret
    route = respx.post('http://test/v1/chat/completions').respond(200, json={
        'choices': [{'message': {'content': reply}}],
        'usage': {'prompt_tokens': 10, 'completion_tokens': 3}})
    cache = tmp_path / 'selector.jsonl'
    live = select(_solo_pool(), sizes=[2], model='m', url='http://test/v1', draws=1,
                  cache=cache, api_key_env='SELECTOR_TEST_KEY')
    assert select(_solo_pool(), sizes=[2], draws=1, cache=cache, offline=True) == live
    assert live['sizes'][2]['fallback'] == 1
    assert secret not in cache.read_text()
    assert other_secret not in cache.read_text()
    record = json.loads(cache.read_text().splitlines()[-1])['value']
    for attempt in record['usage']:
        diagnostic = attempt['diagnostic']
        assert len(diagnostic['reply']) <= 4000
        assert diagnostic['reply_chars'] == len(reply)
        assert '[redacted]' in diagnostic['reply']
    assert route.call_count == 2


@pytest.mark.parametrize('pi', [False, True])
@pytest.mark.parametrize('name,args', [
    ('message_board.read', {}), ('message_board.wait', {}),
    ('bash', {'command': 'legion-tool message_board.read --json \'{"channel": "general"}\''}),
    ('Bash', {'command': 'legion-tool message_board.read\n'}),
    ('exec_command', {'cmd': 'legion-tool message_board.wait 2>&1'}),
    ('shell', ['bash', '-lc', 'legion-tool message_board.read']),
    ('shell', ['sh', '-c', 'legion-tool message_board.read']),
    ('shell', ['zsh', '-lc', 'legion-tool message_board.read']),
    ('shell', ['/bin/bash', '-c', 'legion-tool message_board.read']),
    ('shell', ['legion-tool', 'message_board.read', '--json', '{"channel": "general"}']),
    ('shell', {'command': ['bash', '-lc', 'legion-tool message_board.read']}),
    ('Bash', json.dumps({'command': 'legion-tool message_board.read'})),
    ('exec_command', json.dumps({'cmd': 'legion-tool message_board.wait'})),
    ('shell', json.dumps(['bash', '-lc', 'legion-tool message_board.read'])),
    ('bash', {'command': 'legion-tool message_board.wait'}),
])
def test_extraction_omits_board_poll_observations_but_preserves_own_work(tmp_path, pi, name, args):
    calls = [(name, args, 'board transcript ' * 1000),
             ('message_board.post', {'body': 'my finding'}, 'posted 7'),
             ('bash', {'command': 'legion-tool message_board.read && cat proof.txt'}, 'PROOF-OUT-1'),
             ('bash', {'command': 'legion-tool message_board.read\ncat proof.txt'}, 'PROOF-OUT-2'),
             ('calculate', {}, '42')]
    if pi:
        messages = [{'role': 'user', 'content': 'Problem'}]
        for tool, arguments, result in calls:
            messages += [
                {'role': 'assistant', 'content': [{'type': 'text', 'text': 'Own reasoning'},
                    {'type': 'toolCall', 'id': 'reused', 'name': tool, 'arguments': arguments}]},
                {'role': 'toolResult', 'toolCallId': 'reused', 'toolName': tool, 'content': result}]
        write(tmp_path / 'agent/pi/sessions/s.jsonl',
              '\n'.join(json.dumps({'message': message}) for message in messages))
    else:
        steps = [{'source': 'user', 'message': 'Problem'}]
        for i, (tool, arguments, result) in enumerate(calls):
            steps.append({'source': 'agent', 'message': 'Own reasoning', 'tool_calls': [
                {'tool_call_id': str(i), 'function_name': tool, 'arguments': arguments}],
                'observation': {'results': [{'source_call_id': str(i), 'content': result}]}})
        write(tmp_path / 'agent/trajectory.json', json.dumps({'steps': steps}))
    candidate, problem = extract(tmp_path, '42', [])
    assert problem == 'Problem'
    assert 'board transcript' not in candidate
    assert 'Own reasoning' in candidate and 'my finding' in candidate and 'posted 7' in candidate
    assert 'Tool observation bash: PROOF-OUT-1' in candidate
    assert 'Tool observation bash: PROOF-OUT-2' in candidate
    assert 'Tool observation calculate: 42' in candidate
    assert candidate.endswith('Final answer: 42')


@pytest.mark.parametrize('body', [{}, {'choices': None}, {'choices': []},
                                 {'choices': [{}]}, {'choices': [{'message': None}]}])
@respx.mock
def test_selector_rejects_malformed_success_instead_of_using_fallback(body):
    route = respx.post('http://test/v1/chat/completions').respond(200, json=body)
    with pytest.raises(ValueError, match=r'choices\[0\].message'):
        choose([('one', None), ('two', None)], model='m',
               inference=Inference(urls=['http://test/v1']), usage=[])
    assert route.call_count == 1


@pytest.mark.parametrize('mixed', [False, True])
@pytest.mark.parametrize('plain', [False, True])
def test_atif_poll_only_and_mixed_observations(tmp_path, mixed, plain):
    calls = [{'tool_call_id': 'poll', 'function_name': 'Bash',
              'arguments': {'command': 'legion-tool message_board.read'}}]
    results = [{'source_call_id': 'poll', 'content': 'BOARD-ONLY'}]
    if mixed:
        calls.append({'tool_call_id': 'work', 'function_name': 'exec_command',
                      'arguments': {'cmd': 'cat work.txt'}})
        results.append({'source_call_id': 'work', 'content': 'OWN-WORK-OUTPUT'})
    observation = ('BOARD-ONLY OWN-WORK-OUTPUT' if mixed else 'BOARD-ONLY') if plain else {'results': results}
    write(tmp_path / 'agent/trajectory.json', json.dumps({'steps': [
        {'source': 'agent', 'message': 'My reasoning', 'tool_calls': calls,
         'observation': observation}]}))
    candidate, _ = extract(tmp_path, 'final', [])
    assert ('OWN-WORK-OUTPUT' in candidate) == mixed
    assert ('BOARD-ONLY' in candidate) == (plain and mixed)
    assert 'My reasoning' in candidate and candidate.endswith('Final answer: final')


@pytest.mark.parametrize('arguments', [
    ['cat', 'legion-tool message_board.read'],
    ['python', '-c', 'legion-tool message_board.read'],
    ['bash', 'script.sh', 'legion-tool message_board.read'],
    ['bash', '-lc', 'printf own-work', 'legion-tool message_board.read'],
    {'command': ['cat', 'legion-tool message_board.read']},
    json.dumps(['cat', 'legion-tool message_board.read']),
])
def test_atif_non_shell_argv_retains_observation(tmp_path, arguments):
    write(tmp_path / 'agent/trajectory.json', json.dumps({'steps': [
        {'source': 'agent', 'tool_calls': [
            {'tool_call_id': 'work', 'function_name': 'shell', 'arguments': arguments}],
         'observation': {'results': [{'source_call_id': 'work', 'content': 'ARGV-OWN-OUTPUT'}]}}
    ]}))
    candidate, _ = extract(tmp_path, 'final', [])
    assert 'Tool observation shell: ARGV-OWN-OUTPUT' in candidate


@pytest.mark.parametrize('name', ['bash', 'Bash', 'exec_command', 'shell', 'calculate'])
@pytest.mark.parametrize('arguments', ['[' * 2000 + '0' + ']' * 2000, 'not JSON'])
def test_atif_unparseable_arguments_preserve_observations(tmp_path, name, arguments):
    write(tmp_path / 'agent/trajectory.json', json.dumps({'steps': [
        {'source': 'agent', 'tool_calls': [
            {'tool_call_id': 'work', 'function_name': name, 'arguments': arguments}],
         'observation': {'results': [{'source_call_id': 'work', 'content': 'UNPARSED-OUTPUT'}]}}
    ]}))
    candidate, _ = extract(tmp_path, 'final', [])
    assert f'Tool observation {name}: UNPARSED-OUTPUT' in candidate


@pytest.mark.parametrize('kind', ['solo', 'cohort'])
@respx.mock
def test_null_cached_choice_refills_live_and_names_cache_offline(tmp_path, kind):
    cache = tmp_path / 'choices.jsonl'
    inference = Inference(urls=['http://test/v1'])
    route = respx.post('http://test/v1/chat/completions').respond(200, json={
        'choices': [{'message': {'content': '2'}}],
        'usage': {'prompt_tokens': 10, 'completion_tokens': 2}})

    def run(offline=False):
        options = {} if offline else {'model': 'm', 'inference': inference}
        if kind == 'cohort':
            return select_cohorts([{'task': 'task', 'name': 'run',
                                    'candidates': [('one', None), ('two', None)]}],
                                  cache=cache, offline=offline, **options)
        return select(_solo_pool(), sizes=[2], draws=1, cache=cache, offline=offline, **options)

    run()
    records = [json.loads(line) for line in cache.read_text().splitlines()]
    records[-1]['value']['index'] = None
    cache.write_text(''.join(json.dumps(record) + '\n' for record in records))
    with pytest.raises(ValueError, match='cached selector choice is missing') as error:
        run(offline=True)
    assert str(error.value).startswith(f'{cache}:')
    assert route.call_count == 1
    route.respond(200, json={'choices': [{'message': {'content': '1'}}],
                            'usage': {'prompt_tokens': 10, 'completion_tokens': 2}})
    live = run()
    assert route.call_count == 2
    assert json.loads(cache.read_text().splitlines()[-1])['value']['index'] == 1
    assert run(offline=True) == live
    assert route.call_count == 2
