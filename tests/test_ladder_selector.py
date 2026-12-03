import json

import httpx
import pytest
import respx
from typer.testing import CliRunner

from legion import export
from legion.cli import app
from legion.ladder import load_paths, score
from legion.selector import extract, select
from tests.test_export import trial_result, write
from tests.test_ladder import row


def inputs():
    team = [row('team', 'x', 'team', 1, 15, 3)]
    solo = [row('a', 'x', 'right', 1, 10, 1), row('b', 'x', 'wrong', 0, 10, 2)]
    for item in solo:
        item['_candidate'] = (item['answer'], 'Problem')
    return team, solo


def test_extraction(tmp_path):
    (tmp_path / 'artifacts/app').mkdir(parents=True)
    (tmp_path / 'artifacts/app/proof.md').write_text('proof')
    (tmp_path / 'agent').mkdir()
    (tmp_path / 'agent/trajectory.json').write_text(json.dumps({'steps': [
        {'source': 'user', 'message': 'problem'}, {'source': 'agent', 'message': 'first'},
        {'source': 'agent', 'message': 'last'}]}))
    assert extract(tmp_path, None, ['/app/proof.md']) == ('proof', 'problem')
    assert extract(tmp_path, None, []) == ('last', 'problem')
    assert extract(tmp_path, 'answer', []) == ('answer', 'problem')
    (tmp_path / 'agent/trajectory.json').unlink()
    sessions = tmp_path / 'sessions'
    sessions.mkdir()
    (sessions / 's.jsonl').write_text('\n'.join(json.dumps({'message': {'role': role, 'content': [{'type': 'text', 'text': value}]}}) for role, value in [('user', 'question'), ('assistant', 'old'), ('assistant', 'new')]))
    assert extract(tmp_path, None, [], sessions=sessions) == ('new', 'question')


@respx.mock
def test_selection_cache_and_retry(tmp_path):
    requests = []
    def respond(request):
        requests.append(json.loads(request.content))
        text = 'invalid' if len(requests) == 1 else '1'
        return httpx.Response(200, json={'choices': [{'message': {'content': text}}],
                                        'usage': {'prompt_tokens': 12, 'completion_tokens': 2}})
    route = respx.post('http://test/v1/chat/completions').mock(side_effect=respond)
    team, solo = inputs()
    opts = {'model': 'model', 'url': 'http://test/v1', 'cache': tmp_path / 'cache.jsonl', 'draws': 8}
    result = score(team, solo, size=2, seed=3, selector=opts)['selector']
    assert route.call_count == 9  # eight draws at n=2 and one retry; n=1 is exact
    assert result['tokens_by_size'][2]['prompt_tokens']['mean'] == 12
    assert result['tokens_by_size'][2]['completion_tokens']['median'] == 2
    assert result['select_N']['mean'] == pytest.approx(sum('Candidate 1:\nright' in p for p in [r['messages'][1]['content'] for r in requests[1:] if 'Candidate 2:' in r['messages'][1]['content']]) / 8)
    assert result['select_n_B']['mean'] == pytest.approx(
        (result['per_task'][0]['draws_by_size'][1]['accuracy'] + result['select_N']['mean']) / 2)
    assert result['per_task'][0]['select_N']['latency'] >= 2
    prompts = [r['messages'][1]['content'] for r in requests if 'Candidate 2:' in r['messages'][1]['content']]
    assert any(p.index('right') < p.index('wrong') for p in prompts)
    assert any(p.index('right') > p.index('wrong') for p in prompts)
    again = score(team, solo, size=2, seed=3, selector=opts)['selector']
    assert result == again
    assert route.call_count == 9
    lines = opts['cache'].read_text().splitlines()
    opts['cache'].write_text('\n'.join(lines[:4]) + '\n')
    resumed = score(team, solo, size=2, seed=3, selector=opts)['selector']
    assert resumed['select_N'] == result['select_N']
    assert route.call_count == 13


@respx.mock
def test_malformed_unscored():
    respx.post('http://test/v1/chat/completions').respond(200, json={
        'choices': [{'message': {'content': 'not a number'}}], 'usage': {}})
    team, solo = inputs()
    result = score(team, solo, size=2, selector={'model': 'm', 'url': 'http://test/v1', 'draws': 1})['selector']
    assert result['select_N']['mean'] is None
    assert result['per_task'][0]['select_N']['unscored'] == 1


def test_local_and_exported_proof_without_answer(tmp_path):
    root = tmp_path / 'run'
    root.mkdir()
    (root / 'run.json').write_text(json.dumps({
        'swarm': 'run', 'started_at': '2026-11-27T10:00:00+00:00',
        'ended_at': '2026-11-27T11:00:00+00:00', 'stop_reason': 'idle',
        'spec': {'types': {'agent': {'replicas': 1, 'harbor': {'config': {'task': {}}}}}},
        'agents': [{'name': 'a', 'worker': 'w0'}], 'workers': [{'id': 'w0', 'crashes': 0}]}))
    trial = root / 'agents/_harbor/a/trials/t1'
    trial.mkdir(parents=True)
    (trial / 'result.json').write_text(json.dumps({'task_name': 'task',
        'verifier_result': {'rewards': {'reward': 1}},
        'agent_result': {'n_input_tokens': 5, 'n_output_tokens': 10}}))
    write(trial / 'artifacts/app/proof.md', 'local proof')
    rows = load_paths([root], selector_artifacts=['/app/proof.md'])
    assert rows[0]['_candidate'][0] == 'local proof'

    bucket = tmp_path / 'bucket'
    trial = bucket / 'agent/a/harness/results/t1'
    trial_result(trial, 't1', reward=1)
    write(trial / 'artifacts/app/proof.md', 'exported proof')
    out = tmp_path / 'out'
    export.export([export.Source('run', bucket=bucket)], out, export.Secrets(shell=False))
    rows = load_paths([out], selector_artifacts=['/app/proof.md'])
    assert rows[0]['_candidate'][0] == 'exported proof'


@respx.mock
def test_default_is_offline(tmp_path):
    for name in ('team', 'solo'):
        folder = tmp_path / name
        folder.mkdir()
        (folder / 'index.jsonl').write_text(json.dumps(row(name, 'x', 'yes', 1, 10, 1)) + '\n')
    result = CliRunner().invoke(app, ['ladder', '--team', str(tmp_path / 'team'),
                                      '--solo', str(tmp_path / 'solo'), '--json'])
    assert result.exit_code == 0, result.output
    assert 'selector' not in json.loads(result.output)
    assert not respx.calls


def response(text='1', usage=None):
    return httpx.Response(200, json={'choices': [{'message': {'content': text}}], 'usage': usage})


@respx.mock
def test_abstentions_preserve_offline_vote_metrics():
    route = respx.post('http://test/v1/chat/completions').mock(return_value=response('1'))
    team, solo = inputs()
    solo[1]['answer'] = None
    solo[1]['_candidate'] = ('attempt', 'problem')
    serial = [row('serial', 'x', 'right', 1, 15, 4)]
    offline = score(team, solo, serial, size=2)
    selected = score(team, solo, serial, size=2, selector={'model': 'm', 'url': 'http://test/v1', 'draws': 2})
    for key in ('team', 'vote_N', 'vote_n_B', 'serial', 'tests', 'level'):
        assert selected[key] == offline[key]
    assert route.call_count == 2


@respx.mock
def test_answerless_proofs_and_deterministic_order():
    route = respx.post('http://test/v1/chat/completions').mock(return_value=response('1'))
    team, solo = inputs()
    team[0]['answer'] = None
    for item in solo:
        item['answer'] = None
    opts = {'model': 'm', 'url': 'http://test/v1', 'draws': 4}
    first = score(team, solo, size=2, selector=opts)
    prompts = [json.loads(c.request.content)['messages'] for c in route.calls]
    second = score(team, list(reversed(solo)), size=2, selector=opts)
    assert first['selector']['select_N'] == second['selector']['select_N']
    assert prompts == [json.loads(c.request.content)['messages'] for c in route.calls[4:]]
    assert 0 <= first['selector']['select_N']['mean'] <= 1


@respx.mock
def test_derived_latency_retry_and_missing_usage():
    route = respx.post('http://test/v1/chat/completions').mock(side_effect=[
        response('invalid', {'prompt_tokens': 15000, 'completion_tokens': 50}),
        response('1', {'prompt_tokens': 30000, 'completion_tokens': 100})])
    team, solo = inputs()
    result = score(team, solo, size=2, selector={'model': 'm', 'url': 'http://test/v1', 'draws': 1})['selector']
    assert result['per_task'][0]['select_N']['latency'] == pytest.approx(2 + 6)
    assert len(json.loads(route.calls[1].request.content)['messages']) == 4
    route.mock(return_value=response('1', {'prompt_tokens': None, 'completion_tokens': 2}))
    result = score(team, solo, size=2, selector={'model': 'm', 'url': 'http://test/v1', 'draws': 1})['selector']
    assert result['latency']['select_N'] is None
    solo[0]['latency_s'] = None
    route.mock(return_value=response('1', {'prompt_tokens': 1, 'completion_tokens': 1}))
    result = score(team, solo, size=2, selector={'model': 'm', 'url': 'http://test/v1', 'draws': 1})['selector']
    assert result['latency']['select_N'] is None


@pytest.mark.parametrize('reply', ['0', '3', '١', '１', '9' * 5000, None, [], ''])
@respx.mock
def test_invalid_indices_are_unscored(reply):
    route = respx.post('http://test/v1/chat/completions').mock(return_value=response(reply))
    team, solo = inputs()
    result = score(team, solo, size=2, selector={'model': 'm', 'url': 'http://test/v1', 'draws': 1})['selector']
    assert result['select_N']['mean'] is None
    assert result['select_N']['unscored_tasks'] == 1
    assert route.call_count == 2


@pytest.mark.parametrize('payload', [[], {'error': 'bad'}, {'usage': {'prompt_tokens': -1}},
                                    {'usage': {'prompt_tokens': True}}, {'usage': []}])
@respx.mock
def test_invalid_response_payload(payload):
    respx.post('http://test/v1/chat/completions').respond(200, json=payload)
    team, solo = inputs()
    with pytest.raises(ValueError):
        score(team, solo, size=2, selector={'model': 'm', 'url': 'http://test/v1', 'draws': 1})


@respx.mock
def test_sparse_choices_are_unscored_and_cached(tmp_path):
    route = respx.post('http://test/v1/chat/completions').respond(200, json={'choices': [], 'usage': None})
    team, solo = inputs()
    opts = {'model': 'm', 'url': 'http://test/v1', 'draws': 1, 'cache': tmp_path / 'cache'}
    assert score(team, solo, size=2, selector=opts)['selector']['select_N']['mean'] is None
    assert score(team, solo, size=2, selector=opts)['selector']['select_N']['mean'] is None
    assert route.call_count == 2
    record = json.loads(opts['cache'].read_text())
    record['value']['index'] = True
    opts['cache'].write_text(json.dumps(record) + '\n')
    with pytest.raises(ValueError, match=r'cache:1:.*index'):
        score(team, solo, size=2, selector=opts)


@respx.mock
def test_one_candidate_pool_and_missing_or_capped_tasks():
    team, solo = inputs()
    solo = solo[:1]
    result = score(team, solo, size=2, selector={'model': 'm', 'url': 'http://test/v1', 'draws': 1})['selector']
    assert result['select_N']['mean'] is None
    assert result['select_N']['insufficient_pool_tasks'] == 1
    assert result['select_n_B']['mean'] == 1
    assert result['per_task'][0]['select_n_B']['capped']
    assert not respx.calls
    solo[0]['_candidate'] = (None, None)
    with pytest.raises(ValueError, match='missing candidate text'):
        score(team, solo, selector={'model': 'm', 'url': 'http://test/v1'})


@respx.mock
def test_multiple_tasks_ci_and_small_pool():
    respx.post('http://test/v1/chat/completions').mock(return_value=response('1'))
    team, solo = inputs()
    other_team = dict(team[0], job='team2', task='y')
    other_solo = [dict(s, job=s['job'] + '2', task='y') for s in solo]
    result = score(team + [other_team], solo + other_solo, size=2,
                   selector={'model': 'm', 'url': 'http://test/v1', 'draws': 2})['selector']
    assert result['select_N']['ci95'] is not None
    result = score(team + [other_team], solo + other_solo[:1], size=2,
                   selector={'model': 'm', 'url': 'http://test/v1', 'draws': 1})['selector']
    assert result['select_N']['mean'] is None
    assert result['select_N']['insufficient_pool_tasks'] == 1


@pytest.mark.parametrize(('kwargs', 'error'), [({'draws': True}, 'draws'), ({'size': 0}, 'size'),
                                              ({'nb': float('nan')}, 'budget'), ({'nb': None}, 'budget')])
def test_invalid_python_inputs(kwargs, error):
    args = {'solos': {'x': []}, 'details': [{'task': 'x'}], 'nb': 1, 'size': 1,
            'seed': 0, 'model': 'm', 'draws': 1}
    args.update(kwargs)
    with pytest.raises(ValueError, match=error):
        select(**args)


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


@respx.mock
def test_transient_retry_and_auth(monkeypatch):
    monkeypatch.setenv('OPENAI_BASE_URL', 'http://test/v1/chat/completions/')
    monkeypatch.setenv('TEST_SELECTOR_KEY', ' secret ')
    monkeypatch.setattr('legion.selector.time.sleep', lambda _: None)
    route = respx.post('http://test/v1/chat/completions').mock(side_effect=[httpx.Response(429, headers={'Retry-After': '0'}), response('1')])
    team, solo = inputs()
    score(team, solo, size=2, selector={'model': 'm', 'api_key_env': 'TEST_SELECTOR_KEY', 'draws': 1})
    assert route.call_count == 2
    assert route.calls[1].request.headers['Authorization'] == 'Bearer secret'
    monkeypatch.setenv('TEST_SELECTOR_KEY', 'x\ny')
    with pytest.raises(ValueError, match='invalid'):
        score(team, solo, size=2, selector={'model': 'm', 'api_key_env': 'TEST_SELECTOR_KEY'})


@pytest.mark.parametrize('flags', [['--selector', ''], ['--selector', ' '], ['--selector-url', ''],
                                   ['--selector-api-key-env', ''], ['--selector', 'm', '--selector-url', 'ftp://x'],
                                   ['--selector', 'm', '--selector-artifact', ' ']])
def test_cli_validation(flags):
    result = CliRunner().invoke(app, ['ladder', '--team', 'missing', '--solo', 'missing', *flags])
    assert result.exit_code == 1
    assert 'selector' in result.output.lower()


@respx.mock
def test_cli_selector_text_and_json(tmp_path):
    route = respx.post('http://test/v1/chat/completions').mock(return_value=response('1', {'prompt_tokens': 1, 'completion_tokens': 2}))
    for name in ('team', 'solo'):
        folder = tmp_path / name
        folder.mkdir()
        items = [row(name, 'x', 'yes', 1, 20 if name == 'team' else 10, 1)]
        if name == 'solo':
            items.append(row('solo2', 'x', 'no', 0, 10, 1))
        (folder / 'index.jsonl').write_text(''.join(json.dumps(item) + '\n' for item in items))
    args = ['ladder', '--team', str(tmp_path / 'team'), '--solo', str(tmp_path / 'solo'),
            '--selector', 'm', '--selector-url', 'http://test/v1', '--size', '2']
    result = CliRunner().invoke(app, [*args, '--json'])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)['selector']['select_N']['mean'] is not None
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert 'Select@2:' in result.output and 'CI95=' in result.output
    assert route.calls and 'Authorization' not in route.calls[0].request.headers


@respx.mock
def test_http_failure_redacts_key_and_invalid_json(monkeypatch):
    monkeypatch.setenv('ODD_NAME', 'my-special-secret')
    route = respx.post('http://test/v1/chat/completions').respond(403, text='rejected my-special-secret')
    team, solo = inputs()
    with pytest.raises(ValueError, match='403') as error:
        score(team, solo, size=2, selector={'model': 'm', 'url': 'http://test/v1',
                                            'api_key_env': 'ODD_NAME', 'draws': 1})
    assert 'my-special-secret' not in str(error.value)
    route.respond(200, text='invalid json')
    with pytest.raises(ValueError, match='HTTP 200: invalid JSON'):
        score(team, solo, size=2, selector={'model': 'm', 'url': 'http://test/v1', 'draws': 1})


@respx.mock
def test_transport_retry(monkeypatch):
    monkeypatch.setattr('legion.selector.time.sleep', lambda _: None)
    route = respx.post('http://test/v1/chat/completions').mock(side_effect=[httpx.ConnectError('offline'), response('1')])
    team, solo = inputs()
    score(team, solo, size=2, selector={'model': 'm', 'url': 'http://test/v1', 'draws': 1})
    assert route.call_count == 2


@respx.mock
def test_unscored_task_count_and_size_pool():
    def respond(request):
        prompt = json.loads(request.content)['messages'][1]['content']
        return response('invalid' if 'bad problem' in prompt else '1')
    respx.post('http://test/v1/chat/completions').mock(side_effect=respond)
    team, solo = inputs()
    team2 = dict(team[0], job='t2', task='y')
    solo2 = [dict(s, job=s['job'] + '2', task='y', _candidate=(s['answer'], 'bad problem')) for s in solo]
    result = score(team + [team2], solo + solo2, size=2,
                   selector={'model': 'm', 'url': 'http://test/v1', 'draws': 1})['selector']
    assert result['select_N']['tasks'] == 1
    assert result['select_N']['unscored_tasks'] == 1


def test_cache_record_and_input_validation(tmp_path, monkeypatch):
    monkeypatch.delenv('MISSING_SELECTOR_KEY', raising=False)
    monkeypatch.delenv('OPENAI_BASE_URL', raising=False)
    with pytest.raises(ValueError, match='missing'):
        select({}, [], 1, size=1, seed=0, model='m', api_key_env='MISSING_SELECTOR_KEY')
    with pytest.raises(ValueError, match='empty solo pool'):
        select({}, [{'task': 'x'}], 1, size=1, seed=0, model='m')
    path = tmp_path / 'bad.jsonl'
    path.write_text('{bad\n')
    with pytest.raises(ValueError, match=r'bad.jsonl:1:'):
        select({}, [], 1, size=1, seed=0, model='m', cache=path)


@respx.mock
def test_insufficient_pool_has_no_partial_selection_latency():
    respx.post('http://test/v1/chat/completions').mock(return_value=response('1', {
        'prompt_tokens': 12, 'completion_tokens': 2}))
    team, solo = inputs()
    team2 = dict(team[0], job='team2', task='y')
    solo2 = dict(solo[0], job='solo2', task='y')
    result = score(team + [team2], solo + [solo2], size=2,
                   selector={'model': 'm', 'url': 'http://test/v1', 'draws': 1})['selector']
    assert result['select_N']['insufficient_pool_tasks'] == 1
    assert result['latency']['select_N'] is None


def test_whitespace_api_key_error_is_readable(monkeypatch):
    monkeypatch.setenv('MY_SELECTOR_KEY', ' ')
    monkeypatch.setenv('OTHER_API_KEY', '        ')
    result = CliRunner().invoke(app, ['ladder', '--team', 'missing', '--solo', 'missing',
                                     '--selector', 'm', '--selector-url', 'http://test/v1',
                                     '--selector-api-key-env', 'MY_SELECTOR_KEY'])
    assert result.exit_code == 1
    assert 'selector API key environment variable MY_SELECTOR_KEY is missing or invalid' in result.output
    assert '[redacted]' not in result.output


@respx.mock
def test_redirect_rejected_and_null_error_accepted():
    route = respx.post('http://test/v1/chat/completions').respond(302, json={'choices': []})
    team, solo = inputs()
    opts = {'model': 'm', 'url': 'http://test/v1', 'draws': 1}
    with pytest.raises(ValueError, match='HTTP 302'):
        score(team, solo, size=2, selector=opts)
    route.respond(200, json={'error': None, 'choices': [{'message': {'content': '1'}}]})
    assert score(team, solo, size=2, selector=opts)['selector']['select_N']['mean'] is not None


@pytest.mark.parametrize('url', ['http://@example.com/v1', 'http://example.com:abc/v1',
                                 'http://example.com:99999/v1'])
def test_invalid_selector_urls(url):
    result = CliRunner().invoke(app, ['ladder', '--team', 'missing', '--solo', 'missing',
                                     '--selector', 'm', '--selector-url', url])
    assert result.exit_code == 1
    assert 'selector URL' in result.output


@pytest.mark.parametrize('cache', ['', '   ', '.'])
def test_selector_cache_rejects_empty_or_directory(cache):
    result = CliRunner().invoke(app, ['ladder', '--team', 'missing', '--solo', 'missing',
                                     '--selector', 'm', '--selector-cache', cache])
    assert result.exit_code == 1
    assert '--selector-cache must be a non-empty file path' in result.output
