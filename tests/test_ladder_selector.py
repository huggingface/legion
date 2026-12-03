import json

import httpx
import pytest
import respx

from legion.ladder import score
from legion.selector import extract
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
    assert route.call_count == 17  # eight draws at each of n=1,2 and one retry
    assert result['prompt_tokens_per_call']['mean'] == 12
    assert result['completion_tokens_per_call']['median'] == 2
    assert result['select_N']['mean'] == pytest.approx(sum('Candidate 1:\nright' in p for p in [r['messages'][1]['content'] for r in requests if 'Candidate 2:' in r['messages'][1]['content']]) / 8)
    assert result['select_n_B']['mean'] == pytest.approx(
        (result['per_task'][0]['draws_by_size'][1]['accuracy'] + result['select_N']['mean']) / 2)
    assert result['per_task'][0]['select_N']['latency'] >= 2
    prompts = [r['messages'][1]['content'] for r in requests if 'Candidate 2:' in r['messages'][1]['content']]
    assert any(p.index('right') < p.index('wrong') for p in prompts)
    assert any(p.index('right') > p.index('wrong') for p in prompts)
    again = score(team, solo, size=2, seed=3, selector=opts)['selector']
    assert result == again
    assert route.call_count == 17
    lines = opts['cache'].read_text().splitlines()
    opts['cache'].write_text('\n'.join(lines[:8]) + '\n')
    resumed = score(team, solo, size=2, seed=3, selector=opts)['selector']
    assert resumed['select_N'] == result['select_N']
    assert route.call_count == 25


@respx.mock
def test_malformed_unscored():
    respx.post('http://test/v1/chat/completions').respond(200, json={
        'choices': [{'message': {'content': 'not a number'}}], 'usage': {}})
    team, solo = inputs()
    result = score(team, solo, size=2, selector={'model': 'm', 'url': 'http://test/v1', 'draws': 1})['selector']
    assert result['select_N']['mean'] is None
    assert result['per_task'][0]['select_N']['unscored'] == 1


def test_local_and_exported_proof_without_answer(tmp_path):
    from legion import export
    from legion.ladder import load_paths
    from tests.test_export import trial_result, write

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
    from typer.testing import CliRunner

    from legion.cli import app

    for name in ('team', 'solo'):
        folder = tmp_path / name
        folder.mkdir()
        (folder / 'index.jsonl').write_text(json.dumps(row(name, 'x', 'yes', 1, 10, 1)) + '\n')
    result = CliRunner().invoke(app, ['ladder', '--team', str(tmp_path / 'team'),
                                      '--solo', str(tmp_path / 'solo'), '--json'])
    assert result.exit_code == 0, result.output
    assert 'selector' not in json.loads(result.output)
    assert not respx.calls
