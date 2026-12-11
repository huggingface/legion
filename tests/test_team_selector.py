"""A team can select one agent's Trial after its final round, live or replayed from an export."""

import hashlib
import json
import statistics
import time
from pathlib import Path

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from legion import cli, comparison, evidence, export, latency, selector_config
from legion.controller.api import create_app
from legion.controller.reconcile import reconcile
from legion.harbor.spec import Spec, compile_spec
from legion.models import SwarmSpec, selector_enabled
from legion.specrender import render
from tests.conftest import TOKEN
from tests.test_export import trial_result, write
from tests.test_parallel_mode import REMOTE_URL, _bucket_run, _release, _reply, selection_endpoint  # noqa: F401
from tests.worker_fakes import MemoryStore

TASK = {'repo': 'ns/tasks', 'selector': 't'}
TEAM = {'name': 'team', 'mode': 'team', 'task': TASK, 'model': 'fake-model', 'agents': {'count': 2},
        'resources': {'message_board': {'channels': ['general']}},
        'loop': {'prompt': 'Solve', 'while': {'until': '1m', 'agent_output_tokens': 4096}}}
# A selector call: 80 prompt tokens and 10 completion tokens, 1.8 s at 100 and 10 tokens/s.
SELECTOR_S = 80 / 100 + 10 / 10


def _first(names: list[str], run: str) -> str:
    """The agent the controller shows as candidate 1: sorted names rotated by the run's name."""
    names = sorted(names)
    return names[int.from_bytes(hashlib.sha256(run.encode()).digest()[:8], 'big') % len(names)]


def test_team_selector_schema_and_inherited_request():
    spec = Spec.model_validate({**TEAM, 'selector': {'enabled': True}, 'inference': {'urls': [REMOTE_URL], 'context_window': 6000},
                                'workers': {'turn_timeout': '6m'}})
    swarm = compile_spec(spec, TASK)
    assert swarm.mode == 'team' and swarm.selector == spec.selector
    assert swarm.types['agent'].harbor.resources
    model, inference, timeout = selector_config.for_run(swarm)
    # As a parallel selector: the loop's per-agent budget, at most half the context window.
    assert (model, inference.urls, inference.max_tokens, timeout) == ('fake-model', [REMOTE_URL], 3000, 360)

    roles = {'a': {'count': 1}, 'b': {'count': 1, 'model': 'other'}}
    override = {'enabled': True, 'model': 'judge', 'inference': {'urls': ['http://judge.example/v1']}}
    swarm = compile_spec(Spec.model_validate({**TEAM, 'agents': {'roles': roles}, 'selector': override}), TASK)
    assert sorted(swarm.types) == ['a', 'b']
    assert selector_config.for_run(swarm)[:2] == ('judge', swarm.selector.inference)


@pytest.mark.parametrize('fields,error', [
    ({'agents': {'count': 1}}, 'at least two agents'),
    ({'loop': None, 'limits': {'run_timeout_seconds': 60}}, 'a loop'),
    ({'spawn': {'agent': {'types': ['agent'], 'max': 1}}}, 'no spawn'),
    ({'agents': {'roles': {'a': {'count': 1}, 'b': {'count': 1, 'model': 'other'}}}}, 'set selector.model'),
    ({'stop_on_success': True, 'success_check': {'service': 'maze', 'command': 'check'}},
     'stop_on_success disabled'),
    ({'compute': 'slurm'}, 'remote team selector requires bucket_id'),
    ({'harness': 'codex'}, 'Chat Completions'),
    ({'task': {**TASK, 'selector': ['a', 'b']}, 'naming': 'consecutive-id'}, 'one task.selector'),
])
def test_team_selector_schema_rejects_incompatible_fields(fields, error):
    with pytest.raises(ValueError, match=error):
        Spec.model_validate({**TEAM, 'selector': {'enabled': True}, **fields})



def test_selector_enabled_is_required_and_false_turns_the_block_off(tmp_path):
    with pytest.raises(ValueError, match='selector.enabled is required'):
        Spec.model_validate({**TEAM, 'selector': {}})
    with pytest.raises(ValueError, match='valid boolean'):
        Spec.model_validate({**TEAM, 'selector': {'enabled': 'yes'}})
    on = compile_spec(Spec.model_validate({**TEAM, 'selector': {'enabled': True}}), TASK)
    compiled = on.model_dump(mode='json')
    assert on.selector.enabled and SwarmSpec.model_validate(compiled).selector == on.selector
    with pytest.raises(ValueError, match='selector.enabled is required'):  # a compiled spec too
        SwarmSpec.model_validate({**compiled, 'selector': {}})

    # Off, the block's other fields are ignored, and so are a selector's requirements.
    off = {'enabled': False, 'model': 'judge', 'artifact': ['/app/proof.md']}
    lone = Spec.model_validate({**TEAM, 'agents': {'count': 1}, 'stop_on_success': True,
                                'success_check': {'service': 'maze', 'command': 'check'}, 'selector': off})
    assert lone.selector is None and compile_spec(lone, TASK).selector is None
    assert SwarmSpec.model_validate({**compiled, 'selector': off}).selector is None
    assert not selector_enabled(off) and not selector_enabled({}) and selector_enabled({'enabled': True})
    disabled = _selector_spec(tmp_path, selector='\n  enabled: false\n  artifact: [/app/proof.md]')
    assert selector_config.artifacts_from_spec(disabled) == []
    (tmp_path / 'without').mkdir()
    without = _selector_spec(tmp_path / 'without', selector='null')  # the workers' request, as with no block
    assert selector_config.request_from_spec(disabled) == selector_config.request_from_spec(without)

    # A launch turns an enabled selector off from the command line, for a single agent.
    enabled = _selector_spec(tmp_path, selector='\n  enabled: true\n  artifact: [/app/proof.md]')
    result = CliRunner().invoke(cli.app, ['launch', str(enabled), '--dry-run', '--json',
                                          '--selector.enabled', 'false', '--agents.count', '1'])
    assert result.exit_code == 0, result.output
    launched = json.loads(result.stdout)
    assert launched['selector'] is None and launched['agents']['count'] == 1

def _trajectory(i: int) -> str:
    """An agent that posted to the board before answering."""
    return json.dumps({'steps': [
        {'source': 'user', 'message': 'Problem'},
        {'source': 'agent', 'message': f'Working {i}',
         'tool_calls': [{'tool_call_id': 'c1', 'function_name': 'message_board.post',
                         'arguments': {'text': f'I think it is {i}'}}],
         'observation': {'results': [{'source_call_id': 'c1', 'content': 'posted 7'}]}},
        {'source': 'agent', 'message': f'Solution {i}'}]})


def _team_trials(root: Path, agents: list[str], outputs: list[int], *, kind: str = 'agent') -> None:
    """Each agent's graded Trial, its session for latency replay, and the board export."""
    for i, (agent, output) in enumerate(zip(agents, outputs, strict=True), 1):
        home = root / kind / agent / 'harness'
        trial = home / 'results' / 't1'
        trial_result(trial, 't1', reward=int(i == 1))
        doc = json.loads((trial / 'result.json').read_text())
        doc['agent_result'] = {'n_input_tokens': 100, 'n_output_tokens': output}
        (trial / 'result.json').write_text(json.dumps(doc))
        write(trial / 'artifacts/app/answer.txt', str(i))
        write(trial / 'agent/trajectory.json', _trajectory(i))
        write(home / 'sessions/s.jsonl', json.dumps({
            'type': 'message', 'timestamp': '2026-12-01T00:00:00Z', 'message': {
                'role': 'assistant', 'usage': {'input': 100, 'output': output}}}) + '\n')
    write(root / '_workers/w/resources/message_board/board.jsonl', '')


def test_remote_team_selects_after_final_round_and_reports_the_selected_arm(
        tmp_path, store, jobs, settings, clock, respx_mock):
    name = 'team-r0'
    bucket = MemoryStore()
    app = create_app(store, TOKEN, buckets=lambda _: bucket, loop_interval=0, servers_interval=0)
    spec = compile_spec(Spec.model_validate({
        **TEAM, 'name': name, 'compute': {'kind': 'slurm', 'partition': 'cpu'}, 'bucket_id': 'ns/results',
        'selector': {'enabled': True}, 'inference': {'urls': [REMOTE_URL], 'context_window': 262144},
        'workers': {'turn_timeout': '6m'}}), TASK)
    store.put_swarm(spec, clock().timestamp())
    reconcile(store, jobs, clock(), settings)
    agents = sorted(a['name'] for a in store.list_agents(name))
    assert len(agents) == 2
    root = tmp_path / name
    _team_trials(root, agents, [10, 30])
    bucket.upload([(p, f'{name}/{p.relative_to(root)}') for p in root.rglob('*') if p.is_file()])
    route = respx_mock.post(REMOTE_URL + '/chat/completions').respond(200, json=_reply('<choice>1</choice>'))

    path = f'/swarms/{name}/selection'
    with TestClient(app, headers={'Authorization': f'Bearer {TOKEN}'}) as client:
        _release(app, store, name, finished=False)  # the final round is still running
        assert client.post(path).status_code == 409
        assert not route.called
        store.put_loop(name, 'agent', {'state': 'done'})
        response = client.post(path)
    assert response.status_code == 200, response.text
    chosen = _first(agents, name)
    assert response.json() == {'recorded': True, 'selected': {'agent': chosen, 'trial': 't1'}}
    request = json.loads(route.calls[0].request.content)
    assert request['max_tokens'] == 4096 and 'temperature' not in request  # the server's own sampling
    prompt = request['messages'][1]['content']
    assert prompt.startswith('Problem:\nProblem') and prompt.count('Candidate ') == 2
    # The same evidence as a parallel candidate: the agent's own board calls and its answer.
    assert 'Tool call message_board.post' in prompt and 'Tool observation message_board.post: posted 7' in prompt
    assert 'Final answer: 1' in prompt and 'Final answer: 2' in prompt
    record = bucket.files[f'{name}/{latency.RECORD}']
    (root / latency.RECORD).write_bytes(record)
    head, *calls = latency.read_selector(root / latency.RECORD)
    assert head['after'] == agents and head['selected'] == {'agent': chosen, 'trial': 't1'}
    assert [(c['new'], c['out']) for c in calls] == [(80, 10)]

    out = tmp_path / 'export'
    rows = export.export([export.Source(name, bucket=root, spec=spec.model_dump(mode='json'))], out,
                         export.Secrets(shell=False), prefill_rate=100, decode_rate=10)
    assert len(rows) == 2
    assert all(r['mode'] == 'team' and r['selector_configured'] and r['selector_called']
               and r['selection'] == {'agent': chosen, 'trial': 't1'} and r['latency_complete']
               and r['worker_latency_complete'] and (r['selector_input_tokens'], r['selector_output_tokens']) == (80, 10)
               for r in rows)
    meta = json.loads(next(out.glob('*/latency.json')).read_text())
    assert meta['board'] is True and meta['independent'] is False
    assert meta['latency_s'] == pytest.approx(4 + SELECTOR_S)  # the team's 4 s, then the selector
    streams = latency.read_summaries(next(out.glob('*/latency.jsonl')))
    assert [s[0]['agent'] for s in streams][-1] == latency.SELECTOR

    arms = comparison.compare([out])['arms']
    assert set(arms) == {'Team@2', 'Select(Team@2)'}
    team, select = arms['Team@2'], arms['Select(Team@2)']
    assert team['accuracy']['mean'] == .5  # the mean Trial is unchanged by the selector
    assert select['accuracy']['mean'] == float(chosen == agents[0])
    assert select['kind'] == 'select' and select['group'] == 'Team@2'
    assert team['latency_s']['mean'] == pytest.approx(4)
    assert select['latency_s']['mean'] == pytest.approx(4 + SELECTOR_S)
    assert (team['tokens']['output_mean'], select['tokens']['output_mean']) == (40, 50)
    assert (team['tokens']['total_mean'], select['tokens']['total_mean']) == (240, 330)
    # Rate replay applies to the team's clocks and the selector's calls alike.
    rerated = comparison.compare([out], prefill_rate=200, decode_rate=20)['arms']
    assert rerated['Team@2']['latency_s']['mean'] == pytest.approx(2)
    assert rerated['Select(Team@2)']['latency_s']['mean'] == pytest.approx(2 + SELECTOR_S / 2)
    # A team that the controller selected for is not replayed: no cache or model call is needed.
    assert comparison.compare([out], select=[2], selector_cache=tmp_path / 'unused.jsonl')['arms'] == arms
    assert route.call_count == 1
    # Reward scoring keeps the team's own critical path and scores the chosen Trial's reward.
    reward = comparison.compare([out], metric='reward')['arms']
    assert set(reward) == {'Team@2', 'Select(Team@2)'} and reward['Team@2']['latency_s']['mean'] == pytest.approx(4)
    assert reward['Select(Team@2)']['reward']['mean'] == select['accuracy']['mean']
    assert reward['Select(Team@2)']['latency_s']['mean'] == pytest.approx(4 + SELECTOR_S)
    named = comparison.compare([], named={'mine': out})['arms']
    assert set(named) == {'mine', 'mine Select(Team@2)'}


def _selector_spec(tmp_path: Path, *, mode: str = 'team', selector: str = '{enabled: true}') -> Path:
    path = tmp_path / f'{mode}.yaml'
    board = 'resources:\n  message_board:\n    channels: [general]\n' if mode == 'team' else ''
    path.write_text(f'''name: {mode}
mode: {mode}
model: fake-model
task:
  repo: ns/tasks
  selector: t
agents:
  count: 2
inference:
  urls: [{REMOTE_URL}]
selector: {selector}
{board}loop:
  prompt: Solve
  while:
    until: 1m
    agent_output_tokens: 4096
''')
    return path


def test_offline_replay_selects_within_exported_teams_and_replays_the_cache(tmp_path, respx_mock):
    source = _bucket_run(tmp_path / 'team', 'team', [10, 30])
    for i in (1, 2):
        write(source.bucket / f'agent/a{i}/harness/results/t{i}/agent/trajectory.json', _trajectory(i))
    out = tmp_path / 'export'
    export.export([source], out, export.Secrets(shell=False), prefill_rate=100, decode_rate=10)
    assert set(comparison.compare([out])['arms']) == {'Team@2'}
    route = respx_mock.post(REMOTE_URL + '/chat/completions').respond(200, json=_reply('<choice>1</choice>'))
    cache = tmp_path / 'team-selector.jsonl'
    live = comparison.compare([out], select=[2], selector_spec=_selector_spec(tmp_path), selector_cache=cache)
    assert route.call_count == 1
    request = json.loads(route.calls[0].request.content)
    assert request['max_tokens'] == 4096 and 'temperature' not in request  # resolved as the controller does
    prompt = request['messages'][1]['content']
    assert prompt.count('Candidate ') == 2 and 'Tool call message_board.post' in prompt
    chosen = _first(['a1', 'a2'], 'team')
    assert prompt.index(f'Solution {chosen[1]}') < prompt.index(f'Solution {3 - int(chosen[1])}')

    arms = live['arms']
    assert set(arms) == {'Team@2', 'Select(Team@2)'}
    team, select = arms['Team@2'], arms['Select(Team@2)']
    assert team['accuracy']['mean'] == .5
    assert select['accuracy']['mean'] == float(chosen == 'a1')
    assert team['latency_s']['mean'] == pytest.approx(4)
    assert select['latency_s']['mean'] == pytest.approx(4 + SELECTOR_S)
    assert (select['tokens']['output_mean'], select['tokens']['total_mean']) == (
        team['tokens']['output_mean'] + 10, team['tokens']['total_mean'] + 90)

    # Offline: the cache alone gives the same arms, without a model call.
    offline = comparison.compare([out], select=[2], selector_cache=cache)
    assert offline['arms'] == arms and route.call_count == 1
    rerated = comparison.compare([out], select=[2], selector_cache=cache, prefill_rate=200, decode_rate=20)['arms']
    assert rerated['Team@2']['latency_s']['mean'] == pytest.approx(2)
    assert rerated['Select(Team@2)']['latency_s']['mean'] == pytest.approx(2 + SELECTOR_S / 2)
    result = CliRunner().invoke(cli.app, ['results', str(out), '--select', '2', '--selector-cache', str(cache), '--json'])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)['arms'] == arms
    with pytest.raises(ValueError, match='missing selection'):
        comparison.compare([out], select=[2], selector_cache=_reseeded(cache, tmp_path))
    with pytest.raises(ValueError, match='no eligible solo runs or teams'):
        comparison.compare([out], select=[3], selector_cache=cache)
    assert route.call_count == 1


def test_reward_replay_scores_the_chosen_team_trial_by_its_reward(tmp_path, respx_mock):
    """`--metric reward --select K` replays team selection and scores the chosen Trial's own
    fractional reward, live and from the cache."""
    source = _bucket_run(tmp_path / 'team', 'team', [10, 30], rewards=[.75, .25])
    for i in (1, 2):
        write(source.bucket / f'agent/a{i}/harness/results/t{i}/agent/trajectory.json', _trajectory(i))
    out = tmp_path / 'export'
    export.export([source], out, export.Secrets(shell=False), prefill_rate=100, decode_rate=10)
    route = respx_mock.post(REMOTE_URL + '/chat/completions').respond(200, json=_reply('<choice>1</choice>'))
    cache = tmp_path / 'team-selector.jsonl'
    live = comparison.compare([out], metric='reward', select=[2], selector_spec=_selector_spec(tmp_path),
                              selector_cache=cache)
    chosen = _first(['a1', 'a2'], 'team')
    arms = live['arms']
    assert live['metric'] == 'reward' and set(arms) == {'Team@2', 'Select(Team@2)'}
    assert arms['Team@2']['reward']['mean'] == pytest.approx(.5)
    assert arms['Select(Team@2)']['reward']['mean'] == {'a1': .75, 'a2': .25}[chosen]  # not thresholded
    assert arms['Select(Team@2)']['latency_s']['mean'] == pytest.approx(4 + SELECTOR_S)
    offline = comparison.compare([out], metric='reward', select=[2], selector_cache=cache)
    assert offline['arms'] == arms and route.call_count == 1
    runner = CliRunner()
    args = ['results', str(out), '--metric', 'reward', '--select', '2', '--selector-cache', str(cache)]
    result = runner.invoke(cli.app, [*args, '--json'])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)['arms'] == arms
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    assert 'Reward (95% CI)' in result.output and 'Select(Team@2)' in result.output
    result = runner.invoke(cli.app, [*args, '--vote', '2'])
    assert result.exit_code == 1 and '--metric reward is incompatible with --vote' in result.output


def _reseeded(cache: Path, tmp_path: Path) -> Path:
    """The same selector settings without any choices."""
    empty = tmp_path / 'empty.jsonl'
    empty.write_text(cache.read_text().splitlines()[0] + '\n')
    return empty


def test_offline_replay_leaves_an_incomplete_team_unscored(tmp_path, respx_mock):
    source = _bucket_run(tmp_path / 'team', 'team', [10, 30])
    trial_result(source.bucket / 'agent/a2/harness/results/t2', 't2', reward=None, error='AgentTimeoutError')
    out = tmp_path / 'export'
    export.export([source], out, export.Secrets(shell=False))
    route = respx_mock.post(REMOTE_URL + '/chat/completions')
    data = comparison.compare([out], select=[2], selector_spec=_selector_spec(tmp_path),
                              selector_cache=tmp_path / 'cache.jsonl')
    assert not route.called
    assert data['per_task'][0]['arms']['Select(Team@2)'] == {
        'accuracy': None, 'latency_s': None, 'output_tokens': None, 'total_tokens': None}


def test_local_team_run_selects_after_its_last_round(tiny, selection_endpoint):  # noqa: F811 - the imported fixture
    url, requests, _ = selection_endpoint
    spec = tiny.spec(replicas=2)
    with (tiny.root / spec).open('a') as f:
        f.write(f'''
mode: team
naming: consecutive-id
selector:
  enabled: true
  model: chooser
  inference:
    urls: [{url}]
loop:
  prompt: Finish the task.
  every: turn_end
  while:
    until: 1m
    max_rounds: 1
''')
    tiny.legion('launch', spec, '--skip-preflight')
    (bundle,) = list((tiny.root / '.legion').glob('tiny-*'))
    tiny.wait(lambda: (bundle / 'run.json').is_file())
    assert json.loads((bundle / 'run.json').read_text())['stop_reason'] == 'idle'
    head, *calls = latency.read_selector(bundle / latency.RECORD)
    assert head['after'] == ['agent-001', 'agent-002'] and head['selected']['agent'] in head['after']
    assert len(calls) == 2 and [r['model'] for r in requests] == ['chooser', 'chooser']
    rows = evidence.load_paths([bundle])
    assert all(r['mode'] == 'team' and r['selector_configured'] and r['selection'] == head['selected'] for r in rows)
    arms = comparison.compare([], named={'local': bundle})['arms']
    assert set(arms) == {'local', 'local Select(Team@2)'}
    assert arms['local Select(Team@2)']['accuracy']['tasks'] == 1


def test_selector_spec_resolves_a_team_selector_as_the_controller_does(tmp_path):
    """`--selector-spec` gives offline replay the request the controller would make."""
    harbor = _selector_spec(tmp_path)
    team = compile_spec(Spec.load(harbor), TASK)
    parallel = compile_spec(Spec.load(_selector_spec(tmp_path, mode='parallel')), TASK)
    assert selector_config.for_run(team) == selector_config.for_run(parallel)
    assert selector_config.request_from_spec(harbor) == selector_config.for_run(team)
    assert selector_config.request_from_spec(harbor)[1].max_tokens == 4096

    # A compiled spec's own selector wins over its workers' inference, even across models.
    roles = {'a': {'count': 1}, 'b': {'count': 1, 'model': 'other'}}
    judge = {'enabled': True, 'model': 'judge', 'inference': {'urls': ['http://judge.example/v1'], 'max_tokens': 37}}
    compiled = compile_spec(Spec.model_validate({**TEAM, 'agents': {'roles': roles}, 'selector': judge}), TASK)
    path = tmp_path / 'compiled.yaml'
    path.write_text(yaml.safe_dump(compiled.model_dump(mode='json')))
    model, inference, _ = selector_config.request_from_spec(path)
    assert (model, inference.urls, inference.max_tokens) == ('judge', ['http://judge.example/v1'], 37)


def test_compiled_team_selector_requires_one_shared_task():
    data = compile_spec(Spec.model_validate({**TEAM, 'selector': {'enabled': True}}), TASK).model_dump(mode='json')
    data['types']['agent']['harbor']['config']['task']['selector'] = ['a', 'b']
    with pytest.raises(ValueError, match='one task.selector'):
        SwarmSpec.model_validate(data)


def test_compiled_team_selector_requires_every_role_to_pin_the_same_task():
    team = {**TEAM, 'agents': {'roles': {'solver': {'count': 1}, 'checker': {'count': 1}}}, 'selector': {'enabled': True}}
    data = compile_spec(Spec.model_validate(team), TASK).model_dump(mode='json')

    def pin(role, task, selector):
        harbor = data['types'][role]['harbor']
        harbor['task']['task'] = {'git_url': 'https://huggingface.co/datasets/ns/tasks',
                                  'git_commit_id': 'a' * 40, 'path': f'tasks/{task}'}
        harbor['config']['task']['selector'] = selector

    pin('solver', 'math', 'math')
    pin('checker', 'math', 'math')
    SwarmSpec.model_validate(data)
    pin('checker', 'geography', 'geography')
    with pytest.raises(ValueError, match='every role to pin the same task'):
        SwarmSpec.model_validate(data)
    pin('checker', 'geography', 'math')  # the pinned path alone differs
    with pytest.raises(ValueError, match='every role to pin the same task'):
        SwarmSpec.model_validate(data)


def test_a_dormant_role_does_not_hold_back_team_selection(tmp_path, store, jobs, settings, clock, respx_mock):
    name = 'dormant-r0'
    bucket = MemoryStore()
    app = create_app(store, TOKEN, buckets=lambda _: bucket, loop_interval=0, servers_interval=0)
    spec = compile_spec(Spec.model_validate({
        **TEAM, 'name': name, 'agents': {'roles': {'solver': {'count': 2}, 'reserve': {'count': 0}}},
        'compute': {'kind': 'slurm', 'partition': 'cpu'}, 'bucket_id': 'ns/results', 'selector': {'enabled': True},
        'inference': {'urls': [REMOTE_URL]},
        'loop': {'prompt': 'Solve', 'while': {'until': '1m', 'until_from': 'first_turn'}}}), TASK)
    assert spec.types['reserve'].replicas == 0
    store.put_swarm(spec, clock().timestamp())
    reconcile(store, jobs, clock(), settings)
    agents = sorted(a['name'] for a in store.list_agents(name))
    root = tmp_path / name
    _team_trials(root, agents, [10, 30], kind='solver')
    bucket.upload([(p, f'{name}/{p.relative_to(root)}') for p in root.rglob('*') if p.is_file()])
    respx_mock.post(REMOTE_URL + '/chat/completions').respond(200, json=_reply('<choice>1</choice>'))
    _release(app, store, name)
    store.put_loop(name, 'solver', {'state': 'done'})
    store.put_loop(name, 'reserve', {'state': 'running'})  # it never had an agent to start its rounds
    with TestClient(app, headers={'Authorization': f'Bearer {TOKEN}'}) as client:
        response = client.post(f'/swarms/{name}/selection')
    assert response.status_code == 200, response.text
    assert response.json()['selected']['agent'] in agents


def test_teams_with_the_same_prompt_share_one_choice_live_and_in_the_cache(tmp_path, respx_mock):
    sources = []
    for run in ('team-a', 'team-b', 'team-c'):
        source = _bucket_run(tmp_path / run, 'team', [10, 30])
        for i in (1, 2):  # every agent answers alike, so each team's prompt is the same
            write(source.bucket / f'agent/a{i}/harness/results/t{i}/artifacts/app/answer.txt', '7')
        sources.append(source)
    out = tmp_path / 'export'
    export.export(sources, out, export.Secrets(shell=False))
    replies = iter((1, 2, 1))

    def slow(_):  # concurrent teams all miss the cache before any choice is written
        n = next(replies)
        time.sleep(.3)
        return httpx.Response(200, json=_reply(f'<choice>{n}</choice>'))

    route = respx_mock.post(REMOTE_URL + '/chat/completions').mock(side_effect=slow)
    cache = tmp_path / 'cache.jsonl'
    live = comparison.compare([out], select=[2], selector_spec=_selector_spec(tmp_path), selector_cache=cache)
    assert route.call_count == 1
    assert len(cache.read_text().splitlines()) == 2  # its settings, then one choice
    offline = comparison.compare([out], select=[2], selector_cache=cache)
    assert offline['arms'] == live['arms'] and offline['per_task'] == live['per_task']
    # The choice is the first candidate for every team; which agent that is follows each run's name.
    expected = statistics.fmean(_first(['a1', 'a2'], run) == 'a1' for run in ('team-a', 'team-b', 'team-c'))
    assert live['arms']['Select(Team@2)']['accuracy']['mean'] == pytest.approx(expected)


def test_offline_replay_reads_the_spec_artifacts_unless_the_flag_overrides_them(tmp_path, respx_mock):
    source = _bucket_run(tmp_path / 'team', 'team', [10, 30])
    for i in (1, 2):
        write(source.bucket / f'agent/a{i}/harness/results/t{i}/artifacts/app/proof.md', f'Proof by agent {i}')
    out = tmp_path / 'export'
    export.export([source], out, export.Secrets(shell=False))
    route = respx_mock.post(REMOTE_URL + '/chat/completions').respond(200, json=_reply('<choice>1</choice>'))
    spec = _selector_spec(tmp_path, selector='\n  enabled: true\n  artifact: [/app/proof.md]')
    comparison.compare([out], select=[2], selector_spec=spec, selector_cache=tmp_path / 'cache.jsonl')
    prompt = json.loads(route.calls[-1].request.content)['messages'][1]['content']
    assert 'Proof by agent 1' in prompt and 'Proof by agent 2' in prompt
    comparison.compare([out], select=[2], selector_spec=spec, selector_cache=tmp_path / 'cache.jsonl',
                       selector_artifacts=['/app/answer.txt'])
    prompt = json.loads(route.calls[-1].request.content)['messages'][1]['content']
    assert 'Proof by agent' not in prompt and route.call_count == 2


def test_select_skips_a_serial_baseline_too_small_to_pool(tmp_path, respx_mock):
    exports = {}
    for name, mode, outputs in [('parallel', 'parallel', [10, 20, 30, 40]), ('team', 'team', [10, 20, 30, 40]),
                                ('textless', 'serial', [10]), ('failed', 'serial', [10])]:
        source = _bucket_run(tmp_path / name, mode, outputs, answers=mode != 'serial')
        if name == 'failed':  # an infrastructure failure: never a candidate
            trial_result(source.bucket / 'agent/a1/harness/results/t1', 't1', error='RuntimeError')
        out = tmp_path / f'{name}-export'
        export.export([source], out, export.Secrets(shell=False))
        exports[name] = out
    respx_mock.post(REMOTE_URL + '/chat/completions').respond(200, json=_reply('<choice>1</choice>'))
    for serial in ('failed', 'textless'):
        arms = comparison.compare([exports['parallel'], exports[serial], exports['team']], baseline='serial', select=[4],
                                  selector_spec=_selector_spec(tmp_path), selector_cache=tmp_path / 'cache.jsonl')['arms']
        assert {'serial', 'Team@4', 'Select(Team@4)'} <= set(arms)
        assert not any(arm.startswith('serial ') for arm in arms)  # one run per task: no pool


def test_a_pool_keeps_every_row_of_the_jobs_it_takes(tmp_path):
    legacy = _bucket_run(tmp_path / 'legacy', None, [10, 10])  # a multi-agent job without a mode
    result = legacy.bucket / 'agent/a2/harness/results/t2/result.json'  # its second agent: a task no one else ran
    result.write_text(json.dumps({**json.loads(result.read_text()), 'task_name': 'math/two'}))
    out = tmp_path / 'export'
    export.export([legacy, _bucket_run(tmp_path / 'solo', None, [10])], out, export.Secrets(shell=False))
    with pytest.raises(ValueError, match='multiple tasks'):  # not a solo run of math/one in a Vote@2 pool
        comparison.compare([out], vote=[2])


def test_a_disabled_selector_needs_none_of_its_variables(tmp_path, monkeypatch):
    monkeypatch.delenv('JUDGE_URL', raising=False)
    monkeypatch.delenv('SELECT', raising=False)
    path = _selector_spec(tmp_path, selector='\n  enabled: true\n  model: judge\n  inference:\n    urls: ["${JUDGE_URL}"]')
    with pytest.raises(ValueError, match='JUDGE_URL'):
        render(path)
    assert render(path, overrides={'selector': {'enabled': False}})['selector'] == {'enabled': False}
    result = CliRunner().invoke(cli.app, ['launch', str(path), '--dry-run', '--json',
                                          '--selector.enabled', 'false', '--agents.count', '1'])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)['selector'] is None
    template = path.read_text()
    path.write_text(template.replace('enabled: true', 'enabled: ${SELECT:-false}'))  # off by default
    assert Spec.load(path).selector is None
    monkeypatch.setenv('JUDGE_URL', 'http://judge.example/v1')
    path.write_text(template.replace('enabled: true', 'enabled: "false"'))  # a string, not a bool
    with pytest.raises(ValueError, match='valid boolean'):
        Spec.load(path)


def test_team_replay_keeps_parse_failures_visible_and_scores_fallback(tmp_path, respx_mock):
    source = _bucket_run(tmp_path / 'team', 'team', [10, 30])
    out = tmp_path / 'export'
    export.export([source], out, export.Secrets(shell=False), prefill_rate=100, decode_rate=10)
    route = respx_mock.post(REMOTE_URL + '/chat/completions').respond(200, json=_reply('unclear'))
    cache = tmp_path / 'team-selector.jsonl'
    live = comparison.compare([out], select=[2], selector_spec=_selector_spec(tmp_path),
                              selector_cache=cache)
    arm = live['arms']['Select(Team@2)']
    assert arm['accuracy']['tasks'] == arm['latency_s']['tasks'] == 1
    assert arm['accuracy']['mean'] == float(_first(['a1', 'a2'], 'team') == 'a1')
    assert arm['fallback'] == 1 and arm['unscored'] == 0
    assert comparison.compare([out], select=[2], selector_cache=cache)['arms'] == live['arms']
    saved = json.loads(cache.read_text().splitlines()[-1])['value']
    assert all(u['diagnostic']['parse'] == 'invalid' for u in saved['usage'])
    assert saved['usage'][-1]['fallback'] == 'first_candidate'
    assert route.call_count == 2
