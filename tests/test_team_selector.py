"""A team can select one agent's Trial after its final round, live or replayed from an export."""

import hashlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from legion import cli, comparison, evidence, export, latency, selector_config
from legion.controller.api import create_app
from legion.controller.reconcile import reconcile
from legion.harbor.spec import Spec, compile_spec
from tests.conftest import TOKEN
from tests.test_export import trial_result, write
from tests.test_parallel_mode import REMOTE_URL, _bucket_run, _release, _reply, selection_endpoint  # noqa: F401
from tests.worker_fakes import MemoryStore

ROOT = Path(__file__).resolve().parents[1]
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
    spec = Spec.model_validate({**TEAM, 'selector': {}, 'inference': {'urls': [REMOTE_URL], 'context_window': 6000},
                                'workers': {'turn_timeout': '6m'}})
    swarm = compile_spec(spec, TASK)
    assert swarm.mode == 'team' and swarm.selector == spec.selector
    assert swarm.types['agent'].harbor.resources
    model, inference, timeout = selector_config.for_run(swarm)
    # As a parallel selector: the loop's per-agent budget, at most half the context window.
    assert (model, inference.urls, inference.max_tokens, timeout) == ('fake-model', [REMOTE_URL], 3000, 360)

    roles = {'a': {'count': 1}, 'b': {'count': 1, 'model': 'other'}}
    override = {'model': 'judge', 'inference': {'urls': ['http://judge.example/v1']}}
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
])
def test_team_selector_schema_rejects_incompatible_fields(fields, error):
    with pytest.raises(ValueError, match=error):
        Spec.model_validate({**TEAM, 'selector': {}, **fields})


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
        'selector': {}, 'inference': {'urls': [REMOTE_URL], 'context_window': 262144},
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
    assert request['max_tokens'] == 4096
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
    named = comparison.compare([], named={'mine': out})['arms']
    assert set(named) == {'mine', 'mine Select(Team@2)'}


def _selector_spec(tmp_path: Path) -> Path:
    path = tmp_path / 'team.yaml'
    path.write_text(f'''name: team
mode: team
model: fake-model
task:
  repo: ns/tasks
  selector: t
agents:
  count: 2
inference:
  urls: [{REMOTE_URL}]
selector: {{}}
resources:
  message_board:
    channels: [general]
loop:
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
    assert request['max_tokens'] == 4096  # the spec's selector, resolved as the controller does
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


@pytest.mark.parametrize('experiment', ['smallmath', 'aops-math'])
def test_team_experiment_specs_select_like_parallel(experiment):
    folder = ROOT / 'experiments' / experiment
    env = {'SERVER_URL': 'http://model.example/v1'}
    team, parallel = (Spec.load(folder / name, env=env) for name in ('team.yaml', 'parallel.yaml'))
    assert team.mode == 'team' and team.selector is not None and team.selector == parallel.selector
    swarm, single = (compile_spec(spec, spec.task.model_dump()) for spec in (team, parallel))
    assert selector_config.for_run(swarm) == selector_config.for_run(single)
    model, inference, timeout = selector_config.for_run(swarm)
    assert (model, inference.max_tokens, timeout) == ('Qwen/Qwen3.5-9B', 32768, 360)
    offline = selector_config.request_from_spec(folder / 'team.yaml')
    assert offline[0] == 'Qwen/Qwen3.5-9B' and offline[1].max_tokens == 32768 and offline[2] == 360
