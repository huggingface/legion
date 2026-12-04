"""A parallel run keeps its candidate Trials and replays the controller after their join."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from legion import cli, comparison, evidence, export, latency
from legion.controller.api import create_app
from legion.controller.reconcile import reconcile
from legion.harbor.spec import Spec, compile_spec
from legion.sweep import make_plan
from tests.conftest import TOKEN
from tests.test_export import trial_result, write
from tests.worker_fakes import MemoryStore

TASK = {'repo': 'https://huggingface.co/datasets/ns/tasks', 'selector': 't'}
BASE = {'name': 'parallel', 'mode': 'parallel', 'task': TASK, 'model': 'fake-model',
        'agents': {'count': 2}, 'loop': {'prompt': 'Solve', 'while': {'until': '1m'}}}


@pytest.mark.parametrize('selector', [None, {}, {'artifact': ['/app/answer.txt']}])
def test_parallel_schema(selector):
    spec = Spec.model_validate({**BASE, 'selector': selector})
    compiled = compile_spec(spec, TASK)
    assert compiled.mode == 'parallel'
    assert compiled.types['agent'].replicas == 2
    assert not compiled.types['agent'].harbor.resources
    assert compiled.selector == spec.selector


@pytest.mark.parametrize('fields,error', [
    ({'agents': {'count': 1}}, 'parallel mode'),
    ({'loop': None}, 'parallel mode'),
    ({'resources': {'message_board': {'channels': ['general']}}}, 'no shared resources'),
    ({'mode': 'team', 'selector': {}}, 'selector requires parallel'),
    ({'selector': {'artifact': ['../file']}}, 'inside the Trial'),
    ({'selector': {'inference': {'urls': ['http://localhost'], 'api_format': 'openai_responses'}}},
     'Chat Completions'),
    ({'stop_on_success': True, 'success_check': {'service': 'maze', 'command': 'check'},
      'selector': {}}, 'stop_on_success disabled'),
])
def test_parallel_schema_rejects_incompatible_fields(fields, error):
    with pytest.raises(ValueError, match=error):
        Spec.model_validate({**BASE, **fields})


@pytest.fixture
def selection_endpoint():
    requests = []

    class Endpoint(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == '/v1/chat/completions'
            requests.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            # Force one corrective call, and account for the cached prefix of the second call.
            choice = 'unclear' if len(requests) == 1 else '<choice>1</choice>'
            body = json.dumps({'choices': [{'message': {'content': choice}}],
                               'usage': {'prompt_tokens': 80, 'completion_tokens': 10,
                                         'prompt_tokens_details': {'cached_tokens': 30}}})
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(('127.0.0.1', 0), Endpoint) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f'http://127.0.0.1:{server.server_port}/v1', requests
        finally:
            server.shutdown()
            thread.join()


def test_controller_selects_after_local_trials_and_results_rerates(tiny, selection_endpoint):
    url, requests = selection_endpoint
    spec = tiny.spec(replicas=2)
    path = tiny.root / spec
    with path.open('a') as f:
        f.write(f'''
mode: parallel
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
    (record,) = latency.read_summaries(bundle / latency.RECORD)
    head, *calls = record
    assert head['agent'] == latency.SELECTOR
    assert len(head['after']) == 2
    assert head['selected']['agent'] in head['after']
    assert [(call['new'], call['out']) for call in calls] == [(50, 10), (50, 10)]
    assert [r['model'] for r in requests] == ['chooser', 'chooser']
    assert requests[0]['messages'][1]['content'].count('Candidate ') == 2

    out = tiny.root / 'parallel'
    tiny.legion('export', str(bundle), '--out', str(out), '--prefill-rate', '100', '--decode-rate', '10')
    (replay,) = list(out.glob('*/latency.jsonl'))
    streams = latency.read_summaries(replay)
    assert len(streams) == 3
    native = latency.derive(streams, prefill_rate=100, decode_rate=10)
    worker = latency.derive(streams[:-1], prefill_rate=100, decode_rate=10)
    assert native['latency_s'] == pytest.approx(worker['latency_s'] + 3)
    assert all(r['latency_complete'] for r in evidence.load_paths([out]))
    data = json.loads(tiny.legion('results', str(out), '--json', '--prefill-rate', '200',
                                  '--decode-rate', '20'))
    assert set(data['arms']) == {'S1', 'Pass@2', 'Select@2'}
    assert data['arms']['Select@2']['accuracy']['mean'] == 1
    assert data['arms']['Select@2']['latency_s']['mean'] == pytest.approx(native['latency_s'] / 2)
    assert data['arms']['Select@2']['tokens']['output_mean'] == (
        data['arms']['Pass@2']['tokens']['output_mean'] + 20)


def _bucket_run(root, mode, outputs, *, race=False):
    for i, output in enumerate(outputs, 1):
        home = root / 'agent' / f'a{i}' / 'harness'
        trial = home / 'results' / f't{i}'
        trial_result(trial, trial.name, reward=int(i == 1))
        if not race:
            write(trial / 'artifacts/app/answer.txt', str(i))
        write(home / 'sessions/s.jsonl', json.dumps({
            'type': 'message', 'timestamp': '2026-12-01T00:00:00Z', 'message': {
                'role': 'assistant', 'usage': {'input': 100, 'output': output}}}) + '\n')
    if mode == 'team':
        write(root / '_workers/w/resources/message_board/board.jsonl', '')
    return export.Source(root.name, bucket=root, spec={'mode': mode, 'stop_on_success': race,
                                                       'types': {'agent': {'replicas': len(outputs)}}})


def test_remote_selection_waits_for_drain_and_publishes_once(
        tmp_path, selection_endpoint, store, jobs, settings, clock):
    url, requests = selection_endpoint
    bucket = MemoryStore()
    app = create_app(store, TOKEN, buckets=lambda _: bucket, loop_interval=0, servers_interval=0)
    spec = compile_spec(Spec.model_validate({
        **BASE, 'compute': {'kind': 'slurm', 'partition': 'cpu'}, 'bucket_id': 'ns/results',
        'selector': {'inference': {'urls': [url]}},
        'inference': {'urls': ['http://workers.example/v1']},
    }), TASK)
    store.put_swarm(spec, clock().timestamp())
    reconcile(store, jobs, clock(), settings)
    agents = store.list_agents(spec.swarm)
    assert len(agents) == 2
    root = tmp_path / spec.swarm
    for i, agent in enumerate(agents, 1):
        t = root / agent['type'] / agent['name'] / 'harness' / 'results' / 't1'
        trial_result(t, t.name, reward=int(i == 1))
        write(t / 'artifacts/app/answer.txt', str(i))
    bucket.upload([(p, f'{spec.swarm}/{p.relative_to(root)}')
                   for p in root.rglob('*') if p.is_file()])

    path = f'/swarms/{spec.swarm}/selection'
    with TestClient(app, headers={'Authorization': f'Bearer {TOKEN}'}) as client:
        assert client.post(path).status_code == 409
        store.put_loop(spec.swarm, 'agent', {'state': 'done'})
        app.state.loops.pause(spec.swarm, release=True, reason='sweep')
        assert client.post(path).status_code == 409
        assert requests == []
        for worker in store.list_workers(spec.swarm):
            store.update_worker(worker['id'], job_id=None, drained=1)
        response = client.post(path)
        assert response.status_code == 200, response.text
        assert response.json()['recorded']
        assert client.post(path).json() == response.json()

    assert len(requests) == 2
    assert bucket.uploads.count([f'{spec.swarm}/{latency.RECORD}']) == 1
    record = bucket.files[f'{spec.swarm}/{latency.RECORD}']
    assert json.loads(record.splitlines()[0])['selected'] == response.json()['selected']


def test_exports_compare_single_mode_runs(tmp_path):
    exports = []
    for mode, counts in [('parallel', [10, 20]), ('serial', [50]), ('team', [10, 30])]:
        source = _bucket_run(tmp_path / f'run-{mode}', mode, counts)
        out = tmp_path / mode
        rows = export.export([source], out, export.Secrets(shell=False), prefill_rate=100, decode_rate=10)
        assert len(rows) == len(counts)
        assert all(r['latency_complete'] for r in rows)
        exports.append(out)
    compared = comparison.compare(exports, baseline='S1', prefill_rate=200, decode_rate=20)
    arms = compared['arms']
    assert set(arms) == {'S1', 'Vote@2', 'Pass@2', 'serial', 'Team@2'}
    assert arms['S1']['accuracy']['mean'] == .5
    assert arms['S1']['latency_s']['mean'] == 1.25
    assert arms['Vote@2']['accuracy']['mean'] == .5
    assert arms['Pass@2']['accuracy']['mean'] == 1
    assert arms['Pass@2']['latency_s']['mean'] == 1.5
    assert arms['serial']['latency_s']['mean'] == 3
    assert arms['Team@2']['latency_s']['mean'] == 2
    assert len(compared['per_task']) == 1
    assert all(pair['paired_tasks'] == 1 for pair in compared['pairwise'])
    assert set(comparison.compare([], named={'experiment': exports[0]})['arms']) == {
        'experiment S1', 'experiment Vote@2', 'experiment Pass@2'}
    result = CliRunner().invoke(cli.app, ['results', *map(str, exports), '--baseline', 'S1'])
    assert result.exit_code == 0, result.output
    assert all(arm in result.output for arm in arms)


def test_selector_free_race_exports_pass_without_answers(tmp_path):
    source = _bucket_run(tmp_path / 'race', 'parallel', [10, 20], race=True)
    # A race can still prove success when the losing Trial was stopped before its grade.
    lost = source.bucket / 'agent/a2/harness/results/t2'
    trial_result(lost, 't2', reward=None, error='CancelledError')
    out = tmp_path / 'out'
    rows = export.export([source], out, export.Secrets(shell=False),
                         prefill_rate=100, decode_rate=10)
    assert len(rows) == 2
    arms = comparison.compare([out])['arms']
    assert set(arms) == {'Pass@2'}
    assert arms['Pass@2']['accuracy']['mean'] == 1
    assert arms['Pass@2']['latency_s']['mean'] == 3


@pytest.mark.parametrize('experiment,filenames', [
    ('aops-math', ['parallel.yaml', 'serial.yaml', 'team.yaml']),
    ('s3-maze', ['parallel.yaml', 'solo.yaml', 'team.yaml']),
])
def test_single_mode_experiment_specs(experiment, filenames):
    root = Path(__file__).resolve().parents[1] / 'experiments' / experiment
    specs = [Spec.load(root / name, env={'SERVER_URL': 'http://model.example/v1'}) for name in filenames]
    assert [s.mode for s in specs] == ['parallel', 'serial', 'team']
    assert {s.model for s in specs} == {'Qwen/Qwen3.5-9B'}
    assert {s.task.revision for s in specs} == {specs[0].task.revision}
    for spec in specs:
        swarm = compile_spec(spec, spec.task.model_dump())
        assert swarm.inference.urls == ['http://model.example/v1']
        assert swarm.mode == spec.mode
    assert not specs[0].resources and specs[2].resources['message_board']
    assert specs[1].agents.count == 1
    assert bool(specs[0].selector) == (experiment == 'aops-math')
    assert specs[0].stop_on_success == (experiment == 's3-maze')


def test_aops_single_mode_sweeps_share_the_same_numeric_tasks(monkeypatch):
    root = Path(__file__).resolve().parents[1] / 'experiments/aops-math'
    monkeypatch.setenv('SLURM_PARTITION', 'cpu')
    monkeypatch.setenv('BUCKET_ID', 'ns/results')
    tasks = set()
    for mode in ('parallel', 'serial', 'team'):
        plan = make_plan(root / f'sweep-{mode}.yaml')
        selected = {cell.spec.task.selector for cell in plan.cells}
        assert len(selected) == len(plan.cells) == 200
        assert not tasks or selected == tasks
        tasks = selected
        assert {cell.spec.mode for cell in plan.cells} == {mode}
