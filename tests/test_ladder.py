import json

import pytest
from typer.testing import CliRunner

from legion.cli import app
from legion.ladder import interpolate, pass_at, score, straggler, vote_at, vote_score


def test_estimators():
    assert pass_at(4, 0, 4) == 0
    assert pass_at(4, 4, 1) == 1
    assert pass_at(4, 2, 3) == 1
    assert interpolate(1.5, 4, lambda n: pass_at(4, 2, n)) == pytest.approx(2 / 3)
    assert straggler([1, 2, 3], 2) == pytest.approx(8 / 3)
    assert interpolate(1.5, 3, lambda n: straggler([1, 2, 3], n)) == pytest.approx(7 / 3)
    assert vote_score([('right', True), ('wrong', False)]) == .5
    assert vote_score([(None, False), (None, False)]) == 0
    assert vote_score([('right', True), ('bad', False), (' b a d ', False)]) == 0
    pool = [('yes', True)] * 8 + [('no', False)] * 8
    assert vote_at(pool, 8, seed=9) == vote_at(pool, 8, seed=9)


def row(job, task, answer, reward, tokens, latency):
    return {'_source': 'fixture', 'job': job, 'agent': 'a', 'trial': 't1', 'task': task,
            'answer': answer, 'reward': reward, 'tokens': {'output': tokens, 'total_input': 5},
            'latency_s': latency, '_new_prefill': 3}


def test_budget_and_serial():
    team = [row('team', 'x', 'yes', 1, 60, 3)]
    solo = [row('s1', 'x', 'yes', 1, 10, 1), row('s2', 'x', None, None, 10, 2)]
    serial = [row('serial', 'x', 'yes', 1, 50, 6)]
    result = score(team, solo, serial)
    assert result['axes']['output']['c1'] == 20
    assert result['axes']['output']['n_B'] == 3
    assert not result['level_3_gradable']
    assert result['serial']['latency_speedup'] == 2


def test_cli_export(tmp_path):
    for arm in ('team', 'solo'):
        path = tmp_path / arm
        path.mkdir()
        r = row(arm, 'x', 'yes', 1, 10, 1)
        (path / 'index.jsonl').write_text(json.dumps(r) + '\n')
    result = CliRunner().invoke(app, ['ladder', '--team', str(tmp_path / 'team'),
                                      '--solo', str(tmp_path / 'solo'), '--json'])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)['v1'] == 1


@pytest.mark.parametrize(('correct_count', 'expected'), [(4, 0), (3, 1), (2, 2), (0, 3)])
def test_sequential_levels(correct_count, expected):
    team, solo = [], []
    for i in range(5):
        task = f't{i}'
        team.append(row(f'team{i}', task, 'yes', 1, 40, 3))
        for j in range(4):
            right = j < correct_count
            solo.append(row(f'solo{i}-{j}', task, 'yes' if right else 'no', int(right), 10, 1))
    assert score(team, solo)['level'] == expected


def test_missing_telemetry_is_not_zero():
    team = [row('t', 'x', 'yes', 1, 10, 1)]
    solo = [row('s', 'x', 'yes', 1, 10, 1)]
    solo[0]['tokens'] = None
    with pytest.raises(ValueError, match='missing token telemetry'):
        score(team, solo)


def test_cli_raw_local_bundles(tmp_path):
    def bundle(name):
        root = tmp_path / name
        root.mkdir()
        (root / 'run.json').write_text(json.dumps({
            'swarm': name, 'started_at': '2026-11-27T10:00:00+00:00',
            'ended_at': '2026-11-27T11:00:00+00:00', 'stop_reason': 'idle',
            'spec': {'types': {'agent': {'replicas': 1, 'harbor': {'config': {'task': {}}}}}},
            'agents': [{'name': 'a', 'worker': 'w0'}], 'workers': [{'id': 'w0', 'crashes': 0}]}))
        trial = root / 'agents/_harbor/a/trials/t1'
        (trial / 'verifier').mkdir(parents=True)
        (trial / 'result.json').write_text(json.dumps({
            'task_name': 'task', 'verifier_result': {'rewards': {'reward': 1}},
            'agent_result': {'n_input_tokens': 5, 'n_output_tokens': 10}}))
        (trial / 'verifier/grade.json').write_text(json.dumps({'submission': 'yes'}))
        (root / 'latency.jsonl').write_text('\n'.join(map(json.dumps, [
            {'format': 'legion-latency/1', 'agent': 'a', 'harness': 'pi', 'parent': None,
             'skipped': 0, 'sources': {}}, {'type': 'call', 'ts': 1, 'new': 4, 'out': 10}])))
        return root

    team, solo = bundle('team'), bundle('solo')
    out = CliRunner().invoke(app, ['ladder', '--team', str(team), '--solo', str(solo), '--json'])
    assert out.exit_code == 0, out.output
    data = json.loads(out.output)
    assert data['axes']['output']['n_B'] == 1
    assert data['axes']['unique']['c1'] == 14
    assert data['latency']['team_latency']['mean'] > 0
