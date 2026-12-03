import json

import pytest
from typer.testing import CliRunner

from legion import export, latency
from legion.cli import app
from legion.ladder import (
    canonical,
    interpolate,
    load_paths,
    paired,
    pass_at,
    score,
    straggler,
    vote_at,
    vote_score,
)
from tests.test_export import T0, jsonl, pi_entries, pi_session, trial_result, write
from tests.test_results import local_bundle


def test_estimators():
    assert pass_at(4, 0, 4) == 0
    assert pass_at(4, 4, 1) == 1
    assert pass_at(4, 2, 3) == 1
    assert interpolate(1.5, 4, lambda n: pass_at(4, 2, n)) == pytest.approx(2 / 3)
    assert straggler([1, 2, 3], 2) == pytest.approx(8 / 3)
    assert interpolate(1.5, 3, lambda n: straggler([1, 2, 3], n)) == pytest.approx(7 / 3)
    assert vote_score([('right', True), ('wrong', False)]) == .5
    assert vote_score([(None, False), (None, False)]) == 0
    assert vote_score([('right', True), ('bad', False), (' bad ', False)]) == 0
    pool = [('yes', True)] * 8 + [('no', False)] * 8
    assert vote_at(pool, 8, seed=9) == vote_at(pool, 8, seed=9)


def row(job, task, answer, reward, tokens, latency):
    return {'_source': 'fixture', 'job': job, 'agent': 'a', 'trial': 't1', 'task': task,
            'answer': answer, 'reward': reward, 'tokens': {'output': tokens, 'total_input': 5},
            'latency_s': latency, '_new_prefill': 3}


def test_budget_and_serial():
    team = [row('team', 'x', 'yes', 1, 60, 3)]
    solo = [row('s1', 'x', 'yes', 1, 10, 1), row('s2', 'x', None, 0, 10, 2)]
    serial = [row('serial', 'x', 'yes', 1, 50, 6)]
    result = score(team, solo, serial)
    assert result['axes']['output']['c1'] == 10
    assert result['axes']['output']['n_B'] == 6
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
    for i in range(8):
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
        sessions = root / 'agents/_harbor/a/pi/sessions'
        sessions.mkdir(parents=True)
        (sessions / 's.jsonl').write_text(json.dumps({
            'type': 'message', 'timestamp': '2026-11-30T01:00:02.000Z',
            'message': {'role': 'assistant', 'usage': {'input': 4, 'output': 10}, 'content': []}}) + '\n')
        return root

    team, solo = bundle('team'), bundle('solo')
    out = CliRunner().invoke(app, ['ladder', '--team', str(team), '--solo', str(solo), '--json'])
    assert out.exit_code == 0, out.output
    data = json.loads(out.output)
    assert data['axes']['output']['n_B'] == 1
    assert data['axes']['unique']['c1'] == 14
    assert data['latency']['team_latency']['mean'] > 0
    (team / 'latency.json').write_text(json.dumps({'latency_s': 8, 'board': True,
                                                    'missing_sessions': [], 'skipped': {}}))
    (team / 'latency.jsonl').write_text('\n'.join(map(json.dumps, [
        {'format': 'legion-latency/1', 'agent': 'a', 'skipped': 0, 'sources': {'s.jsonl': 1}},
        {'type': 'call', 'ts': 1, 'new': 7, 'out': 10}])))
    out = CliRunner().invoke(app, ['ladder', '--team', str(team), '--solo', str(solo), '--json'])
    assert out.exit_code == 0, out.output
    assert json.loads(out.output)['latency']['team_latency']['mean'] == 8


def test_canonical_and_full_pool_conflicts():
    assert {canonical(x) for x in ('0.5', '1/2', r'\frac{1}{2}', r'$\boxed{0.5}$')} == {'1/2'}
    assert canonical('1 2') != canonical('12')
    with pytest.raises(ValueError, match='inconsistent'):
        vote_at([('42', True), ('$42$', False)], 1)


def test_paired_small_sample():
    assert paired([.01, .01])['p_one_sided'] == .25
    assert paired([.01] * 5)['p_one_sided'] == .03125
    assert paired([1.0])['ci95'] is None
    with pytest.raises(ValueError):
        paired([])
    # mean / SE = 2, df = 1
    assert paired([1, 3])['p_one_sided'] == pytest.approx(.1475836177)


def test_capped_and_abstention_aa():
    team, solo = [], []
    for i in range(8):
        task = f'x{i}'
        team.append(row(f't{i}', task, 'yes', 1, 200, 2))
        solo += [row(f's{i}-a', task, 'yes', 1, 100, 1),
                 row(f's{i}-b', task, None, 0, 100, 1)]
    result = score(team, solo)
    assert result['axes']['output']['c1'] == 100
    assert result['vote_n_B'] == 1
    assert result['level'] <= 1
    assert result['latency']['straggler_latency']['mean'] == 1
    for r in team:
        r['tokens']['output'] = 2000
    capped = score(team, solo)
    assert capped['level'] <= 1
    assert not capped['level_2_gradable'] and not capped['level_3_gradable']


@pytest.mark.parametrize('field,value', [('run_outcome', 'timeout'), ('agent_outcome', 'preempted'),
                                         ('exception_type', 'Error'), ('reward', None),
                                         ('reward', True), ('reward', float('nan'))])
def test_reject_bad_evidence(field, value):
    team, solo = [row('t', 'x', 'yes', 1, 10, 1)], [row('s', 'x', 'yes', 1, 10, 1)]
    team[0][field] = value
    with pytest.raises(ValueError):
        score(team, solo)


def test_retry_and_trial_selection():
    team, solo = [row('t', 'x', 'yes', 1, 10, 1)], [row('s', 'x', 'yes', 1, 10, 1)]
    team.append({'_source': 'fixture', 'job': 'retry', 'selected': False})
    old = row('s', None, None, 0, 10, 1)
    old['trial'] = 't0'
    solo.append(old)
    assert score(team, solo)['v1'] == 1
    team[0]['status'] = 'running'
    with pytest.raises(ValueError, match='unsettled'):
        score(team, solo)


def test_export_pipeline_and_job_path(tmp_path):
    bucket = tmp_path / 'bucket'
    trial = bucket / 'agent/a/harness/results/t1'
    trial_result(trial, 't1', reward=1)
    doc = json.loads((trial / 'result.json').read_text())
    doc['agent_result'] = {'n_input_tokens': 10, 'n_output_tokens': 5}
    (trial / 'result.json').write_text(json.dumps(doc))
    write(trial / 'verifier/grade.json', json.dumps({'submission': '2'}))
    write(bucket / 'agent/a/harness/sessions/s.jsonl', pi_session('harmless'))
    out = tmp_path / 'out'
    export.export([export.Source('myrun', bucket=bucket)], out, export.Secrets(shell=False))
    rows = load_paths([out])
    assert rows[0]['answer'] == '2'
    assert rows[0]['_new_prefill'] == 10
    assert rows[0]['latency_s'] is not None
    with pytest.raises(ValueError, match='overlapping'):
        load_paths([out, out / 'myrun'])


def test_cli_serial_text_and_invalid_threshold(tmp_path):
    for name in ('team', 'solo', 'serial'):
        directory = tmp_path / name
        directory.mkdir()
        (directory / 'index.jsonl').write_text(json.dumps(row(name, 'x', 'yes', 1, 10, 1)) + '\n')
    args = ['ladder', '--team', str(tmp_path / 'team'), '--solo', str(tmp_path / 'solo'),
            '--serial', str(tmp_path / 'serial')]
    output = CliRunner().invoke(app, args)
    assert output.exit_code == 0, output.output
    assert 'serial:' in output.output and 'p=' in output.output
    assert 'latency mean=- median=-' in output.output
    bad = CliRunner().invoke(app, [*args, '--threshold', 'nan'])
    assert bad.exit_code != 0 and 'threshold must be finite' in bad.output


def test_aa_split_and_multiagent_team():
    team, solo = [], []
    for i in range(12):
        task = f'x{i}'
        right = i % 2 == 0
        answer = 'yes' if right else 'no'
        for j in range(2):
            team.append(row(f't{i}-{j}', task, answer, int(right), 10, 1))
            solo.append(row(f's{i}-{j}', task, answer, int(right), 10, 1))
    result = score(team, solo)
    assert result['tests']['v1']['delta'] == 0
    assert result['level'] == 0
    team = [row('multi', 'x', 'yes', 1, 20, 2), row('multi', 'x', 'no', 0, 20, 2)]
    team[1]['agent'] = 'b'
    solo = [row('s', 'x', 'yes', 1, 10, 1)]
    assert score(team, solo)['team'] == .5


def test_dropped_team_does_not_poison_solo_budget():
    team = [row('t', 'x', 'yes', 1, 10, 1), row('u', 'y', 'no', 0, 10, 1)]
    team[1]['tokens'] = None
    solo = [row('s', 'x', 'yes', 1, 10, 1), row('v', 'y', 'no', 0, 10, 1)]
    solo[1]['tokens'] = None
    result = score(team, solo)
    assert result['axes']['output']['c1'] == 10
    assert result['axes']['output']['missing_team_tasks'] == ['y']


def test_budget_is_task_balanced_with_unequal_pools():
    team = [row('t1', 'x', 'yes', 1, 10, 1), row('t2', 'y', 'yes', 1, 100, 1)]
    solo = [row(f's{i}', 'x', 'yes', 1, 10, 1) for i in range(4)]
    solo.append(row('s4', 'y', 'yes', 1, 100, 1))
    data = score(team, solo)
    assert data['axes']['output']['c1'] == 55
    assert data['axes']['output']['n_B'] == 1


def test_raw_team_replays_board_and_sessions(tmp_path):
    root = tmp_path / 'run'
    root.mkdir()
    (root / 'run.json').write_text(json.dumps({
        'swarm': 'r', 'started_at': '2026-11-27T10:00:00+00:00',
        'ended_at': '2026-11-27T11:00:00+00:00', 'stop_reason': 'idle',
        'spec': {'types': {'agent': {'replicas': 2, 'harbor': {'config': {'task': {}}}}}},
        'agents': [{'name': a, 'worker': 'w0', 'type': 'agent'} for a in ('lead', 'peer')],
        'workers': [{'id': 'w0', 'crashes': 0}]}))
    message = {'id': 7, 'channel_id': 1, 'seq': 1, 'sender': {'external_id': 'lead'},
               'thread_id': None, 'created_at': T0 + 6, 'body': 'done'}
    sessions = {
        'lead': pi_entries(('call', 5, 10, 500, [])),
        'peer': pi_entries(('call', 2, 10, 50, [('r', 'legion-tool message_board.read',
                 json.dumps({'messages': [message]}), 7, 100)]), ('call', 8, 10, 50, []))}
    summaries = []
    for name, entries in sessions.items():
        home = root / 'agents/_harbor' / name
        trial = home / 'trials/t1'
        (trial / 'verifier').mkdir(parents=True)
        (trial / 'result.json').write_text(json.dumps({'task_name': 'task',
            'verifier_result': {'rewards': {'reward': 1}},
            'agent_result': {'n_input_tokens': 10, 'n_output_tokens': 50}}))
        (trial / 'verifier/grade.json').write_text(json.dumps({'submission': 'yes'}))
        session = jsonl(home / 'pi/sessions/s.jsonl', entries)
        summaries.append(latency.summarize(name, 'pi', session.parent, '*.jsonl'))
    board = jsonl(root / 'agents/_harbor/_worker/resources/message_board/board.jsonl',
                  [{'channel_id': 1, 'message': message}])
    expected = latency.derive(summaries, latency.Board(board))['latency_s']
    assert expected > latency.derive(summaries)['latency_s']
    rows = load_paths([root])
    assert rows[0]['latency_s'] == expected


def test_fractional_below_one_and_zero_latency():
    team = [row('t', 'x', 'yes', 1, 5, 0)]
    solo = [row('s1', 'x', 'yes', 1, 10, 2), row('s2', 'x', 'no', 0, 10, 4)]
    result = score(team, solo)
    assert result['axes']['output']['n_B'] == .5
    assert result['vote_n_B'] == .5
    assert result['pass_n_B'] == .5
    assert result['latency']['straggler_latency']['mean'] == 3


def test_missing_correct_answer_and_bad_values():
    team, solo = [row('t', 'x', None, 1, 10, 1)], [row('s', 'x', 'yes', 1, 10, 1)]
    with pytest.raises(ValueError, match='correct trial has no answer'):
        score(team, solo)
    team[0]['answer'] = 'yes'
    for value in (True, -1, float('inf'), float('nan')):
        team[0]['tokens']['output'] = value
        with pytest.raises(ValueError, match='finite non-negative'):
            score(team, solo)


def test_paired_roundoff_and_invalid_inputs():
    result = paired([2 / 3 - 1 / 3, 1 - 2 / 3])
    assert result['se'] == 0
    assert result['p_one_sided'] == .25
    for values, draws in [([1, float('nan')], 1), ([True], 1), ([1], 0), ([1], True)]:
        with pytest.raises(ValueError):
            paired(values, draws=draws)
    assert paired([1, 1 + 1e-10])['se'] > 0


@pytest.mark.parametrize(('answer', 'expected'), [
    (r'-\frac{1}{2}', '-1/2'), (r'-\frac{-1}{2}', '1/2'),
    (r'\frac{ 1 }{ 2 }', '1/2'), ('.5', '1/2'),
    ('1 / 2', '1/2'), (r'\boxed{42}.', '42'), (r'$\boxed{0.5}$.', '1/2'),
    (r'\boxed{1} + \boxed{2}', r'\boxed{1} + \boxed{2}'),
    ('$1$ and $2$', '$1$ and $2$'),
])
def test_math_canonicalization(answer, expected):
    assert canonical(answer) == expected


def test_serial_conflicting_rewards():
    team = [row('team', 'x', '42', 1, 10, 1)]
    solo = [row('solo', 'x', '42', 1, 10, 1)]
    serial = [row('serial', 'x', '$42$', 0, 10, 1)]
    with pytest.raises(ValueError, match='inconsistent'):
        score(team, solo, serial)


def test_serial_zero_matches_text(tmp_path):
    for arm, task in [('team', 'x'), ('solo', 'x'), ('serial', 'other')]:
        path = tmp_path / arm
        path.mkdir()
        (path / 'index.jsonl').write_text(json.dumps(row(arm, task, 'yes', 1, 10, 1)) + '\n')
    args = ['ladder', '--team', str(tmp_path / 'team'), '--solo', str(tmp_path / 'solo'),
            '--serial', str(tmp_path / 'serial')]
    out = CliRunner().invoke(app, args)
    assert out.exit_code == 0, out.output
    assert 'serial: no matched serial tasks' in out.output
    assert '[]' not in out.output
    out = CliRunner().invoke(app, [*args, '--json'])
    assert json.loads(out.output)['serial']['tasks'] == 0


def make_two_agent_bundle(root, *, answers=True):
    bundle = local_bundle(root, [(1, ['a', 'b'], 'drained')], workers={'w0': 0})
    for name in ('a', 'b'):
        trial = bundle / 'agents/_harbor' / name / 'trials' / f'r-{name}-t1'
        doc = {'task_name': 'task', 'verifier_result': {'rewards': {'reward': 1}},
               'agent_result': {'n_input_tokens': 5, 'n_output_tokens': 10}}
        (trial / 'result.json').write_text(json.dumps(doc))
        if answers:
            (trial / 'verifier').mkdir()
            (trial / 'verifier/grade.json').write_text(json.dumps({'submission': 'yes'}))
    return bundle


def test_sweep_selected_attempt_and_invalid_rows(tmp_path):
    root = tmp_path / 'sweep'
    make_two_agent_bundle(root / 'cell')
    row_data = {'status': 'completed', 'selected_attempt': 'cell',
                'attempts': [{'run': 'cell', 'attempt_id': 'cell', 'status': 'completed'}]}
    index = root / 'rows.jsonl'
    index.write_text(json.dumps(row_data))
    assert len(load_paths([root])) == 2
    for doc in [
        '{broken',
        json.dumps({'status': 'pending', 'selected_attempt': None, 'attempts': []}),
        json.dumps({**row_data, 'status': 'running'}),
        json.dumps({**row_data, 'selected_attempt': '../outside',
                    'attempts': [{'run': '../outside', 'attempt_id': 'cell', 'status': 'completed'}]}),
        json.dumps({**row_data, 'selected_attempt': 'missing',
                    'attempts': [{'run': 'missing', 'attempt_id': 'cell', 'status': 'completed'}]}),
    ]:
        index.write_text(doc)
        with pytest.raises(ValueError):
            load_paths([root])


def test_raw_threshold_is_used_for_answer_validation(tmp_path):
    bundle = make_two_agent_bundle(tmp_path, answers=False)
    with pytest.raises(ValueError, match='correct but have no answer'):
        load_paths([bundle])
    rows = load_paths([bundle], threshold=2)
    assert len(rows) == 2
    assert rows[0]['answer'] is None and rows[0]['reward'] == 1


def test_empty_sources_and_unrepresented_agents_are_incomplete(tmp_path):
    folder = tmp_path / 'out'
    job = folder / 'job'
    job.mkdir(parents=True)
    index = folder / 'index.jsonl'
    index.write_text(json.dumps(row('job', 'x', 'yes', 1, 10, 0)) + '\n')
    (job / 'latency.json').write_text(json.dumps({'latency_s': 0, 'board': False,
                                                  'missing_sessions': [], 'skipped': {}}))
    record = job / 'latency.jsonl'
    header = {'format': 'legion-latency/1', 'agent': 'a', 'skipped': 0, 'sources': {}}
    record.write_text(json.dumps(header) + '\n')
    assert load_paths([folder])[0]['latency_s'] is None
    header['sources'] = {'s.jsonl': 1}
    extra = {**header, 'agent': 'unrepresented'}
    record.write_text(json.dumps(header) + '\n' + json.dumps(extra) + '\n')
    assert load_paths([folder])[0]['latency_s'] is None
    (job / 'latency.json').write_text('[]')
    with pytest.raises(ValueError, match='must be an object'):
        load_paths([folder])


def test_removed_agents_suppress_raw_latency(tmp_path):
    bundle = make_two_agent_bundle(tmp_path)
    doc = json.loads((bundle / 'run.json').read_text())
    doc['removed_agents'] = [{'name': 'old'}]
    (bundle / 'run.json').write_text(json.dumps(doc))
    (bundle / 'latency.json').write_text(json.dumps({'latency_s': 1, 'board': True}))
    headers = [{'format': 'legion-latency/1', 'agent': a, 'sources': {'s': 1}} for a in ('a', 'b')]
    (bundle / 'latency.jsonl').write_text('\n'.join(json.dumps(h) for h in headers))
    rows = load_paths([bundle])
    assert all(r['latency_s'] is None and r['_new_prefill'] is None for r in rows)


def test_prebuilt_raw_empty_sources_are_not_latency(tmp_path):
    bundle = make_two_agent_bundle(tmp_path)
    (bundle / 'latency.json').write_text(json.dumps({'latency_s': 0, 'board': True}))
    headers = [{'format': 'legion-latency/1', 'agent': a, 'sources': {}} for a in ('a', 'b')]
    (bundle / 'latency.jsonl').write_text('\n'.join(json.dumps(h) for h in headers))
    rows = load_paths([bundle])
    assert all(r['latency_s'] is None and r['_new_prefill'] is None for r in rows)


def test_single_valid_bundle_with_unrelated_run_json(tmp_path):
    make_two_agent_bundle(tmp_path)
    unrelated = tmp_path / '.legion' / 'viewer' / 'run.json'
    unrelated.parent.mkdir()
    unrelated.write_text('{}')
    assert len(load_paths([tmp_path])) == 2


def test_straggler_cap_reported_only_for_available_latency():
    team = [row('team', 'x', 'yes', 1, 40, 2)]
    solo = [row('solo', 'x', 'yes', 1, 10, 1)]
    result = score(team, solo)
    assert result['latency']['straggler_latency']['capped'] is True
    assert result['per_task'][0]['straggler_capped'] is True
    solo[0]['latency_s'] = None
    result = score(team, solo)
    assert result['latency']['straggler_latency'] is None
    assert result['per_task'][0]['straggler_capped'] is False
