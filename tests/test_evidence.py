import json

import pytest

from legion import evidence, export, latency
from legion.evidence import load_paths
from tests.evidence_helpers import make_two_agent_bundle, row
from tests.test_export import T0, jsonl, pi_entries, pi_session, trial_result, write


def test_non_numeric_runs_do_not_require_an_answer(tmp_path):
    bundle = make_two_agent_bundle(tmp_path, answers=False)
    rows = evidence.load_paths([bundle])
    runs = evidence.runs(rows, 1.0)
    assert len(runs) == 1
    assert all(answer is None for answer, _ in runs[0]['votes'])


def test_summary_groups_arms_and_rerates(tmp_path):
    sources = []
    for arm, output in [('solo', 5), ('team', 10)]:
        bucket = tmp_path / arm
        trial = bucket / 'agent/agent-001/harness/results' / f'{arm}-agent-001-t1'
        trial_result(trial, trial.name)
        session = bucket / 'agent/agent-001/harness/sessions/s.jsonl'
        write(session, json.dumps({'type': 'message', 'timestamp': '2026-11-30T01:00:02.000Z',
                                   'message': {'role': 'assistant', 'usage': {'input': 100, 'output': output},
                                               'content': []}}) + '\n')
        sources.append(export.Source(arm, bucket=bucket, axes={'arm': arm}))
    out = tmp_path / 'out'
    rows = export.export(sources, out, export.Secrets(shell=False), workers=1,
                         prefill_rate=100, decode_rate=10)
    result = json.loads((out / 'summary.json').read_text())
    assert result['format'] == 'legion-summary/1'
    assert result['rates'] == {'prefill_rate': 100, 'decode_rate': 10}
    assert set(result['arms']) == {'solo', 'team'}
    assert all(row['latency_complete'] for row in rows)
    assert result['arms']['solo']['latency_s']['mean'] == 1.5
    assert result['arms']['team']['latency_s']['mean'] == 2
    loaded = evidence.load_paths([out / 'summary.json'])
    rerated = evidence.rerate(loaded, prefill_rate=200, decode_rate=20)
    assert evidence.summarize(rerated, prefill_rate=200, decode_rate=20)['arms']['solo']['latency_s']['mean'] == .75


def test_sweep_axes_are_preserved(tmp_path):
    root = tmp_path / 'sweep'
    make_two_agent_bundle(root / 'cell', answers=False)
    row = {'status': 'completed', 'selected_attempt': 'cell', 'axes': {'arm': 'team'},
           'attempts': [{'run': 'cell', 'attempt_id': 'cell', 'status': 'completed'}]}
    (root / 'rows.jsonl').write_text(json.dumps(row) + '\n')
    runs = evidence.runs(evidence.load_paths([root]), 1.0)
    assert runs[0]['axes']['arm'] == 'team'


def test_results_votes_and_cached_selection(tmp_path):
    import httpx
    import respx
    from typer.testing import CliRunner

    from legion.cli import app
    from legion.selector import select

    sources = []
    for name, reward in [('a', 1), ('b', 0)]:
        bucket = tmp_path / name
        trial = bucket / 'agent/agent-001/harness/results' / f'{name}-agent-001-t1'
        trial_result(trial, trial.name, reward=reward)
        write(trial / 'artifacts/app/answer.txt', name)
        sources.append(export.Source(name, bucket=bucket))
    out = tmp_path / 'out'
    export.export(sources, out, export.Secrets(shell=False), workers=1)
    rows = evidence.load_paths([out], selector_artifacts=[])
    cache = tmp_path / 'selector.jsonl'
    with respx.mock:
        respx.post('http://test/v1/chat/completions').mock(return_value=httpx.Response(200, json={
            'choices': [{'message': {'content': '1'}}],
            'usage': {'prompt_tokens': 10, 'completion_tokens': 2}}))
        select(evidence.runs(rows, 1.0, selection=True), sizes=[2], model='m', url='http://test/v1', cache=cache)
    result = CliRunner().invoke(app, ['results', str(out), '--vote', '2', '--select', '2',
                                       '--selector-cache', str(cache), '--json'])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert set(data['arms']) == {'out', 'out Vote@2', 'out Select@2'}
    assert data['arms']['out Vote@2']['accuracy']['mean'] == .5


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



def test_mixed_arm_comparison_and_axis_grouping(tmp_path):
    from legion import comparison

    rows = []
    for task in ('x', 'y'):
        for arm, latency_s, correct in [('solo', 4, 0), ('team', 2, 1)]:
            rows.append({'job': f'{arm}-{task}', 'task': task, 'trial': 't1', 'agent': 'a',
                         'reward': correct, 'latency_complete': True, 'new_prefill': 10,
                         'latency_s': latency_s, 'tokens': {'output': 8, 'total_input': 2},
                         'axes': {'variant': arm}})
    (tmp_path / 'index.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    result = comparison.compare([tmp_path], group_by='axes.variant', baseline='solo')
    assert set(result['arms']) == {'solo', 'team'}
    assert result['arms']['team']['accuracy']['ci95'] == [1, 1]
    assert result['arms']['team']['latency_s']['ci95'] == [2, 2]
    assert result['pairwise'][0]['accuracy']['delta'] == 1
    assert result['pairwise'][0]['speedup']['mean'] == 2
    assert [r['task'] for r in result['per_task']] == ['x', 'y']
    with pytest.raises(ValueError, match='no .* axis'):
        comparison.compare([tmp_path], group_by='missing')


def test_latest_trial_selected_for_each_agent():
    old = row('job', 'task', 'old', 0, 10, 1)
    current = {**old, 'trial': 't2', 'answer': None, 'reward': 1}
    result = evidence.runs([current, old], 1.0)
    assert result[0]['votes'] == [(None, True)]
