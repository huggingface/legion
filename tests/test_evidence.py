import json

import httpx
import pytest
import respx
from typer.testing import CliRunner

from legion import comparison, evidence, export, latency, stats, tracker
from legion.cli import app
from legion.evidence import load_paths
from legion.models import Inference
from legion.selector import select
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
    sources = []
    for name, reward in [('a', 1), ('b', 0)]:
        bucket = tmp_path / name
        trial = bucket / 'agent/agent-001/harness/results' / f'{name}-agent-001-t1'
        trial_result(trial, trial.name, reward=reward)
        write(trial / 'artifacts/app/answer.txt', name)
        write(trial / 'artifacts/app/proof.md', f'proof {name}')
        sources.append(export.Source(name, bucket=bucket))
    out = tmp_path / 'out'
    export.export(sources, out, export.Secrets(shell=False), workers=1)
    rows = evidence.load_paths([out], selector_artifacts=['/app/proof.md'])
    cache = tmp_path / 'selector.jsonl'
    with respx.mock:
        respx.post('http://test/v1/chat/completions').mock(return_value=httpx.Response(200, json={
            'choices': [{'message': {'content': '1'}}],
            'usage': {'prompt_tokens': 10, 'completion_tokens': 2}}))
        select(evidence.runs(rows, 1.0, selection=True), sizes=[2], model='m', url='http://test/v1', cache=cache, seed=7)
    result = CliRunner().invoke(app, ['results', str(out), '--vote', '2', '--select', '2',
                                       '--selector-cache', str(cache), '--selector-seed', '7',
                                       '--selector-artifact', '/app/proof.md', '--json'])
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
    with board.open('a') as f:
        f.write('bad json\n')
    rows = load_paths([root])
    assert all(r['latency_s'] is None and r['new_prefill'] is None for r in rows)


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


def test_paired_speedup_is_ratio_of_means_and_cli_exposes_sample_sizes(tmp_path):
    rows = []
    for task, baseline, arm, reward in [('x', 10, 1, 1), ('y', 1, 20, None)]:
        for name, seconds in [('baseline', baseline), ('other', arm)]:
            rows.append({'job': f'{name}-{task}', 'task': task, 'agent': 'a', 'trial': 't1',
                         'mode': 'parallel', 'planned_agents': 1, 'latency_complete': True,
                         'new_prefill': 0, 'agent_latency_s': seconds, 'worker_latency_complete': True,
                         'reward': reward, 'axes': {'arm': name}})
    # A completed null selection counts as an accuracy failure and retains latency.
    rows = [{**r, 'reward': 1, 'selector_configured': True, 'selector_called': True, 'latency_s': r['agent_latency_s'],
             'selection': {'agent': 'a', 'trial': 't1'} if r['reward'] else None} for r in rows]
    (tmp_path / 'index.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    data = comparison.compare([tmp_path], baseline='baseline Select@1')
    pair = next(p for p in data['pairwise']
                if p['baseline'] == 'baseline Select@1' and p['arm'] == 'other Select@1')
    assert pair['speedup'] == {'mean': 11 / 21, 'median': 5.025, 'ci95': [0.05, 10], 'tasks': 2}
    assert pair['accuracy']['tasks'] == 2 and pair['latency']['tasks'] == 2
    assert data['arms']['other Select@1']['unscored'] == 1
    result = CliRunner().invoke(app, ['results', str(tmp_path), '--baseline', 'baseline Select@1'])
    assert result.exit_code == 0, result.output
    assert 'other Select@1 vs baseline Select@1: speedup 0.52×' in result.output
    assert '(accuracy 2, latency 2, speedup 2)' in result.output


def test_speedup_keeps_zero_denominator_tasks_in_the_pair():
    assert stats.speedup([(3, 0), (1, 2)]) == {'mean': 2, 'median': .5, 'ci95': None, 'tasks': 2}
    assert stats.speedup([(0, 0)]) == {'mean': None, 'median': None, 'ci95': None, 'tasks': 1}


@pytest.mark.parametrize('draws', [0, -1, True, 1.5])
def test_speedup_rejects_invalid_draws(draws):
    with pytest.raises(ValueError, match='positive integer'):
        stats.speedup([(1, 2)], draws=draws)


@pytest.mark.parametrize('latency_s', [-1, float('nan'), float('inf'), '5', True])
def test_speedup_rejects_invalid_latencies(latency_s):
    with pytest.raises(ValueError, match='finite non-negative'):
        stats.speedup([(1, latency_s)])


@pytest.mark.parametrize('reward,worker_latency,expected', [(1, False, 30), (None, True, None)])
def test_vote_keeps_graded_tokens_without_clocks_but_rejects_ungraded_cohorts(reward, worker_latency, expected):
    rows = [{'job': 'parallel', 'agent': 'a', 'trial': 't1', 'task': 'x', 'mode': 'parallel',
             'planned_agents': 2, 'answer': '1', 'reward': 1, 'worker_latency_complete': worker_latency,
             'agent_latency_s': 10 if worker_latency else None, 'tokens': {'output': 30, 'total_input': 5}}]
    rows.append({**rows[0], 'agent': 'b', 'reward': reward})
    metrics = evidence.summarize(rows)['per_task'][0]['arms']['Vote@2']
    assert metrics['latency_s'] is None
    assert metrics['output_tokens'] == expected
    assert metrics['total_tokens'] == (35 if expected else None)


@pytest.mark.parametrize('race', [False, True])
def test_multi_task_parallel_withholds_job_costs(race):
    rows = [{'job': 'parallel', 'agent': agent, 'trial': 't1', 'task': task, 'mode': 'parallel',
             'planned_agents': None, 'reward': 1, 'answer': '1', 'stop_on_success': race,
             'agent_latency_s': 2, 'worker_latency_complete': True, 'latency_s': 4, 'latency_complete': True,
             'selector_configured': not race, 'selection': {'agent': agent, 'trial': 't1'},
             'selector_output_tokens': 3, 'selector_input_tokens': 2, 'tokens': {'output': 30, 'total_input': 10}}
            for agent, task in [('a', 'x'), ('b', 'y')]]
    summary = evidence.summarize(rows)
    for task in summary['per_task']:
        arms = task['arms']
        assert set(arms) == ({'Pass@1'} if race else {'Pass@1', 'S1', 'Vote@1', 'Select@1'})
        for values in arms.values():
            assert values['accuracy'] == 1
            assert values['output_tokens'] is None and values['total_tokens'] is None
            assert values['latency_s'] == (2 if race else None)


@pytest.mark.parametrize('zero_run', [False, True])
def test_index_only_drops_zero_clocks_with_positive_output(tmp_path, zero_run):
    rows = [{'job': 'parallel', 'agent': name, 'trial': 't1', 'task': 'x', 'mode': 'parallel',
             'planned_agents': 2, 'reward': 1, 'worker_latency_complete': True, 'latency_complete': True,
             'agent_latency_s': 0, 'latency_s': 0 if zero_run else 5, 'new_prefill': 1,
             'agent_tokens': {} if zero_run else {'output': 2}, 'tokens': {'output': 4, 'total_input': 5}}
            for name in ('a', 'b')]
    index = tmp_path / 'index.jsonl'
    index.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    loaded = evidence.load_paths([index])
    assert all(r['agent_latency_s'] is None and not r['agent_latency_complete']
               and not r['worker_latency_complete'] for r in loaded)
    assert comparison.compare([index])['arms']['Pass@2']['latency_s']['mean'] is None


def test_spawned_team_requires_board_when_only_the_lead_has_a_trial(tmp_path):
    job = tmp_path / 'team'
    job.mkdir()
    index = tmp_path / 'index.jsonl'
    row = {'job': 'team', 'agent': 'lead', 'trial': 't1', 'task': 'x', 'mode': 'team',
           'reward': 1, 'stop_on_success': True, 'agent_latency_s': 2,
           'latency_s': 2, 'new_prefill': 0, 'agent_latency_complete': True, 'worker_latency_complete': False}
    index.write_text(json.dumps(row) + '\n')
    streams = [[{'format': latency.FORMAT, 'agent': name, 'parent': parent, 'sources': {'s': 1}},
                {'type': 'call', 'ts': 1, 'new': 0, 'out': 100}]
               for name, parent in [('lead', None), ('helper', 'lead')]]
    (job / 'latency.jsonl').write_text(''.join(latency.dumps(s) for s in streams))
    (job / 'latency.json').write_text(json.dumps({**latency.derive(streams), 'board': False}))
    loaded, = evidence.load_paths([index])
    assert not loaded['agent_latency_complete'] and loaded['agent_latency_s'] is None
    rerated, = evidence.rerate([{**row, '_source': str(index)}], prefill_rate=100, decode_rate=10)
    assert not rerated['agent_latency_complete'] and rerated['agent_latency_s'] is None


def test_partial_raw_race_cost_counts_untrialed_peers_with_sessions(tmp_path):
    bundle = make_two_agent_bundle(tmp_path, answers=False)
    doc = json.loads((bundle / 'run.json').read_text())
    doc['spec'].update(mode='team', stop_on_success=True)
    doc['stop_reason'] = 'success'
    (bundle / 'run.json').write_text(json.dumps(doc))
    (bundle / 'agents/_harbor/b/trials/r-b-t1/result.json').unlink()
    streams = [[{'format': latency.FORMAT, 'agent': name, 'sources': {'s': 1}},
                {'type': 'call', 'ts': 1, 'new': 0, 'out': 10}] for name in ('a', 'b')]
    (bundle / 'latency.jsonl').write_text(''.join(latency.dumps(s) for s in streams))
    (bundle / 'latency.json').write_text(json.dumps({**latency.derive(streams), 'board': True}))
    winner, = evidence.load_paths([bundle])
    assert winner['agent_tokens']['output'] == 10 and winner['tokens'] is None


def test_index_without_summary_preserves_recorded_rates_and_rejects_invalid_metadata(tmp_path):
    bucket = tmp_path / 'bucket'
    trial_result(bucket / 'agent/a/harness/results/t1', 't1')
    write(bucket / 'agent/a/harness/sessions/s.jsonl', pi_session('safe'))
    out = tmp_path / 'out'
    export.export([export.Source('runs', bucket=bucket)], out, export.Secrets(shell=False),
                  prefill_rate=120, decode_rate=10)
    (out / 'summary.json').unlink()
    (out / 'runs').rename(tmp_path / 'job')  # a tracked leaf's layout, with a job named `runs`
    (out / 'runs').mkdir()
    (tmp_path / 'job').rename(out / 'runs/runs')
    assert comparison.compare([out])['rates'] == {'prefill_rate': 120, 'decode_rate': 10}
    assert comparison.compare([out], decode_rate=20)['rates'] == {'prefill_rate': 120, 'decode_rate': 20}
    meta = out / 'runs/runs/latency.json'
    meta.write_text(json.dumps({**json.loads(meta.read_text()), 'decode_rate': 0}))
    with pytest.raises(ValueError, match='finite and positive'):
        comparison.compare([out])


def test_a_tracked_leaf_with_a_job_named_result_json_reads_it_under_runs(tmp_path):
    """A leaf's runs/result.json/ is a job folder, not the result file of a job named `runs`."""
    bucket = tmp_path / 'bucket'
    trial_result(bucket / 'agent/a/harness/results/t1', 't1')
    write(bucket / 'agent/a/harness/sessions/s.jsonl', pi_session('safe'))
    out = tmp_path / 'out'
    export.export([export.Source('result.json', bucket=bucket)], out, export.Secrets(shell=False),
                  prefill_rate=120, decode_rate=10)
    (out / 'summary.json').unlink()
    (out / 'runs').mkdir()
    (out / 'result.json').rename(out / 'runs/result.json')  # a tracked leaf's layout
    assert comparison.compare([out], decode_rate=20)['rates'] == {'prefill_rate': 120, 'decode_rate': 20}


def test_an_export_with_a_job_named_runs_reads_each_job_beside_its_index(tmp_path):
    """A job named `runs` whose Trial is named like another job (runs/t1 beside t1/): t1's
    latency records are its own folder's, not that Trial's."""
    sources = []
    for job, trial in (('runs', 't1'), ('t1', 't2')):
        bucket = tmp_path / job / 'bucket'
        trial_result(bucket / 'agent/a/harness/results' / trial, trial)
        write(bucket / 'agent/a/harness/sessions/s.jsonl', pi_session('safe'))
        sources.append(export.Source(job, bucket=bucket))
    out = tmp_path / 'out'
    export.export(sources, out, export.Secrets(shell=False), prefill_rate=120, decode_rate=10)
    (out / 'summary.json').unlink()
    assert (out / 'runs/t1').is_dir() and (out / 't1/latency.json').is_file()
    assert comparison.compare([out], decode_rate=20)['rates'] == {'prefill_rate': 120, 'decode_rate': 20}


@pytest.mark.parametrize('mode', [None, 'parallel'])
def test_raw_replay_checks_rates_and_ignores_symlinked_metadata(tmp_path, mode):
    bundle = make_two_agent_bundle(tmp_path, answers=False)
    doc = json.loads((bundle / 'run.json').read_text())
    doc['spec']['mode'] = mode
    (bundle / 'run.json').write_text(json.dumps(doc))
    streams = [[{'format': latency.FORMAT, 'agent': name, 'sources': {'s': 1}},
                {'type': 'call', 'ts': 2, 'new': 5, 'out': 10}] for name in ('a', 'b')]
    meta = latency.derive(streams, prefill_rate=100, decode_rate=10) | {'board': True}
    (bundle / 'latency.jsonl').write_text(''.join(latency.dumps(st) for st in streams))
    metadata = bundle / 'latency.json'
    metadata.write_text(json.dumps(meta))
    first = comparison.compare([bundle])
    assert first['rates'] == {'prefill_rate': 100, 'decode_rate': 10}
    metadata.write_text(json.dumps({**meta, 'prefill_rate': -1}))
    with pytest.raises(ValueError, match='finite and positive'):
        comparison.compare([bundle])
    if mode is None:
        outside = tmp_path / 'latency.json'
        metadata.rename(outside)
        metadata.symlink_to(outside)
        assert all(r['latency_s'] is None for r in evidence.load_paths([bundle]))


def test_latest_trial_selected_for_each_agent():
    old = row('job', 'task', 'old', 0, 10, 1)
    current = {**old, 'trial': 't2', 'answer': None, 'reward': 1}
    result = evidence.runs([current, old], 1.0)
    assert result[0]['votes'] == [(None, True)]


def test_reward_summary_weights_runs_and_tasks_equally():
    first = row('one', 'x', None, 0.0, 10, 1)
    rows = [first, {**first, 'agent': 'b', 'reward': .35},
            {**first, 'trial': 't2', 'reward': .85},
            row('two', 'x', None, 1.0, 10, 1),
            row('three', 'y', None, 1.25, 10, 1),
            row('four', 'z', None, -.5, 10, 1)]
    data = evidence.summarize(rows, metric='reward')
    # Task x is the mean of two run scores (0.6 and 1.0), regardless of team size.
    assert data['metric'] == 'reward'
    assert [task['arms']['default']['reward'] for task in data['per_task']] == pytest.approx([.8, 1.25, -.5])
    assert data['arms']['default']['reward']['mean'] == pytest.approx((.8 + 1.25 - .5) / 3)
    assert data['arms']['default']['reward']['ci95'] == pytest.approx([-.5, 1.25])
    assert data['arms']['default']['reward']['tasks'] == 3


@pytest.mark.parametrize('reward', [None, float('nan'), float('inf'), float('-inf'), True, False])
def test_reward_summary_requires_finite_numeric_rewards(reward):
    first = row('team', 'x', None, .35, 10, 1)
    other = {**first, 'agent': 'b'}
    data = evidence.summarize([first, other, {**other, 'trial': 't2', 'reward': reward}], metric='reward')
    assert data['per_task'][0]['arms']['default']['reward'] is None
    assert data['arms']['default']['reward'] == {'mean': None, 'ci95': None, 'tasks': 0}


def test_comparison_validates_metric_and_binary_options(tmp_path):
    with pytest.raises(ValueError, match='unknown metric'):
        evidence.summarize([], metric='REWARD')
    with pytest.raises(ValueError, match='unknown metric'):
        comparison.compare([tmp_path], metric='score')
    with pytest.raises(ValueError, match='--metric reward is incompatible with --vote'):
        comparison.compare([tmp_path], metric='reward', vote=[2])
    with pytest.raises(ValueError, match='--select requires --selector-cache or --selector-spec'):
        comparison.compare([tmp_path], metric='reward', select=[2])


@pytest.mark.parametrize('bad', ['running', 'missing_task', 'failed'])
@pytest.mark.parametrize('metric', ['accuracy', 'reward'])
def test_incomplete_jobs_do_not_contribute_metrics(bad, metric):
    first = {'job': 'one', 'task': 'x', 'agent': 'a', 'trial': 't1', 'reward': 1,
             'tokens': {'output': 20, 'total_input': 10}, 'latency_s': 4, 'latency_complete': True}
    second = {**first, 'agent': 'b'}
    if bad == 'running':
        first['status'] = 'running'
    elif bad == 'missing_task':
        second['task'] = None
    else:
        second['agent_outcome'] = 'harness_error'
    data = evidence.summarize([first, second], metric=metric)
    arm = data['arms']['default']
    assert arm[metric]['mean'] is None
    assert arm[metric]['tasks'] == 0
    assert arm['latency_s']['tasks'] == 0
    assert arm['tokens']['output_mean'] is None


def test_reward_scores_the_controllers_team_choice_by_its_reward():
    """A team's recorded selection scores the chosen Trial's continuous reward under
    `--metric reward`, at the same clock and tokens as its accuracy, and a leaf records it."""
    base = {'job': 'team', 'task': 'x', 'trial': 't1', 'mode': 'team', 'planned_agents': 2,
            'selector_configured': True, 'selector_called': True, 'selection': {'agent': 'b', 'trial': 't1'},
            'selector_output_tokens': 3, 'selector_input_tokens': 5, 'tokens': {'output': 20, 'total_input': 10},
            'latency_s': 9, 'latency_complete': True, 'worker_latency_complete': True, 'agent_latency_complete': True}
    rows = [{**base, 'agent': 'a', 'reward': .25, 'agent_latency_s': 4},
            {**base, 'agent': 'b', 'reward': .75, 'agent_latency_s': 6}]
    reward = evidence.summarize(rows, metric='reward')
    assert reward['per_task'][0]['arms'] == {
        'Team@2': {'reward': .5, 'latency_s': 6, 'output_tokens': 20, 'total_tokens': 30},
        'Select(Team@2)': {'reward': .75, 'latency_s': 9, 'output_tokens': 23, 'total_tokens': 38}}
    assert reward['arms']['Select(Team@2)']['kind'] == 'select'
    accuracy = evidence.summarize(rows)['per_task'][0]['arms']['Select(Team@2)']
    assert accuracy == {'accuracy': 0.0, 'latency_s': 9, 'output_tokens': 23, 'total_tokens': 38}
    _, metrics, *_ = tracker.scores(rows, 'Team@2')
    recorded = {(m['reducer'], m['name']): m['value'] for m in metrics}
    assert recorded[('Select(Team@2)', 'reward')] == .75 and recorded[('Select(Team@2)', 'accuracy')] == 0
    assert recorded[('Select(Team@2)', 'latency_s')] == 9


@pytest.mark.parametrize('mode,arm,latency_s', [('parallel', 'Parallel@2', 10), ('team', 'Team@2', 12)])
def test_reward_race_needs_full_grades_and_uses_full_cohort_latency(mode, arm, latency_s):
    winner = {'job': 'race', 'agent': 'a', 'trial': 't1', 'task': 'maze', 'reward': 1,
              'mode': mode, 'stop_on_success': True, 'planned_agents': 2, 'agent_latency_s': 2,
              'agent_latency_complete': True, 'worker_latency_complete': True,
              'latency_s': 12, 'latency_complete': True, 'tokens': {'output': 20, 'total_input': 10}}
    peer = {**winner, 'agent': 'b', 'reward': .5, 'agent_latency_s': 10}
    summary = evidence.summarize([winner, peer], metric='reward')
    assert set(summary['arms']) == {arm}  # a race censors its peers: no S1 or Select@k
    assert summary['per_task'][0]['arms'][arm] == {
        'reward': .75, 'latency_s': latency_s, 'output_tokens': 20, 'total_tokens': 30}
    partial = evidence.summarize([winner, {**peer, 'reward': None, 'exception_type': 'CancelledError'}],
                                 metric='reward')
    assert all(value is None for value in partial['per_task'][0]['arms'][arm].values())


@pytest.mark.parametrize('mode,arm', [('parallel', 'Pass@2'), ('team', 'Team@2')])
@pytest.mark.parametrize('run,peer,accuracy,cost', [
    pytest.param({'status': 'infrastructure_failure'}, {}, None, False, id='failed-sweep'),
    pytest.param({'status': 'infrastructure_failure'}, None, None, False, id='failed-partial-sweep'),
    pytest.param({'run_outcome': 'preempted'}, {}, None, False, id='preempted'),
    pytest.param({'run_outcome': 'worker_replaced'}, None, None, False, id='replaced'),
    pytest.param({'run_outcome': 'worker_lost'}, None, None, False, id='lost'),
    pytest.param({'run_outcome': 'timeout'}, {}, None, False, id='timed-out-run'),
    pytest.param({}, {'reward': None, 'exception_type': 'AgentTimeoutError'}, None, False, id='timed-out-peer'),
    pytest.param({}, {'agent_outcome': 'worker_lost'}, None, False, id='lost-peer'),
    pytest.param({'status': 'completed', 'run_outcome': 'unknown'}, None, 1, True, id='verified-short-sweep'),
    pytest.param({'run_outcome': 'harness_error'}, {
        'reward': None, 'exception_type': 'CancelledError', 'agent_outcome': 'harness_error',
    }, 1, True, id='standalone-cancelled-peer'),
])
def test_first_success_requires_clean_run(mode, arm, run, peer, accuracy, cost):
    winner = {'job': 'race', 'task': 'maze', 'agent': 'a', 'trial': 't1', 'reward': 1,
              'mode': mode, 'planned_agents': 2, 'stop_on_success': True,
              'latency_complete': True, 'worker_latency_complete': True, 'latency_s': 4,
              'agent_latency_s': 3, 'tokens': {'output': 20, 'total_input': 10}, **run}
    rows = [winner]
    if peer is not None:
        rows.append({**winner, 'agent': 'b', 'reward': 0, 'agent_latency_s': 4, **peer})
    assert evidence.summarize(rows)['per_task'][0]['arms'][arm] == {
        'accuracy': accuracy, 'latency_s': 3 if cost else None,
        'output_tokens': 20 if cost else None, 'total_tokens': 30 if cost else None,
    }


def test_rerate_archived_independent_final_round(tmp_path):
    job = tmp_path / 'job'
    job.mkdir()
    index = tmp_path / 'index.jsonl'
    streams = []
    for name, before, after in [('a', 3, 4), ('b', 8, 20)]:
        streams.append([
            {'format': latency.FORMAT, 'agent': name, 'sources': {'s': 1}},
            {'type': 'call', 'ts': 1, 'new': 0, 'out': before},
            {'type': 'prompt', 'ts': 2, 'final': {'id': 'round', 'reason': 'max_rounds', 'agents': ['a', 'b']}},
            {'type': 'call', 'ts': 3, 'new': 0, 'out': after},
        ])
    selector = [{'format': latency.FORMAT, 'agent': latency.SELECTOR, 'sources': {'s': 1}, 'after': ['a', 'b']},
                {'type': 'call', 'ts': 4, 'new': 0, 'out': 2}]
    streams.append(selector)
    old = latency.derive(streams, decode_rate=1)
    assert old['agents']['a'] == 12
    (job / 'latency.json').write_text(json.dumps({**old, 'board': False, 'independent': True}))
    (job / 'latency.jsonl').write_text(''.join(latency.dumps(s) for s in streams))
    rows = [{**row('job', 'task', 'yes', 1, 35, 30), 'agent': name, 'trial': f't-{name}',
             'mode': 'parallel', 'planned_agents': 2, 'latency_complete': True,
             'worker_latency_complete': True, 'agent_latency_s': old['agents'][name]}
            for name in ('a', 'b')]
    index.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    loaded = evidence.load_paths([index])
    rerated = evidence.rerate(loaded, prefill_rate=100, decode_rate=1)
    assert {r['agent']: r['agent_latency_s'] for r in rerated} == {'a': 7, 'b': 28}
    assert all(r['latency_s'] == 30 for r in rerated)
    assert evidence.summarize(rerated, prefill_rate=100, decode_rate=1)['arms']['S1']['latency_s']['mean'] == 17.5


def test_rerate_spawned_helper_and_reject_unsafe_or_corrupt_files(tmp_path):
    root = tmp_path / 'out'
    job = root / 'job'
    job.mkdir(parents=True)
    index = root / 'index.jsonl'
    index.write_text('')
    rows = [{'_source': str(index), 'job': 'job', 'agent': a, 'trial': f't-{a}', 'latency_complete': True}
            for a in ('a', 'b')]
    lines = []
    for agent, parent in [('a', None), ('b', None), ('child', 'a')]:
        lines += [{'format': latency.FORMAT, 'agent': agent, 'parent': parent, 'sources': {'s': 1}},
                  {'type': 'call', 'ts': 1, 'new': 100, 'out': 10}]
    (job / 'latency.json').write_text(json.dumps({'latency_s': 2, 'board': True}))
    (job / 'latency.jsonl').write_text(''.join(json.dumps(line) + '\n' for line in lines))
    board = job / 't-a/artifacts/legion/board.jsonl'
    write(board, '')
    rerated = evidence.rerate(rows, prefill_rate=100, decode_rate=10)
    assert all(r['latency_s'] == 2 for r in rerated)
    board.write_text('not json\n')
    with pytest.raises(ValueError, match='board evidence is malformed'):
        evidence.rerate(rows, prefill_rate=100, decode_rate=10)
    board.unlink()
    outside = tmp_path / 'outside'
    outside.write_text('')
    board.symlink_to(outside)
    with pytest.raises(ValueError, match='board evidence is missing'):
        evidence.rerate(rows, prefill_rate=100, decode_rate=10)
    board.unlink()
    write(board, '')
    (job / 'latency.json').write_text('[]')
    with pytest.raises(ValueError, match='metadata must be an object'):
        evidence.rerate(rows, prefill_rate=100, decode_rate=10)
    (job / 'latency.json').unlink()
    (job / 'latency.json').symlink_to(outside)
    with pytest.raises(ValueError, match='evidence is missing'):
        evidence.rerate(rows, prefill_rate=100, decode_rate=10)


def test_export_summary_is_atomic_on_failure(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError('summary failed')
    monkeypatch.setattr(evidence, 'summarize', fail)
    out = tmp_path / 'out'
    with pytest.raises(ValueError, match='summary failed'):
        export.export([export.Source('empty')], out, export.Secrets(shell=False))
    assert not (out / 'index.jsonl').exists()
    assert not (out / 'summary.json').exists()


def test_export_and_rerate_trialless_spawned_helper(tmp_path):
    bucket = tmp_path / 'bucket'
    trial = bucket / 'agent/a/harness/results/t1'
    trial_result(trial, 't1')
    write(bucket / 'agent/a/harness/sessions/s.jsonl', pi_session('safe'))
    write(bucket / 'agent/child/harness/sessions/s.jsonl', pi_session('safe'))
    write(bucket / 'agent/child/sessions/child.jsonl', json.dumps({
        'type': 'custom', 'customType': 'session_started',
        'timestamp': '2026-11-30T01:00:00.000Z', 'data': {'parent': 'a'}}) + '\n')
    write(bucket / '_workers/w0/resources/message_board/board.jsonl', '')
    out = tmp_path / 'out'
    rows = export.export([export.Source('run', bucket=bucket)], out, export.Secrets(shell=False))
    assert rows[0]['latency_complete'] is True
    loaded = evidence.load_paths([out])
    assert evidence.rerate(loaded, prefill_rate=100, decode_rate=10)[0]['latency_complete'] is True


def test_no_phantom_vote_arms_and_stable_sampling(tmp_path):
    rows = []
    for i in range(16):
        rows.append({'job': f'j{i:02}', 'run': f'j{i:02}', 'agent': 'a', 'trial': 't', 'task': 'x',
                     'answer': 'yes' if i < 8 else 'no', 'reward': int(i < 8),
                     'latency_complete': True, 'new_prefill': 10, 'latency_s': 1})
    index = tmp_path / 'index.jsonl'
    index.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    first = comparison.compare([tmp_path], vote=[8, 20])
    assert set(first['arms']) == {tmp_path.name, f'{tmp_path.name} Vote@8'}
    index.write_text(''.join(json.dumps(r) + '\n' for r in reversed(rows)))
    second = comparison.compare([tmp_path], vote=[8])
    assert first['arms'][f'{tmp_path.name} Vote@8']['accuracy'] == second['arms'][f'{tmp_path.name} Vote@8']['accuracy']
    with pytest.raises(ValueError, match='no eligible solo runs'):
        comparison.compare([tmp_path], vote=[20])
    team = [{**rows[0], 'job': 'team', 'agent': agent} for agent in ('a', 'b')]
    index.write_text(''.join(json.dumps(r) + '\n' for r in team))
    with pytest.raises(ValueError, match='no eligible solo runs'):
        comparison.compare([tmp_path], vote=[2])


def test_export_summary_scrub_check_removes_index(tmp_path, monkeypatch):
    secrets = export.Secrets(shell=False)
    original = type(secrets.scrubber).found
    def found(scrubber, path):
        return path.name == 'summary.json' or original(scrubber, path)
    monkeypatch.setattr(type(secrets.scrubber), 'found', found)
    out = tmp_path / 'out'
    with pytest.raises(ValueError, match='secrets remain'):
        export.export([export.Source('empty')], out, secrets)
    assert not (out / 'index.jsonl').exists()
    assert not (out / 'summary.json').exists()


def test_empty_job_with_sessions_is_not_latency_complete(tmp_path):
    bucket = tmp_path / 'bucket'
    write(bucket / 'agent/a/harness/sessions/s.jsonl', pi_session('safe'))
    out = tmp_path / 'out'
    rows = export.export([export.Source('run', bucket=bucket)], out, export.Secrets(shell=False))
    assert rows[0]['trial'] is None
    assert rows[0]['latency_complete'] is False
    assert rows[0]['new_prefill'] is None


def test_rerate_rejects_symlinked_job_folder(tmp_path):
    root = tmp_path / 'out'
    root.mkdir()
    index = root / 'index.jsonl'
    index.write_text('')
    outside = tmp_path / 'outside'
    outside.mkdir()
    (root / 'job').symlink_to(outside, target_is_directory=True)
    rows = [{'_source': str(index), 'job': 'job', 'agent': 'a', 'trial': 't', 'latency_complete': True}]
    with pytest.raises(ValueError, match='evidence is missing'):
        evidence.rerate(rows, prefill_rate=100, decode_rate=10)


def test_team_only_selection_has_no_eligible_arm(tmp_path):
    rows = [{**row('team', 'x', name, 1, 10, 1), 'agent': name,
             'latency_complete': False, 'new_prefill': None} for name in ('a', 'b')]
    (tmp_path / 'index.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    with pytest.raises(ValueError, match='no eligible solo runs'):
        comparison.compare([tmp_path], select=[2], selector_cache=tmp_path / 'missing')


def test_trialless_unparented_agent_is_incomplete_in_export_and_rerate(tmp_path):
    bucket = tmp_path / 'bucket'
    trial_result(bucket / 'agent/a/harness/results/t1', 't1')
    write(bucket / 'agent/a/harness/sessions/s.jsonl', pi_session('safe'))
    write(bucket / 'agent/orphan/harness/sessions/s.jsonl', pi_session('safe'))
    write(bucket / '_workers/w0/resources/message_board/board.jsonl', '')
    out = tmp_path / 'out'
    rows = export.export([export.Source('run', bucket=bucket)], out, export.Secrets(shell=False))
    assert rows[0]['latency_complete'] is False
    assert rows[0]['new_prefill'] is None
    loaded = evidence.load_paths([out])
    rerated = evidence.rerate(loaded, prefill_rate=100, decode_rate=10)
    assert rerated[0]['latency_complete'] is False
    assert rerated[0]['latency_s'] is None


@respx.mock
def test_vote_is_invariant_to_selector_seed(tmp_path):
    rows = [{'job': f'j{i:02}', 'run': f'j{i:02}', 'agent': 'a', 'trial': 't', 'task': 'x',
             'answer': 'yes' if i < 8 else 'no', 'reward': int(i < 8),
             'tokens': {'output': 5, 'total_input': 10},
             'latency_complete': False, 'new_prefill': None} for i in range(16)]
    index = tmp_path / 'index.jsonl'
    index.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    spec = tmp_path / 'selector.yaml'
    spec.write_text('''name: run
compute: slurm
bucket_id: example/sweep
task:
  repo: example/tasks
  selector: sample
  revision: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
model: test-model
inference:
  urls: [http://test/v1]
''')
    route = respx.post('http://test/v1/chat/completions').respond(200, json={
        'choices': [{'message': {'content': '1'}}],
        'usage': {'prompt_tokens': 10, 'completion_tokens': 2}})
    results = []
    for seed in (1, 7):
        result = CliRunner().invoke(app, ['results', str(index), '--vote', '8', '--select', '8',
                                         '--selector-spec', str(spec), '--selector-draws', '1',
                                         '--selector-seed', str(seed), '--json'])
        assert result.exit_code == 0, result.output
        results.append(json.loads(result.output)['arms'][f'{tmp_path.name} Vote@8']['accuracy'])
    assert results[0] == results[1]
    assert route.call_count == 2


@pytest.mark.parametrize('mode,arm', [('team', 'Select(Team@2)'), ('parallel', 'Select@2')])
def test_selection_denominators_expose_completed_nulls_and_fallbacks(mode, arm):
    rows = []
    for task, selection in [('null', None), ('fallback', {'agent': 'a', 'trial': 't1',
                                                       'fallback': 'first_candidate'}),
                            ('picked', {'agent': 'a', 'trial': 't1'})]:
        for agent in ('a', 'b'):
            rows.append({'job': task, 'task': task, 'agent': agent, 'trial': 't1',
                         'mode': mode, 'planned_agents': 2, 'reward': 1,
                         'selector_configured': True, 'selector_called': True,
                         'selection': selection, 'latency_complete': True, 'latency_s': 2,
                         'worker_latency_complete': True, 'agent_latency_s': 1,
                         'tokens': {'output': 10, 'total_input': 20},
                         'selector_input_tokens': 5, 'selector_output_tokens': 3})
    summary = evidence.summarize(rows)['arms'][arm]
    assert summary['accuracy']['tasks'] == summary['latency_s']['tasks'] == 3
    assert summary['accuracy']['mean'] == pytest.approx(2 / 3)
    assert summary['unscored'] == 1 and summary['fallback'] == 1
    incomplete = [{**r, 'agent_outcome': 'harness_error'} for r in rows]
    summary = evidence.summarize(incomplete)['arms'][arm]
    assert summary['accuracy']['tasks'] == 0
    assert summary['unscored'] == summary['fallback'] == 0


def _selection_rows(task, selection, *, called=True, job=None):
    return [{'job': job or task, 'task': task, 'agent': agent, 'trial': 't1',
             'mode': 'team', 'planned_agents': 2, 'reward': 1,
             'selector_configured': True, 'selector_called': called, 'selection': selection,
             'worker_latency_complete': True, 'agent_latency_s': 1,
             'latency_complete': called, 'latency_s': 2,
             'tokens': {'output': 10, 'total_input': 20},
             'selector_input_tokens': 5, 'selector_output_tokens': 3}
            for agent in ('a', 'b')]


@pytest.mark.parametrize('metric', ['accuracy', 'reward'])
def test_selection_accounting_distinguishes_missing_unmatched_and_null(metric):
    rows = (_selection_rows('null', None) + _selection_rows('missing', None, called=False)
            + _selection_rows('unmatched', {'agent': 'a', 'trial': 'old'})
            + _selection_rows('fallback', {'agent': 'a', 'trial': 't1', 'fallback': 'first_candidate'})
            + _selection_rows('picked', {'agent': 'a', 'trial': 't1'}))
    arm = evidence.summarize(rows, metric=metric)['arms']['Select(Team@2)']
    assert arm['unscored'] == 1 and arm['fallback'] == 1 and arm['selector_missing'] == 1
    assert arm[metric]['tasks'] == (3 if metric == 'accuracy' else 2)
    assert arm[metric]['mean'] == pytest.approx(2 / 3 if metric == 'accuracy' else 1)


@pytest.mark.parametrize('metric', ['accuracy', 'reward'])
def test_selection_counts_exclude_tasks_with_incomplete_repeats(metric):
    fallback = {'agent': 'a', 'trial': 't1', 'fallback': 'first_candidate'}
    rows = []
    for name, selection, called in [('null', None, True), ('fallback', fallback, True),
                                     ('missing', None, False)]:
        rows += _selection_rows(name, selection, called=called)
        partial = _selection_rows(name, selection, called=called, job=name + '-partial')
        partial[1]['agent_outcome'] = 'harness_error'
        rows += partial
    rows += _selection_rows('picked', {'agent': 'a', 'trial': 't1'})
    arm = evidence.summarize(rows, metric=metric)['arms']['Select(Team@2)']
    assert arm[metric]['tasks'] == 1
    assert arm['unscored'] == arm['fallback'] == arm['selector_missing'] == 0


@pytest.mark.parametrize('missing_counter', ['unscored', 'selector_missing'])
def test_legacy_select_summary_recomputed_or_warns_without_index(tmp_path, missing_counter):
    rows = _selection_rows('null', None)
    (tmp_path / 'index.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    old = evidence.summarize(rows)
    arm = old['arms']['Select(Team@2)']
    del arm[missing_counter]
    arm['accuracy']['mean'] = None
    arm['accuracy']['tasks'] = 0
    (tmp_path / 'summary.json').write_text(json.dumps(old))
    current = comparison.compare([tmp_path])['arms']['Select(Team@2)']
    assert current['unscored'] == 1 and current['accuracy']['tasks'] == 1
    (tmp_path / 'index.jsonl').unlink()
    with pytest.warns(UserWarning, match='legacy Select summary.*index.jsonl is absent'):
        comparison.compare([tmp_path])


@respx.mock
def test_select_teams_replays_missing_selector_but_preserves_recorded_attempts():
    rows = (_selection_rows('missing', None, called=False)
            + _selection_rows('legacy-null', None)
            + _selection_rows('picked', {'agent': 'a', 'trial': 't1'}))
    for entry in rows:
        entry['_candidate'] = (entry['agent'], 'problem')
    route = respx.post('http://test/v1/chat/completions').respond(200, json={
        'choices': [{'message': {'content': '<choice>2</choice>'}}],
        'usage': {'prompt_tokens': 10, 'completion_tokens': 2}})
    replayed, count = evidence.select_teams(rows, [2], model='m',
                                          inference=Inference(urls=['http://test/v1']))
    assert route.call_count == 1 and count == 3
    missing = [r for r in replayed if r['task'] == 'missing']
    assert all(r['selector_called'] and r['selection'] for r in missing)
    assert next(r for r in replayed if r['task'] == 'legacy-null')['selection'] is None
    arm = evidence.summarize(replayed)['arms']['Select(Team@2)']
    assert arm['accuracy']['tasks'] == 3 and arm['selector_missing'] == 0
    assert arm['unscored'] == 1


@respx.mock
def test_derived_select_counts_tasks_and_exposes_fallback_draws(tmp_path):
    rows = [row('one', 'task', 'right', 1, 10, 1), row('two', 'task', 'wrong', 0, 20, 2)]
    (tmp_path / 'index.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    spec = tmp_path / 'selector.yaml'
    spec.write_text('name: test\ncompute: slurm\nbucket_id: example/test\ntask:\n  repo: example/tasks\n  selector: task\n  revision: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\nmodel: m\ninference:\n  urls: [http://test/v1]\n')
    respx.post('http://test/v1/chat/completions').respond(200, json={
        'choices': [{'message': {'content': 'unclear'}}],
        'usage': {'prompt_tokens': 10, 'completion_tokens': 2}})
    data = comparison.compare([tmp_path], select=[2], selector_spec=spec, selector_draws=3)
    arm = next(value for value in data['arms'].values() if value['kind'] == 'select')
    assert arm['accuracy']['tasks'] == arm['fallback'] == 1
    assert arm['fallback_draws'] == 3 and arm['unscored'] == arm['selector_missing'] == 0


@pytest.mark.parametrize('metric', ['accuracy', 'reward'])
def test_native_selection_counters_count_tasks_not_repeated_cohorts(metric):
    rows = []
    for name, selection, called in [
        ('fallback', {'agent': 'a', 'trial': 't1', 'fallback': 'first_candidate'}, True),
        ('null', None, True), ('missing', None, False),
    ]:
        for repeat in range(2):
            rows += _selection_rows(name, selection, called=called, job=f'{name}-{repeat}')
    arm = evidence.summarize(rows, metric=metric)['arms']['Select(Team@2)']
    assert arm['fallback'] == arm['unscored'] == arm['selector_missing'] == 1
    assert arm[metric]['tasks'] == (2 if metric == 'accuracy' else 1)
