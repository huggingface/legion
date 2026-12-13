"""Test plotting against Legion's actual comparison and evidence summaries."""
import copy
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip('matplotlib')
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.container import ErrorbarContainer
from typer.testing import CliRunner

from legion import comparison, evidence
from legion.cli import app

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'plot.py'
SPEC = importlib.util.spec_from_file_location('swarm_plot', SCRIPT)
plot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(plot)


def rows(mode, size, budget, *, label=None, reward=1, metric_latency=True, jobs=1):
    result = []
    for task in ('first',):
        for job in range(jobs):
            for index in range(size):
                result.append({'job': f'{label}-{mode}-{size}-{task}-{job}', 'task': task,
                               'trial': 't1', 'agent': f'a{index}', 'mode': mode, 'planned_agents': size,
                               'axes': {'arm': label} if label else {}, 'reward': reward, 'answer': '1',
                               'tokens': {'output': budget, 'total_input': 5},
                               'latency_complete': metric_latency, 'new_prefill': 5, 'latency_s': 120 if metric_latency else None,
                               'agent_latency_s': 90 if metric_latency else None,
                               'worker_latency_complete': metric_latency, 'selector_configured': mode == 'parallel',
                               'selection': {'agent': 'a0', 'trial': 't1'},
                               'selector_output_tokens': 10, 'selector_input_tokens': 2})
    return result


def export_summary(path, entries, *, metric='accuracy'):
    path.mkdir()
    (path / 'summary.json').write_text(json.dumps(evidence.summarize(entries, metric=metric)))
    return path


@pytest.fixture(scope='module')
def base_document(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp('pooled')
    # Each condition is one pooled export: all arms come from a single real summary.
    entries = [row for label in ('A', 'B') for k in (1, 2, 4, 8)
               for row in rows('parallel', k, k * 100, label=label)]
    pooled = export_summary(tmp_path / 'pooled', entries)
    team = export_summary(tmp_path / 'team', rows('team', 4, 410))
    short = export_summary(tmp_path / 'short', rows('serial', 1, 405))
    long = export_summary(tmp_path / 'long', rows('serial', 1, 800))
    return comparison.compare([pooled, team], named={'A short': short, 'B short': short, 'A long': long},
                              baseline='A S1')


@pytest.fixture
def document(base_document):
    return copy.deepcopy(base_document)


def test_condition_selection_and_defaults(document, capsys):
    metric, solo, team, optional, curves = plot.select_data(document)
    assert metric == 'accuracy' and solo['name'] == 'A S1' and team['name'] == 'Team@4'
    assert [p['name'] for p in optional] == ['A Select@4', 'A short']
    assert [p['name'] for p in curves['vote']] == ['A Vote@2', 'A Vote@4', 'A Vote@8']
    assert 'solo=A S1; team=Team@4; select=A Select@4; serial=A short' in capsys.readouterr().err
    assert [p['name'] for p in plot.select_data(document, select='A Select@2', serial='A long')[3]] == [
        'A Select@2', 'A long']
    with pytest.raises(ValueError, match='not a selector for solo condition'):
        plot.select_data(document, select='B Select@4')
    del document['arms']['A Select@4']
    with pytest.raises(ValueError, match='choose a selector with --select'):
        plot.select_data(document)


def test_k1_jitter_missing_latency_and_incomplete_curves(document, capsys):
    # S1 represents k=1 even when its pooled budget differs; vote/pass points need no clocks.
    for kind in ('Vote', 'Pass'):
        document['arms'][f'A {kind}@1']['tokens']['output_mean'] = 1
        document['arms'][f'A {kind}@8']['latency_s']['mean'] = None
    document['arms']['A Vote@2']['accuracy'] = {'mean': None, 'ci95': None, 'tasks': 0}
    curves = plot.select_data(document)[4]
    assert [p['k'] for p in curves['vote']] == [4, 8]
    assert [p['k'] for p in curves['pass']] == [2, 4, 8]
    assert 'skipping incomplete curve arm A Vote@2' in capsys.readouterr().err


def test_duplicate_k_rejected_but_nonmonotonic_budgets_are_measured(document):
    document['arms']['A Vote@04'] = document['arms']['A Vote@4'].copy()
    with pytest.raises(ValueError, match='duplicate vote k'):
        plot.select_data(document)
    del document['arms']['A Vote@04']
    document['arms']['A Vote@2']['tokens']['output_mean'] = document['arms']['A Vote@4']['tokens']['output_mean']
    document['arms']['A Pass@8']['tokens']['output_mean'] = 150
    curves = plot.select_data(document)[4]
    assert [p['tokens'] for p in curves['vote']] == [400, 400, 800]
    assert curves['pass'][-1]['tokens'] == 150
    fig = plot.make_figure(document, title='Nonmonotonic budgets', subtitle='Benchmark')
    assert 'Pass@k' in [t.get_text() for t in fig.legends[0].texts]
    plt.close(fig)



def test_dodge_is_local_capped_and_keeps_team_exact():
    points = [{'name': str(i), 'tokens': x} for i, x in enumerate((100, 104, 108, 400, 400, 460))]
    focal = points[4]
    offsets = plot._dodge(points, 1000, 500, focal=focal)
    assert offsets[focal['name']] == 0
    assert offsets[points[2]['name']] == 0  # No transitive chain from 100 through 104 to 108.
    assert offsets[points[5]['name']] == 0
    assert max(abs(value) for value in offsets.values()) <= 500 * .012
    assert [p['tokens'] for p in points] == [100, 104, 108, 400, 400, 460]
    ladder = [{'name': 'Pass@4', 'tokens': 4000}, {'name': 'Vote@4', 'tokens': 4000},
              {'name': 'Team@4', 'tokens': 4600}]
    offsets = plot._dodge(ladder, 21600, 500, focal=ladder[-1])
    assert offsets['Team@4'] == 0
    assert all(abs(value) <= 500 * .012 for value in offsets.values())
    assert abs(offsets['Pass@4'] / 500 * 21600) <= 21600 * .012


def test_solo_fallback_ambiguity_and_invalid_arms(document):
    assert plot.select_data(document)[1]['name'] == 'A S1'
    document['baseline'] = 'Team@4'
    with pytest.raises(ValueError, match='A S1.*B S1'):
        plot.select_data(document)
    with pytest.raises(ValueError, match='Team@4'):
        plot.select_data(document, solo='A S1', team='unknown')
    document['arms']['broken'] = [1]
    with pytest.raises(ValueError, match='object value'):
        plot.select_data(document)


def test_ambiguous_serial_and_selector(document):
    only_other = copy.deepcopy(document)
    del only_other['arms']['A short'], only_other['arms']['A long']
    with pytest.raises(ValueError, match='--serial'):
        plot.select_data(only_other)
    document['arms']['A short']['tokens']['output_mean'] = 300
    document['arms']['A long']['tokens']['output_mean'] = 520
    with pytest.raises(ValueError, match='--serial'):
        plot.select_data(document)
    assert plot.select_data(document, serial='A short')[3][-1]['name'] == 'A short'
    document['arms']['candidate'] = document['arms'].pop('Team@4')
    with pytest.raises(ValueError, match='--select'):
        plot.select_data(document, team='candidate', serial='A short')


def test_serial_pool_uses_real_results_votes(tmp_path):
    serial = tmp_path / 'serial'
    serial.mkdir()
    (serial / 'index.jsonl').write_text(''.join(json.dumps(row) + '\n'
                                                for row in rows('serial', 1, 100, jobs=8)))
    team_rows = rows('team', 4, 410)
    team = export_summary(tmp_path / 'team', team_rows)
    (team / 'index.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in team_rows))
    result = CliRunner().invoke(app, ['results', str(serial), str(team), '--baseline', 'serial',
                                      '--vote', '2', '--vote', '4', '--vote', '8', '--json'])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    _, solo, _, optional, curves = plot.select_data(data, solo='serial')
    assert solo['name'] == 'serial' and solo['kind'] == 'solo'
    assert [p['name'] for p in curves['vote']] == ['serial Vote@2', 'serial Vote@4', 'serial Vote@8']
    assert optional == []
    fig = plot.make_figure(data, title='Solo pool', subtitle='Same weights')
    assert len(fig.axes[1].collections) == 2
    plt.close(fig)


@pytest.mark.parametrize(('pass_score', 'vote_score'), [(0.86, 0.85), (1.0, 1.0)])
def test_render_legend_and_hero(document, pass_score, vote_score):
    for arm in document['arms'].values():
        arm['accuracy']['mean'] = .5
        arm['accuracy']['ci95'] = [.45, .55]
    document['arms']['A Pass@8']['accuracy']['mean'] = pass_score
    document['arms']['A Vote@8']['accuracy']['mean'] = vote_score
    for name, value in [('A Pass@8', pass_score), ('A Vote@8', vote_score)]:
        document['arms'][name]['accuracy']['ci95'] = [value - .05, min(1, value + .05)]
    fig = plot.make_figure(document, title='A measured comparison', subtitle='Same checkpoint',
                           serial_label='Serial Solo S4')
    ax, bx = fig.axes
    fig.canvas.draw()
    measurements = [c for c in ax.containers if isinstance(c, ErrorbarContainer)]
    assert len(measurements) == 10
    assert all(c.has_yerr for c in measurements)
    assert not any(isinstance(c, PolyCollection) for c in ax.collections)
    # Vote@4 and Pass@4 retain their measured x while rendering at distinct positions.
    vote, best = measurements[2].lines[0], measurements[5].lines[0]
    assert vote.get_xdata()[0] == best.get_xdata()[0] == 400
    assert vote.get_transform().transform((400, vote_score * 100))[0] != best.get_transform().transform((400, pass_score * 100))[0]
    assert all(line.get_linestyle() in ('None', '--') for line in ax.lines)
    assert not ax.texts
    assert [t.get_text() for t in bx.texts] == ['← Faster, higher accuracy ↑']
    cue = bx.texts[0].get_window_extent(fig.canvas.get_renderer())
    point_tops = [bx.transData.transform(c.get_offsets()[0])[1] + math.sqrt(c.get_sizes()[0]) / 2 * fig.dpi / 72
                  for c in bx.collections]
    assert cue.y0 > max(point_tops)
    reference = next(line for line in ax.lines if line.get_linestyle() == '--')
    assert list(reference.get_xdata()) == [410, 410]
    team = measurements[-1].lines[0]
    assert team.get_transform().transform((410, 50))[0] == pytest.approx(ax.transData.transform((410, 50))[0])
    assert ax.get_ylim()[0] < 45 and ax.get_ylim()[1] > 100 * pass_score
    top = ax.child_axes[0]
    assert top.get_xlabel() == 'Compute budget (× Solo)'
    ticks = [tick.get_text() for tick in top.get_xticklabels()]
    assert ticks[:5] == ['1×', '2×', '4×', '6×', '8×']
    team_rays = [line for line in bx.lines if line.get_color() == plot.COLORS['team']]
    assert team_rays and team_rays[0].get_zorder() > max(line.get_zorder() for line in bx.lines
                                                         if line.get_color() != plot.COLORS['team'])
    assert len(bx.collections) == 4
    assert all(t.get_position()[1] > .8 for t in fig.texts)
    assert 'Serial Solo S4' in [text.get_text() for text in fig.legends[0].texts]
    legend = dict(zip((t.get_text() for t in fig.legends[0].texts), fig.legends[0].legend_handles, strict=True))
    assert list(legend) == ['Solo', 'Serial Solo S4', 'Vote@k', 'Select@4', 'Pass@k', 'Team@4']
    assert legend['Vote@k'].get_marker() == '^'
    assert legend['Pass@k'].get_marker() == 's'
    assert legend['Pass@k'].get_markerfacecolor() == 'white'
    plt.close(fig)



def test_top_headroom_clears_highest_latency_marker(document):
    for arm in document['arms'].values():
        arm['accuracy']['mean'] = 0
        arm['accuracy']['ci95'] = None
    document['arms']['Team@4']['accuracy']['mean'] = 1
    fig = plot.make_figure(document, title='Comparison', subtitle='Benchmark')
    ax, bx = fig.axes
    fig.canvas.draw()
    cue_bottom = bx.texts[0].get_window_extent(fig.canvas.get_renderer()).y0
    for marker in bx.collections:
        center = bx.transData.transform(marker.get_offsets()[0])[1]
        top = center + math.sqrt(marker.get_sizes()[0]) / 2 * fig.dpi / 72
        assert cue_bottom > top
    assert ax.get_ylim()[0] == pytest.approx(-5)
    plt.close(fig)


@pytest.mark.parametrize('single_kind', ['Vote', 'Pass'])
def test_single_and_multiple_series_sizes_in_legend(document, single_kind):
    for size in (2, 8):
        del document['arms'][f'A {single_kind}@{size}']
    fig = plot.make_figure(document, title='Comparison', subtitle='Benchmark')
    labels = [t.get_text() for t in fig.legends[0].texts]
    vote = 'Vote@4' if single_kind == 'Vote' else 'Vote@k'
    passed = 'Pass@4' if single_kind == 'Pass' else 'Pass@k'
    assert labels == ['Solo', 'Serial Solo', vote, 'Select@4', passed, 'Team@4']
    plt.close(fig)


@pytest.mark.parametrize('omitted', [(), ('serial', 'select'), ('vote', 'pass'),
                                      ('serial', 'vote', 'select', 'pass')])
def test_legend_order_omits_missing_arms(document, omitted):
    for name, arm in list(document['arms'].items()):
        if arm['kind'] in omitted:
            del document['arms'][name]
    fig = plot.make_figure(document, title='Comparison', subtitle='Benchmark')
    ordered = [('solo', 'Solo'), ('serial', 'Serial Solo'), ('vote', 'Vote@k'),
               ('select', 'Select@4'), ('pass', 'Pass@k'), ('team', 'Team@4')]
    assert [t.get_text() for t in fig.legends[0].texts] == [label for kind, label in ordered if kind not in omitted]
    plt.close(fig)


def test_interval_can_exclude_estimate(document):
    document['arms']['A S1']['accuracy']['mean'] = .5
    document['arms']['A S1']['accuracy']['ci95'] = [.6, .7]
    fig = plot.make_figure(document, title='Comparison', subtitle='Benchmark')
    containers = [c for c in fig.axes[0].containers if isinstance(c, ErrorbarContainer)]
    assert any(c.has_yerr and c.lines[0] is None for c in containers)
    assert any(c.lines[0] is not None and c.lines[0].get_ydata()[0] == 50 for c in containers)
    plt.close(fig)

def test_invalid_score_interval_is_rejected(document):
    document['arms']['A S1']['accuracy']['ci95'] = [.8, .2]
    with pytest.raises(ValueError, match='invalid score confidence interval'):
        plot.select_data(document)


@pytest.mark.parametrize('max_k', [16, 32])
@pytest.mark.parametrize('half_width', [.04, .08])
def test_dense_ladders_render_without_point_annotations(tmp_path, max_k, half_width):
    pooled_rows = [row for k in range(1, max_k + 1) for row in rows('parallel', k, k * 100, label='A')]
    pooled = export_summary(tmp_path / 'pooled', pooled_rows)
    team = export_summary(tmp_path / 'team', rows('team', 4, 410))
    serial = export_summary(tmp_path / 'serial', rows('serial', 1, 405))
    data = comparison.compare([pooled, team], named={'A short': serial}, baseline='A S1')
    for arm in data['arms'].values():
        score = arm['accuracy']
        score['mean'] = .5
        score['ci95'] = [.5 - half_width, .5 + half_width]
    fig = plot.make_figure(data, title='Dense comparison', subtitle='Benchmark')
    ax = fig.axes[0]
    fig.canvas.draw()
    assert not ax.texts
    assert [t.get_text() for t in fig.axes[1].texts] == ['← Faster, higher accuracy ↑']
    assert [t.get_text() for t in fig.legends[0].texts] == [
        'Solo', 'Serial Solo', 'Vote@k', 'Select@4', 'Pass@k', 'Team@4']
    assert len([c for c in ax.containers if isinstance(c, ErrorbarContainer)]) == 2 * (max_k - 1) + 4
    assert ax.get_ylim()[1] > (0.5 + half_width) * 100
    plt.close(fig)

def test_reward_cli_file_and_stdin_without_legion(tmp_path):
    paths = [export_summary(tmp_path / mode, rows(mode, size, 400, reward=.63), metric='reward')
             for mode, size in [('parallel', 4), ('team', 4), ('serial', 1)]]
    document = comparison.compare(paths, metric='reward', baseline='S1')
    payload = json.dumps(document)
    source = tmp_path / 'comparison.json'
    source.write_text(payload)
    env = {**os.environ, 'MPLBACKEND': 'Agg', 'PYTHONDONTWRITEBYTECODE': '1'}
    for input_name in (str(source), '-'):
        out = tmp_path / ('file.png' if input_name != '-' else 'stdin.png')
        launcher = "import runpy,sys; sys.modules['legion']=None; sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name='__main__')"
        args = [sys.executable, '-c', launcher, str(SCRIPT), input_name, '--out', str(out),
                '--title', 'Reward comparison', '--subtitle', 'Same weights',
                '--select', 'Select@4', '--serial', 'serial', '--serial-label', 'Serial Solo S4']
        result = subprocess.run(args, check=False, input=payload if input_name == '-' else None,
                                text=True, capture_output=True, env=env)
        assert result.returncode == 0, result.stderr
        assert 'arms: solo=S1; team=Team@4; select=Select@4; serial=serial' in result.stderr
        assert out.read_bytes().startswith(b'\x89PNG')
    fig = plot.make_figure(document, title='Reward comparison', subtitle='Same weights')
    assert fig.axes[0].get_ylabel() == 'Reward'
    plt.close(fig)


def test_invalid_arms_cli_fails_cleanly(tmp_path):
    source = tmp_path / 'broken.json'
    source.write_text(json.dumps({'format': 'legion-summary/1', 'arms': {'S1': [1]}}))
    result = subprocess.run([sys.executable, str(SCRIPT), str(source), '--out', str(tmp_path / 'x.png'),
                             '--title', 'Title', '--subtitle', 'Subtitle'], check=False, text=True, capture_output=True)
    assert result.returncode == 2 and 'each arm' in result.stderr and 'Traceback' not in result.stderr
