"""Regression checks using comparison output built from exported evidence."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip('matplotlib')
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from legion import comparison, evidence

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'plot.py'
SPEC = importlib.util.spec_from_file_location('swarm_plot', SCRIPT)
plot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(plot)


def summary(mode, size, budget, *, reward=1, latency=True, metric='accuracy'):
    rows = []
    for task in ('first', 'second', 'third'):
        for index in range(size):
            rows.append({'job': f'{mode}-{task}', 'task': task, 'trial': 't1', 'agent': f'a{index}',
                         'mode': mode, 'planned_agents': size, 'reward': reward, 'answer': '1',
                         'tokens': {'output': budget, 'total_input': 5}, 'latency_complete': latency,
                         'latency_s': 120 if latency else None, 'agent_latency_s': 90 if latency else None,
                         'worker_latency_complete': latency, 'selector_configured': mode == 'parallel',
                         'selection': {'agent': 'a0', 'trial': 't1'},
                         'selector_output_tokens': 10, 'selector_input_tokens': 2})
    return evidence.summarize(rows, metric=metric)


@pytest.fixture
def document(tmp_path):
    paths = {}
    for name, value in [('p4', summary('parallel', 4, 400)), ('team', summary('team', 4, 410)),
                        ('serial', summary('serial', 1, 405)), ('serial2', summary('serial', 1, 800))]:
        path = tmp_path / name
        path.mkdir()
        (path / 'summary.json').write_text(json.dumps(value))
        paths[name] = path
    data = comparison.compare([paths['team']], named={'A': paths['p4'], 'B': paths['p4'],
                                                       'short': paths['serial'], 'long': paths['serial2']},
                              baseline='A S1')
    # Add genuine independent cohort summaries at other sizes as if pooled by results.
    for size, budget in [(2, 200), (8, 800)]:
        other = summary('parallel', size, budget, latency=size != 8)
        for kind in ('Vote', 'Pass', 'Select'):
            name = f'{kind}@{size}'
            data['arms'][f'A {name}'] = other['arms'][name]
    return data


def test_condition_selection_and_multi_arm_defaults(document):
    metric, solo, team, optional, curves = plot.select_data(document)
    assert metric == 'accuracy' and solo['name'] == 'A S1' and team['kind'] == 'team'
    assert [p['name'] for p in optional] == ['A Select@4', 'short']
    assert [p['name'] for p in curves['vote']] == ['A Vote@2', 'A Vote@4', 'A Vote@8']
    assert curves['vote'][-1]['latency'] is None
    assert [p['name'] for p in plot.select_data(document, select='A Select@2', serial='long')[3]] == [
        'A Select@2', 'long']
    with pytest.raises(ValueError, match='not a selector for solo condition'):
        plot.select_data(document, select='B Select@4')
    del document['arms']['A Select@4']
    # The missing-clock selector cannot be plotted; an explicit lower k remains available.
    with pytest.raises(ValueError, match='latency'):
        plot.select_data(document)
    assert plot.select_data(document, select='A Select@2')[3][0]['name'] == 'A Select@2'
    document['arms']['A Select@8']['latency_s'] = document['arms']['A Select@2']['latency_s']
    assert plot.select_data(document)[3][0]['name'] == 'A Select@8'


def test_reject_ambiguous_curve_data(document):
    document['arms']['A Vote@04'] = document['arms']['A Vote@4'].copy()
    with pytest.raises(ValueError, match='duplicate vote k'):
        plot.select_data(document)
    del document['arms']['A Vote@04']
    document['arms']['A Vote@2']['tokens']['output_mean'] = document['arms']['A Vote@4']['tokens']['output_mean']
    with pytest.raises(ValueError, match='duplicate vote output tokens'):
        plot.select_data(document)


def test_solo_fallback_and_bad_baseline(document):
    assert plot.select_data(document)[1]['name'] == 'A S1'
    document['baseline'] = 'Team@4'
    with pytest.raises(ValueError, match='--solo'):
        plot.select_data(document)
    document['arms'] = {k: v for k, v in document['arms'].items() if not k.startswith('B ')}
    assert plot.select_data(document)[1]['name'] == 'A S1'


def test_render_hero_high_end_label_and_footer(document):
    for name, arm in document['arms'].items():
        if name != 'A Pass@8':
            arm['accuracy']['mean'] = .5
            arm['accuracy']['ci95'] = None
    fig = plot.make_figure(document, title='A measured comparison', subtitle='Same checkpoint; 95% bootstrap CI',
                           serial_label='Serial solo S4')
    ax, bx = fig.axes
    fig.canvas.draw()
    label = next(t for t in ax.texts if t.get_text() == 'Pass@8')
    assert label.xyann[1] < 0
    assert label.get_window_extent().y1 <= ax.get_window_extent().y1
    team_rays = [line for line in bx.lines if line.get_color() == plot.COLORS['team']]
    assert team_rays and team_rays[0].get_zorder() > max(line.get_zorder() for line in bx.lines
                                                         if line.get_color() != plot.COLORS['team'])
    assert len(bx.collections) == 4
    assert all(t.get_position()[1] > .8 for t in fig.texts)
    assert 'Serial solo S4' in [text.get_text() for text in fig.legends[0].texts]
    plt.close(fig)


def test_reward_and_real_json_cli_file_and_stdin(tmp_path):
    paths = []
    for mode, size in [('parallel', 4), ('team', 4), ('serial', 1)]:
        path = tmp_path / mode
        path.mkdir()
        (path / 'summary.json').write_text(json.dumps(summary(mode, size, 400, reward=.63, metric='reward')))
        paths.append(path)
    document = comparison.compare(paths, metric='reward', baseline='S1')
    payload = json.dumps(document)
    source = tmp_path / 'comparison.json'
    source.write_text(payload)
    env = {**os.environ, 'MPLBACKEND': 'Agg', 'PYTHONDONTWRITEBYTECODE': '1'}
    for input_name in (str(source), '-'):
        out = tmp_path / ('file.png' if input_name != '-' else 'stdin.png')
        args = [sys.executable, str(SCRIPT), input_name, '--out', str(out), '--title', 'Reward comparison',
                '--subtitle', 'Same weights; 95% CI', '--select', 'Select@4', '--serial', 'serial',
                '--serial-label', 'Serial solo S4']
        result = subprocess.run(args, check=False, input=payload if input_name == '-' else None,
                                text=True, capture_output=True, env=env)
        assert result.returncode == 0, result.stderr
        assert out.read_bytes().startswith(b'\x89PNG')
    fig = plot.make_figure(document, title='Reward comparison', subtitle='Same weights')
    assert fig.axes[0].get_ylabel() == 'Reward'
    plt.close(fig)
