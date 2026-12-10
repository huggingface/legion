"""The plot consumes the same summary emitted by the comparison CLI."""
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

pytest.importorskip('matplotlib')
import matplotlib

matplotlib.use('Agg')

from legion.cli import app
from legion.plot import plot_comparison


def comparison():
    def arm(kind, score, tokens, latency):
        return {'kind': kind, 'tasks': 2, 'accuracy': {'mean': score, 'ci95': [score - .1, score + .1], 'tasks': 2},
                'latency_s': {'mean': latency}, 'tokens': {'output_mean': tokens}}
    return {'format': 'legion-summary/1', 'baseline': 'S1', 'rates': {'prefill_rate': 15000, 'decode_rate': 50},
            'arms': {'S1': arm('solo', .5, 1000, 60), 'Team@4': arm('team', .7, 4000, 120),
                     'Vote@4': arm('vote', .65, 4000, 90), 'Pass@4': arm('pass', .8, 4000, 90),
                     'Select@4': arm('select', .68, 4100, 100), 'serial': arm('serial', .6, 4200, 300)},
            'per_task': [], 'pairwise': []}


def test_render_comparison_and_no_provenance_footer(tmp_path, monkeypatch):
    import matplotlib.figure
    saved = []
    real_save = matplotlib.figure.Figure.savefig
    def capture(fig, *args, **kwargs):
        saved.append(fig)
        return real_save(fig, *args, **kwargs)
    monkeypatch.setattr(matplotlib.figure.Figure, 'savefig', capture)
    path = tmp_path / 'figure.png'
    plot_comparison(comparison(), path, title='Team improves accuracy', subtitle='Same weights; 95% bootstrap CI')
    assert path.read_bytes().startswith(b'\x89PNG')
    fig = saved[0]
    assert len(fig.axes) == 2
    assert fig.axes[1].get_xscale() == 'log'
    assert len(fig.axes[1].lines) == 3
    assert all(text.get_position()[1] > .8 for text in fig.texts)
    assert not any('provenance' in t.get_text().lower() for t in fig.texts)


def test_cli_plots_real_summary_schema(tmp_path):
    source = tmp_path / 'summary.json'
    source.write_text(json.dumps(comparison()))
    out = tmp_path / 'result.png'
    result = CliRunner().invoke(app, ['results', str(source), '--plot', str(out), '--plot-title', 'Team improves accuracy',
                                      '--plot-subtitle', 'Same weights; 95% bootstrap CI', '--json'])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)['format'] == 'legion-summary/1'
    assert out.is_file()


def test_invalid_and_missing_evidence(tmp_path):
    data = comparison()
    data['arms']['S1']['tokens']['output_mean'] = 0
    with pytest.raises(ValueError, match='positive'):
        plot_comparison(data, tmp_path / 'out.png', title='Title', subtitle='Subtitle')
    data = comparison()
    data['arms']['Team@8'] = data['arms']['Team@4']
    with pytest.raises(ValueError, match='select one team'):
        plot_comparison(data, tmp_path / 'out.png', title='Title', subtitle='Subtitle')
    result = CliRunner().invoke(app, ['results', str(Path(tmp_path) / 'missing'), '--plot', str(tmp_path / 'out.png')])
    assert result.exit_code != 0


def test_reward_and_missing_optional_arms(tmp_path):
    data = comparison()
    data['metric'] = 'reward'
    for arm in data['arms'].values():
        arm['reward'] = arm.pop('accuracy')
    data['arms'] = {key: data['arms'][key] for key in ('S1', 'Team@4')}
    plot_comparison(data, tmp_path / 'reward.png', title='Reward comparison', subtitle='Same weights')
    assert (tmp_path / 'reward.png').is_file()
