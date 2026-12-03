"""The public CLI resolves spec overrides without contacting a controller."""
import json
from pathlib import Path

import yaml
from typer.testing import CliRunner

from legion.cli import app

RUNNER = CliRunner()
SPEC = Path('experiments/aops-math/spec.yaml')
BASE = ['launch', str(SPEC), '--dry-run', '--json', '--model', '0123',
        '--inference.urls', 'http://one/v1', '--task.selector', '1.0']


def test_dry_run_overrides_placeholders_and_types(monkeypatch):
    for key in ('MODEL', 'SERVER_URL', 'TASK_ID'):
        monkeypatch.delenv(key, raising=False)
    result = RUNNER.invoke(app, [*BASE, '--inference.urls=http://two/v1',
                                 '--loop.final.agent-output-tokens=1234', '--no-loop.notices'])
    assert result.exit_code == 0, result.output
    spec = json.loads(result.stdout)
    assert spec['model'] == '0123'
    assert spec['task']['selector'] == '1.0'
    assert spec['inference']['urls'] == ['http://one/v1', 'http://two/v1']
    assert spec['loop']['final']['agent_output_tokens'] == 1234
    assert spec['loop']['notices'] is False
    assert result.stderr == ''


def test_list_literal_bool_null_and_validation():
    result = RUNNER.invoke(app, [*BASE, '--inference.urls=[http://two/v1]',
                                 '--loop.notices=true', '--loop.final.agent_output_tokens', 'null'])
    assert result.exit_code == 0, result.output
    spec = json.loads(result.stdout)
    assert spec['loop']['notices'] is True
    assert spec['loop']['final']['agent_output_tokens'] is None
    result = RUNNER.invoke(app, [*BASE, '--loop.final.agent_output_token', '2'])
    assert result.exit_code != 0
    assert 'Did you mean --loop.final.agent_output_tokens?' in result.output
    result = RUNNER.invoke(app, [*BASE, '--agents.count', 'wrong'])
    assert result.exit_code != 0 and '--agents.count:' in result.output


def test_schema_lookup_and_stop_confirmation():
    result = RUNNER.invoke(app, ['spec', 'schema', 'loop.final', '--json'])
    assert result.exit_code == 0, result.output
    assert '--loop.final.agent_output_tokens' in [r['flag'] for r in json.loads(result.stdout)]
    result = RUNNER.invoke(app, ['stop', 'x', '--delete'])
    assert result.exit_code != 0 and 'Use --yes to skip confirmation.' in result.output


def test_init_persists_overrides(tmp_path, monkeypatch):
    # init may fail its infrastructure checks offline, but the run copy is the durable input.
    for key in ('MODEL', 'SERVER_URL', 'TASK_ID'):
        monkeypatch.delenv(key, raising=False)
    run = tmp_path / 'run'
    result = RUNNER.invoke(app, ['init', str(run), '--from', 'experiments/aops-math',
                                 '--model', '0123', '--inference.urls', 'http://one/v1',
                                 '--task.selector', 'math-1e0f5b785c687e40'])
    assert (run / 'experiment/spec.yaml').exists(), result.output
    data = yaml.safe_load((run / 'experiment/spec.yaml').read_text())
    assert data['model'] == '0123'
    assert data['inference']['urls'] == ['http://one/v1']
    assert data['task']['selector'] == 'math-1e0f5b785c687e40'
    dry = RUNNER.invoke(app, ['launch', str(run / 'experiment'), '--dry-run', '--json'])
    assert dry.exit_code == 0, dry.output
    by_run = RUNNER.invoke(app, ['launch', '--run', str(run), '--dry-run', '--json'])
    assert by_run.exit_code == 0, by_run.output
    assert json.loads(by_run.stdout)['model'] == '0123'
