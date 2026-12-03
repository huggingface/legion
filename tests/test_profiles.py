"""Cluster profile resolution and CLI layering, entirely offline."""
import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from legion import export
from legion.cli import app
from legion.profiles import profile_path
from tests.test_rundir import _folder

RUNNER = CliRunner()
SPEC = Path(__file__).resolve().parents[1] / 'experiments/aops-math/spec.yaml'
BASE = ['--inference.urls', 'http://example/v1', '--task.selector', 'math-example']


@pytest.fixture(autouse=True)
def isolated_config(monkeypatch, tmp_path):
    monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path / 'config'))
    monkeypatch.delenv('LEGION_CONFIG_DIR', raising=False)
    monkeypatch.delenv('LEGION_RUN_DIR', raising=False)
    monkeypatch.delenv('LEGION_URL', raising=False)
    monkeypatch.delenv('HF_TOKEN', raising=False)
    monkeypatch.setattr('huggingface_hub.get_token', lambda: None)
    monkeypatch.delenv('SERVER_URL', raising=False)
    monkeypatch.delenv('TASK_ID', raising=False)


def test_names_paths_and_missing(tmp_path, monkeypatch):
    root = tmp_path / 'config/legion/profiles'
    root.mkdir(parents=True)
    file = root / 'cluster.yml'
    file.write_text('bucket_id: test/bucket\n')
    assert profile_path('cluster') == file
    assert profile_path(file) == file
    monkeypatch.setenv('LEGION_CONFIG_DIR', str(tmp_path / 'elsewhere'))
    with pytest.raises(ValueError, match='not found'):
        profile_path('cluster')
    with pytest.raises(ValueError, match='no such file'):
        profile_path(tmp_path / 'missing.yaml')


@pytest.mark.parametrize('command', ['launch', 'update', 'serve'])
def test_cli_profile_precedence(command, tmp_path):
    profile = tmp_path / 'cluster.yaml'
    profile.write_text('compute:\n  kind: slurm\n  partition: cpu\nmodel: profile-model\n')
    result = RUNNER.invoke(app, [command, str(SPEC), '--profile', str(profile), '--dry-run', '--json',
                                 '--model', 'cli-model', *BASE])
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data['model'] == 'cli-model'
    assert data['compute']['kind'] == 'slurm' and data['compute']['partition'] == 'cpu'
    local = RUNNER.invoke(app, [command, str(SPEC), '--profile', str(profile), '--dry-run', '--json',
                                '--compute', 'local', *BASE])
    assert local.exit_code == 0, local.output
    assert json.loads(local.stdout)['compute']['kind'] == 'local'


def test_init_persists_overlay_and_cli_override(tmp_path):
    source = _folder(tmp_path)
    profile = tmp_path / 'cluster.yaml'
    profile.write_text('types:\n  researcher:\n    replicas: 4\n    model: profile-model\n')
    run = tmp_path / 'run'
    dry = RUNNER.invoke(app, ['init', str(run), '--from', str(source), '--profile', str(profile),
                              '--dry-run', '--json', '--types.researcher.replicas', '3'])
    assert dry.exit_code == 0, dry.output
    assert not run.exists()
    assert json.loads(dry.stdout)['types']['researcher']['replicas'] == 3
    result = RUNNER.invoke(app, ['init', str(run), '--from', str(source), '--profile', str(profile),
                                 '--types.researcher.replicas', '3'])
    assert result.exit_code == 0, result.output
    saved = yaml.safe_load((run / 'experiment/spec.yaml').read_text())
    assert saved['types']['researcher']['model'] == 'profile-model'
    assert saved['types']['researcher']['replicas'] == 3
    assert not (run / 'cluster.env').exists()


@pytest.mark.parametrize('content,problem', [
    ('[one, two]', 'must be a mapping'),
    ('compute: [', 'invalid YAML'),
    ('compute:\n  partitio: cpu\n', 'Did you mean compute.partition?'),
    ('workers:\n  env:\n    API_KEY: secret-value\n', 'credentials belong in --secrets'),
])
def test_invalid_profiles_fail_cleanly(tmp_path, content, problem):
    profile = tmp_path / 'bad.yaml'
    profile.write_text(content)
    result = RUNNER.invoke(app, ['launch', str(SPEC), '--profile', str(profile), '--dry-run', *BASE])
    assert result.exit_code != 0 and problem in result.output
    assert 'secret-value' not in result.output


def test_env_profile_still_substitutes(tmp_path):
    profile = tmp_path / 'cluster.env'
    profile.write_text('SERVER_URL=http://profile/v1\nTASK_ID=abc\n')
    result = RUNNER.invoke(app, ['launch', str(SPEC), '--profile', str(profile), '--dry-run', '--json'])
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data['inference']['urls'] == ['http://profile/v1']
    assert data['task']['selector'] == 'math-abc'


def test_profile_secrets_are_redacted_in_init_dry_run(tmp_path):
    source = _folder(tmp_path)
    profile = tmp_path / 'profile.yaml'
    profile.write_text('types:\n  researcher:\n    model: ${MY_SECRET}\n')
    secrets = tmp_path / 'secrets.env'
    secrets.write_text('MY_SECRET=private-value\n')
    secrets.chmod(0o600)
    result = RUNNER.invoke(app, ['init', str(tmp_path / 'run'), '--from', str(source),
                                 '--profile', str(profile), '--secrets', str(secrets), '--dry-run', '--json'])
    assert result.exit_code == 0, result.output
    assert 'private-value' not in result.output and '[REDACTED]' in result.output


def test_export_uses_profile_bucket(tmp_path, monkeypatch):
    profile = tmp_path / 'profile.yaml'
    profile.write_text('bucket_id: example/results\n')

    def bucket(url):
        raise ValueError('selected bucket: ' + url)

    monkeypatch.setattr(export, 'Bucket', bucket)
    result = RUNNER.invoke(app, ['export', str(tmp_path), '--out', str(tmp_path / 'out'), '--profile', str(profile)])
    assert result.exit_code != 0 and 'selected bucket: hf://buckets/example/results' in result.output


def test_named_profile_cli_and_environment_redaction(tmp_path, monkeypatch):
    directory = tmp_path / 'config/legion/profiles'
    directory.mkdir(parents=True)
    (directory / 'hfc.yaml').write_text('model: ${PROFILE_SECRET}\n')
    monkeypatch.setenv('PROFILE_SECRET', 'unique-private-value')
    result = RUNNER.invoke(app, ['launch', str(SPEC), '--profile', 'hfc', '--dry-run', '--json', *BASE])
    assert result.exit_code == 0, result.output
    assert 'unique-private-value' not in result.output
    assert json.loads(result.stdout)['model'] == '[REDACTED]'
