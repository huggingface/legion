"""The public CLI resolves spec overrides without contacting a controller."""
import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from legion.cli import app
from tests.test_rundir import _folder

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


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for key in ("MODEL", "SERVER_URL", "TASK_ID", "LEGION_RUN_DIR", "LEGION_URL", "HF_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr("huggingface_hub.get_token", lambda: None)


def test_init_persists_overrides(tmp_path):
    source = _folder(tmp_path)
    run = tmp_path / 'run'
    result = RUNNER.invoke(app, ['init', str(run), '--from', str(source),
                                 '--types.researcher.model', '0123',
                                 '--types.researcher.replicas', '3'])
    assert result.exit_code == 0, result.output
    data = yaml.safe_load((run / 'experiment/spec.yaml').read_text())
    assert data['types']['researcher']['model'] == '0123'
    assert data['types']['researcher']['replicas'] == 3
    by_run = RUNNER.invoke(app, ['launch', '--run', str(run), '--dry-run', '--json'])
    assert by_run.exit_code == 0, by_run.output
    assert json.loads(by_run.stdout)['types']['researcher']['model'] == '0123'
    failed = RUNNER.invoke(app, ['init', str(run), '--types.researcher.replicas', 'invalid'])
    assert failed.exit_code != 0
    assert yaml.safe_load((run / 'experiment/spec.yaml').read_text()) == data


def test_schema_types_dynamic_keys_and_repetition():
    from legion.harbor.spec import Spec
    from legion.models import SwarmSpec
    from legion.speccli import parse

    result = parse(['--inference.reasoning_effort', 'off', '--team_file', '2026-12-03',
                    '--task.selector', '[0123, 1.0]', '--task.selector', 'next',
                    '--agents.roles.red-team.count', '3', '--workers.env.PORT', '8000',
                    '--loop.while.agent_usd.Qwen/Qwen3.5-9B', '1.0',
                    '--spawn.lead.types', '{helper: 2}'], Spec)
    assert result['inference']['reasoning_effort'] == 'off'
    assert result['team_file'] == '2026-12-03'
    assert result['task']['selector'] == ['0123', '1.0', 'next']
    assert result['agents']['roles']['red-team']['count'] == 3
    assert result['workers']['env']['PORT'] == '8000'
    assert result['loop']['while']['agent_usd']['Qwen/Qwen3.5-9B'] == 1.0
    assert result['spawn']['lead']['types'] == {'helper': 2}
    assert parse(['--types.red-team.replicas', '3'], SwarmSpec)['types']['red-team']['replicas'] == 3
    for flags in (['--compute', 'local', '--compute.kind', 'local'],
                  ['--compute.kind', 'local', '--compute', 'local']):
        with pytest.raises(ValueError, match='conflicts'):
            parse(flags)


def test_cli_order_and_offline_commands(tmp_path, monkeypatch):
    src = _folder(tmp_path)
    target = str(src / 'spec.yaml')
    result = RUNNER.invoke(app, ['launch', '--types.researcher.model', '0123', target,
                                 '--dry-run', '--json'])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)['types']['researcher']['model'] == '0123'
    result = RUNNER.invoke(app, ['launch', target, '--skip_preflight'])
    assert result.exit_code == 2 and '--skip_preflight' in result.output
    run = tmp_path / 'run'
    assert RUNNER.invoke(app, ['init', str(run), '--from', str(src)]).exit_code == 0
    monkeypatch.setenv('LEGION_RUN_DIR', str(run))
    for command in ('update', 'serve'):
        result = RUNNER.invoke(app, [command, target, '--dry-run', '--json'])
        assert result.exit_code == 0, result.output
        json.loads(result.stdout)
    result = RUNNER.invoke(app, ['spec', 'schema', 'types', '--swarm', '--json'])
    assert result.exit_code == 0 and '--types.<key>.replicas' in result.output
    result = RUNNER.invoke(app, ['launch', '--run', str(run), '--types.researcher.model', '0123',
                                 '--dry-run', '--json'])
    assert result.exit_code == 0, result.output


def test_placeholder_types_and_sources(tmp_path):
    from legion.specrender import render, substitute

    assert substitute({'a': '${X}', 'b': '${Y}'}, {'X': '0123', 'Y': '10:20'}) == {
        'a': '0123', 'b': '10:20'}
    file = tmp_path / 'spec.yaml'
    file.write_text('compute: local\ncomms:\n  board: space\n')
    sources = {}
    result = render(file, sources=sources, overrides={'compute': {'worker_unknown_after': '30s'},
                                                      'comms': {'board': 'local'}})
    assert result['compute']['kind'] == 'local'
    assert sources['comms.board'] == 'CLI override'
    assert '${BOARD_URL}' not in str(result)


def test_init_dry_run_profile_and_secrets(tmp_path):
    source = _folder(tmp_path)
    run = tmp_path / 'run'
    missing = RUNNER.invoke(app, ['init', str(run), '--from', str(source), '--dry-run',
                                  '--profile', str(tmp_path / 'missing')])
    assert missing.exit_code != 0 and 'no such file' in missing.output
    secret = tmp_path / 'secrets.env'
    secret.write_text('HF_TOKEN=private-value\n')
    secret.chmod(0o644)
    bad = RUNNER.invoke(app, ['init', str(run), '--from', str(source), '--dry-run',
                              '--secrets', str(secret)])
    assert bad.exit_code != 0 and 'private-value' not in bad.output
    secret.chmod(0o600)
    good = RUNNER.invoke(app, ['init', str(run), '--from', str(source), '--dry-run', '--json',
                               '--secrets', str(secret)])
    assert good.exit_code == 0 and 'private-value' not in good.output


def test_local_process_receives_and_loads_overrides(tmp_path, monkeypatch):
    from legion import ops
    from legion.controller import localrun
    from tests.conftest import make_spec

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LEGION_STATE_URL", raising=False)
    spec = make_spec()
    spec.compute.kind = 'local'
    data = spec.model_dump(mode='json')
    data['types']['researcher']['model'] = '${MODEL}'
    data['bucket_id'] = 'runs'
    path = tmp_path / 'spec.yaml'
    path.write_text(yaml.safe_dump(data))
    seen = []

    def popen(cmd, **kwargs):
        seen.extend(cmd)
        raise RuntimeError('captured')

    monkeypatch.setattr(ops.subprocess, 'Popen', popen)
    patch = {'types': {'researcher': {'model': '0123'}}}
    with pytest.raises(RuntimeError, match='captured'):
        ops.start_local(spec, str(path), env={}, overrides=patch)
    encoded = seen[seen.index('--spec-overrides') + 1]
    assert json.loads(encoded) == patch
    result = RUNNER.invoke(localrun.app, [str(path), '--no-apply', '--spec-overrides', encoded,
                                          '--data-dir', str(tmp_path / 'local')])
    assert 'unset variables' not in result.output
    assert 'requires LEGION_STATE_URL' in result.output
