"""The public CLI resolves spec overrides without contacting a controller."""
import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from legion.cli import app
from tests.test_rundir import _folder

RUNNER = CliRunner()
SPEC = Path(__file__).resolve().parents[1] / 'experiments/aops-math/team.yaml'
BASE = ['launch', str(SPEC), '--dry-run', '--json', '--model', '0123',
        '--inference.urls', 'http://one/v1', '--task.selector', '1.0']


def test_dry_run_overrides_placeholders_and_types(tmp_path, monkeypatch):
    for key in ('MODEL', 'SERVER_URL', 'TASK_ID'):
        monkeypatch.delenv(key, raising=False)
    source = tmp_path / 'required.yaml'
    source.write_text(SPEC.read_text().replace('${SERVER_URL:-http://localhost:8000/v1}', '${SERVER_URL}')
                      .replace('${TASK_ID:-1e0f5b785c687e40}', '${TASK_ID}')
                      .replace('team_file: team.md', f'team_file: {SPEC.parent / "team.md"}'))
    args = ['launch', str(source), *BASE[2:]]
    result = RUNNER.invoke(app, [*args, '--inference.urls=http://two/v1',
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
    assert spec['inference']['urls'] == ['http://one/v1', 'http://two/v1']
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
    old_env = (run / 'run.env').read_bytes()
    failed = RUNNER.invoke(app, ['init', str(run), '--types.researcher.replicas', 'invalid',
                                  '--types.researcher.env.NEW', '${NEW_VAR}'])
    assert failed.exit_code != 0
    assert (run / 'run.env').read_bytes() == old_env
    failed = RUNNER.invoke(app, ['init', str(run), '--types.researcher.replicas', '-1',
                                  '--types.researcher.env.NEW', '${NEW_VAR}'])
    assert failed.exit_code != 0 and 'must be >= 0' in failed.output
    assert (run / 'run.env').read_bytes() == old_env
    assert 'updated' in result.output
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
    assert sources['comms.board'] == 'spec override (profile or CLI)'
    assert '${BOARD_URL}' not in str(result)


def test_init_dry_run_profile_and_secrets(tmp_path):
    source = _folder(tmp_path)
    run = tmp_path / 'run'
    missing = RUNNER.invoke(app, ['init', str(run), '--from', str(source), '--dry-run',
                                  '--profile', str(tmp_path / 'missing')])
    assert missing.exit_code != 0 and 'no such file' in missing.output
    secret = tmp_path / 'secrets.env'
    data = yaml.safe_load((source / 'spec.yaml').read_text())
    data['types']['researcher']['model'] = '${HF_TOKEN}'
    (source / 'spec.yaml').write_text(yaml.safe_dump(data))
    secret.write_text('HF_TOKEN=private-value #private-suffix\n')
    secret.chmod(0o644)
    bad = RUNNER.invoke(app, ['init', str(run), '--from', str(source), '--dry-run',
                              '--secrets', str(secret)])
    assert bad.exit_code != 0 and 'private-value' not in bad.output
    secret.chmod(0o600)
    good = RUNNER.invoke(app, ['init', str(run), '--from', str(source), '--dry-run', '--json',
                               '--secrets', str(secret)])
    assert good.exit_code == 0 and 'private-value' not in good.output
    assert '[REDACTED]' in good.output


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


def test_dry_run_role_spec_round_trips(tmp_path):
    from legion.harbor.spec import Spec
    from legion.models import load_spec_yaml

    data = load_spec_yaml(SPEC.read_text())
    data['model'] = 'Qwen/Qwen3.5-9B'
    data['task']['selector'] = 'math-123'
    data['inference']['urls'] = ['http://host/v1']
    data['agents'] = {'roles': {'lead': {'count': 1, 'harness': 'pi',
                                          'environment': {'backend': 'podman'}}}}
    data.pop('harness', None)
    data.pop('environment', None)
    data.pop('selector', None)  # a one-agent team has nothing to select among
    path = tmp_path / 'spec.yaml'
    path.write_text(yaml.safe_dump(data))
    result = RUNNER.invoke(app, ['launch', str(path), '--dry-run', '--json'])
    assert result.exit_code == 0, result.output
    output = json.loads(result.stdout)
    assert 'harness' not in output and 'environment' not in output
    Spec.model_validate(output)


def test_list_union_literals_dicts_and_invalid_paths():
    from legion.models import SwarmSpec
    from legion.speccli import parse

    assert parse(['--types.red.tools', 'comms:post'], SwarmSpec)['types']['red']['tools'] == ['comms:post']
    assert parse(['--types.red.tools', 'all'], SwarmSpec)['types']['red']['tools'] == 'all'
    assert parse(['--spawn.lead.types', '{a: 1}', '--spawn.lead.types', '{b: 2}']) == {
        'spawn': {'lead': {'types': {'a': 1, 'b': 2}}}}
    with pytest.raises(ValueError, match='cannot mix'):
        parse(['--spawn.lead.types', '{a: 1}', '--spawn.lead.types', 'b'])
    with pytest.raises(ValueError, match='unknown spec field'):
        parse(['--agents.roles..count', '1'])


def test_boolean_null_separator_suggestions_and_empty_sources(tmp_path):
    from pydantic import ValidationError

    from legion.harbor.spec import Spec
    from legion.speccli import validation_lines
    from legion.specrender import render

    source = _folder(tmp_path)
    target = str(source / 'spec.yaml')
    for value in ('null', '~'):
        result = RUNNER.invoke(app, ['launch', target, '--types.researcher.comms', value,
                                     '--dry-run', '--json'])
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout)['types']['researcher']['comms'] is None
    result = RUNNER.invoke(app, ['launch', '--', '--model', '--dry-run'])
    assert 'expected a spec flag' not in result.output
    try:
        Spec.model_validate({'model': 'm', 'task': {'repo': 'a', 'selector': 'x'},
                             'agents': {'roles': {'red-team': {'counnt': 1}}}})
    except ValidationError as error:
        assert any('--agents.roles.red-team.count?' in line for line in validation_lines(error))
    else:
        pytest.fail('expected validation error')
    sources = {}
    render(target, sources=sources, overrides={'types': {'researcher': {'env': {}}}})
    assert sources['types.researcher.env'] == 'spec override (profile or CLI)'


def test_launch_ref_uses_checked_out_schema(tmp_path):
    import subprocess

    source = _folder(tmp_path)
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    subprocess.run(['git', '-C', str(tmp_path), 'add', 'exp'], check=True)
    subprocess.run(['git', '-C', str(tmp_path), '-c', 'user.name=Test', '-c',
                    'user.email=test@example.com', 'commit', '-qm', 'spec'], check=True)
    (source / 'spec.yaml').write_text('task:\n  repo: a\n  selector: b\n')
    result = RUNNER.invoke(app, ['launch', str(source), '--ref', 'HEAD',
                                 '--types.researcher.model', '0123', '--dry-run', '--json'])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)['types']['researcher']['model'] == '0123'
    result = RUNNER.invoke(app, ['launch', 'my-swarm', '--types.researcher.replicas', '2'])
    assert 'spec overrides and --dry-run require' in result.output


def test_init_overrides_use_model_before_validators(tmp_path):
    import warnings

    source = _folder(tmp_path)
    data = yaml.safe_load((source / 'spec.yaml').read_text())
    data['types']['researcher']['loop'] = {'prompt': 'continue'}
    (source / 'spec.yaml').write_text(yaml.safe_dump(data))
    run = tmp_path / 'run'
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = RUNNER.invoke(app, ['init', str(run), '--from', str(source), '--compute', 'local',
                                     '--inference.reasoning_effort=',
                                     '--types.researcher.loop.while', '{max_rounds: 5}'])
    assert result.exit_code == 0, result.output
    assert not any(type(w.message).__name__ == 'UnsupportedFieldAttributeWarning' for w in caught)
    saved = yaml.safe_load((run / 'experiment/spec.yaml').read_text())
    assert saved['compute'] == 'local'
    assert saved['inference']['reasoning_effort'] == ''


@pytest.mark.parametrize('which', ['profile', 'cluster', 'run'])
def test_init_dry_run_malformed_env_fails_cleanly(tmp_path, which):
    source = _folder(tmp_path)
    run = tmp_path / 'run'
    run.mkdir()
    target = tmp_path / 'profile.env' if which == 'profile' else run / f'{which}.env'
    target.write_text('invalid environment line\n')
    args = ['init', str(run), '--from', str(source), '--dry-run']
    if which == 'profile':
        args += ['--profile', str(target)]
    result = RUNNER.invoke(app, args)
    assert result.exit_code == 1
    assert 'expected NAME=value' in result.output
    assert 'Traceback' not in result.output


def test_init_partial_substitution_handles_shared_and_string_placeholders(tmp_path, monkeypatch):
    monkeypatch.delenv('DUAL', raising=False)
    source = _folder(tmp_path)
    path = source / 'spec.yaml'
    data = yaml.safe_load(path.read_text())
    data['types']['researcher']['env']['WITH_DEFAULT'] = '${DUAL:-fallback}'
    data['types']['researcher']['env']['WITHOUT_DEFAULT'] = '${DUAL}'
    path.write_text(yaml.safe_dump(data))
    run = tmp_path / 'run'
    result = RUNNER.invoke(app, ['init', str(run), '--from', str(source),
                                 '--types.researcher.env', '{}'])
    assert result.exit_code == 1  # the required variable still needs a value
    assert 'invalid spec overrides' not in result.output
    assert (run / 'run.env').is_file()
    assert 'DUAL' in result.output


def test_harbor_init_accepts_shorthand_and_empty_effort_offline(tmp_path, monkeypatch):
    from legion.harbor import sources

    async def pin_tasks(settings, names):
        return {'registry_commit': 'a' * 40, 'dataset': 'sample@1',
                'task': {'git_url': 'https://huggingface.co/datasets/a/b', 'path': 'tasks/x',
                         'git_commit_id': 'b' * 40}}

    async def verify_waits(task):
        return {'verify_wait': 30, 'agent_env_wait': 30}

    monkeypatch.setattr(sources, 'pin_tasks', pin_tasks)
    monkeypatch.setattr(sources, 'verify_waits', verify_waits)
    monkeypatch.delenv('NEVER_SET_TEST_KEY', raising=False)
    source = tmp_path / 'experiment'
    source.mkdir()
    (source / 'spec.yaml').write_text('''name: team
model: Qwen/Qwen3.5-9B
inference:
  urls: [http://localhost:8000/v1]
  api_key_env: NEVER_SET_TEST_KEY
task:
  repo: a/b
  selector: x
agents:
  count: 1
environment:
  backend: podman
''')
    result = RUNNER.invoke(app, ['init', str(tmp_path / 'run'), '--from', str(source),
                                 '--compute', 'local', '--inference.reasoning_effort='])
    assert result.exit_code == 0, result.output
