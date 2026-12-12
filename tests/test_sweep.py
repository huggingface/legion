import contextlib
import hashlib
import json
import os
import shutil
import sys
import time
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from subprocess import CompletedProcess, check_output
from threading import Event
from types import SimpleNamespace

import httpx
import huggingface_hub
import pytest
import yaml
from huggingface_hub.utils import httpx as hf_httpx
from typer.testing import CliRunner

import legion
from legion import client, evidence, export, hub_retry, latency, ops, results, rundir, sweep
from legion.cli import app
from legion.controller.preflight import PreflightReport
from legion.harbor import sources
from legion.harbor.results import write_json
from legion.models import SwarmSpec
from legion.results import Outcome
from legion.selector import select
from legion.specrender import read_env_file
from legion.sweep import Attempt, make_plan

from .conftest import HARBOR, make_spec
from .harbor import fake_worker
from .test_export import trial_result
from .test_rundir import FakeBucket
from .worker_fakes import MemoryStore


@pytest.fixture(autouse=True)
def fake_bucket_info(monkeypatch):
    monkeypatch.setattr(huggingface_hub.HfApi, "bucket_info", lambda self, bucket_id: None)


@pytest.fixture
def matrix(tmp_path):
    experiment = tmp_path / "experiment"
    experiment.mkdir()
    (experiment / "spec.yaml").write_text("""\
name: one-run
compute: slurm
bucket_id: example/sweep
task:
  repo: example/tasks
  selector: original
  revision: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
model: test-model
agents:
  count: 1
inference:
  urls: [http://model.example/v1]
loop:
  prompt: solve
  while:
    until: 30s
    max_rounds: 1
""")
    path = experiment / "sweep.yaml"
    path.write_text("""\
run_timeout: 10s
max_runs: 2
matrix:
  trial:
    a:
      task:
        selector: task-a
    b:
      task:
        selector: task-b
""")
    return path


def _record(root, matrix, phase):
    plan = make_plan(matrix)
    root.mkdir()
    write_json(root / "sweep.json", {"id": "test", "fingerprint": plan.fingerprint})
    cell = plan.cells[0]
    run = root / cell.key / f"sweep-test-{cell.key}-r0"
    run.mkdir(parents=True)
    write_json(run / "attempt.json", Attempt(phase=phase).model_dump())
    return plan, run


def _worker_record(run, *, worker="worker-1", agents=("agent-001",), job="555",
                   incarnation="inc-1", exit="drained", **extra):
    path = run / "results" / run.name / results.WORKERS / worker / f"{incarnation}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, {"worker": worker, "job_id": job, "exit": exit, "agents": list(agents), **extra})
    return path


def test_plan_resolves_variants_without_creating_run_directories(matrix, tmp_path):
    root = tmp_path / "runs"
    command = ["sweep", str(matrix), "--root", str(root), "--plan"]
    runner = CliRunner()
    first = runner.invoke(app, command)
    second = runner.invoke(app, command)
    assert first.exit_code == second.exit_code == 0, first.output
    assert first.output == second.output
    cells = json.loads(first.output)
    assert [c["selector"] for c in cells] == ["task-a", "task-b"]
    assert all(c["agents"] == 1 and c["revision"] == "a" * 40 for c in cells)
    assert not root.exists()


def test_repo_id_in_spec_and_sweep_fingerprint(matrix):
    original = make_plan(matrix)
    assert all(cell.spec.task.repo == "example/tasks" for cell in original.cells)
    assert original.fingerprint == make_plan(matrix).fingerprint
    spec_path = matrix.parent / "spec.yaml"
    spec_path.write_text(spec_path.read_text().replace("example/tasks", "example/other-tasks"))
    edited = make_plan(matrix)
    assert all(cell.spec.task.repo == "example/other-tasks" for cell in edited.cells)
    assert edited.fingerprint != original.fingerprint
    assert all(a.fingerprint != b.fingerprint
               for a, b in zip(edited.cells, original.cells, strict=True))


def _token_summary(path, tasks, arms=('team-run',)):
    write_json(path, {'format': 'legion-summary/1',
                      'arms': {arm: {'kind': 'team'} for arm in arms},
                      'per_task': [{'task': task, 'arms': {arm: {'output_tokens': count} for arm in arms}}
                                   for task, count in tasks]})


@pytest.mark.parametrize("format", ["directory", "summary", "index", "index-directory"])
def test_match_tokens_uses_task_totals_and_subtracts_final_budget(matrix, tmp_path, format):
    spec_path = matrix.parent / 'spec.yaml'
    spec = yaml.safe_load(spec_path.read_text())
    spec['loop']['while']['agent_output_tokens'] = 555
    spec['loop']['final'] = {'prompt': 'finish', 'agent_output_tokens': 10}
    spec_path.write_text(yaml.safe_dump(spec))
    folder = tmp_path / 'team'
    folder.mkdir()
    tasks = [('namespace/task-a', 40.6), ('task-b', 8)]
    path = folder / ('index.jsonl' if format.startswith('index') else 'summary.json')
    if format.startswith('index'):
        # Both rows in each team run carry the same run total. Count it once.
        path.write_text(''.join(json.dumps({'job': f'run-{task.rsplit("/", 1)[-1]}', 'agent': agent, 'trial': 't1',
                                           'task': task, 'mode': 'team', 'planned_agents': 2, 'reward': 1,
                                           'tokens': {'output': count, 'total_input': 50}}) + '\n'
                                for task, count in tasks for agent in ('a', 'b')))
    else:
        _token_summary(path, tasks)
    source = folder if format.endswith('directory') else path
    plain = make_plan(matrix)
    matched = make_plan(matrix, match_tokens=source,
                        overrides={'loop': {'while': {'agent_output_tokens': 999}}})
    assert [cell.spec.loop.while_.agent_output_tokens for cell in plain.cells] == [555, 555]
    assert [cell.spec.loop.while_.agent_output_tokens for cell in matched.cells] == [31, 1]
    assert [cell.raw['loop']['while']['agent_output_tokens'] for cell in matched.cells] == [31, 1]
    assert [cell.spec.loop.final.agent_output_tokens for cell in matched.cells] == [10, 10]


def test_match_tokens_cli_and_fingerprints_follow_budgets(matrix):
    folder = matrix.parent / 'export'
    folder.mkdir()
    summary = folder / 'summary.json'
    tasks = [('math/task-a', 32), ('task-b', 48)]
    _token_summary(summary, tasks)
    first = make_plan(matrix, match_tokens=folder)
    response = CliRunner().invoke(app, ['sweep', str(matrix), '--plan', '--match-tokens', str(folder)])
    assert response.exit_code == 0, response.output
    assert [r['fingerprint'] for r in json.loads(response.output)] == [c.fingerprint for c in first.cells]
    _token_summary(summary, list(reversed(tasks)))
    again = make_plan(matrix, match_tokens=folder)
    assert first.fingerprint == again.fingerprint
    assert first.source_hash == again.source_hash
    assert [c.spec.loop.while_.agent_output_tokens for c in again.cells] == [32, 48]
    _token_summary(summary, [('task-a', 33), tasks[1]])
    changed = make_plan(matrix, match_tokens=folder)
    assert changed.fingerprint != first.fingerprint
    assert changed.cells[0].fingerprint != first.cells[0].fingerprint
    assert changed.cells[1].fingerprint == first.cells[1].fingerprint


@pytest.mark.parametrize("tasks,arms,reason", [
    ([('task-a', 10)], ('team-run',), "task 'task-b' is missing"),
    ([('task-a', 10), ('task-b', None)], ('team-run',), 'positive output_tokens'),
    ([('task-a', 10), ('task-b', 0)], ('team-run',), 'positive output_tokens'),
    ([('task-a', 10), ('task-b', 10)], ('team-a', 'team-b'), 'unambiguous team arm'),
    ([('task-a', 10), ('other/task-a', 10), ('task-b', 20)], ('team-run',), "ambiguous task 'task-a'"),
])
def test_match_tokens_rejects_missing_or_ambiguous_evidence(matrix, tmp_path, tasks, arms, reason):
    summary = tmp_path / 'summary.json'
    _token_summary(summary, tasks, arms)
    with pytest.raises(ValueError, match=reason):
        make_plan(matrix, match_tokens=summary)


def test_match_tokens_selects_single_team_arm_and_requires_a_loop(matrix, tmp_path):
    summary = tmp_path / 'summary.json'
    _token_summary(summary, [('task-a', 20), ('task-b', 24)])
    doc = json.loads(summary.read_text())
    doc['arms']['Team@4'] = {'kind': 'serial'}
    doc['per_task'][0]['arms']['Team@4'] = {'output_tokens': 8}
    write_json(summary, doc)
    matched = make_plan(matrix, match_tokens=summary)
    assert [c.spec.loop.while_.agent_output_tokens for c in matched.cells] == [20, 24]
    for overrides in ({'loop': None}, {'loop': {'while': None}}):
        with pytest.raises(ValueError, match=r'requires loop\.while'):
            make_plan(matrix, match_tokens=summary, overrides=overrides)


def test_match_tokens_renders_task_selectors_and_matches_role_specific_loops(matrix, tmp_path, monkeypatch):
    spec_path = matrix.parent / "spec.yaml"
    raw = yaml.safe_load(spec_path.read_text())
    loop = raw.pop("loop")
    loop["final"] = {"prompt": "finish", "agent_output_tokens": "${FINAL_BUDGET}"}
    raw["agents"] = {"roles": {"solo": {"count": 1, "loop": loop}}}
    spec_path.write_text(yaml.safe_dump(raw))
    matrix.write_text(matrix.read_text().replace("selector: task-a", "selector: ${MATCH_TASK}"))
    monkeypatch.setenv("MATCH_TASK", "other/task-a")
    monkeypatch.setenv("FINAL_BUDGET", "10")
    summary = tmp_path / "summary.json"
    _token_summary(summary, [("math/task-a", 20), ("task-b", 24)])
    with pytest.raises(ValueError, match="task 'other/task-a' is missing"):
        make_plan(matrix, match_tokens=summary)
    monkeypatch.setenv("MATCH_TASK", "math/task-a")
    matched = make_plan(matrix, match_tokens=summary)
    assert [c.spec.agents.roles["solo"].loop.while_.agent_output_tokens for c in matched.cells] == [10, 14]
    assert "loop" not in matched.cells[0].raw
    assert matched.cells[0].raw["agents"]["roles"]["solo"]["loop"]["final"]["agent_output_tokens"] == "${FINAL_BUDGET}"


@pytest.mark.parametrize('matched', [False, True])
def test_pinned_task_resolution_is_reused_across_preparations(matrix, tmp_path, monkeypatch, matched):
    calls = []

    async def pin_tasks(settings, names):
        calls.append(settings.selector)
        return {"registry_commit": "a" * 40, "dataset": "sample@1",
                "task": {"git_url": "https://huggingface.co/datasets/a/b", "path": "tasks/x",
                         "git_commit_id": "b" * 40}}

    async def verify_waits(task):
        return {"verify_wait": 30, "agent_env_wait": 30}

    monkeypatch.setattr(sources, "pin_tasks", pin_tasks)
    monkeypatch.setattr(sources, "verify_waits", verify_waits)
    monkeypatch.setenv("HF_TOKEN", "test-only")
    monkeypatch.setattr(rundir, "bucket_store", lambda url, token: FakeBucket())
    monkeypatch.setattr(rundir, "check_providers", lambda spec, env, **kwargs: rundir.Check("providers", True))
    match_tokens = matrix.parent / "team" if matched else None
    if match_tokens is not None:
        match_tokens.mkdir()
        _token_summary(match_tokens / "summary.json", [("task-a", 100), ("task-b", 200)])
    plan = make_plan(matrix, match_tokens=match_tokens)
    cache = rundir.InitCache()
    for index in range(2):
        run = tmp_path / f"run-{index}"
        run.mkdir()
        sweep._prepare(plan, plan.cells[0], run, None, None, cache)
        if match_tokens is not None:
            spec = yaml.safe_load((run / "experiment/spec.yaml").read_text())
            assert spec["loop"]["while"]["agent_output_tokens"] == 100
            assert not (run / "experiment/team").exists()
            if index == 0:
                match_tokens.rename(tmp_path / "moved-team")
    assert calls == ["task-a"]


def test_read_spec_preserves_transient_oserror_for_sweep(monkeypatch, tmp_path):
    def unavailable(*args, **kwargs):
        raise TimeoutError("Hub timed out")

    monkeypatch.setattr(ops, "render", unavailable)
    with pytest.raises(TimeoutError):
        ops.read_spec(str(tmp_path / "spec.yaml"), task_cache=rundir.InitCache())


def test_staging_excludes_designated_secrets_in_linked_directories(matrix, tmp_path):
    tools = tmp_path / "shared-tools"
    tools.mkdir()
    source = tools / "private.env"
    source.write_text("TEST_TOKEN=dummy\n")
    source.chmod(0o600)
    (tools / "lookup.py").write_text("# ordinary tool input\n")
    (matrix.parent / "tools").symlink_to(tools, target_is_directory=True)
    target = tmp_path / "run" / "experiment"
    rundir.copy_experiment(matrix.parent, target, rundir.InitReport(), exclude=source)
    assert (target / "tools" / "lookup.py").is_file()
    assert not (target / "tools" / source.name).exists()


@pytest.mark.parametrize("kind", ["linked_folder", "absolute_prompt"])
def test_resume_refuses_changed_file_dependencies(matrix, tmp_path, kind):
    spec = matrix.parent / "spec.yaml"
    if kind == "linked_folder":
        external = tmp_path / "shared-tools"
        external.mkdir()
        (matrix.parent / "tools").symlink_to(external, target_is_directory=True)
        spec.write_text(f"{spec.read_text()}tools_dir: tools\n")
        dependency = external / "lookup.py"
    else:
        dependency = tmp_path / "instructions.md"
        spec.write_text(spec.read_text().replace("prompt: solve", f"prompt_file: {dependency}"))
    dependency.write_text("initial\n")
    root = tmp_path / "runs"
    old, _ = _record(root, matrix, "completed")
    dependency.write_text("edited\n")
    new = make_plan(matrix)
    assert [cell.key for cell in old.cells] == [cell.key for cell in new.cells]
    assert new.fingerprint != old.fingerprint
    result = CliRunner().invoke(app, ["sweep", str(matrix), "--root", str(root)])
    assert result.exit_code == 1
    assert "the sweep inputs changed" in result.output


def test_default_tools_and_resources_affect_fingerprint(matrix, tmp_path):
    package = tmp_path / "installed" / "legion"
    shutil.copytree(Path(legion.__file__).parent, package, ignore=shutil.ignore_patterns("__pycache__"))
    env = {**os.environ, "PYTHONPATH": str(package.parent), "PYTHONDONTWRITEBYTECODE": "1"}
    command = [sys.executable, "-c", "from legion.cli import app; app()",
               "sweep", str(matrix), "--plan"]
    original = json.loads(check_output(command, env=env))
    for filename in ("tools/message_board.py", "resources/message_board.py"):
        module = package / "harbor" / "builtin" / filename
        with module.open("a") as file:
            file.write("\n# locally changed built-in\n")
        changed = json.loads(check_output(command, env=env))
        assert [cell["cell"] for cell in original] == [cell["cell"] for cell in changed]
        assert original != changed
        original = changed


@pytest.mark.parametrize("dummy", ["example-file-credential", """escaped-quote-'\"-\\-suffix""",
                                   "prefix-file-secret-" + "x" * 120 + "-suffix-file-secret"])
def test_plan_redacts_values_loaded_from_the_secrets_file(matrix, tmp_path, dummy):
    spec = matrix.parent / "spec.yaml"
    spec.write_text(spec.read_text().replace("inference:", "inference:\n  api_key_env: ${FILE_KEY}"))
    secrets = tmp_path / "secrets.env"
    secrets.write_text(f"FILE_KEY={dummy}\n")
    secrets.chmod(0o600)
    result = CliRunner().invoke(app, ["sweep", str(matrix), "--secrets", str(secrets), "--plan"])
    assert result.exit_code == 1
    assert "api_key_env" in result.output
    assert "input_value" not in result.output
    assert dummy[:15] not in result.output
    assert dummy[-14:] not in result.output


def test_unconfirmed_submission_blocks_new_cells_without_submitting(matrix, tmp_path, monkeypatch):
    root = tmp_path / "runs"
    _, run = _record(root, matrix, "launching")

    def slurm(*argv):
        assert argv[0] == "squeue", argv
        return CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(ops, "_slurm", slurm)
    result = CliRunner().invoke(app, ["sweep", str(matrix), "--root", str(root)])
    assert result.exit_code == 1
    assert "launch outcome unknown" in result.output
    rows = [json.loads(line) for line in (root / "rows.jsonl").read_text().splitlines()]
    assert [(row["status"], row["selected_attempt"]) for row in rows] == [
        ("launching", str(run.relative_to(root))), ("pending", None),
    ]


@pytest.mark.parametrize("scenario", [None, "replaced", "execution", "failed_step", "rollover"])
def test_resume_adopts_existing_swarm_and_keeps_run_evidence(matrix, tmp_path, monkeypatch, scenario):
    root = tmp_path / "runs"
    plan, run = _record(root, matrix, "launching")
    # The other matrix cell is done already and must not be submitted or resumed.
    other = root / plan.cells[1].key / f"sweep-test-{plan.cells[1].key}-r0"
    other.mkdir(parents=True)
    write_json(other / "attempt.json", Attempt(phase="completed").model_dump())
    host = run / "hosts" / "controller.host"
    host.parent.mkdir()
    host.write_text("https://controller.example")
    artifact = run / "results" / run.name / "agent-001" / "trials" / "t1" / "result.json"
    artifact.parent.mkdir(parents=True)
    trial = {"exception_info": None, "verifier_result": {"rewards": {"reward": 0.0}}}
    if scenario == "rollover":
        write_json(artifact, {"exception_info": {"exception_type": "AgentTimeoutError"}})
        artifact = artifact.parents[1] / "t10" / "result.json"
        artifact.parent.mkdir()
    if scenario == "failed_step":
        trial["step_results"] = [{"exception_info": {"exception_type": "AgentTimeoutError"}}]
    write_json(artifact, trial)
    _worker_record(run)
    released, ended = False, False

    def http(request):
        nonlocal released
        path = request.url.path
        if path == "/healthz":
            return httpx.Response(200, json={"ok": True, "process": 123})
        if path == f"/swarms/{run.name}":
            return httpx.Response(200, json={"spec": {"compute": {"kind": "slurm"}}, "status": {
                "agents_total": 1, "pending_prompts": 0,
                "released": {"unsynced": {}} if released else None,
                "types": {"role": {"loop": {"state": "done"}, "replicas": 1, "health": "ok",
                                   "agents_by_state": {"idle": 1}}},
            }})
        if path == "/workers":
            return httpx.Response(200, json=[{
                "id": "worker-1", "job_id": None if released else "555", "agents": ["agent-001"],
                "crashes": 0,
            }])
        if path == f"/swarms/{run.name}/loop":
            reason = "errors" if scenario == "execution" else "max_rounds"
            return httpx.Response(200, json=[{"per_agent": {"agent-001": {"done_reason": reason}}}])
        if path == f"/swarms/{run.name}/pause":
            assert json.loads(request.content)["release"] is True
            released = True
            return httpx.Response(200, json={})
        if path == "/swarms":
            return httpx.Response(200, json=[{"swarm": run.name, "released": released}])
        if path == "/checkpoint":
            return httpx.Response(200, json={"files": 1})
        pytest.fail(f"unexpected controller call {request.method} {path}")

    def slurm(*argv):
        nonlocal ended
        controller = ops._job_name("controller", run)
        stdout = ""
        if argv[0] == "squeue":
            if controller in argv[argv.index("-n") + 1].split(",") and not ended:
                stdout = "RUNNING\n"
        elif argv[0] == "scancel":
            assert controller in argv
            ended = True
        elif argv[0] == "sacct":
            stdout = "worker-1|555|COMPLETED|0:0\n"
            if scenario == "replaced":
                stdout += "worker-1|554|PREEMPTED|0:75\n"
        else:
            pytest.fail(f"unexpected scheduler call {argv}")
        return CompletedProcess(argv, 0, stdout, "")

    monkeypatch.setattr(client, "connect", lambda _: httpx.Client(
        base_url="https://controller.example", transport=httpx.MockTransport(http),
    ))
    monkeypatch.setattr(ops, "_slurm", slurm)
    result = CliRunner().invoke(app, ["sweep", str(matrix), "--root", str(root)])
    failed = scenario in {"replaced", "execution", "failed_step"}
    assert result.exit_code == int(failed), result.output
    assert released and ended
    row, previous = [json.loads(line) for line in (root / "rows.jsonl").read_text().splitlines()]
    assert len(row["attempts"]) == len(previous["attempts"]) == 1
    assert previous["status"] == "completed"
    assert row["status"] == ("infrastructure_failure" if failed else "completed")
    if failed:
        assert row["artifacts"] is None
    else:
        assert (root / row["artifacts"] / "agent-001" / "trials" / artifact.parent.name
                / "result.json").samefile(artifact)
    # legion.results names the attempt as the row does
    r = results.load(run)
    assert (r.run_id, r.attempt_id, r.attempt) == (row["run_id"], run.name, 0)
    assert row["run_id"] == f"sweep-test-{plan.cells[0].key}"
    assert [a["attempt_id"] for a in row["attempts"]] == [run.name]


@pytest.mark.parametrize("mode,started,winner_reward,peer_error,expected", [
    ("team", 4, 1, None, 1.0),
    ("team", 4, 0, None, 0.0),
    ("team", 1, 1, None, 1.0),
    ("team", 1, 0, None, None),
    ("team", 4, 1, "AgentTimeoutError", None),
    ("team", 4, 1, "CancelledError", 1.0),
    ("team", 4, 1, "not-started", 1.0),
    ("team", 4, 0, "CancelledError", None),
    ("serial", 1, 1, None, 1.0),
    ("team", 1, 1, "replaced-winner", None),
    ("team", 1, 1, "cancelled-allocation", 1.0),
    ("team", 2, 1, "cancelled-worker", 1.0),
    ("team", 2, 1, "externally-terminated-worker", None),
    ("team", 1, 1, "peer-node-fail", None),
])
def test_maze_sweep_accounts_for_success_release(tmp_path, monkeypatch, mode, started,
                                                  winner_reward, peer_error, expected):
    """The CLI resumes an auto-released cell, waits for grades, and scores the maze outcome."""
    source = Path(__file__).resolve().parents[1] / "experiments/s3-maze"
    experiment = shutil.copytree(source, tmp_path / "experiment")
    matrix = experiment / f"sweep-{mode}.yaml"
    data = yaml.safe_load(matrix.read_text())
    data["infrastructure_retries"] = 0
    data["matrix"]["problem"] = {"maze-t01": {"task": {"selector": "maze-t01"}}}
    matrix.write_text(yaml.safe_dump(data))
    monkeypatch.setenv("SERVER_URL", "http://model.example/v1")
    monkeypatch.setenv("BUCKET_ID", "ns/results")
    monkeypatch.delenv("N", raising=False)
    monkeypatch.setattr(ops, "_sleep", lambda _: None)
    plan, run = _record(tmp_path / "runs", matrix, "running")
    spec = plan.cells[0].spec
    assert spec.stop_on_success and spec.success_check.service == "maze"
    assert spec.loop.while_.max_rounds == 6
    names = list(spec.agents.roster())
    (run / "experiment").mkdir()
    write_json(run / "experiment/spec.yaml", spec.model_dump(mode="json") | {"name": run.name})
    (run / "hosts").mkdir()
    (run / "hosts/controller.host").write_text("https://controller.example")
    base = run / "results" / run.name
    winner = names[0]
    task_success = {"agent": winner, "trial_id": f"{run.name}-{winner}-t1", "verification": "pending"}
    # An early solve may have drained before the first driver poll.
    drained = started < len(names)
    accounted = False
    stopped = False
    worker_reads = 0
    terminated_peer = peer_error in {"cancelled-worker", "externally-terminated-worker"}

    def keep_results():
        for index, agent in enumerate(names[:started]):
            trial = base / agent / "trials" / f"{run.name}-{agent}-t1"
            if peer_error == "not-started" and index == 1:
                trial.mkdir(parents=True)
                write_json(trial / "config.json", {})
            elif peer_error and index == 1:
                error = "CancelledError" if peer_error.endswith("-worker") else peer_error
                trial_result(trial, trial.name, reward=None, error=error)
            else:
                trial_result(trial, trial.name, reward=winner_reward if index == 0 else 0)
        peer_slot = terminated_peer or peer_error in {"cancelled-allocation", "peer-node-fail"}
        _worker_record(run, agents=names[:1] if peer_slot else names)
        if peer_error == "replaced-winner":
            _worker_record(run, agents=[winner], job="554", incarnation="old")
        if peer_slot:
            launch = run / "launch" / f"worker-2-{'a' * 32}.env"
            launch.parent.mkdir(parents=True)
            launch.write_text("WORKER_ID=worker-2\n")
        if terminated_peer:
            marker = run / "launch/cancelled/556"
            marker.parent.mkdir()
            marker.touch()
            cancelled = datetime.fromtimestamp(marker.stat().st_mtime, UTC)
            requested = cancelled + timedelta(seconds=1 if peer_error == "cancelled-worker" else -1)
            _worker_record(run, worker="worker-2", job="556", agents=names[1:],
                           incarnation="a" * 32, exit="preempted", exit_reason="command",
                           exit_requested_at=(cancelled - timedelta(seconds=20)).isoformat(),
                           preempt_reason="SIGTERM", preempt_requested_at=requested.isoformat())

    if drained:
        keep_results()

    def http(request):
        nonlocal drained, worker_reads
        route = request.url.path
        if route == "/healthz":
            return httpx.Response(200, json={"ok": True, "process": 123})
        if route == f"/swarms/{run.name}":
            return httpx.Response(200, json={"spec": {"compute": {"kind": "slurm"}}, "status": {
                "agents_total": len(names), "pending_prompts": 0, "success": task_success,
                "released": {"reason": "task_success", "unsynced": {}},
                "types": {"agent": {"loop": {"state": "done"}, "replicas": len(names),
                                    "health": "ok", "agents_by_state": {"working": len(names)}}},
            }})
        if route == "/workers":
            worker_reads += 1
            if not drained and worker_reads == 3:
                keep_results()
                drained = True
            workers = [{"id": "worker-1", "crashes": 0, "agents": names[:1] if terminated_peer else names,
                        "job_id": None if drained else "555"}]
            if terminated_peer:
                workers.append({"id": "worker-2", "crashes": 0, "agents": names[1:], "job_id": None})
            return httpx.Response(200, json=workers)
        if route == "/swarms":
            return httpx.Response(200, json=[{"swarm": run.name, "released": True}])
        if route == "/checkpoint":
            assert drained
            return httpx.Response(200, json={"files": 1})
        pytest.fail(f"unexpected call after success release: {request.method} {route}")

    def slurm(*argv):
        nonlocal stopped, accounted
        controller = ops._job_name("controller", run)
        if argv[0] == "squeue":
            return CompletedProcess(argv, 0, "RUNNING\n" if not stopped and controller in argv[argv.index("-n") + 1].split(",") else "", "")
        if argv[0] == "scancel":
            assert controller in argv and drained
            stopped = True
            return CompletedProcess(argv, 0, "", "")
        assert argv[0] == "sacct" and stopped
        if "-X" not in argv:
            assert argv[argv.index("--jobs") + 1] == "556.batch"
            step = "556.batch|FAILED|75:0" if peer_error and peer_error.endswith("-worker") else ""
            return CompletedProcess(argv, 0, step, "")
        assert "worker-1" in argv[argv.index("--name") + 1].split(",")
        accounted = True
        rows = "worker-1|555|COMPLETED|0:0\n"
        if peer_error in {"cancelled-allocation", "peer-node-fail", "cancelled-worker", "externally-terminated-worker"}:
            assert "worker-2" in argv[argv.index("--name") + 1].split(",")
            state = "NODE_FAIL" if peer_error == "peer-node-fail" else "CANCELLED by 1000"
            rows += f"worker-2|556|{state}|0:0\n"
        return CompletedProcess(argv, 0, rows, "")

    monkeypatch.setattr(client, "connect", lambda _: httpx.Client(
        base_url="https://controller.example", transport=httpx.MockTransport(http)))
    monkeypatch.setattr(ops, "_slurm", slurm)
    result = CliRunner().invoke(app, ["sweep", str(matrix), "--root", str(tmp_path / "runs")])
    assert result.exit_code == int(expected is None), result.output
    assert stopped and accounted
    attempt = Attempt.model_validate_json((run / "attempt.json").read_text())
    assert attempt.success == {"agent": winner, "trial_id": task_success["trial_id"]}
    failure = {"replaced-winner": "worker_replacement", "peer-node-fail": "node_fail",
               "externally-terminated-worker": "worker_terminated"}.get(peer_error)
    assert attempt.failure == (failure or ("missing_or_failed_trials" if expected is None else None))
    if expected is not None:
        arm = "Team@4" if mode == "team" else "serial"
        out = tmp_path / "export"
        export.export(export.local_sources(tmp_path / "runs"), out, export.Secrets(shell=False))
        doc = json.loads((out / "summary.json").read_text())
        assert doc["arms"][arm]["accuracy"]["mean"] == expected
        if started < len(names):
            for path in (tmp_path / "runs", run):
                raw = evidence.summarize(evidence.load_paths([path]))
                assert raw["per_task"][0]["arms"][arm]["accuracy"] == expected


def _fake_cluster(monkeypatch, root: Path, *, crash: bool, egress: bool = False,
                  managed: bool = False, account_failure: bool = False,
                  sampling: dict | None = None, checkpoint=None) -> dict[str, list[dict]]:
    """A fresh sweep attempt's world, faked where tests cannot reach: the Hub (the task pin, the
    bucket check), the model probe, Slurm (each job up at once) and the run's controller, whose
    swarm runs one agent to a 0 reward at once. `crash`: r0's worker crashes. `egress`: r0's
    worker cannot start a Trial (Harbor's egress probe keeps failing), so its agent leaves the
    loop as `egress_probe_failed` with no Trial, and the loop keeps running. `sampling`: what a
    managed run's controller pinned (the Hub's defaults)."""
    monkeypatch.setattr(sources, "resolve_task", fake_worker.resolve)
    monkeypatch.setattr(sources, "task_configs", fake_worker.task_configs)
    monkeypatch.setattr(rundir, "bucket_store", lambda url, token: FakeBucket())

    async def preflight(s, secrets, client, **kwargs):
        return PreflightReport(swarm=s.swarm, ok=True, results=[])

    monkeypatch.setattr("legion.controller.preflight.run_preflight", preflight)
    swarms: dict[str, dict] = {}  # what the run's controller holds: name -> {released}
    jobs: set[str] = set()  # live Slurm job names
    server_rows = {}

    def http(request, env):
        path, parts = request.url.path, request.url.path.split("/")
        name = parts[2] if len(parts) > 2 and parts[1] == "swarms" else None
        if path == "/healthz":
            return httpx.Response(200, json={"ok": True, "process": 1})
        if managed and path == f'/swarms/{name}/servers':
            if request.method == 'POST':
                groups, _ = ops.server_groups(SwarmSpec.model_validate(json.loads(request.content)))
                server_rows[name] = [{'group': group, 'replica': 0, 'job_id': f'server-{name}',
                                      'stage': 'RUNNING', 'state': 'ready', 'model': 'test-model',
                                      'kind': 'hf_jobs', 'flavor': 'a10g-small',
                                      'url': 'http://model.example/v1'} for group in groups]
                return httpx.Response(200, json=server_rows[name])
            if request.method == 'DELETE':
                rows = server_rows.pop(name, [])
                return httpx.Response(200, json={'cancelled': [row['job_id'] for row in rows]})
            return httpx.Response(200, json=server_rows.get(name, []))
        if path == f"/swarms/{name}/preflight":
            return httpx.Response(200, json={"ok": True, "unverified": 0, "results": []})
        if path == f"/swarms/{name}/tools":  # Harbor's built-in tools
            return httpx.Response(200, json={"version": "0" * 16, "tools": []})
        if request.method == "PUT" and path == f"/swarms/{name}":  # created: its worker ran
            submitted = json.loads(request.content)
            count = sum(item['replicas'] for item in submitted['types'].values()) if managed else 1
            swarms[name] = {"released": False, 'spec': submitted, 'count': count}
            if egress and name.endswith("-r0"):
                return httpx.Response(200, json={})
            run = root / name.rsplit("-", 2)[1] / name
            _worker_record(run, agents=[f"agent-{n:03d}" for n in range(1, count + 1)])
            for number in range(1, count + 1):
                agent = f'agent-{number:03d}'
                trial = Path(root, name.rsplit("-", 2)[1], name, "results", name, agent,
                             "trials", f"{name}-{agent}-t1", "result.json")
                trial.parent.mkdir(parents=True)
                write_json(trial, {"exception_info": None, "task_name": "same",
                                   "agent_result": {"n_input_tokens": 5, "n_output_tokens": 10},
                                   "verifier_result": {"rewards": {"reward": 0}}})
                if managed:
                    (trial.parent / 'artifacts/app').mkdir(parents=True)
                    (trial.parent / 'artifacts/app/answer.txt').write_text('answer')
            return httpx.Response(200, json={})
        stuck = egress and name is not None and name.endswith("-r0")  # its Trial never starts
        if path == f"/swarms/{name}" and name in swarms:
            loop = {"state": "running", "agents_done": 1} if stuck else {"state": "done"}
            saved_spec = swarms[name]['spec'] if managed else {"compute": {"kind": "slurm"}}
            if managed:
                for item in saved_spec['types'].values():
                    item['resolved_model'] = {'model_id': item['model'], 'inference': {
                        'urls': ['http://model.example/v1'], 'hf_jobs': {
                            'flavor': 'a10g-small', 'tool_call_parser': 'hermes'}},
                        **(sampling or {})}
            count = swarms[name]['count']
            return httpx.Response(200, json={"spec": saved_spec, "status": {
                "agents_total": count, "pending_prompts": 0,
                "released": {"unsynced": {}} if swarms[name]["released"] else None,
                "types": {"agent": {"loop": loop, "replicas": count, "health": "ok",
                                    "agents_by_state": {"idle": count}}}}})
        if path.startswith("/swarms/") and name not in swarms:
            return httpx.Response(404, json={"detail": "no such swarm"})
        if path == "/workers":
            name = request.url.params["swarm"]
            return httpx.Response(200, json=[{
                "id": "worker-1", "job_id": None if swarms[name]["released"] else "555",
                "agents": [f'agent-{number:03d}' for number in range(1, swarms[name]['count'] + 1)],
                "crashes": int(crash and name.endswith("-r0"))}])
        if path == f"/swarms/{name}/loop":
            reason = "egress_probe_failed" if stuck else "max_rounds"
            return httpx.Response(200, json=[{"per_agent": {"agent-001": {"done_reason": reason}}}])
        if path == f"/swarms/{name}/pause":
            swarms[name]["released"] = True
            return httpx.Response(200, json={})
        if path == "/swarms":
            run = Path(env["LEGION_RUN_DIR"]).name
            return httpx.Response(200, json=[{"swarm": run, "released": swarms[run]["released"]}]
                                  if run in swarms else [])
        if path == "/checkpoint":
            if checkpoint is not None:
                return checkpoint(Path(env["LEGION_RUN_DIR"]))
            return httpx.Response(200, json={"files": 1})
        pytest.fail(f"unexpected controller call {request.method} {path}")

    def slurm(*argv):
        stdout = ""
        if argv[0] == "sbatch":  # the run's controller job: up at once
            jobs.add(argv[argv.index("-J") + 1])
            Path(argv[-1], "hosts", "controller.host").write_text("controller.example:443\n")
            stdout = "123\n"
        elif argv[0] == "squeue" and "-n" in argv:
            stdout = "".join("RUNNING\n" for n in argv[argv.index("-n") + 1].split(",") if n in jobs)
        elif argv[0] == "scancel":
            jobs.difference_update(argv[1:])
        elif argv[0] == "sacct":
            stdout = 'worker-1|555|FAILED|1:0\n' if account_failure else 'worker-1|555|COMPLETED|0:0\n'
        return CompletedProcess(argv, 0, stdout, "")

    monkeypatch.setattr(client, "connect", lambda env: httpx.Client(
        base_url="https://controller.example", transport=httpx.MockTransport(lambda r: http(r, env))))
    monkeypatch.setattr(ops, "_slurm", slurm)
    return server_rows


def test_a_fresh_attempt_and_its_retry_agree_with_legion_results(matrix, tmp_path, monkeypatch):
    """A cell from scratch: r0's worker crashes (an infrastructure failure), r1 completes with
    a 0 reward. Each attempt's receipt, its row and `legion.results` give the same run and
    attempt IDs and agree on the outcome, offline, with the spec's ${VLLM_URL} exported."""
    spec = matrix.parent / "spec.yaml"
    spec.write_text(spec.read_text().replace("urls: [http://model.example/v1]", "urls: ['${VLLM_URL}']"))
    matrix.write_text("infrastructure_retries: 1\nrun_timeout: 10s\nmatrix:\n  trial:\n    a:\n"
                      "      task:\n        selector: task-a\n")
    monkeypatch.setenv("VLLM_URL", "http://model.example/v1")
    root = tmp_path / "runs"
    _fake_cluster(monkeypatch, root, crash=True)
    result = CliRunner().invoke(app, ["sweep", str(matrix), "--root", str(root)])
    assert result.exit_code == 0, result.output
    monkeypatch.delenv("VLLM_URL")  # results read the attempt alone

    [row] = [json.loads(line) for line in (root / "rows.jsonl").read_text().splitlines()]
    runs = [root / a["run"] for a in row["attempts"]]
    assert [a["attempt_id"] for a in row["attempts"]] == [r.name for r in runs]
    assert [r.name.rsplit("-", 1)[1] for r in runs] == ["r0", "r1"]
    expected = [(Outcome.WORKER_LOST, "infrastructure_failure"), (Outcome.COMPLETED, "completed")]
    for n, (run, attempt, (outcome, phase)) in enumerate(zip(runs, row["attempts"], expected,
                                                            strict=True)):
        receipt = json.loads((run / "attempt.json").read_text())
        r = results.load(run)
        assert (receipt["run_id"], receipt["attempt"], receipt["phase"]) == (row["run_id"], n, phase)
        assert (r.run_id, r.attempt_id, r.attempt) == (row["run_id"], attempt["attempt_id"], n)
        assert r.outcome is outcome, r.reasons
        assert (r.task.get("selector"), r.planned_agents) == ("task-a", 1), r.reasons  # offline
        assert "VLLM_URL=http://model.example/v1" in (run / "run.env").read_text().splitlines()
    assert row["status"] == "completed" and results.load(runs[1]).agent("agent-001").reward == 0.0


def test_rate_limited_preparation_retries_in_place(matrix, tmp_path, monkeypatch):
    matrix.write_text("infrastructure_retries: 0\nrun_timeout: 10s\nmatrix:\n  trial:\n    a:\n"
                      "      task:\n        selector: task-a\n")
    root = tmp_path / "runs"
    _fake_cluster(monkeypatch, root, crash=False)
    monkeypatch.setenv("HF_TOKEN", "test-only")
    monkeypatch.setattr(hub_retry, "retry_delay", lambda exc, attempt: 0)
    monkeypatch.setattr(sweep, "retry_delay", lambda exc, attempt: 0)
    monkeypatch.setattr(rundir, "retry_delay", lambda exc, attempt: 0)
    bucket = FakeBucket()
    calls = []
    original_upload = bucket.upload

    def upload(files):
        calls.append(1)
        if len(calls) <= 4:
            request = hf_httpx.Request("POST", "https://example.invalid")
            response = hf_httpx.Response(429, headers={"Retry-After": "1"}, request=request)
            raise hf_httpx.HTTPStatusError("rate limited", request=request, response=response)
        original_upload(files)

    monkeypatch.setattr(bucket, "upload", upload)
    monkeypatch.setattr(rundir, "bucket_store", lambda url, token: bucket)
    result = CliRunner().invoke(app, ["sweep", str(matrix), "--root", str(root)])
    assert result.exit_code == 0, result.output
    [row] = [json.loads(line) for line in (root / "rows.jsonl").read_text().splitlines()]
    phases = [json.loads((root / attempt["run"] / "attempt.json").read_text())["phase"]
              for attempt in row["attempts"]]
    assert phases == ["completed"]
    assert len(calls) == 5


def test_launch_reuses_bucket_creation_and_pinned_task(matrix, tmp_path, monkeypatch):
    matrix.write_text("run_timeout: 10s\nmax_runs: 1\nmatrix:\n  trial:\n    a:\n"
                      "      task:\n        selector: task-a\n    b:\n"
                      "      task:\n        selector: task-a\n")
    root = tmp_path / "runs"
    _fake_cluster(monkeypatch, root, crash=False)
    creates, pins = [], []

    def create(*args, **kwargs):
        creates.append(1)

    async def resolve(settings):
        pins.append(1)
        return await fake_worker.resolve(settings)

    monkeypatch.setattr(huggingface_hub.HfApi, "create_bucket", create)
    monkeypatch.setattr(sources, "resolve_task", resolve)
    result = CliRunner().invoke(app, ["sweep", str(matrix), "--root", str(root)])
    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in (root / "rows.jsonl").read_text().splitlines()]
    assert [row["status"] for row in rows] == ["completed", "completed"]
    assert len(creates) == len(pins) == 1


def test_transient_bucket_creation_is_retried_before_launch(matrix, tmp_path, monkeypatch):
    matrix.write_text("run_timeout: 10s\nmatrix:\n  trial:\n    a:\n"
                      "      task:\n        selector: task-a\n")
    root = tmp_path / "runs"
    _fake_cluster(monkeypatch, root, crash=False)
    monkeypatch.setattr(hub_retry, "retry_delay", lambda exc, attempt: 0)
    monkeypatch.setattr(sweep, "retry_delay", lambda exc, attempt: 0)
    monkeypatch.setattr(rundir, "retry_delay", lambda exc, attempt: 0)
    calls = []

    def create(*args, **kwargs):
        calls.append(1)
        if len(calls) <= 4:
            request = hf_httpx.Request("POST", "https://example.invalid")
            response = hf_httpx.Response(429, headers={"Retry-After": "0"}, request=request)
            raise hf_httpx.HTTPStatusError("limited", request=request, response=response)

    monkeypatch.setattr(huggingface_hub.HfApi, "create_bucket", create)
    result = CliRunner().invoke(app, ["sweep", str(matrix), "--root", str(root)])
    assert result.exit_code == 0, result.output
    [row] = [json.loads(line) for line in (root / "rows.jsonl").read_text().splitlines()]
    assert row["status"] == "completed"
    assert len(calls) == 5


def test_reconcile_retries_transient_prelaunch_hub_failure(matrix, tmp_path, monkeypatch):
    root = tmp_path / "runs"
    plan, run = _record(root, matrix, "launching")
    request = hf_httpx.Request("POST", "https://example.invalid")
    response = hf_httpx.Response(429, headers={"Retry-After": "0"}, request=request)
    calls = []

    def launch(*args):
        calls.append(1)
        if len(calls) == 1:
            try:
                raise hf_httpx.HTTPStatusError("limited", request=request, response=response)
            except hf_httpx.HTTPStatusError as exc:
                raise sweep._HubSetupTransient("limited") from exc

    monkeypatch.setattr(sweep, "_launch", launch)
    monkeypatch.setattr(sweep, "_running_status", lambda *args: {})
    monkeypatch.setattr(sweep, "retry_delay", lambda exc, attempt: 0)
    monkeypatch.setattr(hub_retry, "retry_delay", lambda exc, attempt: 0)
    assert sweep._reconcile(plan, plan.cells[0], run, Event(), rundir.InitCache()) is None
    receipt = Attempt.model_validate_json((run / "attempt.json").read_text())
    assert receipt.phase == "running" and len(calls) == 2


def test_preparation_retry_after_beyond_budget_pauses(matrix, tmp_path, monkeypatch):
    plan = make_plan(matrix)
    run = tmp_path / "run"
    run.mkdir()
    write_json(run / "attempt.json", Attempt().model_dump())
    bucket = FakeBucket()
    calls = []

    def limited(files):
        calls.append(1)
        request = hf_httpx.Request("POST", "https://example.invalid")
        response = hf_httpx.Response(429, headers={"Retry-After": "3600"}, request=request)
        raise hf_httpx.HTTPStatusError("limited", request=request, response=response)

    monkeypatch.setattr(bucket, "upload", limited)
    monkeypatch.setattr(rundir, "bucket_store", lambda url, token: bucket)
    monkeypatch.setattr(sources, "resolve_task", fake_worker.resolve)
    monkeypatch.setattr(sources, "task_configs", fake_worker.task_configs)
    monkeypatch.setenv("HF_TOKEN", "test-only")
    assert not sweep._run_attempt(plan, plan.cells[0], run, None, None, Event(), rundir.InitCache())
    receipt = Attempt.model_validate_json((run / "attempt.json").read_text())
    assert receipt.phase == "preparing" and "exceeds" in receipt.note
    assert receipt.retry_at > receipt.preparation_deadline
    assert len(calls) == 1


def test_persistent_preparation_failure_exhausts_budget(matrix, tmp_path, monkeypatch):
    plan = make_plan(matrix)
    run = tmp_path / "run"
    run.mkdir()
    write_json(run / "attempt.json", Attempt().model_dump())
    bucket = FakeBucket()
    calls = []

    def limited(files):
        calls.append(1)
        request = hf_httpx.Request("POST", "https://example.invalid")
        response = hf_httpx.Response(503, request=request)
        raise hf_httpx.HTTPStatusError("unavailable", request=request, response=response)

    monkeypatch.setattr(bucket, "upload", limited)
    monkeypatch.setattr(rundir, "bucket_store", lambda url, token: bucket)
    monkeypatch.setattr(sources, "resolve_task", fake_worker.resolve)
    monkeypatch.setattr(sources, "task_configs", fake_worker.task_configs)
    monkeypatch.setattr(hub_retry, "retry_delay", lambda exc, attempt: 0)
    monkeypatch.setattr(sweep, "retry_delay", lambda exc, attempt: 0)
    monkeypatch.setattr(rundir, "retry_delay", lambda exc, attempt: 0)
    monkeypatch.setenv("HF_TOKEN", "test-only")
    assert not sweep._run_attempt(plan, plan.cells[0], run, None, None, Event(), rundir.InitCache())
    receipt = Attempt.model_validate_json((run / "attempt.json").read_text())
    assert receipt.phase == "preparing" and "budget exhausted" in receipt.note
    assert receipt.preparation_failures == 4
    assert len(calls) == 16


def test_long_retry_after_is_saved_before_driver_stops(matrix, tmp_path, monkeypatch):
    plan = make_plan(matrix)
    run = tmp_path / "run"
    run.mkdir()
    write_json(run / "attempt.json", Attempt().model_dump())
    stop = Event()
    request = hf_httpx.Request("POST", "https://example.invalid")
    response = hf_httpx.Response(429, headers={"Retry-After": "90"}, request=request)

    def unavailable(files):
        stop.set()
        raise hf_httpx.HTTPStatusError("rate limited", request=request, response=response)

    bucket = FakeBucket()
    monkeypatch.setattr(bucket, "upload", unavailable)
    monkeypatch.setattr(rundir, "bucket_store", lambda url, token: bucket)
    monkeypatch.setattr(sources, "resolve_task", fake_worker.resolve)
    monkeypatch.setattr(sources, "task_configs", fake_worker.task_configs)
    monkeypatch.setenv("HF_TOKEN", "test-only")
    before = time.time()
    assert not sweep._run_attempt(plan, plan.cells[0], run, None, None, stop, rundir.InitCache())
    receipt = Attempt.model_validate_json((run / "attempt.json").read_text())
    assert receipt.phase == "preparing"
    assert receipt.retry_at >= before + 90
    resumed = Event()
    waits = []

    def interrupt_wait(delay):
        if delay:
            waits.append(delay)
            return True
        return False

    monkeypatch.setattr(resumed, "wait", interrupt_wait)
    assert not sweep._run_attempt(plan, plan.cells[0], run, None, None, resumed, rundir.InitCache())
    assert waits == [60]


@pytest.mark.parametrize("status", [401, 403, 404])
def test_permanent_task_fetch_error_fails_preparation(matrix, tmp_path, monkeypatch, status):
    plan = make_plan(matrix)
    run = tmp_path / "run"
    run.mkdir()
    write_json(run / "attempt.json", Attempt().model_dump())
    calls = []

    async def pin_tasks(settings, names):
        calls.append(1)
        request = hf_httpx.Request("GET", "https://example.invalid")
        response = hf_httpx.Response(status, request=request)
        raise hf_httpx.HTTPStatusError("permanent failure", request=request, response=response)

    monkeypatch.setattr(sources, "pin_tasks", pin_tasks)
    assert sweep._run_attempt(plan, plan.cells[0], run, None, None, Event(), rundir.InitCache())
    assert Attempt.model_validate_json((run / "attempt.json").read_text()).phase == "setup_failed"
    assert len(calls) == 1


def test_a_worker_that_cannot_start_trials_ends_its_attempt_for_a_retry(matrix, tmp_path,
                                                                       monkeypatch):
    """r0's worker cannot start a Trial (its egress probe keeps failing): its agent leaves the
    loop as `egress_probe_failed` and the sweep ends the attempt at once as that infrastructure
    failure, well inside run_timeout, rather than wait for it. r1, on a fresh worker, completes.
    The reason reads the same in attempt.json, rows.jsonl and legion results."""
    matrix.write_text("infrastructure_retries: 1\nrun_timeout: 1h\nmatrix:\n  trial:\n    a:\n"
                      "      task:\n        selector: task-a\n")
    root = tmp_path / "runs"
    _fake_cluster(monkeypatch, root, crash=False, egress=True)
    started = time.monotonic()
    result = CliRunner().invoke(app, ["sweep", str(matrix), "--root", str(root)])
    assert result.exit_code == 0, result.output
    assert time.monotonic() - started < 120

    [row] = [json.loads(line) for line in (root / "rows.jsonl").read_text().splitlines()]
    assert [(a["status"], a["failure"]) for a in row["attempts"]] == [
        ("infrastructure_failure", "egress_probe_failed"), ("completed", None)]
    assert row["status"] == "completed" and row["selected_attempt"] == row["attempts"][1]["run"]
    r0, r1 = (root / a["run"] for a in row["attempts"])
    receipt = json.loads((r0 / "attempt.json").read_text())
    assert (receipt["phase"], receipt["failure"]) == ("infrastructure_failure", "egress_probe_failed")
    first = results.load(r0)
    assert first.outcome is Outcome.WORKER_LOST
    assert "attempt.json: infrastructure_failure, egress_probe_failed" in first.reasons
    assert results.load(r1).outcome is Outcome.COMPLETED
    shown = CliRunner().invoke(app, ["results", str(r0)])
    assert shown.exit_code == 0 and "egress_probe_failed" in shown.output, shown.output


def test_an_attempt_keeps_shell_values_but_never_secrets(matrix, tmp_path, monkeypatch):
    """The attempt's run.env gets the spec's ${VAR}s this shell set, as bash and legion read
    them back, and no secret from the shell: not a key the spec names (whatever its name, also
    a templated one), a secret-looking name or a --secrets value. Names cluster.env or
    --secrets set keep those values; one run.env cannot hold as written (a line break of any
    kind, a single quote) is left out."""
    shell = {"PLAIN": "plain-value", "SPACED": "a b # c", "QUOTED": "it's", "LINES": "one\ntwo",
             "RETURN": "one\rtwo", "SEPARATOR": "one\u2028two",
             "MY_PROVIDER_BEARER": "bearer-value-1", "EXTRA_API_KEY": "key-value-1",
             "DUPLICATE": "dup-value-1", "FROM_PROFILE": "shell-profile-1",
             "FROM_SECRETS": "shell-secrets-1"}
    spec = matrix.parent / "spec.yaml"
    spec.write_text(spec.read_text().replace(  # the key's name templated, resolved by the plan
        "  urls: [http://model.example/v1]\n",
        "  urls: [http://model.example/v1]\n  api_key_env: ${KEY_VAR:-MY_PROVIDER_BEARER}\n")
        + "workers:\n  env:\n" + "".join(f"    V{i}: '${{{n}}}'\n" for i, n in enumerate(shell)))
    matrix.write_text("matrix:\n  trial:\n    a:\n      task:\n        selector: task-a\n")
    for name, value in shell.items():
        monkeypatch.setenv(name, value)
    profile, secrets = tmp_path / "cluster.env", tmp_path / "secrets.env"
    profile.write_text("FROM_PROFILE=profile-value-1\n")
    secrets.write_text("FROM_SECRETS=file-value-1\nOTHER=dup-value-1\n")
    secrets.chmod(0o600)
    root = tmp_path / "runs"
    _fake_cluster(monkeypatch, root, crash=False)
    result = CliRunner().invoke(app, ["sweep", str(matrix), "--root", str(root),
                                      "--profile", str(profile), "--secrets", str(secrets)])
    assert result.exit_code == 0, result.output  # the attempt launched as planned and completed
    [run] = [path.parent for path in root.glob("*/*/attempt.json")]
    text, values = (run / "run.env").read_text(), read_env_file(run / "run.env")
    assert (values["PLAIN"], values["SPACED"], values["FROM_SECRETS"]) == (
        "plain-value", "a b # c", "file-value-1")
    sourced = check_output(["bash", "-c", 'set -a; . "$1"; printf %s "$SPACED"', "-",
                            str(run / "run.env")], text=True)
    assert sourced == "a b # c"
    for value in ("bearer-value-1", "key-value-1", "dup-value-1", "shell-profile-1",
                  "shell-secrets-1", "it's", "one"):
        assert value not in text, value
    assert not {"QUOTED", "LINES", "RETURN", "SEPARATOR", "FROM_PROFILE", "DUPLICATE",
                "MY_PROVIDER_BEARER"} & values.keys()
    assert read_env_file(run / "cluster.env")["FROM_PROFILE"] == "profile-value-1"
    assert values["CTL_NO_REQUEUE"] == "1" and values["LEGION_END_CHECK_S"] == "0"  # sweep ends it


@pytest.mark.parametrize("selector_state, expected", [
    (None, None),
    ("ready", None),
    ("final", "selector_incomplete"),
    ("unrecorded", "selector_incomplete"),
    ("replacement", "worker_replacement"),
])
def test_sweep_settles_stuck_ended_runs_after_drain(matrix, tmp_path, monkeypatch, selector_state, expected):
    matrix.write_text(
        "run_timeout: 2h\nstuck_timeout: 15m\nmatrix:\n  trial:\n    a:\n"
        "      task:\n        selector: task-a\n"
    )
    count = 2 if selector_state else 1
    if selector_state:
        spec = matrix.parent / "spec.yaml"
        spec.write_text(spec.read_text().replace("count: 1", "count: 2")
                        + "mode: parallel\nselector:\n  enabled: true\n")
    root = tmp_path / "runs"
    _, run = _record(root, matrix, "running")
    host = run / "hosts" / "controller.host"
    host.parent.mkdir()
    host.write_text("https://controller.example")
    agents = [f"agent-{n:03d}" for n in range(1, count + 1)]
    for agent in agents:
        trial_dir = run / "results" / run.name / agent / "trials" / f"{run.name}-{agent}-t1"
        trial_result(trial_dir, trial_dir.name, reward=1)
        (trial_dir / "verifier").mkdir()
        write_json(trial_dir / "verifier/grade.json", {"submission": "42"})
    _worker_record(run, agents=agents)
    if selector_state == "replacement":
        _worker_record(run, agents=agents, job="554", incarnation="old")
    stopped_at = (datetime.now(UTC) - timedelta(minutes=20)).isoformat()
    pause_calls: list[dict] = []
    selection = []
    released, ended = False, False

    def http(request):
        nonlocal released
        path = request.url.path
        if path == "/healthz":
            return httpx.Response(200, json={"ok": True, "process": 1})
        if path == f"/swarms/{run.name}":
            return httpx.Response(200, json={"spec": {"compute": {"kind": "slurm"}}, "status": {
                "agents_total": count, "pending_prompts": 0,
                "released": {"unsynced": {}} if released else None,
                "types": {"role": {
                    "loop": {"state": "final" if selector_state == "final" else "done",
                             "stopped_at": stopped_at},
                    "replicas": count, "health": "ok",
                    "agents_by_state": {"working": count},
                }},
            }})
        if path == "/workers":
            return httpx.Response(200, json=[{
                "id": "worker-1", "job_id": None if released else "555",
                "agents": agents, "crashes": 0,
            }])
        if path == f"/swarms/{run.name}/loop":
            return httpx.Response(200, json=[{"per_agent": {"agent-001": {"done_reason": "until"}}}])
        if path == f"/swarms/{run.name}/pause":
            pause_calls.append(json.loads(request.content))
            released = True
            return httpx.Response(200, json={})
        if path == f"/swarms/{run.name}/selection":
            assert released and not ended and selector_state in {"ready", "unrecorded"}
            selection.append(path)
            if selector_state == "unrecorded":
                return httpx.Response(200, json={"recorded": False})
            selected = {"agent": agents[0], "trial": f"{run.name}-{agents[0]}-t1"}
            (run / latency.RECORD).write_text(latency.dumps([{
                "format": latency.FORMAT, "agent": latency.SELECTOR, "after": agents,
                "model": "judge", "sources": 1, "skipped": 0, "selected": selected,
            }]))
            return httpx.Response(200, json={"recorded": True, "selected": selected})
        if path == "/swarms":
            return httpx.Response(200, json=[{"swarm": run.name, "released": released}])
        if path == "/checkpoint":
            return httpx.Response(200, json={"files": 1})
        pytest.fail(f"unexpected controller call {request.method} {path}")

    def slurm(*argv):
        nonlocal ended
        controller = ops._job_name("controller", run)
        stdout = ""
        if argv[0] == "squeue":
            if controller in argv[argv.index("-n") + 1].split(",") and not ended:
                stdout = "RUNNING\n"
        elif argv[0] == "scancel":
            ended = True
        elif argv[0] == "sacct":
            stdout = "worker-1|555|COMPLETED|0:0\n"
        return CompletedProcess(argv, 0, stdout, "")

    monkeypatch.setattr(client, "connect", lambda _: httpx.Client(
        base_url="https://controller.example", transport=httpx.MockTransport(http),
    ))
    monkeypatch.setattr(ops, "_slurm", slurm)
    result = CliRunner().invoke(app, ["sweep", str(matrix), "--root", str(root)])
    assert result.exit_code == int(expected is not None), result.output
    assert len(pause_calls) == 1 and ended
    assert (pause_calls[0]["release"], pause_calls[0]["interrupt"], pause_calls[0]["reason"]) == (
        True, True, "stuck_agent",
    )
    receipt = Attempt.model_validate_json((run / "attempt.json").read_text())
    assert receipt.stuck_ended and receipt.failure == expected
    assert len(selection) == int(selector_state in {"ready", "unrecorded"})
    assert receipt.selector_recorded is (selector_state == "ready")
    if selector_state == "ready":
        assert latency.read_selector(run / latency.RECORD)[0]["sources"] == 1
    loaded = results.load(run)
    if expected:
        assert receipt.phase == "infrastructure_failure" and not loaded.outcome.completed
    else:
        assert receipt.phase == "completed" and "stuck agent" in receipt.note
        assert loaded.outcome is Outcome.COMPLETED
        vote = results.majority_vote([loaded], by="run", k=count)
        assert vote.scored == 1 and vote.maj_at_k == 1.0


def test_lost_controller_retries_attempt_without_pausing_other_cells(matrix, tmp_path, monkeypatch):
    """A Spot-reclaimed controller on one cell cancels its lingering workers, marks only that
    attempt controller_lost (infrastructure_failure), retries it as -r1, and keeps the other
    cell running without pausing the sweep. Controllers are submitted with --no-requeue."""
    from legion import sweep as sweep_mod

    matrix.write_text(
        "infrastructure_retries: 1\nrun_timeout: 10s\nmax_runs: 2\n"
        "matrix:\n  trial:\n    a:\n      task:\n        selector: task-a\n"
        "    b:\n      task:\n        selector: task-b\n"
    )
    root = tmp_path / "runs"
    monkeypatch.setattr(sweep_mod, "_CONTROLLER_LOST_GRACE", 0.0)
    monkeypatch.setattr(sources, "resolve_task", fake_worker.resolve)
    monkeypatch.setattr(sources, "task_configs", fake_worker.task_configs)
    monkeypatch.setattr(rundir, "bucket_store", lambda url, token: FakeBucket())

    async def preflight(s, secrets, client, **kwargs):
        return PreflightReport(swarm=s.swarm, ok=True, results=[])

    monkeypatch.setattr("legion.controller.preflight.run_preflight", preflight)
    plan = make_plan(matrix)
    cell_a = plan.cells[0].key
    swarms: dict[str, dict] = {}
    jobs: set[str] = set()
    sbatch_calls: list[tuple[str, ...]] = []
    cancelled: list[str] = []

    def http(request):
        path, parts = request.url.path, request.url.path.split("/")
        name = parts[2] if len(parts) > 2 and parts[1] == "swarms" else None
        host = request.url.host
        # Cell a's r0 controller dies right after its swarm is created and its worker is recorded.
        if host.startswith(f"dead-{cell_a}-r0"):
            raise httpx.ConnectError("connection refused")
        if path == "/healthz":
            return httpx.Response(200, json={"ok": True, "process": 1})
        if path == f"/swarms/{name}/preflight":
            return httpx.Response(200, json={"ok": True, "unverified": 0, "results": []})
        if path == f"/swarms/{name}/tools":
            return httpx.Response(200, json={"version": "0" * 16, "tools": []})
        if request.method == "PUT" and path == f"/swarms/{name}":
            swarms[name] = {"released": False, "polls": 0}
            trial = Path(root, name.rsplit("-", 2)[1], name, "results", name, "agent-001",
                         "trials", f"{name}-agent-001-t1", "result.json")
            trial.parent.mkdir(parents=True)
            write_json(trial, {"exception_info": None, "verifier_result": {"rewards": {"reward": 1}}})
            _worker_record(trial.parents[5], worker=f"{name}-worker-1")
            jobs.add(f"{name}-worker-1")
            return httpx.Response(200, json={})
        if path == f"/swarms/{name}" and name in swarms:
            swarms[name]["polls"] += 1
            if cell_a in name and name.endswith("-r0"):
                # Simulate Spot reclaim right after first status/worker poll: kill controller job & host.
                if swarms[name]["polls"] >= 2:
                    jobs.discard(f"legion-ctl-{name}")
                    run_dir = Path(root, name.rsplit("-", 2)[1], name)
                    (run_dir / "hosts" / "controller.host").write_text(f"dead-{cell_a}-r0:443\n")
                    raise httpx.ConnectError("controller node reclaimed")
                return httpx.Response(200, json={"spec": {"compute": {"kind": "slurm"}}, "status": {
                    "agents_total": 1, "pending_prompts": 0, "released": None,
                    "types": {"agent": {"loop": {"state": "running"}, "replicas": 1, "health": "ok",
                                        "agents_by_state": {"working": 1}}}}})
            return httpx.Response(200, json={"spec": {"compute": {"kind": "slurm"}}, "status": {
                "agents_total": 1, "pending_prompts": 0,
                "released": {"unsynced": {}} if swarms[name]["released"] else None,
                "types": {"agent": {"loop": {"state": "done"}, "replicas": 1, "health": "ok",
                                    "agents_by_state": {"idle": 1}}}}})
        if path.startswith("/swarms/") and name not in swarms:
            return httpx.Response(404, json={"detail": "no such swarm"})
        if path == "/workers":
            name = request.url.params["swarm"]
            return httpx.Response(200, json=[{
                "id": f"{name}-worker-1",
                "job_id": None if swarms[name]["released"] else "555",
                "agents": ["agent-001"], "crashes": 0,
            }])
        if path == f"/swarms/{name}/loop":
            return httpx.Response(200, json=[{"per_agent": {"agent-001": {"done_reason": "max_rounds"}}}])
        if path == f"/swarms/{name}/pause":
            swarms[name]["released"] = True
            jobs.discard(f"{name}-worker-1")
            return httpx.Response(200, json={})
        if path == "/swarms":
            return httpx.Response(200, json=[
                {"swarm": n, "released": s["released"]}
                for n, s in swarms.items() if host.startswith(f"{n}.")
            ])
        if path == "/checkpoint":
            return httpx.Response(200, json={"files": 1})
        pytest.fail(f"unexpected controller call {request.method} {path}")

    def slurm(*argv):
        stdout = ""
        if argv[0] == "sbatch":
            sbatch_calls.append(argv)
            jobs.add(argv[argv.index("-J") + 1])
            run_dir = Path(argv[-1])
            (run_dir / "hosts" / "controller.host").write_text(f"{run_dir.name}.controller.example:443\n")
            stdout = "123\n"
        elif argv[0] == "squeue" and "-n" in argv:
            stdout = "".join("RUNNING\n" for n in argv[argv.index("-n") + 1].split(",") if n in jobs)
        elif argv[0] == "scancel":
            for arg in argv[1:]:
                if arg in jobs:
                    cancelled.append(arg)
                    jobs.discard(arg)
        elif argv[0] == "sacct":
            names = argv[argv.index("--name") + 1].split(",")
            stdout = "".join(f"{n}|555|COMPLETED|0:0\n" for n in names)
        return CompletedProcess(argv, 0, stdout, "")

    monkeypatch.setattr(client, "connect", lambda env: httpx.Client(
        base_url=env.get("LEGION_URL") or "https://controller.example",
        transport=httpx.MockTransport(http),
    ))
    monkeypatch.setattr(ops, "_slurm", slurm)
    monkeypatch.setattr(sweep_mod, "_POLL", 0.01)
    result = CliRunner().invoke(app, ["sweep", str(matrix), "--root", str(root)])
    assert result.exit_code == 0, result.output
    assert all("--no-requeue" in call for call in sbatch_calls)
    rows = {r["cell"]: r for r in (json.loads(line) for line in (root / "rows.jsonl").read_text().splitlines())}
    assert rows[cell_a]["status"] == "completed"
    assert [(a["status"], a["failure"]) for a in rows[cell_a]["attempts"]] == [
        ("infrastructure_failure", "controller_lost"),
        ("completed", None),
    ]
    r0 = root / rows[cell_a]["attempts"][0]["run"]
    assert f"{r0.name}-worker-1" in cancelled
    assert results.load(r0).outcome is Outcome.WORKER_LOST
    cell_b = plan.cells[1].key
    assert rows[cell_b]["status"] == "completed" and len(rows[cell_b]["attempts"]) == 1


def test_sweep_abandon_cancels_jobs_and_marks_attempt_abandoned(matrix, tmp_path, monkeypatch):
    root = tmp_path / "runs"
    _, run = _record(root, matrix, "launching")
    controller = ops._job_name("controller", run)
    jobs = {controller}

    def slurm(*argv):
        stdout = ""
        if argv[0] == "squeue" and "-n" in argv:
            stdout = "".join("RUNNING\n" for n in argv[argv.index("-n") + 1].split(",") if n in jobs)
        elif argv[0] == "scancel":
            jobs.difference_update(argv[1:])
        return CompletedProcess(argv, 0, stdout, "")

    monkeypatch.setattr(ops, "_slurm", slurm)
    result = CliRunner().invoke(app, ["sweep", str(matrix), "--root", str(root), "--abandon", run.name])
    assert result.exit_code == 0, result.output
    assert not jobs
    receipt = json.loads((run / "attempt.json").read_text())
    assert receipt["phase"] == "infrastructure_failure" and receipt["failure"] == "abandoned"
    assert results.load(run).outcome is Outcome.WORKER_LOST


@pytest.mark.parametrize("polled", [True, False])
@pytest.mark.parametrize("lagging_row", ["", "worker-1|555|COMPLETING|0:0\n"])
def test_accounting_lag_keeps_attempt_open_until_the_allocation_settles(
    matrix, tmp_path, monkeypatch, polled, lagging_row,
):
    matrix.write_text("matrix:\n  trial:\n    a: {}\n")
    root = tmp_path / "runs"
    _, run = _record(root, matrix, "draining")
    write_json(run / "attempt.json", Attempt(
        phase="draining", workers={"worker-1": "555"} if polled else {},
    ).model_dump())
    trial_result(run / "results" / run.name / "agent-001" / "trials/t1", "t1", reward=1)
    _worker_record(run, incarnation="a" * 32)
    launch = run / "launch"
    launch.mkdir()
    for incarnation in ("a" * 32, "b" * 32):
        (launch / f"worker-1-{incarnation}.env").write_text("WORKER_ID=worker-1\n")

    def slurm(*argv):
        return CompletedProcess(argv, 0, lagging_row if argv[0] == "sacct" else "", "")

    monkeypatch.setattr(ops, "_slurm", slurm)
    monkeypatch.setattr(sweep, "_ACCOUNTING_TIMEOUT", 0)
    command = ["sweep", str(matrix), "--root", str(root)]
    paused = CliRunner().invoke(app, command)
    assert paused.exit_code == 1, paused.output
    receipt = Attempt.model_validate_json((run / "attempt.json").read_text())
    assert receipt.phase == "draining" and receipt.failure is None
    assert "worker accounting is incomplete" in receipt.note

    lagging_row = "worker-1|555|COMPLETED|0:0\n"
    resumed = CliRunner().invoke(app, command)
    assert resumed.exit_code == 0, resumed.output
    receipt = Attempt.model_validate_json((run / "attempt.json").read_text())
    assert receipt.phase == "completed" and receipt.failure is None
    assert results.load(run).outcome is Outcome.COMPLETED


@pytest.mark.parametrize("record_location", ["local", "bucket", "wrong-cohort", "wrong-trial", "missing"])
def test_resume_recovers_a_recorded_selector_without_the_receipt_flag(
    matrix, tmp_path, monkeypatch, record_location,
):
    matrix.write_text("matrix:\n  trial:\n    a: {}\n")
    spec = matrix.parent / "spec.yaml"
    spec.write_text(spec.read_text().replace("count: 1", "count: 2")
                    + "mode: parallel\nselector:\n  enabled: true\n")
    root = tmp_path / "runs"
    _, run = _record(root, matrix, "draining")
    agents = ["agent-001", "agent-002"]
    for name in agents:
        trial_result(run / "results" / run.name / name / "trials/t1", "t1", reward=1)
    _worker_record(run, agents=agents)
    record = latency.dumps([{
        "format": latency.FORMAT, "agent": latency.SELECTOR, "model": "judge", "sources": 1, "skipped": 0,
        "after": agents[:1] if record_location == "wrong-cohort" else agents,
        "selected": {"agent": agents[0], "trial": "t0" if record_location == "wrong-trial" else "t1"},
    }])
    if record_location == "local":
        (run / latency.RECORD).write_text(record)
    else:
        store = MemoryStore()
        bucket = run / "hosts/bucket_id"
        bucket.parent.mkdir()
        bucket.write_text("example/sweep\n")
        if record_location != "missing":
            store.files[f"{run.name}/{latency.RECORD}"] = record.encode()
        monkeypatch.setattr(rundir, "bucket_store", lambda url, token: store)

    def slurm(*argv):
        return CompletedProcess(argv, 0, "worker-1|555|COMPLETED|0:0\n" if argv[0] == "sacct" else "", "")

    monkeypatch.setattr(ops, "_slurm", slurm)
    result = CliRunner().invoke(app, ["sweep", str(matrix), "--root", str(root)])
    valid = record_location in {"local", "bucket"}
    assert result.exit_code == int(not valid), result.output
    receipt = Attempt.model_validate_json((run / "attempt.json").read_text())
    assert receipt.selector_recorded is valid
    assert receipt.phase == ("completed" if valid else "infrastructure_failure")
    assert receipt.failure == (None if valid else "selector_incomplete")


@pytest.mark.parametrize("phase, recorded, added_slot, failure", [
    ("draining", True, None, None),
    ("draining", False, None, "worker_record_missing"),
    ("draining", True, "attempted", None),
    ("draining", True, "ambiguous", "worker_accounting_failed"),
    ("draining", True, "allocated", "worker_record_missing"),
    ("draining", True, "placed", "worker_replacement"),
    ("completed", False, None, None),
])
def test_resume_after_clean_down_and_legacy_receipts(
    matrix, tmp_path, monkeypatch, phase, recorded, added_slot, failure,
):
    """Resume checks worker evidence for open receipts. Historical completed receipts stay scoreable."""
    root = tmp_path / "runs"
    plan, run = _record(root, matrix, "draining")
    other = root / plan.cells[1].key / f"sweep-test-{plan.cells[1].key}-r0"
    other.mkdir(parents=True)
    write_json(other / "attempt.json", Attempt(phase="completed").model_dump())
    write_json(
        run / "attempt.json",
        Attempt(phase=phase, workers={"worker-1": "555"}, agents=["agent-001"]).model_dump(),
    )
    trial = run / "results" / run.name / "agent-001" / "trials" / "t1" / "result.json"
    trial.parent.mkdir(parents=True)
    write_json(trial, {"exception_info": None, "verifier_result": {"rewards": {"reward": 1.0}}})

    if recorded:
        _worker_record(run)
    if added_slot:
        launch = run / "launch" / f"worker-2-{'b' * 32}.env"
        launch.parent.mkdir()
        launch.write_text("WORKER_ID=worker-2\n")
        if added_slot == "ambiguous":
            launch.with_name(f"worker-2-{'c' * 32}.env").write_text("WORKER_ID=worker-2\n")
    if added_slot == "placed":
        _worker_record(run, worker="worker-2", job="556", incarnation="b" * 32)

    def slurm(*argv):
        assert phase != "completed", "historical completed receipts must not query Slurm"
        stdout = ""
        if argv[0] == "sacct":
            names = argv[argv.index("--name") + 1].split(",")
            assert ("worker-2" in names) == bool(added_slot)
            stdout = "worker-1|555|COMPLETED|0:0\n"
            if added_slot in {"allocated", "placed"}:
                stdout += "worker-2|556|COMPLETED|0:0\n"
        return CompletedProcess(argv, 0, stdout, "")

    monkeypatch.setattr(ops, "_slurm", slurm)
    result = CliRunner().invoke(app, ["sweep", str(matrix), "--root", str(root)])
    assert result.exit_code == int(failure is not None), result.output
    receipt = json.loads((run / "attempt.json").read_text())
    assert receipt["phase"] == ("infrastructure_failure" if failure else "completed")
    assert receipt["failure"] == failure
    expected_outcome = {None: Outcome.COMPLETED, "worker_replacement": Outcome.WORKER_REPLACED,
                        "worker_accounting_failed": Outcome.WORKER_REPLACED}
    assert results.load(run).outcome is expected_outcome.get(failure, Outcome.WORKER_LOST)


@pytest.mark.parametrize("sacct_row, records, batch, graded, expected_failure", [
    ("COMPLETED|0:0", [("555", "drained")], "", True, None),
    ("COMPLETED|0:0", [("555", "drained", "memory")], "", True, None),
    ("COMPLETED|0:0", [("555", "preempted")], "", True, "worker_terminated"),
    ("COMPLETED|0:0", [("555", "preempted", "SIGUSR1")], "", True, "worker_preempted"),
    ("COMPLETED|0:0", [("555", "preempted", "memory", {"preempt_reason": "SIGUSR1"})],
     "", True, "worker_preempted"),
    ("COMPLETED|0:0", [("555", "preempted", "memory", {"preempt_reason": "SIGTERM"})],
     "", True, "worker_terminated"),
    ("CANCELLED by 0|0:9", [("555", None, "SIGUSR1")], "", True, "worker_preempted"),
    ("COMPLETED|0:0", [("555", None)], "", True, "worker_exit_missing"),
    ("COMPLETED|0:0", [("554", "preempted"), ("555", "drained")], "", True, "worker_terminated"),
    ("COMPLETED|0:0", [("554", "drained", "memory"), ("555", "drained")], "", True, "worker_replacement"),
    ("COMPLETED|0:0", [("554", "drained"), ("555", "drained")], "", True, "worker_replacement"),
    ("COMPLETED|0:0", [None], "", True, "worker_record_invalid"),
    ("COMPLETED|0:0", [("555", "drained", None, {"worker": "other-worker"})], "", True, "worker_identity_conflict"),
    ("CANCELLED by 1000|0:15", [("555", "drained")], "", True, None),
    ("CANCELLED+|0:0", [("555", "drained")], "999.batch|FAILED|75:0", True, None),
    ("CANCELLED by 1000|0:0", [("555", "drained")], "555.batch|FAILED|1:0", True, "worker_accounting_failed"),
    ("CANCELLED by 1000|0:0", [("555", "drained")], "", False, "missing_or_failed_trials"),
    ("CANCELLED by 1000|0:15", [], "", True, "worker_record_missing"),
    ("CANCELLED by 1000|0:15", [("555", None)], "", True, "worker_exit_missing"),
    ("CANCELLED by 0|0:0", [("555", "preempted", "SIGTERM")],
     "554.batch|OUT_OF_MEMORY|0:125\n555.extern|OUT_OF_MEMORY|0:125\n555.batch|FAILED|75:0",
     True, "worker_terminated"),
    ("CANCELLED by 0|0:0", [], "555.batch|FAILED|75:0", True, "worker_terminated"),
    ("FAILED|75:0", [], "", True, "worker_terminated"),
    ("FAILED|75:0", [("555", None, "oom_kill")], "", True, "worker_oom"),
    ("CANCELLED by 0|0:0", [("555", "preempted", "memory")],
     "555.batch|FAILED|75:0", True, "worker_memory_pressure"),
    ("CANCELLED by 0|0:0", [("555", None, "memory")],
     "555.batch|FAILED|75:0", True, "worker_memory_pressure"),
    ("CANCELLED by 0|0:0", [],
     "555.batch|OUT_OF_MEMORY|0:125", True, "worker_oom"),
    ("CANCELLED by 1000|0:0", [("554", "drained")], "", True, "worker_identity_conflict"),
    ("CANCELLED by 1000|0:0", [("554", None), ("555", "drained")], "", True, "worker_replacement"),
    ("PREEMPTED|0:75", [("555", "preempted")], "", True, "worker_preempted"),
    ("OUT_OF_MEMORY|0:125", [], "", True, "worker_oom"),
    ("OUT_OF_MEMORY|0:125", [("555", "preempted", "memory")], "", True, "worker_oom"),
    ("NODE_FAIL|0:0", [("555", "drained")], "", True, "node_fail"),
    ("TIMEOUT|0:0", [("555", "drained")], "", True, "worker_accounting_failed"),
])
def test_worker_settlement_requires_graded_trials_clean_accounting_and_a_single_drain(
    matrix, tmp_path, monkeypatch, sacct_row, records, batch, graded, expected_failure,
):
    matrix.write_text("run_timeout: 10s\nmatrix:\n  trial:\n    a:\n"
                      "      task:\n        selector: task-a\n")
    root = tmp_path / "runs"
    _fake_cluster(monkeypatch, root, crash=False)
    real_slurm = ops._slurm

    def slurm(*argv):
        if argv[0] == "sacct" and "-X" in argv:
            assert "--jobs" not in argv
            return CompletedProcess(argv, 0, f"worker-1|555|{sacct_row}\n", "")
        if argv[0] == "sacct":
            assert argv[argv.index("--jobs") + 1] == "555.batch"
            return CompletedProcess(argv, 0, batch, "")
        return real_slurm(*argv)

    monkeypatch.setattr(ops, "_slurm", slurm)
    real_connect = client.connect

    def connect(run_dir):
        http_client = real_connect(run_dir)
        transport = http_client._transport

        def wrapped(request):
            response = transport.handle_request(request)
            if request.method == "PUT" and request.url.path.startswith("/swarms/"):
                name = request.url.path.split("/")[2]
                run = root / name.rsplit("-", 2)[1] / name
                if not graded:
                    trial = (run / "results" / name / "agent-001" / "trials"
                             / f"{name}-agent-001-t1" / "result.json")
                    write_json(trial, {"exception_info": {"exception_type": "RuntimeError"}})
                path = run / "results" / name / results.WORKERS / "worker-1/inc-1.json"
                path.unlink()
                for i, record in enumerate(records, 1):
                    if record is None:
                        path.write_text("{incomplete")
                        continue
                    job, exit, *extra = record
                    reason = extra[0] if extra else None
                    path = _worker_record(run, job=job, exit=exit, exit_reason=reason, incarnation=f"inc-{i}")
                    if len(extra) > 1:
                        write_json(path, json.loads(path.read_text()) | extra[1])
                    if reason == "SIGTERM":
                        # The controller asked Slurm to cancel only after the worker signalled.
                        write_json(path, json.loads(path.read_text()) | {
                            "exit_requested_at": (datetime.now(UTC) - timedelta(seconds=10)).isoformat(),
                        })
                        marker = run / "launch/cancelled" / job
                        marker.parent.mkdir(parents=True, exist_ok=True)
                        marker.touch()
            return response

        return httpx.Client(base_url="https://controller.example",
                            transport=httpx.MockTransport(wrapped))

    monkeypatch.setattr(client, "connect", connect)
    result = CliRunner().invoke(app, ["sweep", str(matrix), "--root", str(root)])
    assert result.exit_code == int(expected_failure is not None), result.output
    [row] = [json.loads(line) for line in (root / "rows.jsonl").read_text().splitlines()]
    [attempt_row] = row["attempts"]
    assert attempt_row["failure"] == expected_failure
    assert row["status"] == ("completed" if expected_failure is None else "infrastructure_failure")
    run = root / attempt_row["run"]
    loaded = results.load(run)
    if expected_failure is None:
        assert loaded.outcome is Outcome.COMPLETED, loaded.reasons
    else:
        assert not loaded.outcome.completed, loaded
        assert expected_failure in loaded.run_reasons[0]
    if expected_failure in {"worker_oom", "worker_memory_pressure", "node_fail", "worker_terminated"}:
        assert loaded.outcome is Outcome.WORKER_LOST
    if expected_failure == "worker_preempted":
        assert loaded.outcome is Outcome.PREEMPTED
    if batch and "555.batch|FAILED|75:0" in batch:
        receipt = Attempt.model_validate_json((run / "attempt.json").read_text())
        [allocation] = receipt.worker_accounting["worker-1"]
        [step] = allocation.batch
        assert (step.state, step.exit_code) == ("FAILED", "75:0")
        if records:
            assert loaded.workers[0].incarnations[0].exit_reason == records[0][2]
    if expected_failure == "worker_replacement" and any(r and len(r) > 2 and r[2] == "memory" for r in records):
        assert "drained for memory pressure" in attempt_row["note"]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("failure", ["crash", "oom", "late-oom"])
def test_first_worker_cause_survives_unsynced_teardown_and_late_cancellation(
    matrix, tmp_path, monkeypatch, reverse, failure,
):
    matrix.write_text("matrix:\n  trial:\n    a: {}\n")
    root = tmp_path / "runs"
    _fake_cluster(monkeypatch, root, crash=True)
    connect_fake, slurm_fake = client.connect, ops._slurm
    interrupted = False
    cause = "worker_crash" if failure == "crash" else "worker_oom"
    before = "worker_preempted" if failure == "late-oom" else cause

    def connect(env):
        transport = connect_fake(env)._transport

        def respond(request):
            nonlocal interrupted
            route = request.url.path
            response = transport.handle_request(request)
            if route == "/workers":
                workers = response.json()
                workers.append({"id": "worker-2", "job_id": None if interrupted else "556",
                                "agents": [], "crashes": 0})
                return httpx.Response(200, json=workers[::-1] if reverse else workers)
            if route.endswith("/pause"):
                assert json.loads(request.content)["interrupt"] is True
                name = route.split("/")[2]
                run = next(root.glob(f"*/{name}"))
                saved = Attempt.model_validate_json((run / "attempt.json").read_text())
                assert saved.failure == before and saved.cleanup_started_at is not None
                interrupted = True
                _worker_record(run, exit="preempted", exit_reason="SIGTERM")
            if route.startswith("/swarms/") and route.count("/") == 2 and interrupted:
                data = response.json()
                data["status"]["released"]["unsynced"] = {"agent-001": "interrupted"}
                return httpx.Response(200, json=data)
            return response

        return httpx.Client(base_url="https://controller.example", transport=httpx.MockTransport(respond))

    def slurm(*argv):
        if argv[0] != "sacct":
            return slurm_fake(*argv)
        if "-X" not in argv:
            # The worker's exit 75 is observable only after the driver's interruption.
            return CompletedProcess(argv, 0, "555.batch|FAILED|75:0\n" if interrupted else "", "")
        state = {
            "crash": "RUNNING|0:0", "oom": "NODE_FAIL|0:0|2026-12-12T11:02:00",
            "late-oom": "PREEMPTED|0:0|2026-12-12T11:02:00",
        }[failure]
        if interrupted:
            state = "CANCELLED by 1000|0:0"
        failed = "COMPLETED|0:0"
        if failure == "oom" or (failure == "late-oom" and interrupted):
            failed = "OUT_OF_MEMORY|0:125|2026-12-12T11:01:00"
        allocations = [f"worker-1|555|{state}"]
        if failure != "late-oom" or interrupted:
            allocations.append(f"worker-2|556|{failed}")
        return CompletedProcess(argv, 0, "\n".join(allocations[::-1] if reverse else allocations), "")

    monkeypatch.setattr(client, "connect", connect)
    monkeypatch.setattr(ops, "_slurm", slurm)
    result = CliRunner().invoke(app, ["sweep", str(matrix), "--root", str(root)])
    assert result.exit_code == 1, result.output
    [receipt] = root.glob("*/*/attempt.json")
    attempt = Attempt.model_validate_json(receipt.read_text())
    assert (attempt.phase, attempt.failure) == ("infrastructure_failure", cause)
    assert results.load(receipt.parent).outcome is Outcome.WORKER_LOST
    if cause == "worker_oom":
        assert attempt.failure_at == datetime.fromisoformat("2026-12-12T11:01:00").timestamp()
        [allocation] = attempt.worker_accounting["worker-2"]
        assert (allocation.job_id, allocation.state, allocation.exit_code) == ("556", "OUT_OF_MEMORY", "0:125")


@pytest.mark.parametrize(("verify_wait", "wait"), [
    ("unreadable", 900.0),  # the run's spec unknown: 15 min
    (None, 900.0),  # VERIFY_WAIT + 30 s + 5 min: inside the 15 min
    (1560.0, 1560 + 30 + 300),  # a long verifier: its drain grace plus 5 min
])
def test_a_sweep_waits_out_the_runs_verifiers_before_pausing(verify_wait, wait):
    harbor = {**HARBOR, "task": {**HARBOR["task"], "verify_wait": verify_wait}}
    spec = None if verify_wait == "unreadable" else make_spec(r={"harbor": harbor})
    assert sweep.drain_wait(spec) == wait


@pytest.mark.parametrize("mode", ["scancel_fails", "jobs_linger"])
def test_abandon_stays_unsettled_when_teardown_fails_or_times_out(matrix, tmp_path, monkeypatch, mode):
    """`--abandon` must never settle an attempt if `scancel` fails or its jobs stay active past
    the teardown timeout, so a retry cannot overlap the old jobs."""
    root = tmp_path / "runs"
    _, run = _record(root, matrix, "running")
    controller = ops._job_name("controller", run)
    write_json(
        run / "attempt.json",
        Attempt(phase="running", workers={"worker-1": "555"}, agents=["agent-001"]).model_dump(),
    )
    jobs = {controller, "worker-1"}

    def slurm(*argv):
        if argv[0] == "squeue" and "-n" in argv:
            stdout = "".join("RUNNING\n" for n in argv[argv.index("-n") + 1].split(",") if n in jobs)
            return CompletedProcess(argv, 0, stdout, "")
        if argv[0] == "scancel":
            if mode == "scancel_fails":
                return CompletedProcess(argv, 1, "", "slurmctld temporarily unavailable")
            return CompletedProcess(argv, 0, "", "")  # jobs_linger: squeue still reports RUNNING
        return CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(ops, "_slurm", slurm)
    monkeypatch.setattr(sweep, "_POLL", 0.01)
    monkeypatch.setattr(sweep, "_TEARDOWN_TIMEOUT", 0.05)
    result = CliRunner().invoke(app, ["sweep", str(matrix), "--root", str(root), "--abandon", run.name])
    assert result.exit_code != 0
    receipt = json.loads((run / "attempt.json").read_text())
    assert receipt["phase"] == "running" and receipt["failure"] is None and receipt["note"]


def test_lost_controller_stays_unsettled_when_teardown_times_out(matrix, tmp_path, monkeypatch):
    """If a lost controller's worker jobs stay active past teardown timeout, the sweep pauses
    without settling the attempt or launching a retry that would overlap the lingering jobs."""
    matrix.write_text(
        "infrastructure_retries: 1\nrun_timeout: 10s\nmatrix:\n  trial:\n    a:\n"
        "      task:\n        selector: task-a\n"
    )
    root = tmp_path / "runs"
    plan, run = _record(root, matrix, "running")
    write_json(
        run / "attempt.json",
        Attempt(phase="running", workers={"worker-1": "555"}, agents=["agent-001"]).model_dump(),
    )
    (run / "hosts").mkdir(parents=True, exist_ok=True)
    (run / "hosts" / "controller.host").write_text("dead-host:443\n")
    jobs = {"worker-1"}  # controller gone, worker lingers even after scancel

    def http(request):
        raise httpx.ConnectError("connection refused")

    def slurm(*argv):
        if argv[0] == "squeue" and "-n" in argv:
            stdout = "".join("RUNNING\n" for n in argv[argv.index("-n") + 1].split(",") if n in jobs)
            return CompletedProcess(argv, 0, stdout, "")
        return CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(client, "connect", lambda env: httpx.Client(
        base_url=env.get("LEGION_URL") or "https://dead-host:443",
        transport=httpx.MockTransport(http),
    ))
    monkeypatch.setattr(ops, "_slurm", slurm)
    monkeypatch.setattr(sweep, "_POLL", 0.01)
    monkeypatch.setattr(sweep, "_CONTROLLER_LOST_GRACE", 0.0)
    monkeypatch.setattr(sweep, "_TEARDOWN_TIMEOUT", 0.05)
    result = CliRunner().invoke(app, ["sweep", str(matrix), "--root", str(root)])
    assert result.exit_code != 0
    receipt = json.loads((run / "attempt.json").read_text())
    assert receipt["phase"] == "running" and receipt["note"]
    # No -r1 retry may be created while -r0's teardown is unconfirmed.
    assert len(list((root / plan.cells[0].key).glob("*/attempt.json"))) == 1


def test_controller_death_during_final_checkpoint_recovers_cell_without_stopping_others(
    matrix, tmp_path, monkeypatch
):
    """If one cell's controller dies during ops.down()'s final /checkpoint call, the sweep
    routes it into per-attempt controller_lost recovery, retries that cell, and keeps other
    cells running to completion."""
    matrix.write_text(
        "infrastructure_retries: 1\nrun_timeout: 10s\nmax_runs: 2\n"
        "matrix:\n  trial:\n    a:\n      task:\n        selector: task-a\n"
        "    b:\n      task:\n        selector: task-b\n"
    )
    root = tmp_path / "runs"
    monkeypatch.setattr(sweep, "_CONTROLLER_LOST_GRACE", 0.0)
    monkeypatch.setattr(sources, "resolve_task", fake_worker.resolve)
    monkeypatch.setattr(sources, "task_configs", fake_worker.task_configs)
    monkeypatch.setattr(rundir, "bucket_store", lambda url, token: FakeBucket())

    async def preflight(s, secrets, client, **kwargs):
        return PreflightReport(swarm=s.swarm, ok=True, results=[])

    monkeypatch.setattr("legion.controller.preflight.run_preflight", preflight)
    plan = make_plan(matrix)
    cell_a = plan.cells[0].key
    swarms: dict[str, dict] = {}
    jobs: set[str] = set()
    dead_hosts: set[str] = set()

    def http(request):
        path, parts = request.url.path, request.url.path.split("/")
        name = parts[2] if len(parts) > 2 and parts[1] == "swarms" else None
        host = request.url.host
        if host in dead_hosts:
            raise httpx.ConnectError("controller node reclaimed during checkpoint")
        if path == "/healthz":
            return httpx.Response(200, json={"ok": True, "process": 1})
        if path == f"/swarms/{name}/preflight":
            return httpx.Response(200, json={"ok": True, "unverified": 0, "results": []})
        if path == f"/swarms/{name}/tools":
            return httpx.Response(200, json={"version": "0" * 16, "tools": []})
        if request.method == "PUT" and path == f"/swarms/{name}":
            swarms[name] = {"released": False}
            trial = Path(root, name.rsplit("-", 2)[1], name, "results", name, "agent-001",
                         "trials", f"{name}-agent-001-t1", "result.json")
            trial.parent.mkdir(parents=True)
            write_json(trial, {"exception_info": None, "verifier_result": {"rewards": {"reward": 1}}})
            _worker_record(trial.parents[5], worker=f"{name}-worker-1")
            jobs.add(f"{name}-worker-1")
            return httpx.Response(200, json={})
        if path == f"/swarms/{name}" and name in swarms:
            return httpx.Response(200, json={"spec": {"compute": {"kind": "slurm"}}, "status": {
                "agents_total": 1, "pending_prompts": 0,
                "released": {"unsynced": {}} if swarms[name]["released"] else None,
                "types": {"agent": {"loop": {"state": "done"}, "replicas": 1, "health": "ok",
                                    "agents_by_state": {"idle": 1}}}}})
        if path.startswith("/swarms/") and name not in swarms:
            return httpx.Response(404, json={"detail": "no such swarm"})
        if path == "/workers":
            name = request.url.params["swarm"]
            return httpx.Response(200, json=[{
                "id": f"{name}-worker-1",
                "job_id": None if swarms[name]["released"] else "555",
                "agents": ["agent-001"], "crashes": 0,
            }])
        if path == f"/swarms/{name}/loop":
            return httpx.Response(200, json=[{"per_agent": {"agent-001": {"done_reason": "max_rounds"}}}])
        if path == f"/swarms/{name}/pause":
            swarms[name]["released"] = True
            jobs.discard(f"{name}-worker-1")
            return httpx.Response(200, json={})
        if path == "/swarms":
            return httpx.Response(200, json=[
                {"swarm": n, "released": s["released"]}
                for n, s in swarms.items() if host.startswith(f"{n}.")
            ])
        if path == "/checkpoint":
            # Kill cell a's r0 controller right inside ops.down()'s final /checkpoint.
            if f"-{cell_a}-r0." in host:
                run_name = host.split(".", 1)[0]
                jobs.discard(f"legion-ctl-{run_name}")
                dead_hosts.add(host)
                raise httpx.ConnectError("controller died during final checkpoint")
            return httpx.Response(200, json={"files": 1})
        pytest.fail(f"unexpected controller call {request.method} {path}")

    def slurm(*argv):
        stdout = ""
        if argv[0] == "sbatch":
            jobs.add(argv[argv.index("-J") + 1])
            run_dir = Path(argv[-1])
            (run_dir / "hosts" / "controller.host").write_text(f"{run_dir.name}.controller.example:443\n")
            stdout = "123\n"
        elif argv[0] == "squeue" and "-n" in argv:
            stdout = "".join("RUNNING\n" for n in argv[argv.index("-n") + 1].split(",") if n in jobs)
        elif argv[0] == "scancel":
            jobs.difference_update(argv[1:])
        elif argv[0] == "sacct":
            names = argv[argv.index("--name") + 1].split(",")
            stdout = "".join(f"{n}|555|COMPLETED|0:0\n" for n in names)
        return CompletedProcess(argv, 0, stdout, "")

    monkeypatch.setattr(client, "connect", lambda env: httpx.Client(
        base_url=env.get("LEGION_URL") or "https://controller.example",
        transport=httpx.MockTransport(http),
    ))
    monkeypatch.setattr(ops, "_slurm", slurm)
    monkeypatch.setattr(sweep, "_POLL", 0.01)
    result = CliRunner().invoke(app, ["sweep", str(matrix), "--root", str(root)])
    assert result.exit_code == 0, result.output
    rows = {r["cell"]: r for r in (json.loads(line) for line in (root / "rows.jsonl").read_text().splitlines())}
    assert rows[cell_a]["status"] == "completed"
    assert [(a["status"], a["failure"]) for a in rows[cell_a]["attempts"]] == [
        ("infrastructure_failure", "controller_lost"),
        ("completed", None),
    ]
    cell_b = plan.cells[1].key
    assert rows[cell_b]["status"] == "completed" and len(rows[cell_b]["attempts"]) == 1


def test_selector_plan_is_offline(matrix, tmp_path, respx_mock):
    matrix.write_text(matrix.read_text() + '''\nselector:\n  size: 2\n  draws: 4\n  artifact: [/app/proof.md]\n''')
    root = tmp_path / 'runs'
    result = CliRunner().invoke(app, ['sweep', str(matrix), '--root', str(root), '--plan'])
    assert result.exit_code == 0, result.output
    plan = json.loads(result.output)
    assert plan['selector']['size'] == 2
    assert plan['selector']['artifact'] == ['/app/proof.md']
    assert not root.exists()
    assert not respx_mock.calls




def test_selector_plan_accepts_managed_servers_without_network(matrix):
    spec = matrix.parent / 'spec.yaml'
    spec.write_text(spec.read_text().replace('  urls: [http://model.example/v1]',
                                            '  hf_jobs:\n    flavor: a10g-small\n    tool_call_parser: hermes'))
    matrix.write_text(matrix.read_text() + '\nselector:\n  size: 2\n')
    result = CliRunner().invoke(app, ['sweep', str(matrix), '--plan'])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)['selector']['size'] == 2














def test_selector_omitted_keeps_existing_sweep_fingerprint(matrix):
    plan = sweep.make_plan(matrix)
    original_config = plan.config.model_dump(exclude={'selector'})
    expected = json.dumps([original_config, [cell.fingerprint for cell in plan.cells], None], sort_keys=True, default=str)
    assert plan.fingerprint == hashlib.sha256(expected.encode()).hexdigest()


def test_selector_plan_validates_filters_and_interpolated_overrides(matrix, monkeypatch, respx_mock):
    monkeypatch.setenv('SELECTOR_MODEL', 'different-model')
    matrix.write_text(matrix.read_text() + '''\nselector:\n  model: ${SELECTOR_MODEL}\n  inference:\n    urls: [http://selector.example/v1]\n  solo: [a]\n  size: 2\n''')
    result = CliRunner().invoke(app, ['sweep', str(matrix), '--plan'])
    assert result.exit_code == 0, result.output
    assert not respx_mock.calls
    matrix.write_text(matrix.read_text().replace('solo: [a]', 'solo: [missing]'))
    result = CliRunner().invoke(app, ['sweep', str(matrix), '--plan'])
    assert result.exit_code == 1
    assert 'missing' in result.output


@pytest.mark.parametrize('missing_host', [False, True])
def test_abandon_unreachable_controller_cancels_managed_jobs(matrix, tmp_path, monkeypatch, missing_host):
    spec = matrix.parent / 'spec.yaml'
    spec.write_text(spec.read_text().replace('  urls: [http://model.example/v1]',
        '  hf_jobs:\n    flavor: a10g-small\n    tool_call_parser: hermes'))
    matrix.write_text(matrix.read_text() + '\nselector:\n  size: 2\n')
    root = tmp_path / 'runs'
    _, run = _record(root, matrix, 'running')
    (run / 'experiment').mkdir()
    shutil.copy(spec, run / 'experiment/spec.yaml')
    write_json(run / 'attempt.json', Attempt(phase='running', selector_server_held=True,
        selector_server_jobs=['server-job']).model_dump())
    if not missing_host:
        (run / 'hosts').mkdir()
        (run / 'hosts/controller.host').write_text('controller.example:443\n')
    monkeypatch.setenv('HF_TOKEN', 'test-only')
    jobs = {'server-job'}
    class FakeHub:
        def __init__(self, **kwargs):
            pass
        def whoami(self):
            return {'name': 'test'}
        def list_jobs(self, labels, namespace):
            return [SimpleNamespace(id=job, labels={'inference': labels.get('inference', 'group')},
                    status=SimpleNamespace(stage='RUNNING', expose_urls=[])) for job in jobs]
        def cancel_job(self, job_id, namespace):
            jobs.discard(job_id)
    monkeypatch.setattr(huggingface_hub, 'HfApi', FakeHub)
    def unavailable(request):
        raise httpx.ConnectError('controller unreachable')
    monkeypatch.setattr(client, 'connect', lambda _: httpx.Client(
        base_url='http://controller.example', transport=httpx.MockTransport(unavailable)))
    monkeypatch.setattr(ops, '_slurm', lambda *args: CompletedProcess(args, 0, '', ''))
    result = CliRunner().invoke(app, ['sweep', str(matrix), '--root', str(root), '--abandon', run.name])
    assert result.exit_code == 0, result.output
    assert not jobs
    receipt = json.loads((run / 'attempt.json').read_text())
    assert receipt['phase'] == 'infrastructure_failure' and not receipt['selector_server_held']


@pytest.mark.parametrize('profile_kind', [None, 'yaml', 'env'])
@pytest.mark.parametrize('selector_fails', [False, True])
def test_managed_sweep_runs_selection_before_server_cleanup(matrix, tmp_path, monkeypatch, respx_mock,
                                                            selector_fails, profile_kind):
    spec = matrix.parent / 'spec.yaml'
    spec.write_text(spec.read_text().replace('  urls: [http://model.example/v1]',
        '  api_key_env: HF_INFERENCE_TOKEN\n  hf_jobs:\n    flavor: a10g-small\n    tool_call_parser: hermes'))
    monkeypatch.setenv('HF_INFERENCE_TOKEN', 'test-inference-key')
    profile_args = []
    if profile_kind:
        profile = tmp_path / ('cluster.yaml' if profile_kind == 'yaml' else 'cluster.env')
        profile.write_text('compute:\n  partition: profile-cpu\n' if profile_kind == 'yaml'
                           else 'HF_INFERENCE_TOKEN=test-inference-key\n')
        if profile_kind == 'env':
            monkeypatch.delenv('HF_INFERENCE_TOKEN', raising=False)
        profile_args = ['--profile', str(profile)]
    matrix.write_text(matrix.read_text() + '\nselector:\n  size: 2\n  draws: 1\n')
    root = tmp_path / 'runs'
    server_rows = _fake_cluster(monkeypatch, root, crash=False, managed=True)
    route = respx_mock.post('http://model.example/v1/chat/completions')
    if selector_fails:
        reply = httpx.Response(400, text='bad request')
    else:
        reply = httpx.Response(200, json={'choices': [{'message': {'content': '<choice>1</choice>'}}],
                                         'usage': {'prompt_tokens': 5, 'completion_tokens': 2}})
    def answer(request):
        assert len(server_rows) == 2
        return reply
    route.mock(side_effect=answer)
    result = CliRunner().invoke(app, ['sweep', str(matrix), '--root', str(root), *profile_args])
    assert result.exit_code == int(selector_fails), result.output
    if selector_fails:
        assert 'HTTP 400' in result.output
    rows = [json.loads(line) for line in (root / 'rows.jsonl').read_text().splitlines()]
    assert all(row['status'] == 'completed' for row in rows)
    assert route.call_count == 1
    assert all(not json.loads((root / row['selected_attempt'] / 'attempt.json').read_text())['selector_server_held']
               for row in rows)
    if not selector_fails:
        resumed = CliRunner().invoke(app, ['sweep', str(matrix), '--root', str(root), *profile_args])
        assert resumed.exit_code == 0, resumed.output
        assert route.call_count == 1


HUB_SAMPLING = {'temperature': 0.6, 'top_p': 0.95, 'top_k': 20}
CHOICE = {'choices': [{'message': {'content': '<choice>1</choice>'}}],
          'usage': {'prompt_tokens': 5, 'completion_tokens': 2}}


def _managed(matrix, monkeypatch, selector: str = '', model: str = 'test-model') -> None:
    """The matrix's runs on hf_jobs servers, with a size-2 selector (`selector`: more lines)."""
    spec = matrix.parent / 'spec.yaml'
    spec.write_text(spec.read_text().replace('model: test-model', f'model: {model}').replace(
        '  urls: [http://model.example/v1]',
        '  api_key_env: HF_INFERENCE_TOKEN\n  hf_jobs:\n    flavor: a10g-small\n    tool_call_parser: hermes'))
    monkeypatch.setenv('HF_INFERENCE_TOKEN', 'test-inference-key')
    matrix.write_text(matrix.read_text() + '\nselector:\n  size: 2\n  draws: 1\n' + selector)


def _standalone(monkeypatch) -> list:
    """The selector-only server, faked: each block it is asked to serve, answered at the solo
    runs' URL."""
    asked = []

    @contextlib.contextmanager
    def serve(root, model, inference, namespace, env, say):
        asked.append(inference)
        yield inference.model_copy(update={'urls': ['http://model.example/v1']})

    monkeypatch.setattr(sweep, '_standalone_selector_server', serve)
    return asked


def test_managed_sweep_resume_reuses_a_cache_made_with_hub_sampling(matrix, tmp_path, monkeypatch,
                                                                    respx_mock):
    """The selector samples as the workers' controllers resolved (the Hub's defaults); once the
    servers are gone, a resume replays its complete cache, with no new server or call."""
    _managed(matrix, monkeypatch)
    root = tmp_path / 'runs'
    _fake_cluster(monkeypatch, root, crash=False, managed=True, sampling=HUB_SAMPLING)
    route = respx_mock.post('http://model.example/v1/chat/completions').respond(200, json=CHOICE)
    args = ['sweep', str(matrix), '--root', str(root)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    sent = json.loads(route.calls[0].request.content)
    assert {k: sent.get(k) for k in HUB_SAMPLING} == HUB_SAMPLING
    asked = _standalone(monkeypatch)
    resumed = CliRunner().invoke(app, args)
    assert resumed.exit_code == 0, resumed.output
    assert route.call_count == 1 and asked == []


def test_an_explicit_selector_inference_keeps_its_own_sampling(matrix, tmp_path, monkeypatch, respx_mock):
    """selector.inference borrows the retained servers of the same model and block, but samples as
    it says: no worker top_p or top_k fills its unset fields."""
    _managed(matrix, monkeypatch, selector='  inference:\n    api_key_env: HF_INFERENCE_TOKEN\n'
             '    hf_jobs:\n      flavor: a10g-small\n      tool_call_parser: hermes\n'
             '    temperature: 1.0\n')
    root = tmp_path / 'runs'
    _fake_cluster(monkeypatch, root, crash=False, managed=True, sampling=HUB_SAMPLING)
    asked = _standalone(monkeypatch)
    route = respx_mock.post('http://model.example/v1/chat/completions').respond(200, json=CHOICE)
    result = CliRunner().invoke(app, ['sweep', str(matrix), '--root', str(root)])
    assert result.exit_code == 0, result.output
    assert asked == []  # the retained servers serve it
    sent = json.loads(route.calls[0].request.content)
    assert sent['temperature'] == 1.0 and 'top_p' not in sent and 'top_k' not in sent


def test_a_selector_on_another_revision_never_borrows_the_solo_servers(matrix, tmp_path, monkeypatch,
                                                                     respx_mock):
    """The solo runs' retained servers serve main: a selector pinned to checkpoint-200 gets its
    own server at that revision instead (whose vLLM --revision test_servers.py checks)."""
    _managed(matrix, monkeypatch, model='org/test-model', selector=(
        '  inference:\n    api_key_env: HF_INFERENCE_TOKEN\n'
        '    hf_jobs:\n      flavor: a10g-small\n      tool_call_parser: hermes\n'
        '    revision: checkpoint-200\n'))
    root = tmp_path / 'runs'
    _fake_cluster(monkeypatch, root, crash=False, managed=True)
    asked = _standalone(monkeypatch)
    route = respx_mock.post('http://model.example/v1/chat/completions').respond(200, json=CHOICE)
    result = CliRunner().invoke(app, ['sweep', str(matrix), '--root', str(root)])
    assert result.exit_code == 0, result.output
    assert route.call_count == 1 and [block.revision for block in asked] == ['checkpoint-200']


def test_managed_sweep_selector_with_team_cells(matrix, tmp_path, monkeypatch, respx_mock):
    spec = matrix.parent / 'spec.yaml'
    spec.write_text(spec.read_text().replace('  urls: [http://model.example/v1]',
        '  api_key_env: HF_INFERENCE_TOKEN\n  hf_jobs:\n    flavor: a10g-small\n    tool_call_parser: hermes'))
    monkeypatch.setenv('HF_INFERENCE_TOKEN', 'test-inference-key')
    matrix.write_text(matrix.read_text() + '''    c:
      agents:
        count: 2
selector:
  size: 2
  draws: 1
''')
    root = tmp_path / 'runs'
    servers_live = _fake_cluster(monkeypatch, root, crash=False, managed=True)
    def answer(request):
        assert len(servers_live) == 2  # Team servers have already been drained.
        return httpx.Response(200, json={'choices': [{'message': {'content': '1'}}],
            'usage': {'prompt_tokens': 5, 'completion_tokens': 2}})
    route = respx_mock.post('http://model.example/v1/chat/completions').mock(side_effect=answer)
    result = CliRunner().invoke(app, ['sweep', str(matrix), '--root', str(root)])
    assert result.exit_code == 0, result.output
    assert route.call_count == 1
    rows = [json.loads(line) for line in (root / 'rows.jsonl').read_text().splitlines()]
    plan = make_plan(matrix)
    by_cell = {cell.key: cell for cell in plan.cells}
    solo = [root / row['selected_attempt'] for row in rows if by_cell[row['cell']].agents == 1]
    records = evidence.load_paths(solo, selector_artifacts=[])
    result = select(evidence.runs(records, 1.0, selection=True), sizes=[2], draws=1,
                    cache=root / 'selector-cache.jsonl', offline=True)
    assert result['sizes'][2]['accuracy']['mean'] == 0
    assert route.call_count == 1


@pytest.mark.parametrize('block', [
    'size: 0', 'draws: 0', 'cache: ../outside', 'artifact: ["  "]',
    'solo: [not-a-cell]', 'model: "   "', 'inference: {api_format: anthropic_messages, urls: [http://model.example/v1]}',
])
def test_selector_plan_rejects_invalid_configuration(matrix, block, respx_mock):
    matrix.write_text(matrix.read_text() + '\nselector:\n  ' + block + '\n')
    result = CliRunner().invoke(app, ['sweep', str(matrix), '--plan'])
    assert result.exit_code != 0
    assert not respx_mock.calls


@pytest.mark.parametrize(('teardown_fails', 'empty_cache'), [(False, False), (True, False), (False, True)])
def test_selector_only_server_resume_and_teardown(matrix, tmp_path, monkeypatch, respx_mock, teardown_fails,
                                                  empty_cache):
    spec = matrix.parent / 'spec.yaml'
    spec.write_text(spec.read_text().replace('  urls: [http://model.example/v1]',
        '  api_key_env: HF_INFERENCE_TOKEN\n  hf_jobs:\n    flavor: a10g-small\n    tool_call_parser: hermes'))
    monkeypatch.setenv('HF_INFERENCE_TOKEN', 'test-inference-key')
    matrix.write_text(matrix.read_text() + '\nselector:\n  size: 2\n  draws: 1\n')
    root = tmp_path / 'runs'
    _fake_cluster(monkeypatch, root, crash=False, managed=True)
    route = respx_mock.post('http://model.example/v1/chat/completions').respond(200, json={
        'choices': [{'message': {'content': '1'}}], 'usage': {'prompt_tokens': 5, 'completion_tokens': 2}})
    respx_mock.get('http://model.example/v1/models').respond(200, json={'data': [{'id': 'test-model'}]})
    args = ['sweep', str(matrix), '--root', str(root)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    cache = root / 'selector-cache.jsonl'
    cache.write_text('' if empty_cache else cache.read_text().splitlines()[0] + '\n')
    state = {'job': None, 'cancelled': False, 'cancel_attempted': False}
    class FakeHub:
        def __init__(self, **kwargs):
            pass
        def whoami(self):
            return {'name': 'test'}
        def list_jobs_hardware(self):
            return [SimpleNamespace(name='a10g-small', accelerator=SimpleNamespace(quantity=1))]
        def list_jobs(self, labels, namespace):
            if teardown_fails and state['cancel_attempted']:
                raise RuntimeError('job listing unavailable')
            job = state['job']
            return [job] if job and not state['cancelled'] and all(job.labels.get(k) == v for k, v in labels.items()) else []
        def run_job(self, **kwargs):
            job = SimpleNamespace(id='job1', labels=kwargs['labels'],
                status=SimpleNamespace(stage='RUNNING', expose_urls=['http://model.example']))
            state['job'] = job
            return job
        def inspect_job(self, job_id, namespace):
            return state['job']
        def cancel_job(self, job_id, namespace):
            state['cancel_attempted'] = True
            if teardown_fails:
                raise RuntimeError('cancel failed')
            state['cancelled'] = True
    monkeypatch.setattr(huggingface_hub, 'HfApi', FakeHub)
    result = CliRunner().invoke(app, args)
    assert result.exit_code == int(teardown_fails), result.output
    assert route.call_count == 2
    if teardown_fails:
        assert 'cleanup not confirmed' in result.output
    else:
        assert state['cancelled']


def test_transient_managed_controller_error_keeps_attempt_open(matrix, tmp_path, monkeypatch):
    matrix.write_text('run_timeout: 10s\nmatrix:\n  trial:\n    a: {}\nselector:\n  size: 2\n')
    root = tmp_path / 'runs'
    _, run = _record(root, matrix, 'running')
    write_json(run / 'attempt.json', Attempt(phase='running', selector_server_held=True,
        selector_server_jobs=['server-job']).model_dump())
    (run / 'hosts').mkdir()
    (run / 'hosts/controller.host').write_text('controller.example:443\n')
    calls = {'swarm': 0, 'delete': 0}
    def http(request):
        if request.method == 'DELETE':
            calls['delete'] += 1
        if request.url.path == f'/swarms/{run.name}':
            calls['swarm'] += 1
            if 2 <= calls['swarm'] <= 6:
                raise httpx.ConnectError('temporary interruption')
            return httpx.Response(200, json={'status': {'generation': 1}})
        return httpx.Response(200, json={'ok': True, 'process': 1})
    monkeypatch.setattr(client, 'connect', lambda _: httpx.Client(
        base_url='http://controller.example', transport=httpx.MockTransport(http)))
    monkeypatch.setattr(ops, '_slurm', lambda *args: CompletedProcess(args, 0, 'RUNNING\n', ''))
    result = CliRunner().invoke(app, ['sweep', str(matrix), '--root', str(root)])
    assert result.exit_code == 1
    receipt = json.loads((run / 'attempt.json').read_text())
    assert receipt['phase'] == 'running' and receipt['selector_server_held']
    assert not receipt['failure'] and calls['delete'] == 0


def test_abandon_preserves_unconfirmed_server_cancellation(matrix, tmp_path, monkeypatch):
    matrix.write_text(matrix.read_text() + '\nselector:\n  size: 2\n')
    root = tmp_path / 'runs'
    _, run = _record(root, matrix, 'running')
    write_json(run / 'attempt.json', Attempt(phase='running', selector_server_held=True,
        selector_server_jobs=['server-job']).model_dump())
    (run / 'hosts').mkdir()
    (run / 'hosts/controller.host').write_text('controller.example:443\n')
    def http(request):
        if request.method == 'DELETE':
            return httpx.Response(200, json={'cancelled': []})
        return httpx.Response(200, json=[{'job_id': 'server-job', 'stage': 'RUNNING'}])
    monkeypatch.setattr(client, 'connect', lambda _: httpx.Client(
        base_url='http://controller.example', transport=httpx.MockTransport(http)))
    monkeypatch.setattr(ops, '_slurm', lambda *args: CompletedProcess(args, 0, '', ''))
    result = CliRunner().invoke(app, ['sweep', str(matrix), '--root', str(root), '--abandon', run.name])
    assert result.exit_code == 1
    assert 'cancellation was not confirmed' in result.output
    assert json.loads((run / 'attempt.json').read_text())['selector_server_held']


def test_abandon_retries_controller_shutdown_after_confirmed_cancellation(matrix, tmp_path, monkeypatch):
    matrix.write_text(matrix.read_text() + '\nselector:\n  size: 2\n')
    root = tmp_path / 'runs'
    _, run = _record(root, matrix, 'running')
    write_json(run / 'attempt.json', Attempt(phase='running', selector_server_held=True,
        selector_server_jobs=['server-job']).model_dump())
    (run / 'hosts').mkdir()
    (run / 'hosts/controller.host').write_text('controller.example:443\n')
    state = {'cancelled': False, 'checkpoints': 0, 'controller': True}
    def http(request):
        if request.url.path.endswith('/servers'):
            if request.method == 'DELETE':
                cancelled = [] if state['cancelled'] else ['server-job']
                state['cancelled'] = True
                return httpx.Response(200, json={'cancelled': cancelled})
            return httpx.Response(200, json=[] if state['cancelled'] else [{'job_id': 'server-job', 'stage': 'RUNNING'}])
        if request.url.path == f'/swarms/{run.name}':
            return httpx.Response(200, json={'spec': {'compute': {'kind': 'slurm'}}})
        if request.url.path == '/swarms':
            return httpx.Response(200, json=[{'swarm': run.name, 'released': True}])
        if request.url.path == '/checkpoint':
            state['checkpoints'] += 1
            return httpx.Response(500, text='checkpoint unavailable') if state['checkpoints'] == 1 else httpx.Response(200, json={'files': 1})
        pytest.fail(f'unexpected controller call {request.method} {request.url.path}')
    def slurm(*args):
        if args[0] == 'squeue':
            names = args[args.index('-n') + 1].split(',')
            active = state['controller'] and any(name.startswith('legion-ctl-') for name in names)
            return CompletedProcess(args, 0, 'RUNNING\n' if active else '', '')
        if args[0] == 'scancel':
            state['controller'] = False
        return CompletedProcess(args, 0, '', '')
    monkeypatch.setattr(client, 'connect', lambda _: httpx.Client(
        base_url='http://controller.example', transport=httpx.MockTransport(http)))
    monkeypatch.setattr(ops, '_slurm', slurm)
    args = ['sweep', str(matrix), '--root', str(root), '--abandon', run.name]
    first = CliRunner().invoke(app, args)
    assert first.exit_code == 1
    receipt = json.loads((run / 'attempt.json').read_text())
    assert receipt['selector_server_held'] and receipt['selector_servers_cancelled'] == ['server-job']
    second = CliRunner().invoke(app, args)
    assert second.exit_code == 0, second.output
    assert not json.loads((run / 'attempt.json').read_text())['selector_server_held']


def test_public_sweep_scores_completed_solo_when_team_incomplete(matrix, tmp_path, respx_mock):
    matrix.write_text(matrix.read_text() + '\nselector:\n  size: 1\n  solo: [a]\n  team: [b]\n')
    root = tmp_path / 'runs'
    plan, run = _record(root, matrix, 'completed')
    second = root / plan.cells[1].key / f'sweep-test-{plan.cells[1].key}-r0'
    second.mkdir(parents=True)
    write_json(second / 'attempt.json', Attempt(phase='infrastructure_failure', failure='worker_crash').model_dump())
    (run / 'run.json').write_text(json.dumps({
        'swarm': run.name, 'started_at': '2026-11-27T10:00:00+00:00',
        'ended_at': '2026-11-27T11:00:00+00:00', 'stop_reason': 'idle',
        'spec': {'types': {'agent': {'replicas': 1, 'harbor': {'config': {'task': {}}}}}},
        'agents': [{'name': 'a', 'worker': 'w0'}], 'workers': [{'id': 'w0', 'crashes': 0}]}))
    trial = run / 'agents/_harbor/a/trials/t1'
    (trial / 'verifier').mkdir(parents=True)
    (trial / 'result.json').write_text(json.dumps({'task_name': 'same',
        'verifier_result': {'rewards': {'reward': 1}},
        'agent_result': {'n_input_tokens': 5, 'n_output_tokens': 10}}))
    (trial / 'verifier/grade.json').write_text(json.dumps({'submission': 'yes'}))
    notes = []
    rows = sweep.execute(plan, root, say=notes.append)
    assert [row['status'] for row in rows] == ['completed', 'infrastructure_failure']
    assert not any('team cells are incomplete' in line for line in notes)
    assert (root / 'selector-cache.jsonl').is_file()
    assert not respx_mock.calls


def test_lost_managed_controller_saves_reconciliation_cleanup_failure(matrix, tmp_path, monkeypatch):
    matrix.write_text('run_timeout: 10s\nmatrix:\n  trial:\n    a: {}\nselector:\n  size: 2\n')
    root = tmp_path / 'runs'
    _, run = _record(root, matrix, 'running')
    write_json(run / 'attempt.json', Attempt(phase='running', selector_server_held=True,
        selector_server_jobs=['server-job']).model_dump())
    (run / 'hosts').mkdir()
    (run / 'hosts/controller.host').write_text('controller.example:443\n')
    def unavailable(request):
        raise httpx.ConnectError('controller unreachable')
    monkeypatch.setattr(client, 'connect', lambda _: httpx.Client(
        base_url='http://controller.example', transport=httpx.MockTransport(unavailable)))
    monkeypatch.setattr(ops, '_slurm', lambda *args: CompletedProcess(args, 0, '', ''))
    result = CliRunner().invoke(app, ['sweep', str(matrix), '--root', str(root)])
    assert result.exit_code == 1
    receipt = json.loads((run / 'attempt.json').read_text())
    assert receipt['phase'] == 'running' and receipt['selector_server_held']
    assert 'without the staged spec' in receipt['note']
    assert (root / 'rows.jsonl').is_file()


def test_post_drain_worker_failure_releases_managed_server(matrix, tmp_path, monkeypatch, respx_mock):
    spec = matrix.parent / 'spec.yaml'
    spec.write_text(spec.read_text().replace('  urls: [http://model.example/v1]',
        '  api_key_env: HF_INFERENCE_TOKEN\n  hf_jobs:\n    flavor: a10g-small\n    tool_call_parser: hermes'))
    monkeypatch.setenv('HF_INFERENCE_TOKEN', 'test-inference-key')
    matrix.write_text('run_timeout: 10s\nmatrix:\n  trial:\n    a: {}\nselector:\n  size: 1\n')
    root = tmp_path / 'runs'
    live = _fake_cluster(monkeypatch, root, crash=False, managed=True, account_failure=True)
    result = CliRunner().invoke(app, ['sweep', str(matrix), '--root', str(root)])
    assert result.exit_code == 1
    [row] = [json.loads(line) for line in (root / 'rows.jsonl').read_text().splitlines()]
    receipt = json.loads((root / row['selected_attempt'] / 'attempt.json').read_text())
    assert receipt['failure'] == 'worker_accounting_failed'
    assert not receipt['selector_server_held'] and not live
    assert not respx_mock.calls


def test_yaml_profile_overlaid_before_sweep_matrix(matrix, tmp_path):
    profile = tmp_path / 'cluster.yaml'
    profile.write_text('compute:\n  kind: slurm\n  partition: profile-cpu\nbucket_id: profile/results\n')
    plan = make_plan(matrix, profile=profile)
    assert all(c.spec.compute.partition == 'profile-cpu' and c.spec.bucket_id == 'profile/results'
               for c in plan.cells)
    result = CliRunner().invoke(app, ['sweep', str(matrix), '--profile', str(profile), '--plan'])
    assert result.exit_code == 0, result.output
    assert len(json.loads(result.stdout)) == 2


@pytest.mark.parametrize("profile_compute", ["compute: slurm", "compute:\n  kind: slurm"])
def test_yaml_profile_compute_shorthand_through_prepare(matrix, tmp_path, monkeypatch, profile_compute):
    monkeypatch.delenv('HF_TOKEN', raising=False)
    monkeypatch.setenv('VENV', sys.prefix)
    monkeypatch.setattr('huggingface_hub.get_token', lambda: None)
    monkeypatch.setattr(sources, 'resolve_task', fake_worker.resolve)
    monkeypatch.setattr(sources, 'task_configs', fake_worker.task_configs)

    async def preflight(spec, secrets, client, **kwargs):
        return PreflightReport(swarm=spec.swarm, ok=True, results=[])

    monkeypatch.setattr('legion.controller.preflight.run_preflight', preflight)
    profile = tmp_path / 'cluster.yaml'
    profile.write_text(profile_compute + '\n')
    matrix.write_text('overrides:\n  compute:\n    partition: cpu\n    cpus: 2\n    mem: 3800M\n'
                      '    time: "2:00:00"\nmatrix:\n  trial:\n    a: {}\n')
    plan = make_plan(matrix, profile=str(profile))
    assert plan.cells[0].spec.compute.kind == 'slurm'
    assert plan.cells[0].spec.compute.partition == 'cpu'
    assert plan.cells[0].spec.compute.cpus == 2 and plan.cells[0].spec.compute.mem == '3800M'
    assert plan.cells[0].spec.compute.time == '2:00:00'
    run = tmp_path / 'attempt'
    run.mkdir()
    sweep._prepare(plan, plan.cells[0], run, profile, None, rundir.InitCache())
    data = yaml.safe_load((run / 'experiment/spec.yaml').read_text())
    assert data['compute'] == {'kind': 'slurm', 'partition': 'cpu', 'cpus': 2, 'mem': '3800M', 'time': '2:00:00'}
    assert read_env_file(run / 'run.env')['LEGION_END_CHECK_S'] == '0'
    assert read_env_file(run / 'run.env')['VENV'] == sys.prefix
    assert not (run / 'cluster.env').exists()


@pytest.mark.parametrize('profile_compute', ['compute: slurm', 'compute:\n  kind: slurm'])
def test_aops_profile_preserves_sweep_resources(tmp_path, monkeypatch, profile_compute):
    monkeypatch.setenv('SLURM_PARTITION', 'cpu')
    monkeypatch.setenv('BUCKET_ID', 'example/results')
    monkeypatch.setenv('SERVER_URL', 'http://model/v1')
    source = Path(__file__).resolve().parents[1] / 'experiments/aops-math'
    experiment = tmp_path / 'aops'
    experiment.mkdir()
    (experiment / 'serial.yaml').write_text((source / 'serial.yaml').read_text())
    (experiment / 'aops-math-tasks.yaml').write_text((source / 'aops-math-tasks.yaml').read_text())
    config = yaml.safe_load((source / 'sweep-serial.yaml').read_text())
    config['overrides']['compute']['time'] = '2:00:00'
    path = experiment / 'sweep-serial.yaml'
    path.write_text(yaml.safe_dump(config))
    profile = tmp_path / 'profile.yaml'
    profile.write_text(profile_compute + '\n')
    plan = make_plan(path, profile=profile)
    assert len(plan.cells) == 400
    for cell in plan.cells:
        compute = cell.spec.compute
        assert (compute.kind, compute.partition, compute.cpus, compute.mem, compute.time) == (
            'slurm', 'cpu', 4, '6G', '2:00:00')


def test_execute_resolves_named_yaml_profile(matrix, tmp_path, monkeypatch):
    directory = tmp_path / 'config/legion/profiles'
    directory.mkdir(parents=True)
    (directory / 'hfc.yaml').write_text('compute: slurm\n')
    monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path / 'config'))
    monkeypatch.delenv('LEGION_CONFIG_DIR', raising=False)
    plan = make_plan(matrix, profile='hfc')
    assert sweep.execute(replace(plan, cells=[]), tmp_path / 'out', profile='hfc', say=lambda _: None) == []


def test_selector_plan_inherits_yaml_profile_inference(matrix, tmp_path, respx_mock):
    matrix.write_text(matrix.read_text() + '\nselector:\n  size: 2\n  draws: 1\n')
    profile = tmp_path / 'cluster.yaml'
    profile.write_text('model: profile-model\ninference:\n  context_window: 65536\n')
    plan = make_plan(matrix, profile=profile)
    assert plan.config.selector.model is None and plan.config.selector.inference is None
    assert all(cell.spec.model == 'profile-model' for cell in plan.cells)
    assert all(cell.spec.inference.context_window == 65536 for cell in plan.cells)
    assert not respx_mock.calls


def test_cli_overrides_beat_profiles_matrix_and_placeholders(matrix, tmp_path, monkeypatch):
    monkeypatch.delenv('VLLM_URL', raising=False)
    monkeypatch.delenv('BUCKET_ID', raising=False)
    profile = tmp_path / 'profile.yaml'
    profile.write_text('compute:\n  partition: profile\nbucket_id: profile/bucket\nmodel: profile-model\n')
    matrix.write_text('''overrides:
  compute:
    kind: slurm
    partition: sweep
  bucket_id: ${BUCKET_ID}
  inference:
    urls: ["${VLLM_URL}"]
matrix:
  trial:
    a:
      model: matrix-model
      compute:
        partition: matrix
    b:
      model: matrix-model
      compute:
        partition: matrix
''')
    flags = ['--model', 'cli-model', '--compute.partition', 'cli-cpu', '--bucket_id', 'cli/bucket',
             '--inference.urls', 'http://one/v1', '--inference.urls', 'http://two/v1',
             '--no-loop.notices', '--loop.while.quiet', 'null', '--team_file', '~']
    base = ['sweep', str(matrix), '--profile', str(profile), '--plan', *flags]
    result = CliRunner().invoke(app, base)
    assert result.exit_code == 0, result.output
    rows = json.loads(result.stdout)
    assert len(rows) == 2
    assert all(row['model'] == 'cli-model' and row['bucket_id'] == 'cli/bucket'
               and row['inference']['urls'] == ['http://one/v1', 'http://two/v1'] for row in rows)
    result_json = CliRunner().invoke(app, [*base, '--json'])
    assert result_json.exit_code == 0 and json.loads(result_json.stdout) == rows
    plan = make_plan(matrix, profile=profile, overrides={
        'model': 'cli-model', 'compute': {'partition': 'cli-cpu'}, 'bucket_id': 'cli/bucket',
        'inference': {'urls': ['http://one/v1', 'http://two/v1']},
        'loop': {'notices': False, 'while': {'quiet': None}}, 'team_file': None})
    assert all(c.spec.compute.partition == 'cli-cpu' and c.spec.loop.notices is False for c in plan.cells)
    assert all('quiet' not in c.raw['loop']['while'] for c in plan.cells)
    layered = make_plan(matrix, profile=profile, overrides={'inference': {'urls': ['http://model/v1']}})
    assert all(c.spec.bucket_id == 'profile/bucket' and c.spec.model == 'matrix-model'
               and c.spec.compute.partition == 'matrix' for c in layered.cells)
    assert [c.fingerprint for c in plan.cells] == [row['fingerprint'] for row in rows]
    same = make_plan(matrix, profile=profile, overrides=plan.overrides)
    changed = make_plan(matrix, profile=profile, overrides={**plan.overrides, 'model': 'another-model'})
    assert same.fingerprint == plan.fingerprint and changed.fingerprint != plan.fingerprint
    with pytest.raises(ValueError, match='planned overrides'):
        sweep.execute(plan, tmp_path / 'out', overrides={'model': 'another-model'})


def test_sweep_cli_override_parser_and_selector(matrix):
    matrix.write_text(matrix.read_text() + '\nselector:\n  size: 2\n')
    runner = CliRunner()
    result = runner.invoke(app, ['sweep', '--plan', '--model', 'override-model', '--inference.urls',
                                 'http://new/v1', '--loop.while.agent-output-tokens', '100', '--', str(matrix)])
    assert result.exit_code == 0, result.output
    plan = json.loads(result.stdout)
    assert plan['selector']['size'] == 2
    assert all(cell['model'] == 'override-model' and cell['inference']['urls'] == ['http://new/v1']
               for cell in plan['cells'])
    bad = runner.invoke(app, ['sweep', str(matrix), '--plan', '--inference.urll', 'http://new/v1'])
    assert bad.exit_code != 0 and 'Did you mean --inference.urls?' in bad.output
    missing_plan = runner.invoke(app, ['sweep', str(matrix), '--json'])
    assert missing_plan.exit_code != 0 and '--json requires --plan' in missing_plan.output
    for value in ('null', '~'):
        spaced = runner.invoke(app, ['sweep', str(matrix), '--plan', '--loop.notices', value])
        equals = runner.invoke(app, ['sweep', str(matrix), '--plan', f'--loop.notices={value}'])
        assert spaced.exit_code == equals.exit_code == 0, spaced.output
        assert json.loads(spaced.stdout) == json.loads(equals.stdout)


def test_sweep_aops_overrides_unset_env_and_legacy_env_profile(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / 'experiments/aops-math/sweep-team.yaml'
    for key in ('N', 'INFERENCE_API_KEY_ENV', 'BUCKET_ID', 'SLURM_PARTITION', 'SERVER_URL', 'TASK_ID'):
        monkeypatch.delenv(key, raising=False)
    profile = tmp_path / 'cluster.yaml'
    profile.write_text('compute:\n  partition: cpu\nbucket_id: example/results\n')
    flags = ['--inference.urls', 'http://model.example/v1']
    result = CliRunner().invoke(app, ['sweep', str(path), '--profile', str(profile), '--plan', '--json', *flags])
    assert result.exit_code == 0, result.output
    rows = json.loads(result.stdout)
    assert len(rows) == 400 and all(row['bucket_id'] == 'example/results' for row in rows)
    assert all(row['inference']['urls'] == ['http://model.example/v1'] for row in rows)
    planned = make_plan(path, profile=profile, overrides={'inference': {'urls': ['http://model.example/v1']}})
    assert all(cell.spec.compute.partition == 'cpu' for cell in planned.cells)
    old_profile = tmp_path / 'cluster.env'
    old_profile.write_text('SLURM_PARTITION=cpu\nBUCKET_ID=legacy/bucket\nSERVER_URL=http://legacy/v1\n')
    legacy = CliRunner().invoke(app, ['sweep', str(path), '--profile', str(old_profile), '--plan'])
    assert legacy.exit_code == 0, legacy.output
    assert all(row['bucket_id'] == 'legacy/bucket' and row['inference']['urls'] == ['http://legacy/v1']
               for row in json.loads(legacy.stdout))


def test_sweep_cli_redacts_secret_from_plan_and_errors(matrix, tmp_path, monkeypatch):
    secret = 'example-private-credential'
    secrets = tmp_path / 'secrets.env'
    secrets.write_text(f'PASSWORD={secret}\n')
    secrets.chmod(0o600)
    runner = CliRunner()
    result = runner.invoke(app, ['sweep', str(matrix), '--secrets', str(secrets), '--plan',
                                 '--inference.urls', f'http://host/{secret}/v1'])
    assert result.exit_code == 0, result.output
    assert secret not in result.output and '[redacted]' in result.output
    substituted = runner.invoke(app, ['sweep', str(matrix), '--secrets', str(secrets), '--plan',
                                      '--model', '${PASSWORD}'])
    assert substituted.exit_code == 0 and secret not in substituted.output
    assert all(row['model'] == '[redacted]' for row in json.loads(substituted.stdout))
    profile = tmp_path / 'cluster.env'
    profile.write_text(f'PRIVATE_TOKEN={secret}\n')
    env_profile = runner.invoke(app, ['sweep', str(matrix), '--profile', str(profile), '--plan',
                                       '--model', '${PRIVATE_TOKEN}'])
    assert env_profile.exit_code == 0 and secret not in env_profile.output
    assert all(row['model'] == '[redacted]' for row in json.loads(env_profile.stdout))
    monkeypatch.setenv('OPENAI_KEY', secret)
    ambient = runner.invoke(app, ['sweep', str(matrix), '--plan', '--inference.urls', f'http://host/{secret}'])
    assert ambient.exit_code == 0 and secret not in ambient.output
    bad = runner.invoke(app, ['sweep', str(matrix), '--secrets', str(secrets), '--plan',
                              '--inference.urls', f'[{secret}'])
    assert bad.exit_code != 0 and secret not in bad.output


def test_sweep_redacts_all_credentials_on_early_errors(matrix, tmp_path, monkeypatch):
    ambient = 'ambient-private-value'
    profile_secret = 'profile-private-value'
    explicit = 'explicit-private-value'
    monkeypatch.setenv('OPENAI_KEY', ambient)
    profile = tmp_path / 'cluster.env'
    profile.write_text(f'PRIVATE_KEY={profile_secret}\n')
    secrets = tmp_path / 'secrets.env'
    secrets.write_text(f'PASSWORD={explicit}\n')
    secrets.chmod(0o600)
    runner = CliRunner()
    for secret in (ambient, profile_secret, explicit):
        result = runner.invoke(app, ['sweep', str(matrix), '--profile', str(profile),
                                    '--secrets', str(secrets), '--plan', '--inference.urls', f'[{secret}'])
        assert result.exit_code != 0 and secret not in result.output and '[redacted]' in result.output
    missing = tmp_path / f'{ambient}-{explicit}.yaml'
    result = runner.invoke(app, ['sweep', str(matrix), '--profile', str(missing),
                                '--secrets', str(secrets), '--plan'])
    assert result.exit_code != 0 and ambient not in result.output and explicit not in result.output
    assert '[redacted]' in result.output


def test_sweep_executes_and_resumes_with_cli_overrides(matrix, tmp_path, monkeypatch):
    matrix.write_text(matrix.read_text().replace('max_runs: 2', 'max_runs: 1'))
    root = tmp_path / 'runs'
    _fake_cluster(monkeypatch, root, crash=False)
    flags = ['--bucket_id', 'example/cli', '--inference.urls', 'http://model.example/v1']
    args = ['sweep', str(matrix), '--root', str(root), *flags]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in (root / 'rows.jsonl').read_text().splitlines()]
    assert all(row['status'] == 'completed' for row in rows)
    for row in rows:
        data = yaml.safe_load((root / row['selected_attempt'] / 'experiment/spec.yaml').read_text())
        assert data['bucket_id'] == 'example/cli'
        assert data['inference']['urls'] == ['http://model.example/v1']
    resumed = CliRunner().invoke(app, args)
    assert resumed.exit_code == 0, resumed.output
    changed = CliRunner().invoke(app, ['sweep', str(matrix), '--root', str(root), '--bucket_id', 'example/new'])
    assert changed.exit_code != 0 and 'sweep inputs changed' in changed.output


def test_preparation_budget_resets_on_resume_after_long_retry(matrix, tmp_path, monkeypatch):
    plan = make_plan(matrix)
    run = tmp_path / "run"
    run.mkdir()
    now = time.time()
    write_json(run / "attempt.json", Attempt(retry_at=now - 1, preparation_deadline=now - 300,
                                               preparation_failures=4).model_dump())
    calls = []

    def prepare(*args):
        calls.append(1)
        raise ValueError("bad spec")

    monkeypatch.setattr(sweep, "_prepare", prepare)
    assert sweep._run_attempt(plan, plan.cells[0], run, None, None, Event(), rundir.InitCache())
    attempt = Attempt.model_validate_json((run / "attempt.json").read_text())
    assert calls == [1] and attempt.phase == "setup_failed"
    assert attempt.retry_at is None and attempt.preparation_deadline is None and attempt.preparation_failures == 0


def test_bucket_creation_long_rate_limit_resumes_preparing_attempt(matrix, tmp_path, monkeypatch):
    root = tmp_path / "runs"
    plan, run = _record(root, matrix, "preparing")
    _fake_cluster(monkeypatch, root, crash=False)
    calls = []

    def create(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            request = hf_httpx.Request("POST", "https://example.invalid")
            response = hf_httpx.Response(429, headers={"Retry-After": "3600"}, request=request)
            response.raise_for_status()

    monkeypatch.setattr(huggingface_hub.HfApi, "create_bucket", create)
    assert not sweep._run_attempt(plan, plan.cells[0], run, None, None, Event(), rundir.InitCache())
    attempt = Attempt.model_validate_json((run / "attempt.json").read_text())
    assert attempt.phase == "preparing" and attempt.retry_at > time.time() + 300
    attempt.retry_at = time.time() - 1
    attempt.preparation_deadline = time.time() - 300
    attempt.preparation_failures = 4
    write_json(run / "attempt.json", attempt.model_dump())
    assert sweep._run_attempt(plan, plan.cells[0], run, None, None, Event(), rundir.InitCache())
    attempt = Attempt.model_validate_json((run / "attempt.json").read_text())
    assert attempt.phase == "completed" and attempt.retry_at is None and attempt.preparation_deadline is None
    assert attempt.preparation_failures == 0 and len(calls) == 2


def test_reconcile_resets_expired_launch_budget(matrix, tmp_path, monkeypatch):
    plan, run = _record(tmp_path / "runs", matrix, "launching")
    attempt = Attempt.model_validate_json((run / "attempt.json").read_text())
    attempt.retry_at = time.time() - 1
    attempt.preparation_deadline = time.time() - 300
    attempt.preparation_failures = 4
    write_json(run / "attempt.json", attempt.model_dump())
    calls = []
    monkeypatch.setattr(sweep, "_launch", lambda *args: calls.append(1))
    monkeypatch.setattr(sweep, "_running_status", lambda *args: {})
    assert sweep._reconcile(plan, plan.cells[0], run, Event(), rundir.InitCache()) is None
    attempt = Attempt.model_validate_json((run / "attempt.json").read_text())
    assert calls == [1] and attempt.phase == "running"
    assert attempt.retry_at is None and attempt.preparation_deadline is None and attempt.preparation_failures == 0


def test_attempt_retry_at_never_undershoots_shared_cooldown(monkeypatch):
    monkeypatch.setattr(hub_retry.time, "time", lambda: 100.0)
    cooldown = hub_retry.HubCooldown(101.0, "offline", cached=True)
    assert sweep._attempt_retry_at(cooldown, 3) == 101.0
    fresh = hub_retry.HubCooldown(100.25, "offline")
    assert sweep._attempt_retry_at(fresh, 3) == 102.0


@pytest.mark.parametrize("resume", ["blocked", "expired"])
@pytest.mark.parametrize("slots", [1, 2])
def test_checkpoint_recovery_retains_capacity_and_resumes_same_attempt(matrix, tmp_path, monkeypatch, slots, resume):
    matrix.write_text(matrix.read_text().replace("max_runs: 2", f"max_runs: {slots}")
                      + "\ninfrastructure_retries: 1\n")
    plan = make_plan(matrix)
    cell_a, cell_b = plan.cells
    root = tmp_path / "runs"
    calls = []
    blocked = True

    def checkpoint(run):
        if run.parent.name == cell_a.key:
            calls.append(run.name)
            receipt = Attempt.model_validate_json((run / "attempt.json").read_text())
            assert receipt.phase == "draining" and not receipt.drained
            if blocked:
                return httpx.Response(500, json={"detail": "checkpoint unavailable"})
        return httpx.Response(200, json={"files": 1})

    _fake_cluster(monkeypatch, root, crash=False, checkpoint=checkpoint)
    monkeypatch.setattr(sweep, "_checkpoint_delay", lambda *_: 0)
    monkeypatch.setattr(sweep, "_CHECKPOINT_ATTEMPTS", 2)
    rows = {row["cell"]: row for row in sweep.execute(plan, root)}
    assert rows[cell_b.key]["status"] == ("completed" if slots == 2 else "pending")
    assert rows[cell_a.key]["status"] == "draining"
    assert rows[cell_a.key]["attempts"][0]["checkpoint_blocked"]
    assert len(calls) == 2 and len(set(calls)) == 1
    [receipt] = (root / cell_a.key).glob("*/attempt.json")
    attempt = Attempt.model_validate_json(receipt.read_text())
    assert not attempt.drained and attempt.checkpoint_blocked
    assert (receipt.parent / "hosts/controller.host").exists()
    assert ops._state(f"legion-ctl-{receipt.parent.name}")
    if resume == "expired":
        attempt.checkpoint_blocked = False
        attempt.checkpoint_deadline = time.time() - 1
        write_json(receipt, attempt.model_dump())

    blocked = False
    resumed = {row["cell"]: row for row in sweep.execute(plan, root)}
    assert resumed[cell_b.key]["status"] == resumed[cell_a.key]["status"] == "completed"
    assert calls == [receipt.parent.name] * 3
    assert list((root / cell_a.key).glob("*/attempt.json")) == [receipt]
    assert not ops._state(f"legion-ctl-{receipt.parent.name}")


def test_checkpoint_retries_spread_out_and_honor_server_delay(matrix, tmp_path, monkeypatch):
    from types import ModuleType

    plan = make_plan(matrix)
    root = tmp_path / "runs"
    target = plan.cells[0].key
    called = []
    now = [time.time()]
    clock = ModuleType("clock")
    clock.time = lambda: now[0]
    clock.monotonic = time.monotonic
    clock.strftime = time.strftime
    clock.localtime = time.localtime
    monkeypatch.setattr(sweep, "time", clock)
    original = sweep._check_stop

    def wait(stop, seconds=None):
        original(stop)
        if seconds:
            now[0] += seconds

    def checkpoint(run):
        if run.parent.name != target:
            return httpx.Response(200, json={"files": 1})
        called.append(now[0])
        if len(called) == 1:
            return httpx.Response(500, headers={"Retry-After": "32"}, json={"detail": "rate limited"})
        if len(called) == 2:
            return httpx.Response(200, json={"files": True})  # ambiguous acknowledgement
        return httpx.Response(200, json={"files": 1})

    _fake_cluster(monkeypatch, root, crash=False, checkpoint=checkpoint)
    monkeypatch.setattr(sweep, "_check_stop", wait)
    rows = sweep.execute(plan, root)
    assert all(row["status"] == "completed" for row in rows)
    assert len(called) == 3
    assert 32 <= called[1] - called[0] <= 42
    assert 40 <= called[2] - called[1] <= 60


@pytest.mark.parametrize("mixed", [False, True])
def test_driver_preflight_failure_only_retries_proven_transient_zero_job_attempts(matrix, tmp_path, monkeypatch, mixed):
    from legion.models import PreflightFailure, PreflightResult

    matrix.write_text("infrastructure_retries: 1\nrun_timeout: 10s\nmatrix:\n  trial:\n    a:\n"
                      "      task:\n        selector: task-a\n")
    plan = make_plan(matrix)
    root = tmp_path / "runs"
    _fake_cluster(monkeypatch, root, crash=False)
    submitted = []
    slurm = ops._slurm

    def record(*args):
        if args[0] == "sbatch":
            submitted.append(Path(args[-1]).name)
        return slurm(*args)

    async def preflight(spec, env, client, **kwargs):
        if spec.swarm.endswith("-r1"):
            return PreflightReport(swarm=spec.swarm, ok=True, results=[])
        failures = [PreflightFailure.timeout]
        if mixed:
            failures.append(PreflightFailure.authentication)
        return PreflightReport(swarm=spec.swarm, ok=False, results=[
            PreflightResult(model="test-model", provider="inference", types=["agent"],
                            api="chat_completions", ok=False, error="redacted detail", failures=failures),
        ])

    monkeypatch.setattr(ops, "_slurm", record)
    monkeypatch.setattr("legion.controller.preflight.run_preflight", preflight)
    [row] = sweep.execute(plan, root)
    failed = row["attempts"][0]
    assert "redacted detail" in failed["note"]
    if mixed:
        assert row["status"] == "setup_failed" and not submitted
    else:
        assert failed["status"] == "infrastructure_failure"
        assert failed["failure"] == "provider_preflight_transient"
        assert row["status"] == "completed"
        assert len(submitted) == 1 and submitted[0].endswith("-r1")


def test_initial_reconcile_settles_a_dead_blocked_controller(matrix, tmp_path, monkeypatch):
    root = tmp_path / "runs"
    plan, blocked = _record(root, matrix, "draining")
    write_json(blocked / "attempt.json", Attempt(phase="draining", checkpoint_attempts=3,
                                                checkpoint_blocked=True, note="checkpoint held").model_dump())
    _fake_cluster(monkeypatch, root, crash=False)
    rows = {row["cell"]: row for row in sweep.execute(plan, root)}
    lost = rows[plan.cells[0].key]["attempts"][0]
    assert lost["status"] == "infrastructure_failure" and lost["failure"] == "controller_lost"
    assert "checkpoint_blocked" not in lost
    assert rows[plan.cells[1].key]["status"] == "completed"
