"""Exercise the skill with real Git bundles, local shell workspaces and offline Harbor Trials."""
import asyncio
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from harbor.environments.base import ExecResult
from harbor.models.trial.result import ExceptionInfo, StepResult, TrialResult
from harbor.trial.trial import Trial

from legion import latency
from legion.git_bundle import git
from legion.results import TRAJECTORY_FORMAT, load_trajectory

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "grade_snapshots.py"
SPEC = importlib.util.spec_from_file_location("grade_snapshots", SCRIPT)
grader = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = grader  # Harbor resolves the configured agent by import path.
SPEC.loader.exec_module(grader)
pytestmark = pytest.mark.skipif(not shutil.which("git") or not shutil.which("bash"),
                                reason="grading requires Bash and Git")


def test_sampling_uses_elapsed_time_and_always_includes_head():
    history = [grader.Commit(str(t), t) for t in [0, 1, 3, 10, 30, 50, 100, 500]]
    assert grader.sample(history, 1, "time", 0) == history[-1:]
    linear = grader.sample(history, 4, "time", 0)
    logged = grader.sample(history, 4, "log-time", 0)
    assert [c.timestamp for c in linear] == [0, 50, 100, 500]
    assert [c.timestamp for c in logged] == [0, 10, 50, 500]
    same_time = [grader.Commit(str(i), 5) for i in range(6)]
    assert len(set(grader.sample(same_time, 4, "time", 0))) == 4
    assert same_time[-1] in grader.sample(same_time, 4, "time", 0)


@pytest.mark.parametrize("independent,expected", [(True, 23), (False, 28)])
def test_replay_respects_independent_final_round(tmp_path, independent, expected):
    (tmp_path / "latency.json").write_text(json.dumps({"independent": independent, "prefill_rate": 100,
                                                       "decode_rate": 1}))

    def stream(name, before, after, peers):
        return [{"format": latency.FORMAT, "agent": name},
                {"type": "call", "ts": 1, "new": 0, "out": before},
                {"type": "prompt", "ts": 2, "final": {"id": "f", "reason": "max_rounds", "agents": peers}},
                {"type": "call", "ts": 3, "new": 0, "out": after}]
    summaries = [stream("a", 3, 20, ["a", "b"]), stream("b", 8, 1, ["a", "b"])]
    commits = [grader.Commit("head", 3)]
    result = grader.replay(tmp_path, commits, summaries, 0)
    assert result["latency_complete"]
    assert result["snapshots"][0]["derived_lat_s"] == expected
    summaries[0][2]["final"]["agents"].append("missing")
    result = grader.replay(tmp_path, commits, summaries, 0)
    assert result["latency_complete"] is independent
    assert result["snapshots"][0]["derived_lat_s"] == (23 if independent else None)


def make_bundle(root: Path, timestamps=(100, 110, 120), branch="snapshots") -> Path:
    repo = root / "repo"
    git("init", "-qb", branch, str(repo))
    for i, timestamp in enumerate(timestamps):
        (repo / "program").write_text(str(i))
        git("-C", str(repo), "add", "program")
        # Set both commit clocks without touching the grader's Git environment.
        date = f"@{timestamp} +0000"
        subprocess.run(["git", "-C", str(repo), "-c", "user.name=Legion",
                        "-c", "user.email=grader@legion.invalid", "commit", "-qm", f"Version {i}"],
                       check=True, env={**os.environ, "GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date})
    bundle = root / grader.BUNDLE
    bundle.parent.mkdir()
    git("-C", str(repo), "bundle", "create", str(bundle), branch)
    return bundle


def test_standalone_dry_run_reads_bundle_board_and_prefix_evidence(tmp_path):
    make_bundle(tmp_path)
    a = [{"format": latency.FORMAT, "agent": "a"}, {"type": "call", "ts": 101, "new": 0, "out": 50}]
    b = [{"format": latency.FORMAT, "agent": "b"}, {"type": "seen", "ts": 109, "ids": [7]},
         {"type": "call", "ts": 110, "new": 0, "out": 100}]
    (tmp_path / "latency.jsonl").write_text(latency.dumps(a) + latency.dumps(b))
    (tmp_path / "board.jsonl").write_text(
        '{"message":{"id":7,"created_at":108,"sender":{"external_id":"a"}}}\n')
    (tmp_path / "latency.json").write_text('{"board": true}')
    (tmp_path / "snapshot-task.json").write_text('{"started_at": 100}')
    process = subprocess.run([sys.executable, str(Path(grader.__file__)), str(tmp_path),
                              "--dry-run", "--max-snapshots", "3"],
                             check=True, capture_output=True, text=True)
    data = json.loads(process.stdout)
    assert data["history"] == "first_parent"
    assert data["format"] == TRAJECTORY_FORMAT and data["head"] == data["snapshots"][-1]["commit"]
    assert data["latency_complete"] and data["latency_evidence"]["board"] and not data["complete"]
    assert [(p["wall_s"], p["derived_lat_s"], p["prefix_output_tokens"], p["reward"])
            for p in data["snapshots"]] == [(0, 0, 0, None), (10, 3, 150, None), (20, 3, 150, None)]
    assert not (tmp_path / "trajectory.json").exists()


async def test_team_history_follows_actual_push_tips_across_agent_merge(tmp_path, capsys):
    repo = tmp_path / "repo"
    git("init", "-qb", "main", str(repo))

    def command(*args):
        return git("-C", str(repo), "-c", "user.name=Agent", "-c", "user.email=agent@legion.invalid",
                   *args, text=True, capture_output=True).stdout.strip()

    command("commit", "--allow-empty", "-qm", "Seed")
    seed = command("rev-parse", "HEAD")
    command("switch", "-qc", "b-wip")
    command("commit", "--allow-empty", "-qm", "B work in progress")
    b_wip = command("rev-parse", "HEAD")
    command("switch", "-q", "main")
    command("commit", "--allow-empty", "-qm", "A publishes")
    a = command("rev-parse", "HEAD")
    command("switch", "-q", "b-wip")
    command("merge", "--no-edit", "main")
    b = command("rev-parse", "HEAD")
    command("switch", "-q", "main")
    command("merge", "--ff-only", "b-wip")
    assert command("rev-parse", "main^1") == b_wip
    pushes = [
        {"accepted": True, "at": "1970-01-01T00:01:50.250Z", "changed": {"refs/heads/main": [seed, a]}},
        {"accepted": False, "at": "1970-01-01T00:01:51Z", "changed": {"refs/heads/main": [seed, a]}},
        {"accepted": True, "at": "1970-01-01T00:02:07Z", "changed": {"refs/heads/main": [a, b]}},
    ]
    commits, ref = grader.history(repo, seed, pushes)
    assert ref == "refs/heads/main"
    assert [row.sha for row in commits] == [seed, a, b]
    assert [row.timestamp for row in commits[1:]] == [110.25, 127]
    assert [row.sha for row in grader.history(repo, seed)[0]] == [seed, b]

    with pytest.raises(ValueError, match="does not connect"):
        grader.history(repo, seed, pushes[1:])

    bundle = tmp_path / grader.BUNDLE
    bundle.parent.mkdir()
    git("-C", str(repo), "bundle", "create", str(bundle), "main")
    grader.write_json(bundle.with_name("commit.json"), {"seed_commit": seed, "workspace": "/app"})
    (tmp_path / "latency.jsonl").write_text(latency.dumps([{"format": latency.FORMAT, "agent": "a"}]))
    args = grader.options([str(tmp_path), "--dry-run"])
    assert await grader.run(args) == 0
    legacy = json.loads(capsys.readouterr().out)
    assert (legacy["history"], [p["commit"] for p in legacy["snapshots"]]) == ("seed_head", [seed, b])

    grader.write_json(bundle.with_name("repository.json"), {"pushes": pushes})
    assert await grader.run(args) == 0
    recorded = json.loads(capsys.readouterr().out)
    assert recorded["history"] == "push_log"
    published = [(p["commit"], p["timestamp"]) for p in recorded["snapshots"] if p["commit"] != seed]
    assert published == [(a, 110.25), (b, 127)]

    command("branch", "-m", "snapshots")
    solo, ref = grader.history(repo, None)
    assert ref == grader.SNAPSHOT_REF
    assert [c.sha for c in solo] == [seed, b_wip, b]


def test_seed_before_run_and_skewed_head_are_sampled_correctly():
    seed = grader.Commit("seed", -365 * 86400)
    # A clock-skewed earlier tip can have a timestamp after HEAD.
    commits = [seed, *(grader.Commit(f"c{i}", i * 600) for i in range(1, 25)), grader.Commit("head", 14100)]
    picked = grader.sample(commits, 6, "time", started_at=0)
    assert [c.sha for c in picked] == ["seed", "c5", "c10", "c14", "c19", "head"]
    assert grader.sample(commits, len(commits), "time", started_at=0)[-1].sha == "head"


@pytest.mark.parametrize("content", [None, "not-json\n", '{"message":{}}\n'])
async def test_required_board_missing_or_malformed_stops_before_grading(tmp_path, content):
    make_bundle(tmp_path)
    (tmp_path / "latency.jsonl").write_text(latency.dumps([{"format": latency.FORMAT, "agent": "a"}]))
    (tmp_path / "latency.json").write_text('{"board":true}')
    if content is not None:
        (tmp_path / "board.jsonl").write_text(content)
    with pytest.raises(ValueError, match=r"board\.jsonl"):
        await grader.run(grader.options([str(tmp_path)]))
    assert not (tmp_path / "trajectory.json").exists()
    assert not (tmp_path / ".snapshot-grades").exists()


async def test_trial_board_and_recorded_rates(tmp_path, capsys):
    make_bundle(tmp_path)
    folder = tmp_path / "trial/artifacts/legion"
    folder.mkdir(parents=True)
    (folder / "board.jsonl").write_text(
        '{"message":{"id":7,"created_at":108,"sender":{"external_id":"a"}}}\n')
    (tmp_path / "latency.json").write_text('{"board":true,"prefill_rate":10,"decode_rate":25}')
    a = [{"format": latency.FORMAT, "agent": "a"}, {"type": "call", "ts": 101, "new": 10, "out": 50}]
    b = [{"format": latency.FORMAT, "agent": "b"}, {"type": "seen", "ts": 109, "ids": [7]},
         {"type": "call", "ts": 110, "new": 0, "out": 100}]
    (tmp_path / "latency.jsonl").write_text(latency.dumps(a) + latency.dumps(b))
    await grader.run(grader.options([str(tmp_path), "--dry-run"]))
    data = json.loads(capsys.readouterr().out)
    assert data["latency_evidence"]["board"]
    assert data["snapshots"][1]["derived_lat_s"] == 7


async def test_pinned_task_reuses_existing_receipt_without_downloading(tmp_path):
    make_bundle(tmp_path, (100,))
    (tmp_path / "latency.jsonl").write_text(latency.dumps([{"format": latency.FORMAT, "agent": "a"}]))
    manifest = {"registry_commit": "a" * 40, "dataset": "test", "task": {"git_commit_id": "b" * 40}}
    grader.write_json(tmp_path / "snapshot-task.json", {"manifest": manifest})
    head = git("-C", str(tmp_path / "repo"), "rev-parse", "HEAD", text=True, capture_output=True).stdout.strip()
    for version, reward in ((3, 1), (4, 0.375)):
        key = json.dumps([version, manifest, None, grader.SNAPSHOT_REF, None, "reward", []], sort_keys=True)
        cache = tmp_path / ".snapshot-grades" / hashlib.sha256(key.encode()).hexdigest()
        cache.mkdir(parents=True)
        grader.write_json(cache / f"{head}.json", {"reward": reward})
    assert await grader.run(grader.options([str(tmp_path)])) == 0
    assert load_trajectory(tmp_path)["snapshots"][0]["reward"] == 0.375


def local_task(tmp_path, config='[environment]\ndocker_image = "python:3.12"\n'):
    (tmp_path / "latency.jsonl").write_text(latency.dumps([{"format": latency.FORMAT, "agent": "a"}]))
    task = tmp_path / "task"
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "instruction.md").write_text("Run")
    (task / "task.toml").write_text(config)
    (task / "tests/test.sh").write_text("exit 0")
    return task


def trial_result(trial, rewards, **kwargs):
    cfg = trial.config
    return TrialResult(task_name="test", trial_name=cfg.trial_name,
                       trial_uri=(cfg.trials_dir / cfg.trial_name).as_uri(),
                       task_id={"path": cfg.task.path}, config=cfg, task_checksum="test",
                       agent_info={"name": "nop", "version": "1"},
                       verifier_result={"rewards": rewards} if rewards is not None else None, **kwargs)


async def test_cache_zero_error_retry_diagnostics_and_task_identity(tmp_path, monkeypatch, capsys):
    make_bundle(tmp_path, (100, 110))
    task = local_task(tmp_path)
    args = [str(tmp_path), "--task", str(task), "--workers", "2", "--reward-key", "score",
            "--verifier-secret", "JUDGE_VALUE"]
    attempted = []
    monkeypatch.setenv("JUDGE_VALUE", "diagnostics-secret-value")
    monkeypatch.setenv("SHLVL", "1")
    monkeypatch.setenv("LC_ALL", "C")
    monkeypatch.setenv("PROJECT", "keep-this-text")

    async def container_run(trial):
        assert isinstance(trial.agent, grader.SnapshotAgent)
        attempted.append(trial.agent.commit)
        cfg = trial.config
        folder = cfg.trials_dir / cfg.trial_name
        if len(attempted) == 2:
            (folder / "verifier").mkdir(exist_ok=True)
            (folder / "verifier/test.log").write_text("failed diagnostics-secret-value keep-this-text")
            raise RuntimeError("exit 1 Command failed diagnostics-secret-value")
        return trial_result(trial, {"score": 0 if len(attempted) == 1 else 0.75})

    monkeypatch.setattr(Trial, "run", container_run)
    assert await grader.run(grader.options(args)) == 1
    data = load_trajectory(tmp_path)
    assert not data["complete"] and list(data["grading_errors"]) == [attempted[1]]
    assert [p["reward"] for p in data["snapshots"]] == [0, None]
    cache = tmp_path / ".snapshot-grades"
    receipt = next(cache.rglob(f"{attempted[1]}.json")).read_text()
    for output in (capsys.readouterr().err, json.dumps(data), receipt):
        assert "exit 1 Command failed [redacted]" in output and "diagnostics-secret-value" not in output
    assert next(cache.rglob("test.log")).read_text() == "failed [redacted] keep-this-text"
    assert await grader.run(grader.options(args)) == 1 and len(attempted) == 2
    assert await grader.run(grader.options([*args, "--retry-errors"])) == 0
    assert len(attempted) == 3 and attempted[2] == attempted[1]
    data = load_trajectory(tmp_path)
    assert data["complete"] and [p["reward"] for p in data["snapshots"]] == [0, 0.75]
    assert await grader.run(grader.options(args)) == 0 and len(attempted) == 3
    (task / "tests/test.sh").write_text("exit 1")
    assert await grader.run(grader.options(args)) == 0 and len(attempted) == 5


class ShellSandbox:
    """Map the container's scratch path to a private folder and run its actual Bash commands."""

    def __init__(self, workspace):
        self.workspace = workspace

    def local(self, path):
        return str(path).replace("/tmp/legion-grade-", str(self.workspace.parent / "legion-grade-"))

    async def exec(self, command, timeout_sec, *, user):
        assert user == "root"
        process = await asyncio.create_subprocess_shell(self.local(command), cwd=self.workspace)
        return ExecResult(return_code=await asyncio.wait_for(process.wait(), timeout_sec))

    async def ensure_dirs(self, paths, *, chmod):
        assert not chmod
        for path in paths:
            assert str(path).startswith("/tmp/legion-grade-")
            Path(self.local(path)).mkdir(parents=True, exist_ok=True)

    async def upload_dir(self, source, target):
        shutil.copytree(source, self.local(target), symlinks=True, dirs_exist_ok=True)


@pytest.mark.parametrize("issue", ["invalid seed", "naive time", "bad old", "bad new", "cycle"])
def test_invalid_push_log(tmp_path, issue):
    make_bundle(tmp_path, (100, 110), branch="main")
    repo = tmp_path / "repo"
    head, seed = git("-C", str(repo), "rev-list", "main", text=True, capture_output=True).stdout.split()
    assert grader.history(repo, head, [])[0] == [grader.Commit(head, 110)]
    at = "1970-01-01T00:01:51"
    update = ["abc" if issue == "bad old" else seed, "def" if issue == "bad new" else head]
    pushes = [{"accepted": True, "at": at if issue == "naive time" else at + "Z",
               "changed": {grader.TEAM_REF: update}}]
    if issue == "cycle":
        pushes.append({"accepted": True, "at": at + "Z", "changed": {grader.TEAM_REF: [head, seed]}})
    message = {"invalid seed": "seed_commit", "cycle": "does not connect"}.get(issue, "invalid main update")
    with pytest.raises(ValueError, match=message):
        grader.history(repo, "abc" if issue == "invalid seed" else seed, pushes)


@pytest.mark.parametrize("last", [108, 110.75])
async def test_seed_head_uses_later_of_head_and_last_event(tmp_path, capsys, last):
    bundle = make_bundle(tmp_path, (100, 110), branch="main")
    seed = git("-C", str(tmp_path / "repo"), "rev-parse", "HEAD^", text=True, capture_output=True).stdout.strip()
    (tmp_path / "latency.jsonl").write_text(latency.dumps([
        {"format": latency.FORMAT, "agent": "a"}, {"type": "call", "ts": last, "new": 0, "out": 50}]))
    args = grader.options([str(tmp_path), "--dry-run"])
    with pytest.raises(ValueError, match="seed_commit"):
        await grader.run(args)
    grader.write_json(bundle.with_name("repository.json"), {"seed_commit": seed})
    with pytest.raises(ValueError, match="workspace"):
        await grader.run(args)
    grader.write_json(bundle.with_name("repository.json"), {"seed_commit": seed, "workspace": "/app"})
    await grader.run(args)
    point = json.loads(capsys.readouterr().out)["snapshots"][-1]
    assert point["timestamp"] == max(110, last) and point["derived_lat_s"] == 1


@pytest.mark.parametrize("content", ["", '{"message":{"id":8,"created_at":108,"sender":{"external_id":"a"}}}\n'])
async def test_incomplete_board_nulls_latency_but_keeps_tokens(tmp_path, capsys, content):
    make_bundle(tmp_path)
    a = [{"format": latency.FORMAT, "agent": "a"}, {"type": "call", "ts": 101, "new": 0, "out": 50}]
    b = [{"format": latency.FORMAT, "agent": "b"}, {"type": "prompt", "ts": 109, "message_ids": [7]},
         {"type": "call", "ts": 110, "new": 0, "out": 100}]
    (tmp_path / "latency.jsonl").write_text(latency.dumps(a) + latency.dumps(b))
    (tmp_path / "board.jsonl").write_text(content)
    args = grader.options([str(tmp_path), "--dry-run"])
    for recorded in ([], ["a"]):
        grader.write_json(tmp_path / "latency.json", {"board": True, "incomplete_agents": recorded})
        await grader.run(args)
        data = json.loads(capsys.readouterr().out)
        assert data["latency_evidence"]["incomplete_agents"] == [*recorded, "b"]
        assert not data["latency_complete"]
        assert all(point["derived_lat_s"] is None for point in data["snapshots"])
        assert data["snapshots"][-1]["prefix_output_tokens"] == 150


@pytest.mark.parametrize(("issue", "message"), [
    ("skipped", "malformed board.jsonl"), ("infinite", "malformed board.jsonl"),
    ("windows", "Linux Harbor task"), ("no task", "task.toml"),
])
async def test_bad_inputs_are_fatal(tmp_path, issue, message):
    make_bundle(tmp_path)
    task = local_task(tmp_path, '[environment]\nos = "windows"\ndocker_image = "example"\n')
    (task / "tests/test.bat").write_text("exit 0")
    if issue == "no task":
        (task / "task.toml").unlink()
    if issue == "skipped":
        (tmp_path / "latency.json").write_text('{"skipped":{"board.jsonl":1}}')
    if issue == "infinite":
        (tmp_path / "board.jsonl").write_text(
            '{"message":{"id":7,"created_at":"inf","sender":{"external_id":"a"}}}\n')
    with pytest.raises(ValueError, match=message):
        await grader.run(grader.options([str(tmp_path), "--task", str(task)]))
    assert not (tmp_path / "trajectory.json").exists()


def test_fatal_cli_status(tmp_path):
    process = subprocess.run([sys.executable, SCRIPT, tmp_path], check=False, capture_output=True, text=True)
    assert process.returncode == 2 and "Git bundle" in process.stderr


@pytest.mark.parametrize("failure", ["trial", "step", "missing key", "nan", "no verifier", "exec"])
async def test_harbor_failure_never_caches_a_reward(tmp_path, monkeypatch, failure):
    make_bundle(tmp_path, (100,))
    task = local_task(tmp_path)

    class FailedRestore(ShellSandbox):
        async def exec(self, command, **kwargs):
            return ExecResult(return_code=1)

    async def container_run(trial):
        error = ExceptionInfo.from_exception(TimeoutError("agent timed out"))
        if failure == "exec":
            await trial.agent.run("", FailedRestore(tmp_path / "app"), None)
        rewards = {"missing key": {"other": 1}, "nan": {"reward": float("nan")}, "no verifier": None}
        return trial_result(trial, rewards.get(failure, {"reward": 1}),
                            exception_info=error if failure == "trial" else None,
                            step_results=[StepResult(step_name="run", exception_info=error)]
                            if failure == "step" else None)

    monkeypatch.setattr(Trial, "run", container_run)
    assert await grader.run(grader.options([str(tmp_path), "--task", str(task)])) == 1
    data = load_trajectory(tmp_path)
    point, = data["snapshots"]
    assert point["reward"] is None and not data["complete"]
    message = data["grading_errors"][point["commit"]]
    expected = {"trial": "timed out", "step": "timed out", "exec": "restore failed (exit 1)"}
    assert expected.get(failure, "finite") in message
    receipt = next((tmp_path / ".snapshot-grades").rglob(f"{point['commit']}.json"))
    assert json.loads(receipt.read_text()) == {"status": "error", "error": message}


@pytest.mark.parametrize("configured", [False, True])
async def test_solo_restores_image_workdir_or_task_override(tmp_path, monkeypatch, configured):
    make_bundle(tmp_path, (100,))
    app, alternate = tmp_path / "app", tmp_path / "other"
    for directory in (app, alternate):
        directory.mkdir(mode=0o750)
        (directory / "program").write_text("starter")
    config = '[agent]\nuser = "coder"\n[environment]\n'
    if configured:
        config += f'workdir = "{alternate}"\n'
    task = local_task(tmp_path, config)
    (task / "environment/Dockerfile").write_text("FROM python:3.12\nWORKDIR /app\n")

    async def container_run(trial):
        assert trial.task.config.agent.user == "coder"
        assert trial.agent.workspace == (alternate if configured else None)
        await trial.agent.run("", ShellSandbox(app), None)
        return trial_result(trial, {"reward": 1})

    monkeypatch.setattr(Trial, "run", container_run)
    assert await grader.run(grader.options([str(tmp_path), "--task", str(task)])) == 0
    for directory in (app, alternate):
        expected = "0" if directory == (alternate if configured else app) else "starter"
        assert (directory / "program").read_text() == expected
        assert directory.stat().st_mode & 0o777 == 0o750


async def test_solo_overlay_clears_only_paths_eligible_for_snapshot(tmp_path):
    workspace, snapshot = tmp_path / "workspace", tmp_path / "snapshot"
    workspace.mkdir()
    snapshot.mkdir()
    git("init", "-q", str(workspace))
    (workspace / ".gitignore").write_text("build/\nignored-tracked\n")
    (snapshot / ".gitignore").write_text("build/\nignored-tracked\n")
    (workspace / "ignored-tracked").write_text("tracked despite ignore")
    git("-C", str(workspace), "add", "-f", "ignored-tracked")
    (workspace / "deleted").write_text("from image")
    (workspace / "old-name").write_text("from image")
    (workspace / "dir").mkdir()
    (workspace / "dir" / "old").write_text("obsolete nested data")
    (workspace / "dir" / ".env").write_text("required image setting")
    for name in ("target", "build", "nested"):
        (workspace / name).mkdir()
        (workspace / name / "preserved").write_text("image content")
    git("init", "-q", str(workspace / "nested"))
    worktree = workspace / "linked"
    worktree.mkdir()
    (worktree / ".git").write_text("gitdir: ../missing")
    (worktree / "code").write_text("worktree")
    with (workspace / "large.bin").open("wb") as stream:
        stream.truncate(grader.MAX_FILE_BYTES + 1)
    (snapshot / "new-name").write_text("from snapshot")
    (snapshot / "link").symlink_to("new-name")
    git("init", "-qb", "snapshots", str(snapshot))
    git("-C", str(snapshot), "add", "-A")
    git("-C", str(snapshot), "-c", "user.name=A", "-c", "user.email=a@b.invalid", "commit", "-qm", "Solo")
    tip = git("-C", str(snapshot), "rev-parse", "HEAD", text=True, capture_output=True).stdout.strip()
    agent = grader.SnapshotAgent(workspace=str(workspace), ref=grader.SNAPSHOT_REF, repository=str(snapshot),
                                 commit=tip, seed=None, logs_dir=tmp_path)
    await agent.run("", ShellSandbox(workspace), None)
    assert (workspace / "link").is_symlink() and (workspace / "link").read_text() == "from snapshot"
    assert sorted(p.name for p in workspace.iterdir()) == [
        ".git", ".gitignore", "build", "dir", "large.bin", "link", "linked", "nested", "new-name", "target"]
    assert sorted(p.name for p in (workspace / "dir").iterdir()) == [".env"]
    for name in ("target", "build", "nested"):
        assert (workspace / name / "preserved").read_text() == "image content"
    assert (worktree / "code").read_text() == "worktree"
    assert (workspace / "large.bin").stat().st_size == grader.MAX_FILE_BYTES + 1


@pytest.mark.parametrize("empty_seed", [False, True])
async def test_team_overlay_keeps_image_starters_and_only_removes_seed_deletions(tmp_path, empty_seed):
    workspace, repo = tmp_path / "workspace", tmp_path / "repo"
    workspace.mkdir()
    git("init", "-qb", "main", str(repo))
    (workspace / "executable").write_text("reference binary")
    (workspace / "starter.txt").write_text("untracked documentation")
    (workspace / "old\nname").write_text("initial content")
    # A seed path can cross a symlink in the starter image. Its target stays untouched.
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "file").write_text("outside the grading workspace")
    (workspace / "alias").symlink_to(outside, target_is_directory=True)
    if not empty_seed:
        shutil.copyfile(workspace / "old\nname", repo / "old\nname")
        (repo / "alias").mkdir()
        (repo / "alias" / "file").write_text("tracked")
        git("-C", str(repo), "add", "--", "old\nname", "alias/file")
    git("-C", str(repo), "-c", "user.name=Agent", "-c", "user.email=a@b.invalid",
        "commit", "--allow-empty", "-qm", "Seed")
    seed = git("-C", str(repo), "rev-parse", "HEAD", capture_output=True, text=True).stdout.strip()
    if not empty_seed:
        (repo / "old\nname").rename(repo / "new-name")
        (repo / "alias" / "file").unlink()
    else:
        (repo / "new-name").write_text("submission")
    (repo / ".gitattributes").write_text("*.txt text eol=crlf ident\n")
    (repo / "data.txt").write_bytes(b"$Id$\n")
    git("-C", str(repo), "add", "-A")
    git("-C", str(repo), "-c", "user.name=Agent", "-c", "user.email=a@b.invalid", "commit", "-qm", "Update")
    tip = git("-C", str(repo), "rev-parse", "HEAD", capture_output=True, text=True).stdout.strip()
    agent = grader.SnapshotAgent(workspace=str(workspace), ref=grader.TEAM_REF, repository=str(repo),
                                 commit=tip, seed=seed, logs_dir=tmp_path)

    class UnsafeDeletions(ShellSandbox):
        async def upload_dir(self, source, target):
            with (source / "paths").open("ab") as paths:
                paths.write(b"../outside/file\0" + os.fsencode(outside / "file") + b"\0")
            await super().upload_dir(source, target)

    await agent.run("", UnsafeDeletions(workspace), None)
    assert (workspace / "data.txt").read_bytes() == b"$Id$\n"
    assert (workspace / "executable").read_text() == "reference binary"
    assert (workspace / "starter.txt").read_text() == "untracked documentation"
    assert (workspace / "new-name").read_text() == (repo / "new-name").read_text()
    assert (workspace / "old\nname").exists() == empty_seed
    assert (workspace / "alias").is_symlink()
    assert (outside / "file").is_file()


@pytest.mark.parametrize("workspace", ["/", "relative", "/task/../etc"])
def test_workspace_must_stay_below_root(tmp_path, workspace):
    with pytest.raises(ValueError, match="workspace"):
        grader.SnapshotAgent(workspace=workspace, ref=grader.SNAPSHOT_REF, repository=str(tmp_path),
                             commit="unused", seed=None, logs_dir=tmp_path)


@pytest.mark.parametrize("override", [False, True])
def test_slurm_wrapper_forwards_literal_arguments_and_cleans_up_after_failure(tmp_path, override):
    setup = tmp_path / "scripts/slurm/podman-node.sh"
    setup.parent.mkdir(parents=True)
    setup.write_text('test "$VENV" = "$EXPECTED"\nexport NODE_READY=yes\npodman_node_cleanup() { touch cleaned; }\n')
    uv = tmp_path / "uv"
    uv.write_text('#!/bin/bash\ntest "$NODE_READY" = yes || exit 1\nprintf "%s\\0" "$@"\nexit 42\n')
    uv.chmod(0o755)
    args = ["job with spaces", "--reward-key", "*", "--workers", "2"]
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "SLURM_SUBMIT_DIR": str(tmp_path),
           "VIRTUAL_ENV": "/wrong", "VENV": "/wrong", "UV_PROJECT_ENVIRONMENT": "/custom" if override else "",
           "EXPECTED": "/custom" if override else str(tmp_path / ".venv")}
    result = subprocess.run([SCRIPT.with_name("grade_snapshots_slurm.sh"), *args], cwd=setup.parent, env=env,
                            capture_output=True, text=True, check=False)
    assert result.returncode == 42
    assert result.stdout.split("\0") == ["run", "--no-sync", str(SCRIPT.relative_to(SCRIPT.parents[4])), *args, ""]
    assert (tmp_path / "cleaned").exists()
