"""`legion export`: runs as a Harbor jobs folder that Harbor 0.25.0's viewer loads, with no secret
in any form, nothing read through a symlink, and unfinished attempts shown as such; and the run
viewer Space's read-only boundary over that folder."""

import importlib.util
import json
from datetime import UTC, datetime
from pathlib import Path

import huggingface_hub
import pytest
from fastapi.testclient import TestClient
from harbor.models.job.result import JobResult
from harbor.models.trial.config import TrialConfig
from harbor.models.trial.result import AgentInfo, ExceptionInfo, ModelInfo, TrialResult
from harbor.models.verifier.result import VerifierResult
from harbor.viewer.server import create_app
from typer.testing import CliRunner

from legion import cli, export, redact
from legion.redact import write_scrubbed

RUN = "sweep-abc-cell-r0"
HUB_TOKEN = "hf_" + "a" * 34  # a token shape no file names as a secret
PAT = "github_pat_" + "A" * 22 + "_" + "b" * 59  # another, inside escaped JSON
KNOWN = "known-secret-value-1234"  # a --secrets value, under a name that does not look secret
INVITE = "invite-code-AbC123xyz"  # a run.env value under BOARD_INVITE
VIEWER = Path(__file__).parents[1] / "scripts" / "viewer-space" / "app.py"


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def pi_session(leak: str) -> str:
    lines = [
        {"type": "session", "version": 3, "id": "s1", "timestamp": "2026-11-30T01:00:00.000Z",
         "cwd": "/"},
        {"type": "message", "id": "m1", "parentId": None, "timestamp": "2026-11-30T01:00:01.000Z",
         "message": {"role": "user", "content": [{"type": "text", "text": "Solve 1+1."}]}},
        {"type": "message", "id": "m2", "parentId": "m1", "timestamp": "2026-11-30T01:00:02.000Z",
         "message": {"role": "assistant", "model": "m", "usage": {"input": 10, "output": 5},
                     "content": [{"type": "thinking", "thinking": "easy"},
                                 {"type": "toolCall", "id": "c1", "name": "bash",
                                  "arguments": {"command": "env"}}]}},
        {"type": "message", "id": "m3", "parentId": "m2", "timestamp": "2026-11-30T01:00:03.000Z",
         "message": {"role": "toolResult", "toolCallId": "c1", "toolName": "bash",
                     "content": [{"type": "text", "text": f"HF_TOKEN={leak}"}]}},
    ]
    return "".join(json.dumps(line) + "\n" for line in lines)


def trial_result(folder: Path, name: str, reward: float | None = 1.0, error: str | None = None):
    config = TrialConfig.model_validate({  # as a worker runs it: legion's class, not a name
        "task": {"path": "/tmp/tasks/one"}, "trial_name": name,
        "agent": {"import_path": "legion.harbor.agent:LegionPi", "model_name": "Qwen/Qwen3.5-9B"}})
    result = TrialResult(
        task_name="math/one", trial_name=name, config=config, trial_uri=folder.as_uri(),
        task_id=config.task.get_task_id(), task_checksum="c",
        agent_info=AgentInfo(name="pi", version="1", model_info=ModelInfo(
            name="Qwen/Qwen3.5-9B", provider="harbor-skip-parsing")),
        verifier_result=VerifierResult(rewards={"reward": reward}) if reward is not None else None,
        exception_info=ExceptionInfo(exception_type=error, exception_message="",
                                     exception_traceback="", occurred_at=datetime.now(UTC))
        if error else None)
    write(folder / "result.json", result.model_dump_json())
    return config


@pytest.fixture
def run(tmp_path) -> Path:
    """A run's bucket folder: agent-001 kept as before #201 (a result summary and its Pi
    sessions), agent-002 as workers keep it now (Harbor's files), the board's export, and two
    symlinks that must not be followed (an agent folder, a session file)."""
    root = tmp_path / RUN
    old = root / "agent" / "agent-001"
    write(old / "harness/results" / f"{RUN}-agent-001-t1" / "result.json", json.dumps({
        "task_name": "math/one", "trial_name": f"{RUN}-agent-001-t1",
        "task_id": {"path": "/tmp/tasks/one"}, "task_checksum": "c",
        "verifier_result": {"rewards": {"reward": 1.0}}, "exception_type": None}))
    write(old / "harness/results" / f"{RUN}-agent-001-t1" / "artifacts/app/answer.txt", "2\n")
    write(old / "harness/sessions/2026-11-30_s1.jsonl", pi_session(HUB_TOKEN))
    write(old / "sessions/agent-001.jsonl", json.dumps({"customType": "loop_prompt"}) + "\n")
    new = root / "agent" / "agent-002" / "harness/results" / f"{RUN}-agent-002-t1"
    config = trial_result(new, f"{RUN}-agent-002-t1", reward=0.0)
    masked = json.loads(config.model_dump_json())
    masked["agent"]["env"] = {"MSGBOARD_TOKEN": "abcd****xyz"}  # Harbor's mask of a token
    write(new / "config.json", json.dumps(masked))
    write(new / "agent/trajectory.json", json.dumps({
        "schema_version": "ATIF-v1.6", "session_id": "s", "agent": {"name": "pi", "version": "1"},
        "steps": [{"step_id": 1, "source": "agent",
                   "message": f"cat config:\n{HUB_TOKEN}\t\"wxyz****abc\"",
                   "observation": json.dumps({"t": PAT}) + "\nnext"}]}))
    write(new / "verifier/test-stdout.txt",
          f"graded with {KNOWN}\n{json.dumps(json.dumps({'k': KNOWN}))}\n"  # escaped twice
          "env: HF_TOKEN=qrst****uvw\n")  # Harbor's mask after KEY=
    write(new / "verifier/grade.json", json.dumps({"submission": "3"}))
    outside = tmp_path / "outside"
    write(outside / "harness/results/t9/result.json", "{}")
    write(outside / "host.txt", f"{KNOWN} from outside the run")
    (new / "artifacts").mkdir(parents=True, exist_ok=True)
    (new / "artifacts" / "evil").symlink_to(outside)
    (root / "agent" / "agent-003").symlink_to(outside)  # a linked agent folder: never read
    (old / "harness/sessions/zz.jsonl").symlink_to(outside / "host.txt")
    board = root / "_workers/w0/resources/message_board"
    write(board / "board.jsonl", "".join(json.dumps({"channel_id": 1, "message": m}) + "\n" for m in [
        {"id": 8, "seq": 2, "sender": {"display_name": "agent-002"}, "body": "a*b = 3",
         "created_at": 1000.0, "reply_to": 7},
        {"id": 7, "seq": 1, "sender": {"display_name": "agent-001"},
         "body": f"I get 2, key {HUB_TOKEN}", "created_at": 900.0, "reply_to": None}]))
    write(board / "channels.json", json.dumps([{"id": 1, "name": "general"}]))
    return root


def scan(out: Path) -> None:
    """No secret in any form: as written, Markdown- or JSON-escaped, or masked by Harbor."""
    for path in out.rglob("*"):
        if path.is_file():
            data = path.read_bytes().replace(b"\\", b"")
            for leak in (HUB_TOKEN, PAT, KNOWN, INVITE, "abcd****xyz", "wxyz****abc",
                         "qrst****uvw", "outside the run"):
                assert leak.encode() not in data, (path, leak)
            if path.suffix == ".json":  # scrubbing never breaks a JSON file
                json.loads(path.read_text())
            elif path.suffix == ".jsonl":
                [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_a_runs_bucket_folder_exports_as_a_harbor_job_without_secrets(run, tmp_path):
    secrets = tmp_path / "secrets.env"
    secrets.write_text(f"BOARD_INVITE={KNOWN}  # the board's\n")
    out = tmp_path / "out"
    res = CliRunner().invoke(cli.app, ["export", str(run), "--out", str(out),
                                       "--secrets", str(secrets)])
    assert res.exit_code == 0, res.output
    assert "1 runs, 2 trials" in res.output
    job = out / RUN
    JobResult.model_validate_json((job / "result.json").read_text())
    assert sorted(p.name for p in job.iterdir() if p.is_dir()) == [
        f"{RUN}-agent-001-t1", f"{RUN}-agent-002-t1"]  # nothing from the linked agent-003
    for agent in ("agent-001", "agent-002"):
        trial = job / f"{RUN}-{agent}-t1"
        TrialResult.model_validate_json((trial / "result.json").read_text())
        TrialConfig.model_validate_json((trial / "config.json").read_text())
        board = (trial / "artifacts/legion/board.md").read_text()
        assert board.index("#7 agent-001") < board.index("#8 agent-002")  # by time, not text
        assert "#general" in board and "a\\*b = 3" in board
    old = json.loads((job / f"{RUN}-agent-001-t1/agent/trajectory.json").read_text())
    assert old["steps"][1]["reasoning_content"] == "easy"  # Harbor's Pi converter
    assert old["steps"][1]["observation"]["results"][0]["content"] == "HF_TOKEN=[redacted]"
    kept = json.loads((job / f"{RUN}-agent-002-t1/config.json").read_text())
    assert kept["agent"]["env"] == {"MSGBOARD_TOKEN": "[redacted]"}
    rows = [json.loads(line) for line in (out / "index.jsonl").read_text().splitlines()]
    assert [(r["agent"], r["reward"], r["answer"]) for r in rows] == [
        ("agent-001", 1.0, "2"), ("agent-002", 0.0, "3")]
    scan(out)


def test_secrets_must_exist(run, tmp_path):
    """A --secrets file that is not there stops the export: nothing is written unredacted."""
    res = CliRunner().invoke(cli.app, ["export", str(run), "--out", str(tmp_path / "out"),
                                       "--secrets", str(tmp_path / "missing.env")])
    assert res.exit_code == 1 and not (tmp_path / "out").exists()


@pytest.fixture
def sweep(tmp_path) -> Path:
    """A sweep root: a completed attempt (a multi-step Trial, run.env secrets, an axis with a
    `/`), an attempt the sweep stopped while it ran (a cancelled Trial), one still preparing,
    an attempt path out of the root, and a blank line in rows.jsonl."""
    root = tmp_path / "sweep"
    done = root / "c1" / "sweep-abc-c1-r0"
    write(done / "experiment/spec.yaml", "name: r\nmodel: m\ntask:\n  repo: x\n  selector: y\n")
    write(done / "run.env", f"BOARD_INVITE={INVITE}\nVLLM_URL=http://model-host:8000/v1\n")
    trial = done / "results/r/agent-001/trials/r-agent-001-t1"
    trial_result(trial, "r-agent-001-t1")
    write(trial / "steps/check/verifier/grade.json", json.dumps({"submission": "42"}))
    write(trial / "steps/check/agent/trajectory.json", json.dumps({"steps": [
        {"step_id": 1, "source": "agent", "message": f"posting {INVITE}"}]}))
    stopped = root / "c2" / "sweep-abc-c2-r0"
    write(stopped / "attempt.json", json.dumps({"run_id": "sweep-abc-c2", "attempt": 0,
                                                "phase": "running"}))
    trial_result(stopped / "results/r/agent-001/trials/r-agent-001-t1", "r-agent-001-t1",
                 reward=None, error="CancelledError")
    write(root / "c3" / "sweep-abc-c3-r0" / "attempt.json",
          json.dumps({"run_id": "sweep-abc-c3", "attempt": 0, "phase": "preparing"}))
    write(tmp_path / "outside" / "attempt.json", "{}")
    rows = [{"axes": {"arm": "team/4", "problem": "p1"}, "selected_attempt": "c1/sweep-abc-c1-r0",
             "attempts": [{"run": "c1/sweep-abc-c1-r0", "attempt_id": "sweep-abc-c1-r0",
                           "status": "completed"}]},
            {"axes": {"arm": "solo", "problem": "p1"},
             "attempts": [{"run": "c2/sweep-abc-c2-r0", "attempt_id": "sweep-abc-c2-r0",
                           "status": "running"}]},
            {"axes": {"arm": "solo", "problem": "p2"},
             "attempts": [{"run": "c3/sweep-abc-c3-r0", "attempt_id": "sweep-abc-c3-r0",
                           "status": "preparing"},
                          {"run": "../outside", "attempt_id": "escape", "status": "completed"},
                          {"run": "", "attempt_id": "root", "status": "completed"}]}]
    write(root / "rows.jsonl", json.dumps(rows[0]) + "\n\n" + "".join(
        json.dumps(r) + "\n" for r in rows[1:]))
    return root


def test_a_sweep_root_exports_every_attempt_and_harbor_view_loads_it(sweep, tmp_path):
    out = tmp_path / "out"
    res = CliRunner().invoke(cli.app, ["export", str(sweep), "--out", str(out)])
    assert res.exit_code == 0, res.output
    jobs = sorted(p.name for p in out.iterdir() if p.is_dir())
    assert jobs == ["solo__p1__sweep-abc-c2-r0", "solo__p2__sweep-abc-c3-r0",
                    "team-4__p1__sweep-abc-c1-r0"]  # one segment each; nothing for `../`
    rows = {r["job"]: r for r in map(json.loads, (out / "index.jsonl").read_text().splitlines())}
    done = rows["team-4__p1__sweep-abc-c1-r0"]
    assert (done["answer"], done["steps"], done["reward"]) == ("42", 1, 1.0)  # multi-step
    assert rows["solo__p2__sweep-abc-c3-r0"]["trial"] is None  # preparing: an empty job
    stopped = JobResult.model_validate_json((out / "solo__p1__sweep-abc-c2-r0/result.json")
                                            .read_text()).stats
    assert (stopped.n_running_trials, stopped.n_errored_trials) == (1, 0)  # not an error
    scan(out)
    # Harbor 0.25.0's own viewer loads the folder, as the Space serves it
    client = TestClient(create_app(out, mode="jobs"))
    listed = client.get("/api/jobs?page_size=100").json()
    assert sorted(j["name"] for j in listed["items"]) == jobs
    trials = client.get("/api/jobs/team-4__p1__sweep-abc-c1-r0/trials").json()["items"]
    assert [(t["name"], t["reward"]) for t in trials] == [("r-agent-001-t1", 1.0)]
    # Overview -> Rollouts: the job's eval row (agent__model__dataset) filters the trials, so
    # the trial's agent must be the eval's (`pi`), not legion's class path
    job = client.get("/api/jobs/team-4__p1__sweep-abc-c1-r0").json()
    (key,) = job["stats"]["evals"]
    agent, dataset = key.split("__")[0], key.split("__")[-1]
    model = key.removeprefix(f"{agent}__").removesuffix(f"__{dataset}")
    assert (agent, model, dataset) == ("pi", "Qwen/Qwen3.5-9B", "adhoc")
    rollouts = client.get("/api/jobs/team-4__p1__sweep-abc-c1-r0/trials", params={
        "agent": agent, "model": model, "source": dataset}).json()
    assert [t["name"] for t in rollouts["items"]] == ["r-agent-001-t1"]
    viewer_space(out, tmp_path)


def viewer_space(out: Path, tmp_path: Path) -> None:
    """The Space's app over the folder and an empty one: read-only, cookie switching, pages."""
    spec = importlib.util.spec_from_file_location("legion_viewer_app", VIEWER)
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    second = tmp_path / "second"
    second.mkdir()
    viewer = app.Viewer([create_app(out, mode="jobs", static_dir=app.STATIC),
                         create_app(second, mode="jobs", static_dir=app.STATIC)],
                        datasets=["org/runs-a", "org/runs-b"])
    client = TestClient(viewer, base_url="https://space.example")
    assert client.get("/api/jobs").json()["total"] == 3
    for method, path in [("POST", "/api/run"), ("DELETE", "/api/jobs/x"), ("POST", "/_legion/use/1"),
                         ("GET", "/api/jobs/x/upload"), ("GET", "/api/run/options"),
                         ("GET", "/docs"), ("GET", "/openapi.json"), ("GET", "/api/auth/status"),
                         ("POST", "/api/jobs/x/trials/y/summarize")]:
        assert client.request(method, path).status_code == 403, (method, path)
    page = client.get("/jobs/qwen3.5")  # a client route with a dot still gets the selector
    assert page.status_code == 200 and b"_legion/use" in page.content
    moved = client.get("/_legion/use/1/", follow_redirects=False)
    assert moved.status_code == 303
    cookie = moved.headers["set-cookie"]
    assert "legion_dataset=1" in cookie and "SameSite=None" in cookie and "HttpOnly" in cookie
    client.cookies.set("legion_dataset", "1")
    assert client.get("/api/jobs").json()["total"] == 0  # the second dataset
    client.cookies.clear()  # a malformed sibling cookie and an unknown dataset: the first one
    res = client.get("/api/jobs", headers={"cookie": "foo/bar=1; legion_dataset=9"})
    assert res.status_code == 200 and res.json()["total"] == 3


def test_the_space_without_a_token_only_says_how_to_set_it(monkeypatch):
    spec = importlib.util.spec_from_file_location("legion_viewer_app", VIEWER)
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    monkeypatch.setattr(app, "DATASETS", ["org/runs"])
    monkeypatch.delenv("HF_TOKEN", raising=False)
    page, _, _ = app.load()
    res = TestClient(page).get("/api/jobs")
    assert res.status_code == 503 and b"read-only" in res.content
    with TestClient(page) as client:  # its lifespan too
        assert client.get("/").status_code == 503
    monkeypatch.setattr(app, "DATASETS", [])  # none yet, or all retired: a page, not an error
    page, _, _ = app.load()
    res = TestClient(page).get("/")
    assert res.status_code == 200 and b"No runs to show yet" in res.content
    for value in ("", "soon", "inf", "nan", "1e300"):
        assert app.refresh_seconds(value) == 600.0, value


def test_push_creates_a_private_dataset_and_refuses_a_public_one(monkeypatch, tmp_path):
    """The Hub is faked: a repo that already exists public stays untouched."""
    calls = []

    class Api:
        def __init__(self, token=None):
            pass

        def create_repo(self, repo, **kw):
            calls.append(("create", repo, kw["private"]))
            return huggingface_hub.RepoUrl(f"https://huggingface.co/datasets/{repo}")

        def repo_info(self, repo, **kw):
            return type("Info", (), {"private": repo.endswith("private")})()

        def upload_folder(self, **kw):
            calls.append(("upload", kw["repo_id"]))

    monkeypatch.setattr(export, "HfApi", Api)
    assert export.push(tmp_path, "org/runs-private").endswith("/datasets/org/runs-private")
    with pytest.raises(ValueError, match="public"):
        export.push(tmp_path, "org/runs-public")
    with pytest.raises(ValueError, match="ORG/NAME"):
        export.push(tmp_path, "runs")
    assert calls == [("create", "org/runs-private", True), ("upload", "org/runs-private"),
                     ("create", "org/runs-public", True)]


def test_a_run_dir_with_a_linked_file_is_refused(sweep, tmp_path):
    """legion.results would read a linked attempt.json (or results/, experiment/) wherever it
    points: such a run is not exported."""
    receipt = sweep / "c3" / "sweep-abc-c3-r0" / "attempt.json"
    receipt.unlink()
    write(tmp_path / "elsewhere.json", json.dumps({"phase": "preparing", "note": "outside"}))
    receipt.symlink_to(tmp_path / "elsewhere.json")
    res = CliRunner().invoke(cli.app, ["export", str(sweep), "--out", str(tmp_path / "out")])
    assert res.exit_code == 1 and "a symlink" in res.output


@pytest.mark.parametrize("pad", range(200, 330))
def test_token_shapes_hold_across_a_piece_boundary(tmp_path, monkeypatch, pad):
    """With the export's own patterns: a Markdown-escaped token is replaced whole wherever a
    piece ends (also right after its backslash), and a token-like run inside a longer word is
    never replaced, wherever the piece before it ended."""
    monkeypatch.setattr(redact, "CHUNK", 64)
    token = b"hf\\_" + b"A" * 34
    src = tmp_path / "in.md"
    src.write_bytes(b"x" * pad + b" " + token + b" wordhf_" + b"B" * 34 + b" " + b"y" * 600)
    out = tmp_path / "out.md"
    write_scrubbed(out, src, export.Secrets([], shell=False).scrubber)
    assert out.read_bytes() == (b"x" * pad + b" [redacted] wordhf_" + b"B" * 34 + b" "
                                + b"y" * 600)


def test_env_files_take_export_with_any_whitespace(tmp_path):
    path = tmp_path / "run.env"
    path.write_text("export\tBOARD_INVITE=tab-separated-1234\nexport  X_TOKEN=two-spaces-5678\n")
    assert export.parse_env(path, strict=True) == {"BOARD_INVITE": "tab-separated-1234",
                                                   "X_TOKEN": "two-spaces-5678"}


def test_symlinked_roots_and_run_files_are_refused(sweep, tmp_path):
    linked = tmp_path / "linked-sweep"
    linked.symlink_to(sweep)
    res = CliRunner().invoke(cli.app, ["export", str(linked), "--out", str(tmp_path / "a")])
    assert res.exit_code == 1 and "a symlink" in res.output
    run = sweep / "c1" / "sweep-abc-c1-r0"
    write(tmp_path / "elsewhere.json", "{}")
    (run / "run.json").symlink_to(tmp_path / "elsewhere.json")  # what a local run reads first
    res = CliRunner().invoke(cli.app, ["export", str(sweep), "--out", str(tmp_path / "b")])
    assert res.exit_code == 1 and "run.json" in res.output


def test_stats_of_unsettled_and_empty_runs(sweep, tmp_path):
    """An unsettled run with a finished and a cancelled Trial: the mean is over the finished
    one only; a settled run with no Trial still has a start and a finish."""
    stopped = sweep / "c2" / "sweep-abc-c2-r0" / "results/r"
    trial_result(stopped / "agent-002/trials/r-agent-002-t1", "r-agent-002-t1", reward=1.0)
    write(sweep / "c3" / "sweep-abc-c3-r0" / "attempt.json",
          json.dumps({"run_id": "sweep-abc-c3", "attempt": 0, "phase": "setup_failed"}))
    rows = [json.loads(line) for line in (sweep / "rows.jsonl").read_text().splitlines() if line]
    rows[-1]["attempts"][0]["status"] = "setup_failed"
    (sweep / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "out"
    assert CliRunner().invoke(cli.app, ["export", str(sweep), "--out", str(out)]).exit_code == 0
    running = JobResult.model_validate_json((out / "solo__p1__sweep-abc-c2-r0/result.json")
                                            .read_text())
    (evals,) = running.stats.evals.values()
    assert (running.stats.n_running_trials, running.stats.n_completed_trials) == (1, 1)
    assert evals.metrics == [{"mean": 1.0}] and running.finished_at is None
    empty = JobResult.model_validate_json((out / "solo__p2__sweep-abc-c3-r0/result.json")
                                          .read_text())
    assert empty.n_total_trials == 0 and empty.finished_at is not None


def test_a_board_too_large_to_scrub_is_left_out(run, tmp_path, monkeypatch):
    board = run / "_workers/w0/resources/message_board/board.jsonl"
    monkeypatch.setenv("LEGION_REDACT_MAX_BYTES", str(board.stat().st_size - 1))
    out = tmp_path / "out"
    res = CliRunner().invoke(cli.app, ["export", str(run), "--out", str(out)])
    assert res.exit_code == 0, res.output
    assert not list(out.rglob("board.md")) and not list(out.rglob("board.jsonl"))
    scan(out)
