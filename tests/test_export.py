"""`legion export` on a run's bucket folder: a Harbor jobs folder `harbor view` loads (Harbor's
own models validate it), trajectories from Pi sessions for Trials kept before workers kept
Harbor's files, Legion's extras, and no secret value or token shape in any file."""

import json
from pathlib import Path

import pytest
from harbor.models.job.result import JobResult
from harbor.models.trial.config import TrialConfig
from harbor.models.trial.result import AgentInfo, TrialResult
from harbor.models.verifier.result import VerifierResult
from typer.testing import CliRunner

from legion import cli, export

RUN = "sweep-abc-cell-r0"
HUB_TOKEN = "hf_" + "a" * 34  # a token shape no file names as a secret
KNOWN = "known-secret-value-1234"  # a --secrets value, under a name that does not look secret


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


@pytest.fixture
def run(tmp_path) -> Path:
    """A run's bucket folder: agent-001 kept as before (a result summary and its Pi sessions),
    agent-002 as workers keep it now (Harbor's files), and the board's export."""
    root = tmp_path / RUN
    old = root / "agent" / "agent-001"
    write(old / "harness/results" / f"{RUN}-agent-001-t1" / "result.json", json.dumps({
        "task_name": "math/one", "trial_name": f"{RUN}-agent-001-t1",
        "task_id": {"path": "/tmp/tasks/one"}, "task_checksum": "c",
        "verifier_result": {"rewards": {"reward": 1.0}}, "exception_type": None}))
    write(old / "harness/results" / f"{RUN}-agent-001-t1" / "artifacts/app/answer.txt", "2\n")
    write(old / "harness/sessions/2026-11-30_s1.jsonl", pi_session(HUB_TOKEN))
    write(old / "sessions/agent-001.jsonl", json.dumps({"type": "custom", "customType":
                                                       "loop_prompt"}) + "\n")
    new = root / "agent" / "agent-002" / "harness/results" / f"{RUN}-agent-002-t1"
    config = TrialConfig.model_validate({"task": {"path": "/tmp/tasks/one"},
                                         "trial_name": f"{RUN}-agent-002-t1"})
    result = TrialResult(task_name="math/one", trial_name=config.trial_name, config=config,
                         trial_uri=new.as_uri(), task_id=config.task.get_task_id(),
                         task_checksum="c", agent_info=AgentInfo(name="pi", version="1"),
                         verifier_result=VerifierResult(rewards={"reward": 0.0}))
    write(new / "result.json", result.model_dump_json())
    masked = json.loads(config.model_dump_json())
    masked["agent"]["env"] = {"MSGBOARD_TOKEN": "abcd****xyz"}  # Harbor's mask of a token
    write(new / "config.json", json.dumps(masked))
    write(new / "agent/trajectory.json", json.dumps({"schema_version": "ATIF-v1.6",
          "session_id": "s", "agent": {"name": "pi", "version": "1"}, "steps": [
              {"step_id": 1, "source": "user", "message": "Solve 1+1."}]}))
    write(new / "verifier/test-stdout.txt",
          f"graded with {KNOWN}\n{json.dumps(json.dumps({'k': KNOWN}))}\n")  # escaped twice
    outside = root.parent / "outside"
    write(outside / "host.txt", f"{KNOWN} from outside the run")
    (new / "artifacts").mkdir(parents=True, exist_ok=True)
    (new / "artifacts" / "evil").symlink_to(outside)  # never followed
    write(new / "verifier/grade.json", json.dumps({"submission": "3"}))
    board = root / "_workers/w0/resources/message_board"
    write(board / "board.jsonl", json.dumps({"channel_id": 1, "message": {
        "id": 7, "seq": 1, "sender": {"display_name": "agent-001"}, "body": "I get 2",
        "created_at": 1796000000.0, "reply_to": None}}) + "\n")
    write(board / "channels.json", "[]")
    return root


def test_a_runs_bucket_folder_exports_as_a_harbor_job_without_secrets(run, tmp_path):
    secrets = tmp_path / "secrets.env"
    secrets.write_text(f"BOARD_INVITE={KNOWN}\n")
    out = tmp_path / "out"
    res = CliRunner().invoke(cli.app, ["export", str(run), "--out", str(out),
                                       "--secrets", str(secrets)])
    assert res.exit_code == 0, res.output
    assert "1 runs, 2 trials" in res.output
    job = out / RUN
    JobResult.model_validate_json((job / "result.json").read_text())
    for agent in ("agent-001", "agent-002"):
        trial = job / f"{RUN}-{agent}-t1"
        TrialResult.model_validate_json((trial / "result.json").read_text())
        TrialConfig.model_validate_json((trial / "config.json").read_text())
        assert (trial / "agent/trajectory.json").is_file()
        assert "I get 2" in (trial / "artifacts/legion/board.md").read_text()
    old = json.loads((job / f"{RUN}-agent-001-t1/agent/trajectory.json").read_text())
    agent_step = old["steps"][1]
    assert agent_step["reasoning_content"] == "easy"  # converted by Harbor's Pi converter
    assert agent_step["observation"]["results"][0]["content"] == "HF_TOKEN=[redacted]"
    rows = [json.loads(line) for line in (out / "index.jsonl").read_text().splitlines()]
    assert [(r["agent"], r["reward"], r["answer"]) for r in rows] == [
        ("agent-001", 1.0, "2"), ("agent-002", 0.0, "3")]
    assert not list(out.rglob("host.txt"))  # nothing through the symlink
    kept = json.loads((job / f"{RUN}-agent-002-t1/config.json").read_text())
    assert kept["agent"]["env"] == {"MSGBOARD_TOKEN": "[redacted]"}
    for path in out.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            for leak in (HUB_TOKEN, KNOWN, "abcd****xyz"):
                assert leak.encode() not in data, (path, leak)


def test_push_creates_a_private_dataset_and_refuses_a_public_one(monkeypatch, tmp_path):
    """The Hub is faked: a repo that already exists public stays untouched."""
    import huggingface_hub

    calls = []

    class Api:
        def __init__(self, token=None):
            pass

        def create_repo(self, repo, **kw):
            calls.append(("create", repo, kw["private"]))

        def repo_info(self, repo, **kw):
            return type("Info", (), {"private": repo.endswith("private")})()

        def upload_folder(self, **kw):
            calls.append(("upload", kw["repo_id"]))

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    assert export.push(tmp_path, "org/runs-private").endswith("/datasets/org/runs-private")
    with pytest.raises(ValueError, match="public"):
        export.push(tmp_path, "org/runs-public")
    assert calls == [("create", "org/runs-private", True), ("upload", "org/runs-private"),
                     ("create", "org/runs-public", True)]
