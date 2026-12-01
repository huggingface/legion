"""`legion export`: finished runs as a Harbor jobs folder, which `harbor view` shows (docs/export.md).

One Harbor job per run (a sweep attempt), one Harbor trial folder per agent Trial:

    <out>/<job>/config.json, result.json         Harbor's JobConfig and JobResult
    <out>/<job>/<trial>/result.json, config.json  Harbor's TrialResult and TrialConfig
    <out>/<job>/<trial>/agent/trajectory.json     ATIF; agent/pi/sessions/ (raw, latest Trial)
    <out>/<job>/<trial>/verifier/, artifacts/     as Harbor wrote them
    <out>/<job>/<trial>/artifacts/legion/         run.json, prompts.md, events.jsonl, board.*
    <out>/index.jsonl                             one row per agent Trial

A run is read from its bucket folder (`hf://buckets/<ns>/<name>/<swarm>`, a glob allowed in
<swarm>), a local copy of one, a Slurm run directory or sweep attempt (legion.results), or a sweep
root (its rows.jsonl names every attempt and its axes). With `bucket=`, a local run also gets its
bucket side (sessions, trajectories, board). A Trial kept before workers kept Harbor's files in the
bucket gets a TrialResult built from its summary and its trajectory converted from the Pi
sessions with Harbor's own converter.

Every file is written through `scrub()`: the values of the run's run.env and the given secrets
files under secret-looking names, the exporting shell's secrets, Harbor's masks of secret env
values (`"abcd****xyz"`) and anything shaped like a Hub, OpenAI, Anthropic, GitHub or Slack token
are replaced by `[redacted]`. `push()` uploads the folder
to a private dataset and refuses a public one.
"""

from __future__ import annotations

import fnmatch
import json
import re
import shutil
import sqlite3
import tempfile
import uuid
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from harbor.agents.installed.pi import Pi
from harbor.metrics.mean import Mean
from harbor.models.agent.context import AgentContext
from harbor.models.job.config import JobConfig
from harbor.models.job.result import JobResult, JobStats
from harbor.models.trial.config import TrialConfig
from harbor.models.trial.result import TrialResult
from harbor.utils.env import is_sensitive_env_key

from legion import results
from legion.secrets_file import parse
from legion.worker.harbor import (
    MASKED,
    MIN_SECRET,
    REDACTED,
    redact_env,
    safe_file,
    safe_files,
    scrub,
    secret_forms,
    secret_values,
)
from legion.worker.sync import HubBucketStore, parse_bucket

# Token shapes replaced even when their value is not known: Hub, OpenAI and Anthropic keys,
# GitHub and Slack tokens
TOKEN_SHAPES = re.compile(
    rb"\bhf_[A-Za-z0-9]{30,}|\bsk-(?:ant-)?[A-Za-z0-9_-]{20,}|\bgh[pousr]_[A-Za-z0-9]{30,}"
    rb"|\bgithub_pat_[A-Za-z0-9_]{30,}|\bxox[abprs]-[A-Za-z0-9-]{10,}")
# a bucket's top-level folders that are not runs
NOT_RUNS = {"controller", "events", "snapshots"}
# a run's bucket files the export never needs (an agent's workdir mirror can be large)
SKIP = re.compile(r"(^|/)(workdir/|workdir\.base\.)")
# a sweep attempt still running or being set up (rows.jsonl `status`): not a result yet
UNSETTLED = {"pending", "preparing", "launching", "running", "draining"}  # legion.sweep phases
MARKDOWN = re.compile(r"([\\`*_\[\]<>#|~$])")  # escaped in board posts, shown as written


@dataclass
class Source:
    """One run: where its files are (a Slurm run dir, a local copy of its bucket folder, both)."""

    name: str  # the swarm, which is a sweep attempt's directory name
    run_dir: Path | None = None
    bucket: Path | None = None
    spec: dict | None = None  # the compiled spec, from the controller's checkpoint
    axes: dict[str, str] = field(default_factory=dict)  # a sweep cell's (arm, problem, ...)
    selected: bool | None = None  # the sweep's selected attempt for its cell
    status: str | None = None  # the sweep's for this attempt (completed, running, preparing, ...)


class Secrets:
    """What the export must not write: every form of every known value (worker.harbor's
    secret_forms: as written, JSON-escaped, repr, URL-encoded, Harbor's mask), any Harbor mask,
    and token shapes (TOKEN_SHAPES)."""

    def __init__(self, values: Iterable[str] = ()) -> None:
        self.values = set(secret_values(values=values))
        self._forms: list[bytes] | None = None

    def add_env_file(self, path: Path, *, every_value: bool = False) -> None:
        """An env file's values: every one (`every_value`: a secrets file), else those under
        secret-looking names (a run's run.env, which also holds URLs and names)."""
        if path.is_file():
            self.values |= {v for k, v in parse(path.read_text()).items()
                            if (every_value or is_sensitive_env_key(k)) and len(v) >= MIN_SECRET}
            self._forms = None

    @property
    def forms(self) -> list[bytes]:
        if self._forms is None:
            self._forms = secret_forms(self.values)
        return self._forms

    def clean(self, data: bytes) -> bytes:
        return TOKEN_SHAPES.sub(REDACTED.encode(), scrub(data, self.forms))

    def leaks(self, data: bytes) -> bool:
        return (any(f in data for f in self.forms) or bool(TOKEN_SHAPES.search(data))
                or bool(MASKED.search(data)))


def put(path: Path, data: bytes | str, secrets: Secrets) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(secrets.clean(data.encode() if isinstance(data, str) else data))


def copy_tree(src: Path, dest: Path, secrets: Secrets) -> None:
    """Every regular file under `src` to the same place under `dest`, cleaned: never through a
    symlink at any level, never from outside `src` (worker.harbor.safe_files)."""
    if not src.is_dir() or src.is_symlink():
        return
    for path in safe_files(src, ["."]):
        put(dest / path.relative_to(src), path.read_bytes(), secrets)


# ---------------------------------------------------------------------------------- sources


def fetch(url: str, cache: Path, token: str | None = None) -> list[Source]:
    """The runs a bucket URL names (`hf://buckets/<ns>/<name>/<swarm>`; a glob in <swarm>, or
    none for every run), each downloaded to `cache/<swarm>/` without workdirs, with the compiled
    spec read from the controller's checkpoint (`controller/<swarm>/state.db`, its `swarms` table
    only: it also holds the agents' tokens, so it is deleted at once)."""
    bucket_id, prefix = parse_bucket(url)
    store = HubBucketStore(f"hf://buckets/{bucket_id}", token=token)
    pattern = prefix.strip("/") or "*"
    if any(c in pattern for c in "*?["):
        from huggingface_hub import BucketFolder  # the bucket tree's folder type

        names = sorted(f.path.strip("/") for f in store.api.list_bucket_tree(bucket_id, recursive=False)
                       if isinstance(f, BucketFolder))
        names = [n for n in names if fnmatch.fnmatch(n, pattern) and n not in NOT_RUNS
                 and not n.startswith((".", "_"))]
    else:
        names = [pattern]
    sources = []
    for name in names:
        local = cache / name
        files = [r for r in store.list(f"{name}/") if not SKIP.search(r)]
        store.download([(r, cache / r) for r in files])
        sources.append(Source(name, bucket=local, spec=checkpoint_spec(store, name, cache)))
    return sources


def checkpoint_spec(store: Any, name: str, cache: Path) -> dict | None:
    remote = f"controller/{name}/state.db"
    if store.first(remote) is None:
        return None
    db = cache / ".state" / f"{name}.db"
    try:
        store.download([(remote, db)])
        with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as connection:
            row = connection.execute("SELECT spec FROM swarms WHERE name = ?", (name,)).fetchone()
        return json.loads(row[0]) if row else None
    except (sqlite3.Error, OSError, ValueError):
        return None
    finally:
        db.unlink(missing_ok=True)


def local_sources(path: Path) -> list[Source]:
    """A sweep root (rows.jsonl), a Slurm run or sweep attempt dir, or a run's bucket folder."""
    if (path / "rows.jsonl").is_file():
        out = []
        for line in (path / "rows.jsonl").read_text().splitlines():
            row = json.loads(line)
            for attempt in row.get("attempts") or []:
                run = path / attempt["run"]
                out.append(Source(attempt["attempt_id"], run_dir=run, axes=row.get("axes") or {},
                                  selected=attempt["run"] == row.get("selected_attempt"),
                                  status=attempt.get("status")))
        return out
    if (path / "results").is_dir() or (path / "attempt.json").is_file():
        return [Source(results.load(path).swarm, run_dir=path)]
    if any(path.glob("*/*/harness")) or (path / "_workers").is_dir():
        return [Source(path.name, bucket=path)]
    raise ValueError(f"{path}: not a sweep root, run directory or run bucket folder")


# ------------------------------------------------------------------------------------- runs


@dataclass
class Agent:
    name: str
    type: str | None  # its type in the bucket (`<swarm>/<type>/<agent>/`)
    trials: dict[str, list[Path]] = field(default_factory=dict)  # trial -> its folders, in order


def agents(source: Source, run: results.RunResult | None) -> dict[str, Agent]:
    """Every agent with its Trials' folders: the bucket's copy first, then the run dir's
    (complete verifier files), so the run dir's win where both have a file."""
    out: dict[str, Agent] = {}
    if source.bucket is not None:
        for home in sorted(source.bucket.glob("*/*/harness")):
            agent = out.setdefault(home.parent.name, Agent(home.parent.name, home.parent.parent.name))
            for trial in sorted((home / "results").glob("*")):
                agent.trials.setdefault(trial.name, []).append(trial)
    if run is not None:
        for a in run.agents:
            agent = out.setdefault(a.name, Agent(a.name, None))
            for t in a.trials:
                agent.trials.setdefault(t.name, []).append(run.root / Path(t.result_path).parent)
    return out


def trial_order(name: str) -> tuple[str, int]:
    """`<swarm>-<agent>-t<N>` in N's order (t10 after t9)."""
    stem, _, n = name.rpartition("-t")
    return (stem, int(n)) if n.isdigit() else (name, 0)


def harness_of(source: Source) -> tuple[str, str]:
    """(harness, model) of the run's agents, from its spec (Pi when it is not known)."""
    for spec in (source.spec or {}).get("types", {}).values():
        harbor = spec.get("harbor") or {}
        return (harbor.get("config", {}).get("harness") or "pi"), (spec.get("model") or "")
    return "pi", ""


def prompts(source: Source) -> str | None:
    """prompts.md: what the agents were told besides the task's instruction."""
    parts = []
    for name, spec in (source.spec or {}).get("types", {}).items():
        harbor, loop = spec.get("harbor") or {}, spec.get("loop") or {}
        for title, text in (("Team", harbor.get("team")), ("Role", harbor.get("role_text")),
                            ("Loop prompt", loop.get("prompt")),
                            ("Final prompt", (loop.get("final") or {}).get("prompt")),
                            ("Resume prompt", spec.get("resume_prompt"))):
            if text:
                parts.append(f"## {title} ({name})\n\n{text.strip()}\n")
    if source.run_dir is not None and not parts:
        for path in ("experiment/team.md", "experiment/spec.yaml"):
            if (source.run_dir / path).is_file():
                parts.append(f"## {path}\n\n```\n{(source.run_dir / path).read_text()}\n```\n")
    return "\n".join(parts) or None


def board_files(source: Source, run: results.RunResult | None) -> dict[str, Path]:
    """The board export's files (board.jsonl, channels.json), from the run dir or the bucket."""
    found: dict[str, Path] = {}
    if run is not None:
        for export in run.exports:
            if export.resource == "message_board" and (
                    path := safe_file(run.root, export.path)) is not None:
                found.setdefault(path.name, path)
    if source.bucket is not None:
        for path in sorted(source.bucket.glob("_workers/*/resources/message_board/*")):
            if safe_file(source.bucket, path.relative_to(source.bucket)) is not None:
                found.setdefault(path.name, path)
    return found


def board_markdown(board: Path) -> str:
    """The board as one timeline: time, sender, reply, body."""
    lines = ["# Message board\n"]
    messages = []
    for line in board.read_text().splitlines():
        if line.strip():
            entry = json.loads(line)
            messages.append(entry.get("message", entry))
    for m in sorted(messages, key=lambda m: (str(m.get("created_at")), m.get("seq") or 0)):
        sender = m.get("sender") or {}
        who = sender.get("display_name") or sender.get("external_id") or sender.get("id") or "?"
        when = m.get("created_at")
        if isinstance(when, int | float):
            when = datetime.fromtimestamp(when, UTC).strftime("%H:%M:%S")
        reply = f" (reply to #{m['reply_to']})" if m.get("reply_to") else ""
        body = MARKDOWN.sub(r"\\\1", str(m.get("body", ""))).replace("\n", "  \n")  # math: a*b
        lines.append(f"**#{m.get('id')} {who}** {when}{reply}\n\n{body}\n")
    return "\n".join(lines)


def valid_result(path: Path) -> TrialResult | None:
    try:
        return TrialResult.model_validate_json(path.read_text())
    except (OSError, ValueError):
        return None


def harbor_result(dest: Path, harness: str, model: str) -> TrialResult | None:
    """The trial's result.json as Harbor's TrialResult; a summary kept before workers kept
    Harbor's own (task, reward, times) gets the fields Harbor requires, with a config that holds
    the task and the trial's name only."""
    path = dest / "result.json"
    if (result := valid_result(path)) is not None or not path.is_file():
        return result
    data = json.loads(path.read_text())
    try:
        config = TrialConfig.model_validate_json((dest / "config.json").read_text())
    except (OSError, ValueError):
        config = TrialConfig.model_validate({"task": data.get("task_id") or {"path": "."},
                                             "trial_name": data.get("trial_name")})
    data.update(trial_uri="", config=config.model_dump(mode="json"),
                agent_info={"name": harness, "version": "unknown",
                            "model_info": {"name": model.split("/")[-1],
                                           "provider": model.split("/")[0] if "/" in model else ""}})
    data.setdefault("task_checksum", "unknown")
    return TrialResult.model_validate(data)


def trajectory_from_sessions(dest: Path, sessions: Path, model: str, secrets: Secrets) -> None:
    """agent/trajectory.json from the agent's Pi sessions, by Harbor's own Pi converter."""
    with tempfile.TemporaryDirectory() as tmp:
        logs = Path(tmp)
        shutil.copytree(sessions, logs / "pi" / "sessions", dirs_exist_ok=True)
        Pi(logs_dir=logs, model_name=model or "unknown").populate_context_post_run(AgentContext())
        if (logs / "trajectory.json").is_file():
            put(dest / "agent" / "trajectory.json", (logs / "trajectory.json").read_bytes(), secrets)


def answer_of(dest: Path) -> str | None:
    """The agent's answer: the verifier's grade.json `submission`, else /app/answer.txt."""
    try:
        grade = json.loads((dest / "verifier" / "grade.json").read_text())
        if isinstance(grade, dict) and grade.get("submission") is not None:
            return str(grade["submission"])
    except (OSError, ValueError):
        pass
    path = dest / "artifacts" / "app" / "answer.txt"
    return path.read_text().strip() if path.is_file() else None


def job_name(source: Source) -> str:
    """`<axis values>__<attempt>` for a sweep attempt (arm and problem first), else the swarm."""
    axes = [source.axes[k] for k in sorted(source.axes, key=lambda k: (k != "arm", k))]
    return "__".join([*axes, source.name]) if axes else source.name


def export_run(source: Source, out: Path, secrets: Secrets) -> list[dict]:
    """One run as one Harbor job under `out`; its index rows."""
    run = (results.load(source.run_dir)
           if source.run_dir is not None and (source.run_dir / "results").is_dir() else None)
    if source.run_dir is not None:
        secrets.add_env_file(source.run_dir / "run.env")
    harness, model = harness_of(source)
    job = out / job_name(source)
    board = board_files(source, run)
    text = prompts(source)
    outcomes = {a.name: a.outcome.value for a in run.agents} if run else {}
    rows, trial_results = [], []
    for agent in agents(source, run).values():
        latest = max(agent.trials, key=trial_order) if agent.trials else None
        home = (source.bucket / agent.type / agent.name
                if source.bucket is not None and agent.type else None)
        for trial, folders in sorted(agent.trials.items(), key=lambda t: trial_order(t[0])):
            dest = job / trial
            for folder in folders:
                copy_tree(folder, dest, secrets)
            sessions = home / "harness" / "sessions" if home is not None else None
            if trial == latest and sessions is not None and sessions.is_dir():
                copy_tree(sessions, dest / "agent" / "pi" / "sessions", secrets)
                if harness == "pi" and not (dest / "agent" / "trajectory.json").is_file():
                    kept = valid_result(dest / "result.json")  # its model, when no spec says
                    trajectory_from_sessions(dest, sessions, model or (
                        kept.config.agent.model_name if kept else "") or "", secrets)
                if (events := safe_file(home, f"sessions/{agent.name}.jsonl")) is not None:
                    put(dest / "artifacts" / "legion" / "events.jsonl", events.read_bytes(),
                        secrets)
            result = harbor_result(dest, harness, model)
            if result is None:
                continue
            result.trial_uri = f"legion:{job.name}/{trial}"  # not the machine's own path
            data = json.loads(result.model_dump_json())
            redact_env(data.get("config") or {})  # never a secret env value or Harbor's mask
            put(dest / "result.json", json.dumps(data, indent=2), secrets)
            config = (json.loads((dest / "config.json").read_text())
                      if (dest / "config.json").is_file() else data.get("config") or {})
            put(dest / "config.json", json.dumps(redact_env(config), indent=2), secrets)
            legion = dest / "artifacts" / "legion"
            info = {"run": source.name, "status": source.status,
                    "run_id": run.run_id if run else source.name,
                    "run_outcome": run.outcome.value if run else None,
                    "reasons": run.reasons if run else [], "agent": agent.name,
                    "agent_outcome": outcomes.get(agent.name), "axes": source.axes,
                    "selected": source.selected}
            put(legion / "run.json", json.dumps(info, indent=2), secrets)
            if text:
                put(legion / "prompts.md", text, secrets)
            for name, path in board.items():
                put(legion / name, path.read_bytes(), secrets)
            if "board.jsonl" in board:
                put(legion / "board.md", board_markdown(board["board.jsonl"]), secrets)
            trial_results.append(result)
            rewards = (result.verifier_result.rewards or {}) if result.verifier_result else {}
            steps = 0
            if (path := dest / "agent" / "trajectory.json").is_file():
                steps = len(json.loads(path.read_text()).get("steps") or [])
            rows.append({"job": job.name, **info, "trial": trial, "task": result.task_name,
                         "reward": rewards.get("reward", next(iter(rewards.values()), None)),
                         "answer": answer_of(dest), "exception_type": (
                             result.exception_info.exception_type if result.exception_info
                             else None), "steps": steps})
    unsettled = source.status in UNSETTLED
    started = min((r.started_at for r in trial_results if r.started_at), default=None)
    finished = max((r.finished_at for r in trial_results if r.finished_at), default=None)
    stats = JobStats.from_trial_results(trial_results)
    for evals in stats.evals.values():  # what Harbor's job list shows: the mean reward
        evals.metrics = [Mean().compute([r.verifier_result.rewards if r.verifier_result
                                         else None for r in trial_results])]
    if unsettled:  # a sweep stopped before this attempt settled: its cancelled Trials are
        stats.n_running_trials += stats.n_errored_trials  # incomplete, not errors
        stats.n_errored_trials = 0
        for evals in stats.evals.values():
            evals.n_errors = 0
    if not trial_results:  # nothing ran yet (preparing) or setup failed: an empty job
        rows.append({"job": job.name, "run": source.name, "status": source.status,
                     "run_id": run.run_id if run else source.name,
                     "run_outcome": run.outcome.value if run else None,
                     "reasons": run.reasons if run else [], "axes": source.axes,
                     "selected": source.selected, "trial": None})
    put(job / "result.json", JobResult(
        id=uuid.uuid5(uuid.NAMESPACE_URL, f"legion:{job.name}"),
        started_at=started or (run.started_at if run and run.started_at else datetime.now(UTC)),
        finished_at=None if unsettled else finished, updated_at=finished,
        n_total_trials=len(trial_results), stats=stats).model_dump_json(indent=2), secrets)
    put(job / "config.json", JobConfig(job_name=job.name, agents=[
        {"name": harness, "model_name": model or None}]).model_dump_json(indent=2), secrets)
    return rows


def export(sources: list[Source], out: Path, secrets: Secrets) -> list[dict]:
    """Every source as a job under `out`, `index.jsonl` with every row, then a check that no
    secret value or token shape is in any written file (ValueError: which files)."""
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for source in sources:
        rows += export_run(source, out, secrets)
    put(out / "index.jsonl", "".join(json.dumps(r, default=str) + "\n" for r in rows), secrets)
    leaked = [str(p.relative_to(out)) for p in out.rglob("*")
              if p.is_file() and secrets.leaks(p.read_bytes())]
    if leaked:
        raise ValueError(f"secret values remain in {len(leaked)} files: {leaked[:5]}")
    return rows


def push(out: Path, repo: str, token: str | None = None) -> str:
    """Upload `out` to the dataset `repo`, created private, replacing the jobs it held; an
    existing public repo is refused."""
    from huggingface_hub import HfApi  # only a push needs the Hub client

    api = HfApi(token=token)
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    if not api.repo_info(repo, repo_type="dataset").private:
        raise ValueError(f"{repo} is public: export only to a private dataset")
    # the folder replaces the dataset's jobs: a job left from an earlier export would still show
    api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=out,
                      commit_message="legion export", delete_patterns=["*/**"])
    return f"https://huggingface.co/datasets/{repo}"
