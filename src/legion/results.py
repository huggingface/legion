"""A run's result (docs/results.md): `load(path)` reads a finished run, local or Slurm, into one
typed `RunResult` with an outcome per Trial, per agent and for the run. `majority_vote(runs)`
scores maj@k over the agents' answers, within each run (a team) or across runs of a task.

The result is read from the evidence a run already leaves; nothing is copied or written:

    local run bundle (`.legion/<swarm>-<time>/`, docs/local.md)
      run.json                                  the spec, agents (and their worker), workers
      agents/_harbor/<agent>/trials/<trial>/    Harbor's result.json, verifier/
      agents/_harbor/_workers/<worker>/<incarnation>.json
      agents/_harbor/_worker/resources/<name>/  the resources' exports (the workers share it)
    Slurm run dir (`legion init`'s RUN_DIR, docs/slurm.md)
      experiment/spec.yaml, cluster.env, run.env  the spec as the run resolved it
      attempt.json                              a sweep's receipt (legion sweep), if any
      results/<swarm>/<agent>/trials/<trial>/   Harbor's result.json, verifier/
      results/<swarm>/<worker>/resources/<name>/  the resources' exports (the board's)
      results/<swarm>/_workers/<worker>/<incarnation>.json
      launch/<worker>-<incarnation>.env         one per worker launch (older runs: no records)

Every path in a result is relative to its `root`, so a copied run directory reads the same.

A worker writes its incarnation record (legion.worker.harbor.IncarnationRecord) at start, as
agents are placed on it and at exit. A worker relaunched mid-run reuses its Trial names, so its
agents' Trial files can be overwritten (huggingface/legion#121): such agents are
`worker_replaced`, whatever their Trials say. Read a Slurm run after `legion stop --release`: its
Trials are verified as the workers drain.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, ValidationError

from legion import token_accounting as accounting
from legion.harbor.results import safe_error
from legion.models import EvalMode, selector_enabled
from legion.specrender import read_env_file

WORKERS = "_workers"  # the incarnation records' folder, beside the agents' folders
RECEIPT = "attempt.json"  # a sweep attempt's receipt in its run dir: run_id and attempt
# Harbor's own timeouts (harbor.trial.errors); any other exception in a Trial is a harness error
TIMEOUTS = frozenset({"AgentTimeoutError", "AgentSetupTimeoutError", "VerifierTimeoutError",
                      "EnvironmentStartTimeoutError"})
_TRIAL = re.compile(r"(?:.*-)?t(\d+)")  # <swarm>-<agent>-tN, or a bare tN (as legion sweep)
_LAUNCH = re.compile(r"(.+)-([0-9a-f]{32})\.env")
_ATTEMPT = re.compile(r"(.+)-r(\d+)")


class Outcome(StrEnum):
    """`completed` is a benchmark result (a reward of 0 included). Every other value is an
    infrastructure outcome: nothing to score. The order is the run's priority: a run takes its
    agents' first outcome in this order."""

    COMPLETED = "completed"  # the verifier gave finite rewards; Harbor recorded no exception
    PREEMPTED = "preempted"  # the agent's worker exited preempted (Slurm exit 75)
    WORKER_REPLACED = "worker_replaced"  # its worker was relaunched: Trials may be overwritten
    WORKER_LOST = "worker_lost"  # its worker started and never recorded an exit
    TIMEOUT = "timeout"  # one of Harbor's TIMEOUTS
    HARNESS_ERROR = "harness_error"  # any other exception in the Trial (Pi, Harbor, cancelled)
    UNKNOWN = "unknown"  # no evidence: no result.json, no verifier result, the run didn't end

    @property
    def completed(self) -> bool:
        return self is Outcome.COMPLETED


_ORDER = list(Outcome)
# A sweep receipt's `failure` (legion sweep's attempt.json) as an outcome. Its `phase` and
# `failure` stay in `reasons` as written; a failure not listed here is `unknown`.
# a local run's stop_reason when it failed (legion.controller.localrun); the others are its limits
LOCAL_FAILURES = frozenset({"error", "apply_failed", "prompt_failed"})
RECEIPT_FAILURES = {
    "worker_crash": Outcome.WORKER_LOST,  # worker_replaced if a worker launched twice (_receipt)
    "worker_replacement": Outcome.WORKER_REPLACED,
    "worker_launch_refused": Outcome.WORKER_LOST,
    "worker_unavailable": Outcome.WORKER_LOST,
    "released_before_completion": Outcome.WORKER_LOST,
    "unsynced_workers": Outcome.WORKER_LOST,
    "worker_accounting_failed": Outcome.WORKER_LOST,
    "worker_record_missing": Outcome.WORKER_LOST,
    "worker_record_invalid": Outcome.WORKER_LOST,
    "worker_exit_missing": Outcome.WORKER_LOST,
    "worker_identity_conflict": Outcome.WORKER_LOST,
    "worker_placement_unknown": Outcome.WORKER_LOST,
    "worker_oom": Outcome.WORKER_LOST,
    "node_fail": Outcome.WORKER_LOST,
    "worker_memory_pressure": Outcome.WORKER_LOST,
    "worker_preempted": Outcome.PREEMPTED,
    "worker_terminated": Outcome.WORKER_LOST,
    "selector_incomplete": Outcome.HARNESS_ERROR,
    "selector_failed": Outcome.HARNESS_ERROR,
    "controller_lost": Outcome.WORKER_LOST,
    "abandoned": Outcome.WORKER_LOST,
    "egress_probe_failed": Outcome.WORKER_LOST,  # its worker's Trials could not start (INFRA_STOP_REASONS)
    "run_timeout": Outcome.TIMEOUT,
    "agent_execution_error": Outcome.HARNESS_ERROR,
}


class TrialResult(BaseModel):
    """One Harbor Trial, by reference: `result_path` is Harbor's own result.json. Paths are
    relative to the run's `root`."""

    name: str
    outcome: Outcome
    task: str | None = None  # Harbor's task_name (aops-math/math-0449505ca1df8892)
    reward: float | None = None  # rewards["reward"], or the only reward
    rewards: dict[str, float] = Field(default_factory=dict)
    exception_type: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    result_path: Path
    result_sha256: str | None = None  # None: no result.json
    verifier_dir: Path | None = None
    tokens: accounting.TokenSummary | None = None


class Incarnation(BaseModel):
    """One launch of a worker (its record, else its Slurm launch env file only)."""

    id: str
    job_id: str | None = None
    worker: str | None = None
    host: str | None = None
    started_at: datetime | None = None
    ended_at: datetime | None = None
    exit: Literal["drained", "preempted"] | None = None  # None: no exit recorded
    exit_reason: str | None = None
    exit_requested_at: datetime | None = None
    preempt_reason: str | None = None
    preempt_requested_at: datetime | None = None
    agents: list[str] = Field(default_factory=list)
    recorded: bool = True  # False: known from a launch env file only

    @property
    def preemption_reason(self) -> str | None:
        """The preemption trigger, with a fallback for records that only wrote exit_reason."""
        return self.preempt_reason or self.exit_reason

    @property
    def preemption_requested_at(self) -> datetime | None:
        return self.preempt_requested_at or self.exit_requested_at or self.ended_at


class WorkerResult(BaseModel):
    id: str
    incarnations: list[Incarnation] = Field(default_factory=list)
    crashes: int = 0  # a local run.json's count
    agents: list[str] = Field(default_factory=list)

    def outcome(self) -> Outcome | None:
        """The infrastructure outcome of its agents; None when the worker was not at fault."""
        return _infra(self.incarnations, self.crashes)


def _infra(incarnations: list[Incarnation], crashes: int = 0) -> Outcome | None:
    """What the worker launches an agent ran on say: preempted, relaunched (two launches: its
    Trial names were reused), or a launch that never recorded its exit."""
    if any(i.exit == "preempted" and i.preemption_reason in {"memory", "oom_kill", "SIGTERM"}
           for i in incarnations):
        return Outcome.WORKER_LOST
    if any(i.exit == "preempted" for i in incarnations):
        return Outcome.PREEMPTED
    if len(incarnations) > 1 or crashes:
        return Outcome.WORKER_REPLACED
    if incarnations and incarnations[-1].recorded and incarnations[-1].exit is None:
        return Outcome.WORKER_LOST
    return None


class ResourceExport(BaseModel):
    """A file a resource exported as its worker exited (the board's `board.jsonl` and
    `channels.json`). `worker` is None where the workers share one folder (a local run)."""

    worker: str | None = None
    resource: str  # its name in the spec's `resources:` (message_board, ...)
    path: Path  # relative to the run's root


class AgentResult(BaseModel):
    name: str
    workers: list[str] = Field(default_factory=list)  # every worker that held it
    outcome: Outcome
    reward: float | None = None  # its latest Trial's, when that Trial completed
    trials: list[TrialResult] = Field(default_factory=list)
    tokens: accounting.TokenSummary | None = None


class RunResult(BaseModel):
    run_id: str  # the logical run: a sweep receipt's, else the swarm's name
    attempt_id: str  # this execution: the run directory's name
    attempt: int = 0  # a sweep receipt's attempt number (`-rN`), else 0
    swarm: str
    compute: Literal["local", "slurm"]
    root: Path  # absolute where it was loaded; every other path is relative to it
    outcome: Outcome
    reasons: list[str] = Field(default_factory=list)  # why the run is not completed
    # those of `reasons` that are the run's own, not one agent's: it didn't end or stopped on an
    # error, its spec doesn't load, a worker whose agents are unknown failed, its receipt records
    # a failure (a run_timeout too: the drain verifies the Trials it cut short, so they read as
    # completed), planned agents are missing. majority_vote scores no vote such a run is in.
    run_reasons: list[str] = Field(default_factory=list)
    started_at: datetime | None = None
    ended_at: datetime | None = None
    duration_s: float | None = None
    latency_s: float | None = None  # derived critical-path latency when recorded
    stop_reason: str | None = None  # a local run's (idle, until, budget, success, interrupted, error)
    limits: dict[str, Any] = Field(default_factory=dict)  # the spec's `limits`
    task: dict[str, Any] = Field(default_factory=dict)  # the spec's `task` (repo, revision, selector)
    mode: EvalMode | None = None
    stop_on_success: bool = False
    selector_configured: bool = False
    planned_agents: int | None = None  # None: not known (spawned agents)
    agents: list[AgentResult] = Field(default_factory=list)
    tokens: accounting.TokenSummary | None = None
    workers: list[WorkerResult] = Field(default_factory=list)
    exports: list[ResourceExport] = Field(default_factory=list)

    def agent(self, name: str) -> AgentResult:
        return next(a for a in self.agents if a.name == name)


def load(path: str | Path) -> RunResult:
    """The result of the run at `path`: a local run bundle, a folder holding exactly one (under
    `.legion/`), or a Slurm run directory. ValueError if it is none of those."""
    root = Path(path).resolve()
    if (run := _bundle(root)) is not None:
        return _with_latency(_local(root, run))
    bundles = [p.parent for p in sorted(root.glob(".legion/*/run.json")) if _bundle(p.parent)]
    if len(bundles) == 1:  # before the Slurm layout: a local run dir may hold experiment/ too
        return _with_latency(_local(bundles[0], _bundle(bundles[0])))
    if (root / "experiment").is_dir() or (root / "results").is_dir() or (root / RECEIPT).is_file():
        return _with_latency(_slurm(root))  # a sweep attempt may hold only its receipt (setup failed early)
    found = f"{len(bundles)} run bundles under .legion/" if bundles else "no run"
    raise ValueError(f"{root}: not a local run bundle or a Slurm run directory ({found})")


def export_index(path: Path) -> tuple[Path, str | None]:
    """Return the export index and optional job filter for a comparison input."""
    if path.name in ("index.jsonl", "summary.json"):
        return path.parent / "index.jsonl", None
    index = path / "index.jsonl"
    if path.is_dir() and not index.is_file():
        if (path.parent / "index.jsonl").is_file():
            return path.parent / "index.jsonl", path.name
        if path.parent.name == "runs" and (path.parent.parent / "index.jsonl").is_file():
            return path.parent.parent / "index.jsonl", path.name
    return index, None


TRAJECTORY_FORMAT = "legion-trajectory/1"


def load_trajectory(root: Path) -> dict | None:
    """Read the standalone grader's versioned sidecar if it is present."""
    from legion.redact import safe_file  # Keep the CLI's result models cheap to import.

    path = safe_file(root, "trajectory.json")
    data = _read(path) if path else None
    return data if isinstance(data, dict) and data.get("format") == TRAJECTORY_FORMAT else None


def _with_latency(run: RunResult) -> RunResult:
    """Attach complete latency at the standard rates."""
    # Defer the redaction stack until a run is loaded; CLI startup stays lightweight.
    from legion import latency
    from legion.redact import safe_file

    path, record = (safe_file(run.root, name) for name in ("latency.json", latency.RECORD))
    if not path or not record or _missing_agents(run):
        return run
    if run.compute == "local" and (_bundle(run.root) or {}).get("removed_agents"):
        return run
    meta = _read(path)
    if not isinstance(meta, dict):
        return run
    try:
        if latency.recorded_rates(meta) != latency.recorded_rates({}):
            return run
        replay = latency.replay_evidence(meta, latency.read_summaries(record), {a.name for a in run.agents},
                                         selector_configured=run.selector_configured,
                                         output={a.name: a.tokens.output for a in run.agents if a.tokens},
                                         output_tokens=run.tokens.output if run.tokens else None)
        if replay["latency_complete"]:
            run.latency_s = meta["latency_s"]
    except (OSError, ValueError):
        pass
    return run


# --------------------------------------------------------------------------- evidence


def _read(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _bundle(root: Path) -> dict | None:
    """A local run's run.json (the bucket's viewer run.json has no spec)."""
    doc = _read(root / "run.json")
    return doc if isinstance(doc, dict) and "spec" in doc and "agents" in doc else None


def _time(value: Any) -> datetime | None:
    """An ISO time, UTC when it names no zone."""
    try:
        t = datetime.fromisoformat(value) if isinstance(value, str) else None
    except ValueError:
        return None
    return t.replace(tzinfo=UTC) if t is not None and t.tzinfo is None else t


def _trial(root: Path, path: Path) -> TrialResult:
    """A Trial's outcome from its own result.json."""
    result = path / "result.json"
    doc = _read(result)
    verifier = path / "verifier"
    out = TrialResult(name=path.name, outcome=Outcome.UNKNOWN,
                      result_path=result.relative_to(root),
                      verifier_dir=verifier.relative_to(root) if verifier.is_dir() else None)
    if not isinstance(doc, dict):
        return out
    out.result_sha256 = hashlib.sha256(result.read_bytes()).hexdigest()
    out.started_at, out.finished_at = _time(doc.get("started_at")), _time(doc.get("finished_at"))
    out.task = doc["task_name"] if isinstance(doc.get("task_name"), str) and doc["task_name"] else None
    steps = doc.get("step_results")
    if steps is not None and (not isinstance(steps, list) or any(not isinstance(s, dict) for s in steps)):
        return out
    out.tokens = accounting.harbor(doc)
    verifier_result = doc.get("verifier_result")
    rewards = verifier_result.get("rewards") if isinstance(verifier_result, dict) else None
    if isinstance(rewards, dict) and rewards and all(
            type(v) in (int, float) and math.isfinite(v) for v in rewards.values()):
        out.rewards = {k: float(v) for k, v in rewards.items()}
        out.reward = out.rewards.get("reward", next(iter(out.rewards.values()))
                                     if len(out.rewards) == 1 else None)
    # a multi-step Trial may record a failed step only there, with the other steps' rewards
    steps = [s.get("exception_info") for s in steps or []]
    info = next((i for i in [doc.get("exception_info"), *steps] if i), None)
    if info:
        out.exception_type = str((info if isinstance(info, dict) else {}).get("exception_type")
                                 or "Exception")
        out.outcome = Outcome.TIMEOUT if out.exception_type in TIMEOUTS else Outcome.HARNESS_ERROR
    elif out.rewards:
        out.outcome = Outcome.COMPLETED
    return out


def _trials(root: Path, base: Path) -> dict[str, list[TrialResult]]:
    """Each agent's Trials under `base/<agent>/trials/`, oldest first (`-tN`)."""
    def order(p: Path):
        m = _TRIAL.fullmatch(p.name)
        return (int(m[1]) if m else 0, p.name)

    found = {}
    for agent in sorted(base.iterdir()) if base.is_dir() else []:
        if agent.name.startswith("_") or not (agent / "trials").is_dir():
            continue
        dirs = sorted((p for p in (agent / "trials").iterdir() if p.is_dir()), key=order)
        found[agent.name] = [_trial(root, p) for p in dirs]
    return found


def _incarnations(folder: Path) -> dict[str, list[Incarnation]]:
    """Worker id -> its recorded incarnations, by start. An unreadable record is still a launch,
    with nothing known about it (`recorded` False): its valid siblings are kept."""
    out: dict[str, list[Incarnation]] = {}
    for worker in sorted(folder.iterdir()) if folder.is_dir() else []:
        incs = []
        for path in sorted(worker.glob("*.json")):
            try:
                incs.append(Incarnation.model_validate(
                    {k: v for k, v in _read(path).items() if k in Incarnation.model_fields}
                    | {"id": path.stem}))
            except (AttributeError, ValueError):  # not a JSON object, or not a record
                incs.append(Incarnation(id=path.stem, recorded=False))
        if incs:
            out[worker.name] = sorted(incs, key=lambda i: (
                i.started_at is None, _time(i.started_at.isoformat()) if i.started_at else None))
    return out


def _agent(name: str, trials: list[TrialResult], workers: list[WorkerResult],
           cancelled_peers: set[str] | None = None) -> AgentResult:
    """Its infrastructure outcome, from every worker launch it was placed on (a re-placed agent
    restarts its Trial names on the new worker too), else its latest Trial's."""
    held = [w for w in workers if name in w.agents]
    incs, crashes = [], 0
    for w in held:  # each worker on its own evidence
        if cancelled_peers and w.id in cancelled_peers:
            continue  # the completed sweep verified that the winner's release cancelled this peer
        if mine := [i for i in w.incarnations if i.recorded and name in i.agents]:
            # the launches it was placed on (crashes before it arrived are not its own), and
            # any whose record is unreadable: it may have held the agent too
            incs += mine + [i for i in w.incarnations if not i.recorded]
        else:  # no record names it (none written, or its assignment's write failed): all of it,
            incs += w.incarnations or [Incarnation(id=w.id, recorded=False)]  # at least its placement
            crashes += w.crashes
    infra = _infra(incs, crashes)
    last = trials[-1] if trials else None
    return AgentResult(name=name, workers=[w.id for w in held], trials=trials,
                       outcome=infra or (last.outcome if last else Outcome.UNKNOWN),
                       reward=last.reward if last and last.outcome.completed else None,
                       tokens=accounting.add([t.tokens for t in trials]))


def _receipt(root: Path, workers: list[WorkerResult]) -> tuple[Outcome, str, bool] | None:
    """What a sweep attempt's receipt says went wrong, in its own words; None: nothing. A
    crash is a relaunch only where a worker shows another incarnation (a second launch or
    record, a counted crash)."""
    receipt = _read(root / RECEIPT)
    if not isinstance(receipt, dict) or receipt.get("phase") == "completed":
        return None
    phase, failure = str(receipt.get("phase")), receipt.get("failure")
    why = f"{RECEIPT}: {phase}" + (f", {failure}" if failure else "")
    detail = receipt.get("failure_detail") or receipt.get("note")
    if isinstance(detail, str) and detail:
        why += f" ({detail})"
    primary = (failure in ("worker_oom", "node_fail", "worker_memory_pressure", "worker_preempted", "worker_terminated")
               or (receipt.get("cleanup_started_at") is not None and str(failure) in RECEIPT_FAILURES))
    if failure == "worker_crash" and any(len(w.incarnations) > 1 or w.crashes for w in workers):
        return Outcome.WORKER_REPLACED, why, primary
    if failure:
        return RECEIPT_FAILURES.get(str(failure), Outcome.UNKNOWN), why, primary
    # no failure code: a setup that failed (legion init, the launch), or an attempt not settled
    return (Outcome.HARNESS_ERROR if phase == "setup_failed" else Outcome.UNKNOWN), why, False


def _missing_agents(result: RunResult) -> bool:
    return result.planned_agents is not None and len(result.agents) < result.planned_agents


def local_agent_tokens(root: Path, name: str, row: dict) -> accounting.TokenSummary | None:
    """Controller usage, then a contained worker event log; never follow symlinks."""
    if usage := accounting.models(row.get("tokens")):
        return usage
    if not isinstance(name, str) or Path(name).name != name:
        return None
    folder = root / "events"
    path = folder / f"{name}.jsonl"
    try:
        if folder.is_symlink() or path.is_symlink() or not path.resolve(strict=True).is_relative_to(
                root.resolve(strict=True)):
            return None
    except (OSError, RuntimeError):
        return None
    return accounting.events(path)


def local_removed_tokens(root: Path, run: dict, included: set[str]) -> list[accounting.TokenSummary | None]:
    """Removed agents contribute to spend, but do not become voters or affect outcomes."""
    out = []
    for row in run.get("removed_agents") or []:
        if not isinstance(row, dict) or not isinstance(row.get("name"), str) or row["name"] in included:
            continue
        usage = local_agent_tokens(root, row["name"], row)
        # An empty controller token map means this removed agent used no reported tokens.
        if usage is not None:
            out.append(usage)
        elif row.get("tokens") != {}:
            out.append(None)
    return out


def _settle(result: RunResult, run_reasons: list[tuple[Outcome, str]],
            extra_tokens: list[accounting.TokenSummary | None] | None = None) -> RunResult:
    """The run's outcome: completed only when every agent is and nothing else is wrong. A sweep
    receipt's failure is evidence too: an agent without any of its own takes it."""
    result.tokens = (None if _missing_agents(result) else
                     accounting.add([a.tokens for a in result.agents] + (extra_tokens or [])))
    own = list(run_reasons)  # the run's own, not one agent's
    if (receipt := _receipt(result.root, result.workers)) is not None:
        own.append(receipt[:2])
        for a in result.agents:
            if a.outcome is Outcome.UNKNOWN:
                a.outcome = receipt[0]
    if result.planned_agents is not None and len(result.agents) < result.planned_agents:
        why = f"{len(result.agents)} of the {result.planned_agents} planned agents found"
        own.append((Outcome.UNKNOWN, why))
    if not result.agents:
        own.append((Outcome.UNKNOWN, "no agents"))
    own.sort(key=lambda r: _ORDER.index(r[0]))
    result.run_reasons = [why for _, why in own]
    reasons = list(own)
    for a in result.agents:
        if a.outcome.completed:
            continue
        last = a.trials[-1] if a.trials else None
        if a.workers and a.outcome in (Outcome.PREEMPTED, Outcome.WORKER_REPLACED,
                                       Outcome.WORKER_LOST):
            why = f"worker {', '.join(a.workers)}"
        elif last is not None and last.outcome is a.outcome:
            why = f"Trial {last.name}" + (f" ({last.exception_type})" if last.exception_type else "")
        else:  # no evidence of its own: none at all, or the receipt's
            why = "no Trials" if last is None else f"Trial {last.name} unverified"
            why += f"; see {RECEIPT}" if receipt is not None and a.outcome is receipt[0] else ""
        reasons.append((a.outcome, f"{a.name}: {a.outcome.value}, {why}"))
    reasons.sort(key=lambda r: _ORDER.index(r[0]))
    # A diagnosed cause takes precedence over secondary exits during teardown.
    if receipt is not None and receipt[2]:
        reasons.remove(receipt[:2])
        reasons.insert(0, receipt[:2])
    result.outcome = reasons[0][0] if reasons else Outcome.COMPLETED
    result.reasons = [why for _, why in reasons]
    return result


def _unattributed(workers: Iterable[WorkerResult]) -> list[tuple[Outcome, str]]:
    """A failed worker that no record or placement says held an agent: the run's own problem."""
    out = []
    for w in workers:
        if not w.agents and (outcome := w.outcome()) is not None:
            crashes = f", {w.crashes} crashes" if w.crashes else ""
            why = f"worker {w.id}: {outcome.value} ({len(w.incarnations)} launches{crashes})"
            out.append((outcome, f"{why}, agents unknown"))
    return out


def _exports(root: Path, folder: Path, worker: str | None) -> list[ResourceExport]:
    """The files under `folder/<resource>/`."""
    return [ResourceExport(worker=worker, resource=p.relative_to(folder).parts[0],
                           path=p.relative_to(root))
            for p in sorted(folder.rglob("*")) if p.is_file() and len(p.relative_to(folder).parts) > 1]


def _identity(swarm: str, root: Path) -> dict:
    """A sweep attempt's run dir holds its receipt: its `run_id` and `attempt` when it records
    them, else the attempt's `-rN` name. Without one, the swarm's name is the run's, `-rN` or
    not: a standalone run may be named that way."""
    receipt = _read(root / RECEIPT)
    run_id, attempt = swarm, 0
    if isinstance(receipt, dict):
        if m := _ATTEMPT.fullmatch(swarm):
            run_id, attempt = m[1], int(m[2])
        if isinstance(receipt.get("run_id"), str) and receipt["run_id"]:
            run_id = receipt["run_id"]
        if type(receipt.get("attempt")) is int:
            attempt = receipt["attempt"]
    return {"swarm": swarm, "attempt_id": root.name, "run_id": run_id, "attempt": attempt}


# --------------------------------------------------------------------------- local


def _local(root: Path, run: dict) -> RunResult:
    spec = run.get("spec") or {}
    types = spec.get("types") or {}
    config = next(((t.get("harbor") or {}).get("config") or {}
                   for t in types.values() if t.get("harbor")), {})
    harbor = root / "agents" / "_harbor"
    trials = _trials(root, harbor)
    records = _incarnations(harbor / WORKERS)
    workers = {}
    for w in run.get("workers") or []:
        workers[w["id"]] = WorkerResult(id=w["id"], crashes=int(w.get("crashes") or 0),
                                        incarnations=records.pop(w["id"], []))
    for wid, incs in records.items():
        workers[wid] = WorkerResult(id=wid, incarnations=incs)
    placed = {a["name"]: a.get("worker") for a in run.get("agents") or []}
    for name, wid in placed.items():
        if wid in workers:
            workers[wid].agents.append(name)
    for w in workers.values():  # the records name agents a run.json may have moved since
        w.agents = sorted(set(w.agents) | {a for i in w.incarnations for a in i.agents})
    names = sorted(set(placed) | set(trials))
    replicas = [int(t.get("replicas") or 0) for t in types.values()]
    planned = sum(replicas) if replicas and all(replicas) else None  # 0: a spawned type
    started, ended = _time(run.get("started_at")), _time(run.get("ended_at"))
    result = RunResult(
        **_identity(str(run.get("swarm") or root.name), root), compute="local", root=root,
        outcome=Outcome.UNKNOWN, started_at=started, ended_at=ended,
        duration_s=run.get("duration_s"), stop_reason=run.get("stop_reason"),
        limits={k: v for k, v in (spec.get("limits") or {}).items() if v is not None}
        | (config.get("limits") or {}),
        task={k: v for k, v in (config.get("task") or {}).items() if v is not None},
        mode=spec.get("mode"), stop_on_success=bool(spec.get("stop_on_success")),
        selector_configured=selector_enabled(spec.get("selector")),
        planned_agents=planned,
        agents=[_agent(n, trials.get(n, []), list(workers.values())) for n in names],
        workers=sorted(workers.values(), key=lambda w: w.id),
        exports=_exports(root, harbor / "_worker" / "resources", None))  # legion.worker.harbor
    recorded = {a.get("name"): a for a in (run.get("agents") or []) + (run.get("removed_agents") or [])
                if isinstance(a, dict)}
    for agent in result.agents:
        agent.tokens = local_agent_tokens(root, agent.name, recorded.get(agent.name, {})) or agent.tokens
    removed_tokens = local_removed_tokens(root, run, set(names))
    reasons = []
    if ended is None:
        reasons.append((Outcome.UNKNOWN, "the run has not ended"))
    if run.get("stop_reason") in LOCAL_FAILURES:
        reasons.append((Outcome.UNKNOWN, f"the run stopped on an error ({run['stop_reason']})"))
    reasons += _unattributed(workers.values())
    return _settle(result, reasons, removed_tokens)


# --------------------------------------------------------------------------- slurm


@dataclass
class _SlurmArtifacts:
    trials: dict[str, list[TrialResult]]
    records: dict[str, list[Incarnation]]
    launches: dict[str, list[str]]


def _slurm_launches(root: Path) -> dict[str, list[str]]:
    launches: dict[str, list[str]] = {}
    for path in sorted((root / "launch").glob("*.env")):
        if match := _LAUNCH.fullmatch(path.name):
            launches.setdefault(match[1], []).append(match[2])
    return launches


def _slurm_artifacts(root: Path, swarm: str) -> _SlurmArtifacts:
    """Read Trial, placement and launch evidence without consulting a sweep receipt."""
    base = root / "results" / swarm
    return _SlurmArtifacts(_trials(root, base), _incarnations(base / WORKERS), _slurm_launches(root))


def _sweep_artifact_failure(
    evidence: _SlurmArtifacts, jobs: dict[str, set[str]], agents: list[str], expected: int,
    placements: dict[str, list[str]], success: dict[str, str] | None,
    cancelled_peers: set[str], terminated_peers: set[str],
) -> tuple[str, str] | None:
    """Verify a fixed cohort independently of the receipt's phase. The accepted winner
    still needs a graded Trial and unambiguous placement when peers were cut short."""
    held: dict[str, str] = {}
    drained: set[str] = set()
    winner = success["agent"] if success else None
    for worker, launches in sorted(evidence.launches.items()):
        if len(launches) > 1 and worker not in jobs and worker not in evidence.records:
            return "worker_accounting_failed", f"{worker}: multiple launch files without allocation evidence"
    for worker in sorted(jobs.keys() | evidence.records.keys()):
        records = evidence.records.get(worker, [])
        ids = jobs.get(worker, set())
        if len(records) > 1 or len(ids) > 1:
            return "worker_replacement", f"{worker}: multiple incarnations or allocation IDs"
        if records and (record := records[0]).recorded:
            if (record.worker not in (None, worker) or not (record.job_id or "").isdecimal()
                    or (ids and record.job_id not in ids)):
                return "worker_identity_conflict", f"{worker}: incarnation does not match allocation identity"
            for agent in record.agents:
                if (agent in held and held[agent] != worker) or set(placements.get(agent, ())) - {worker}:
                    return "worker_replacement", f"{agent}: placement changed across worker slots"
                held[agent] = worker
            if record.exit == "drained":
                if not ids and set(evidence.launches.get(worker, ())) - {record.id}:
                    return "worker_accounting_failed", f"{worker}: launch file without a matching incarnation"
                drained.update(record.agents)
                continue
            if record.exit is not None and worker not in terminated_peers:
                return "worker_accounting_failed", f"{worker}: incarnation exited {record.exit}"
        elif records:
            return "worker_record_invalid", f"{worker}: unreadable incarnation record"
        if worker in cancelled_peers and winner not in (records[0].agents if records else ()):
            continue
        if records:
            return "worker_exit_missing", f"{worker}: incarnation has no recorded exit"
        return "worker_record_missing", f"{worker}: no incarnation record"

    trials = {name: own for name, own in evidence.trials.items() if own}
    roster = set(agents) | held.keys()
    missing = ("missing_or_failed_trials", "the required cohort has missing or ungraded Trials")
    if not trials or trials.keys() - roster or len(roster) > expected:
        return missing
    ungraded = {name: own[-1] for name, own in trials.items() if not own[-1].outcome.completed}
    if success is None:
        if ungraded or len(trials) != expected or trials.keys() != roster:
            return missing
    else:
        accepted = next((trial for trial in trials.get(winner, ())
                         if trial.name == success["trial_id"] and trial.outcome.completed), None)
        if accepted is None or winner in ungraded:
            return missing
        if ((len(trials) != expected or ungraded)
                and (accepted.reward is None or accepted.reward < 1
                     or any(trial.exception_type != "CancelledError" and trial.result_sha256 is not None
                            for trial in ungraded.values()))):
            return missing
    if unplaced := (trials.keys() - ungraded.keys()) - drained:
        return "worker_placement_unknown", f"no drained placement for {', '.join(sorted(unplaced))}"
    return None


def _slurm(root: Path) -> RunResult:
    # deferred: Spec imports Harbor, which the `legion` CLI does not load at start
    from legion.harbor.spec import Spec

    reasons: list[tuple[Outcome, str]] = []
    spec = None
    env: dict[str, str] = {}
    try:
        for name in ("cluster.env", "run.env"):  # later wins, as `legion --run` reads them
            if (root / name).is_file():
                env |= read_env_file(root / name)
        # a sweep attempt whose setup failed before staging its experiment has only its receipt
        if (root / "experiment").is_dir() or not (root / RECEIPT).is_file():
            spec = Spec.load(root / "experiment" / "spec.yaml", env)
    except ValidationError as e:  # where and which check: its message may quote the input,
        err = e.errors(include_url=False, include_input=False)[0]  # a resolved secret
        reasons.append((Outcome.UNKNOWN, f"spec: {'.'.join(map(str, err['loc']))}: {err['type']}"))
    except (OSError, TypeError, ValueError, yaml.YAMLError) as e:
        why = safe_error(e, [v for v in env.values() if len(v) >= 4]).splitlines()[0]
        reasons.append((Outcome.UNKNOWN, f"spec: {why}"))
    results = root / "results"
    swarms = sorted(p.name for p in results.iterdir() if p.is_dir()) if results.is_dir() else []
    swarm = spec.name if spec and spec.name else swarms[0] if len(swarms) == 1 else root.name
    base = results / swarm
    artifacts = _slurm_artifacts(root, swarm)
    trials, records, launches = artifacts.trials, artifacts.records, artifacts.launches
    workers = {}
    for wid in sorted(set(records) | set(launches)):
        incs = list(records.get(wid, []))
        if not incs or not all(i.recorded for i in incs):  # no records, or an unreadable one
            known = {i.id for i in incs}
            incs += [Incarnation(id=i, recorded=False) for i in launches.get(wid, []) if i not in known]
        workers[wid] = WorkerResult(id=wid, incarnations=incs,
                                    agents=sorted({a for i in incs for a in i.agents}))
    receipt = _read(root / RECEIPT)
    success = receipt.get("success") if isinstance(receipt, dict) and receipt.get("phase") == "completed" else None
    winner = success.get("agent") if isinstance(success, dict) else None
    peers = receipt.get("cancelled_peers") if winner else None
    cancelled_peers = {w for w in peers if isinstance(w, str)} if isinstance(peers, list) else set()
    reasons += _unattributed(w for name, w in workers.items() if name not in cancelled_peers)
    planned = names = None
    if spec is not None:
        planned = None if spec.spawn else sum(r.count for r in spec.roles().values())
        if spec.naming == "consecutive-id" and planned is not None:
            names = [f"agent-{k:03d}" for k in range(1, planned + 1)]
    names = sorted(set(names or []) | set(trials) | {a for w in workers.values() for a in w.agents})
    times = [t for ts in trials.values() for x in ts for t in (x.started_at, x.finished_at) if t]
    times += [t for w in workers.values() for i in w.incarnations
              for t in (i.started_at, i.ended_at) if t]
    started, ended = (min(times), max(times)) if times else (None, None)
    result = RunResult(
        **_identity(swarm, root), compute="slurm", root=root, outcome=Outcome.UNKNOWN,
        started_at=started, ended_at=ended,
        duration_s=round((ended - started).total_seconds(), 1) if times else None,
        limits=spec.limits.model_dump(mode="json") if spec else {},
        task=spec.task.model_dump(mode="json", exclude_none=True) if spec else {},
        mode=spec.mode if spec else None, stop_on_success=bool(spec and spec.stop_on_success),
        selector_configured=bool(spec and spec.selector is not None),
        planned_agents=planned,
        agents=[_agent(n, trials.get(n, []), list(workers.values()),
                       cancelled_peers if n != winner else None) for n in names],
        workers=list(workers.values()),
        exports=[e for d in sorted(base.glob("*/resources")) if not d.parent.name.startswith("_")
                 for e in _exports(root, d, d.parent.name)])
    return _settle(result, reasons)


# --------------------------------------------------------------------------- majority vote

# Where a Trial's answer is, relative to its Trial directory: `PATH` is a file's text, `PATH:KEY`
# a field of a JSON file (`a.b` for a nested one). The first source present is the answer. The
# default reads the submission the HuggingFaceSwarms math verifiers record (kept on Slurm too),
# then the task's `/app/answer.txt` artifact (Harbor's `artifacts/`, kept only by a local run).
ANSWER = ("verifier/grade.json:submission", "artifacts/app/answer.txt")
CORRECT = "<correct>"  # the group of every correct answer
# the group of a wrong answer whose text is CORRECT's: no answer text holds a space
WRONG_CORRECT = f"{CORRECT} (a wrong answer)"
_AGENT_N = re.compile(r"agent-(\d+)")  # naming: consecutive-id


class Vote(BaseModel):
    """One agent's vote: its latest Trial's reward and answer."""

    run: str  # the run's attempt_id
    agent: str
    trial: str | None = None  # its latest Trial
    outcome: Outcome  # the agent's
    reward: float | None = None
    correct: bool | None = None  # reward >= the threshold; None: the agent did not complete
    answer: str | None = None  # as recorded; None: no answer source was found


class MajorityVote(BaseModel):
    """maj@k over one task's votes: every correct answer is one group, a wrong one is grouped by
    its text with whitespace removed, and an empty or missing wrong answer casts no vote. The
    vote is right when the correct group is the largest; on a tie, `score` is the chance that a
    random pick among the tied groups is the correct one. No vote cast scores 0."""

    task: str  # Harbor's task name
    runs: list[str]  # the attempt_ids voting
    k: int  # the voters: one per agent
    score: float | None  # maj@k; None when `reason` says why it is not scored
    accuracy: float | None  # the voters' mean correctness; None when score is
    reason: str | None = None  # why score is None
    outcome: Outcome  # the runs' outcome: completed when every one is
    groups: dict[str, int]  # CORRECT, or a wrong answer (WRONG_CORRECT for "<correct>"): its votes
    votes: list[Vote]
    output_tokens: int | None = None


class MajoritySummary(BaseModel):
    """`majority_vote`'s result: a vote per task (`by="task"`) or per run and task (`by="run"`),
    and their means over the scored ones."""

    by: Literal["run", "task"]
    answer: list[str]
    threshold: float
    k: int | None  # the scored votes' k: the k asked for, else theirs; None when they differ
    k_counts: dict[int, int]  # each k: its scored votes, so a mixed set shows
    scored: int
    unscored: int  # a voting run or voter has a problem, or there are not k voters (`reason`)
    maj_at_k: float | None  # the scored votes' mean score
    accuracy: float | None  # the scored votes' mean accuracy
    votes: list[MajorityVote]


def majority_vote(runs: Iterable[RunResult | str | Path], *, by: Literal["run", "task"] = "run",
                  answer: str | list[str] | tuple[str, ...] = ANSWER,
                  threshold: float = 1.0, k: int | None = None) -> MajoritySummary:
    """maj@k over the agents' latest Trials (docs/results.md, "Majority vote"). `by="run"` votes
    over each run's agents (a team's maj@N); `by="task"` pools the agents of every given run that
    ran the same task (maj@k over k solo seeds). An agent's answer is the first `answer` source
    present in its Trial directory; it is correct when its reward is at least `threshold`. A vote
    is not scored when a voting run has a problem of its own (`RunResult.run_reasons`: missing
    planned agents, an infrastructure failure no agent shows), a voter did not complete or is
    correct without an answer, the runs differ in task repo, dataset or revision, or, given `k`,
    there are fewer or more than k voters. ValueError for an unknown `by`, a `k` that is not a positive
    int, a threshold that is not a finite number, no answer source or one outside the Trial
    directory, or a run given twice."""
    if by not in ("run", "task"):
        raise ValueError(f"by: 'run' or 'task', not {by!r}")
    if k is not None and (isinstance(k, bool) or not isinstance(k, int) or k < 1):
        raise ValueError(f"k: at least 1 (an int), not {k!r}")
    if isinstance(threshold, bool) or not isinstance(threshold, int | float) \
            or not math.isfinite(threshold):
        raise ValueError(f"threshold: a finite number, not {threshold!r}")
    sources = [answer] if isinstance(answer, str) else list(answer)
    if not sources:
        raise ValueError("answer: at least one source")
    for source in sources:
        rel, sep, key = source.partition(":") if isinstance(source, str) else ("", "", "")
        path = Path(rel)
        if not rel or path.is_absolute() or ".." in path.parts or not path.parts or (
                sep and not all(key.split("."))):
            raise ValueError(f"answer source {source!r}: a path inside the Trial directory, "
                             "then :KEY for a JSON field (a.b for a nested one)")
    loaded = [x if isinstance(x, RunResult) else load(x) for x in runs]
    roots = Counter(r.root.resolve() for r in loaded)
    if twice := sorted(str(p) for p, n in roots.items() if n > 1):
        raise ValueError(f"a run given twice: {', '.join(twice)}")
    observed: dict[tuple, set[str]] = {}  # each (repo, revision): the tasks its Trials name
    for r in loaded:
        observed.setdefault(_source(r), set()).update(
            t.task for a in r.agents for t in a.trials if t.task)
    pools: dict[tuple, list[tuple[int, RunResult, Vote | None]]] = {}  # None: a run, no agents
    for i, r in enumerate(loaded):
        if not r.agents:  # still a run that should have voted
            task = _task(r, None, observed)
            pools.setdefault((i, task) if by == "run" else (task,), []).append((i, r, None))
        for a in r.agents:
            last = a.trials[-1] if a.trials else None
            done = a.outcome.completed and a.reward is not None
            vote = Vote(run=r.attempt_id, agent=a.name, trial=last.name if last else None,
                        outcome=a.outcome, reward=a.reward,
                        correct=a.reward >= threshold if done else None,
                        answer=_answer(r.root, r.root / last.result_path.parent, sources)
                        if last else None)
            task = _task(r, a, observed)
            pools.setdefault((i, task) if by == "run" else (task,), []).append((i, r, vote))
    out = []
    for key, pool in pools.items():
        votes = [v for _, _, v in pool if v is not None]
        voting = list({i: r for i, r, _ in pool}.values())  # each run once, in order
        score, groups = _tally(v for v in votes if v.correct is not None)
        reasons = [f"{r.attempt_id}: {'; '.join(p)}" for r in voting if (p := _problems(r))]
        # a run whose spec didn't load has no task source to compare (and is unscored already)
        if len({_source(r) for r in voting if r.task.get("repo") or not _problems(r)}) > 1:
            reasons.append("the runs differ in task repo, dataset or revision")
        if missing := sum(not v.outcome.completed for v in votes):
            reasons.append(f"{missing} of {len(votes)} voters did not complete")
        if unrewarded := sum(v.outcome.completed and v.reward is None for v in votes):
            reasons.append(f"{unrewarded} of {len(votes)} voters completed without a scalar "
                           "reward (no rewards['reward'])")
        if blank := sum(bool(v.correct) and not _text(v.answer) for v in votes):
            reasons.append(f"{blank} of {len(votes)} voters are correct but have no answer: "
                           "check the answer sources (--answer)")
        if k is not None and len(votes) != k:
            reasons.append(f"{len(votes)} voters, {'fewer' if len(votes) < k else 'more'} "
                           f"than k={k}")
        out.append(MajorityVote(
            task=key[-1], runs=[r.attempt_id for r in voting], k=len(votes),
            score=None if reasons else score,
            accuracy=None if reasons else sum(bool(v.correct) for v in votes) / len(votes),
            reason="; ".join(reasons) or None,
            outcome=next((o for o in _ORDER[1:] if any(r.outcome is o for r in voting)),
                         Outcome.COMPLETED),
            groups=groups, votes=votes,
            output_tokens=(usage.output if not any(_missing_agents(r) for r in voting)
                           and (usage := accounting.add([
                r.agent(v.agent).tokens if v is not None else None for _, r, v in pool])) else None)))
    scored = [v for v in out if v.score is not None]
    k_counts = dict(sorted(Counter(v.k for v in scored).items(), reverse=True))
    return MajoritySummary(
        by=by, answer=sources, threshold=threshold,
        k=k if k is not None else next(iter(k_counts)) if len(k_counts) == 1 else None,
        k_counts=k_counts, scored=len(scored), unscored=len(out) - len(scored),
        maj_at_k=sum(v.score for v in scored) / len(scored) if scored else None,
        accuracy=sum(v.accuracy for v in scored) / len(scored) if scored else None,
        votes=out)


def _source(r: RunResult) -> tuple:
    """The task source a run ran: runs of one task name are comparable only with the same."""
    return r.task.get("repo"), r.task.get("dataset"), r.task.get("revision")


def _problems(r: RunResult) -> list[str]:
    """The run's own problems: its `run_reasons`. A RunResult saved before it had them, or
    built by hand, says them in its other fields: its reasons not about one agent, missing
    planned agents, no agents, or a run that is not completed though every agent is."""
    if r.run_reasons:
        return r.run_reasons
    found = [why for why in r.reasons if not any(why.startswith(f"{a.name}: ") for a in r.agents)]
    planned = f"{len(r.agents)} of the {r.planned_agents} planned agents found"
    if r.planned_agents is not None and len(r.agents) < r.planned_agents and planned not in found:
        found.append(planned)
    if not r.agents and "no agents" not in found:
        found.append("no agents")
    if not found and not r.outcome.completed and all(a.outcome.completed for a in r.agents):
        found.append(f"the run is {r.outcome.value}")
    return found


def _task(r: RunResult, a: AgentResult | None, observed: dict[tuple, set[str]]) -> str:
    """The Harbor task an agent ran: its latest Trial that names one. Without one (a seed that
    failed before Harbor wrote its result.json), what its selector matches: its run's one task,
    else the one task the given runs of its task source name that its selector matches. Else
    its selector, else the run's id: a vote of its own, which it does not complete. A run with
    no selector (a spec that didn't load) still has its one task."""
    if a is not None and (task := next((t.task for t in reversed(a.trials) if t.task), None)):
        return task
    selector = r.task.get("selector")
    if isinstance(selector, list) and len(selector) > 1:  # one task per agent, in naming:
        m = _AGENT_N.fullmatch(a.name) if a is not None else None  # consecutive-id order
        n = int(m[1]) if m else 0
        selector = selector[n - 1] if 1 <= n <= len(selector) else None
    else:  # every agent of the run ran the same task: one a Trial names is theirs
        mine = {t.task for b in r.agents for t in b.trials if t.task}
        if len(mine) == 1:
            return next(iter(mine))
        selector = selector[0] if isinstance(selector, list) else selector
    if not isinstance(selector, str) or not selector:
        return r.run_id
    # Harbor's task_name may carry a dataset prefix (aops-math/math-...) the selector does not
    matches = [t for t in sorted(observed.get(_source(r), ()))
               if fnmatchcase(t, selector) or fnmatchcase(t.rpartition("/")[2], selector)]
    return matches[0] if len(matches) == 1 else selector


def _answer(root: Path, trial: Path, sources: list[str]) -> str | None:
    """The first source present: a file's text, or a JSON file's field (a non-string as JSON).
    Only a regular file inside the Trial directory, once links are resolved, is read: an agent
    may leave a link to any file on the host in its artifacts."""
    try:
        base, top = trial.resolve(strict=True), root.resolve(strict=True)
        if base == top or not base.is_relative_to(top):  # the Trial directory, not the run's
            return None
    except (OSError, RuntimeError):  # missing, or a link loop
        return None
    for source in sources:
        rel, json_field, key = source.partition(":")
        try:
            path = (base / rel).resolve(strict=True)
        except (OSError, RuntimeError):
            continue
        if not path.is_relative_to(base) or not path.is_file():  # a link out, a folder, a FIFO
            continue
        if not json_field:
            try:
                return path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
        value = _read(path)
        for part in key.split("."):
            value = value.get(part) if isinstance(value, dict) else None
        if value is not None:
            return value if isinstance(value, str) else json.dumps(value)
    return None


def _text(answer: str | None) -> str:
    """An answer as it is grouped: its text with whitespace removed."""
    return "".join((answer or "").split())


def _tally(votes) -> tuple[float, dict[str, int]]:
    """The vote's score and groups (MajorityVote). Every correct voter counts in CORRECT; a wrong
    answer whose text is CORRECT's is grouped apart, as WRONG_CORRECT."""
    groups: dict[str, int] = {}
    for v in votes:
        if v.correct:
            key = CORRECT
        elif text := _text(v.answer):
            key = WRONG_CORRECT if text == CORRECT else text
        else:
            continue
        groups[key] = groups.get(key, 0) + 1
    if CORRECT not in groups:
        return 0.0, groups
    top = max(groups.values())
    tied = [g for g, n in groups.items() if n == top]
    return (1 / len(tied) if groups[CORRECT] == top else 0.0), groups
