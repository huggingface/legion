"""Run a pinned Harbor experiment matrix on Slurm, with a receipt for each attempt."""

from __future__ import annotations

import fcntl
import getpass
import hashlib
import itertools
import json
import math
import os
import random
import re
import secrets
import shutil
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from threading import Event
from typing import Any, Literal

import httpx
import httpx2
import yaml
from huggingface_hub.errors import HfHubHTTPError
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, ValidationError, field_validator

from legion import ops, results, rundir
from legion.buckets import bucket_url
from legion.client import Client, ClientError
from legion.controller.slurm import PREEMPT_EXIT, RUNNING, SCHEDULING
from legion.harbor.results import safe_error, write_json
from legion.harbor.spec import Duration, Spec, substitute
from legion.hub_retry import (
    HubCooldown,
    HubStopped,
    _chain,
    retry_at,
    retry_delay,
    server_delay,
    transient,
)
from legion.models import (
    DRAIN_HEADROOM_S,
    INFRA_STOP_REASONS,
    Inference,
    SwarmSpec,
    load_spec_yaml,
)
from legion.profiles import is_sensitive_env_key, is_yaml, overlay, profile_path, yaml_profile
from legion.redact import MIN_SECRET, safe_file
from legion.secrets_file import SecretsFileError, read_file
from legion.specrender import read_env_file

_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}")
_POLL = 5.0
_ACCOUNTING_TIMEOUT = 60.0
_DRAIN_TIMEOUT = 15 * 60.0
_CONTROLLER_LOST_GRACE = 60.0  # s to wait when a running controller stops answering while its job is still listed
_PREP_TIMEOUT = 300.0
_PREP_FAILURES = 4
_CHECKPOINT_ATTEMPTS = 3
_CHECKPOINT_BUDGET = 240.0
_TEARDOWN_TIMEOUT = 60.0  # s to confirm cancelled attempt jobs leave squeue before settling
_OPEN = {"preparing", "launching", "running", "draining"}


class SelectorConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    size: int = Field(default=4, strict=True, ge=1)
    draws: int = Field(default=4, strict=True, ge=1)
    seed: int = Field(default=0, strict=True)
    artifact: list[str] = Field(default_factory=list)
    solo: list[str] | None = None
    team: list[str] | None = None
    cache: str = "selector-cache.jsonl"
    model: str | None = None
    inference: Inference | None = None

    @field_validator('model')
    @classmethod
    def _model(cls, value):
        if value is not None and not value.strip():
            raise ValueError('selector model must be non-empty')
        return value

    @field_validator('artifact', 'solo', 'team')
    @classmethod
    def _paths_and_labels(cls, value):
        if value is not None and any(not item.strip() for item in value):
            raise ValueError('selector paths and labels must be non-empty')
        return value

    @field_validator('cache')
    @classmethod
    def _cache(cls, value):
        path = Path(value)
        if not value.strip() or not path.parts or path.is_absolute() or '..' in path.parts:
            raise ValueError('selector cache must be a relative file path')
        return value


class SweepConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    spec: str = "spec.yaml"
    selector: SelectorConfig | None = None
    overrides: dict[str, Any] = Field(default_factory=dict)
    matrix: dict[str, dict[str, dict[str, Any]]] = Field(min_length=1)
    max_runs: int = Field(default=1, strict=True, ge=1)
    max_agents: int | None = Field(default=None, strict=True, ge=1)
    infrastructure_retries: int = Field(default=0, strict=True, ge=0)
    run_timeout: Duration = 3600
    stuck_timeout: Duration = 900  # s after all loops stop before ending a run with stuck working agents


@dataclass(frozen=True)
class Cell:
    key: str
    labels: dict[str, str]
    raw: dict
    spec: Spec
    fingerprint: str
    dependencies: dict[Path, Path]
    dependency_hash: str

    @property
    def agents(self) -> int:
        return sum(role.count for role in self.spec.roles().values())

    def describe(self) -> dict:
        return {"cell": self.key, "axes": self.labels, "fingerprint": self.fingerprint,
                "agents": self.agents, "model": self.spec.model, "revision": self.spec.task.revision,
                "selector": self.spec.task.selector}


@dataclass(frozen=True)
class Plan:
    config: SweepConfig
    source: Path
    cells: list[Cell]
    fingerprint: str
    source_hash: str
    credentials: tuple[str, ...] = field(repr=False)
    overrides: dict[str, Any] = field(default_factory=dict, repr=False)
    token_evidence: Path | None = None


def _selector_cells(config: SelectorConfig, cells: list[Cell]) -> tuple[list[Cell], list[Cell]]:
    """Validate selector filters and inference against the complete offline plan."""
    known = {cell.key for cell in cells} | {value for cell in cells for value in cell.labels.values()}
    for labels in (config.solo, config.team):
        if labels and (missing := set(labels) - known):
            raise ValueError(f'selector: unknown cell or matrix labels: {sorted(missing)}')
    def select_cells(labels, default):
        return [cell for cell in cells if (cell.agents == default if labels is None else
                cell.key in labels or any(value in labels for value in cell.labels.values()))]
    solo = select_cells(config.solo, 1)
    team = ([cell for cell in cells if cell.agents > 1] if config.team is None else
            select_cells(config.team, 0))
    if not solo:
        raise ValueError('selector: no solo cells matched')
    if any(cell.agents != 1 or len(cell.spec.roles()) != 1 for cell in solo):
        raise ValueError('selector: solo cells must each contain one agent and role')
    first = solo[0].spec
    role = next(iter(first.roles().values()))
    model = config.model or role.model or first.model
    inference = config.inference or role.inference or first.inference
    for cell in solo[1:]:
        other = next(iter(cell.spec.roles().values()))
        if ((config.model is None and (other.model or cell.spec.model) != model) or
                (config.inference is None and (other.inference or cell.spec.inference) != inference)):
            raise ValueError('selector: solo cells disagree on model/inference; set selector overrides')
    if inference.hf_jobs is not None and inference.urls is not None:
        raise ValueError('selector.inference cannot set both hf_jobs and urls')
    if inference.api_format not in ('openai_chat_completions', 'vllm_chat_completions'):
        raise ValueError(f'selector does not support api_format {inference.api_format}')
    return solo, team


def _digest(data: Any) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()




def _yaml(path: Path) -> dict:
    try:
        data = load_spec_yaml(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: invalid YAML") from exc
    if not isinstance(data, dict):
        raise TypeError(f"{path}: expected a YAML mapping")
    return data


def _tree_hash(root: Path) -> str:
    """Hash the staged paths and contents, including links that packaging can reject."""
    return _digest({
        str(path.relative_to(root)): (
            ["link", os.readlink(path)] if path.is_symlink()
            else ["file", path.stat().st_mode & 0o111, hashlib.sha256(path.read_bytes()).hexdigest()]
        )
        for path in root.rglob("*")
        if "__pycache__" not in path.parts and (path.is_symlink() or path.is_file())
    })


def _bind_dependencies(raw: dict, spec: Spec, source: Path, secrets_file: Path | None
                       ) -> dict[Path, Path]:
    """Keep spec dependencies relative to the staged run, including absolute inputs."""
    outside: dict[Path, Path] = {}

    def bind(mapping: dict, name: str, original: str | Path | None) -> None:
        if original is None:
            return
        path = source / Path(original).expanduser()
        target = path.resolve()
        if secrets_file is not None and target.is_file() and target.samefile(secrets_file):
            raise ValueError("a sweep spec input points to its secrets file")
        if path.is_relative_to(source) and ".." not in path.parts:
            relative = path.relative_to(source)
        else:
            relative = Path(".sweep-inputs") / _digest(str(target)) / target.name
            outside[relative] = target
        mapping[name] = relative.as_posix()

    for name in ("tools_dir", "resources_dir"):
        bind(raw, name, getattr(spec, name))
    bind(raw, "team_file", spec.team_file)
    loops = [(raw, spec.loop)]
    for name, role in (spec.agents.roles or {}).items():
        data = raw["agents"]["roles"][name]
        bind(data, "role_file", role.role_file)
        loops.append((data, role.loop))
    for data, loop in loops:
        if loop is not None:
            bind(data["loop"], "prompt_file", loop.prompt_file)
            if loop.final is not None:
                bind(data["loop"]["final"], "prompt_file", loop.final.prompt_file)
    return outside


def _copy_dependencies(dependencies: dict[Path, Path], root: Path,
                       secrets_file: Path | None) -> None:
    for relative, source in dependencies.items():
        dst = root / relative
        if source.is_dir():
            rundir.copy_experiment_tree(source, dst, exclude=secrets_file, symlinks=True)
        elif source.is_file():
            if secrets_file is not None and source.samefile(secrets_file):
                raise ValueError("a sweep spec input points to its secrets file")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dst)


def _sweep_error(exc: BaseException, credentials: tuple[str, ...]) -> str:
    if not isinstance(exc, ValidationError):
        return safe_error(exc, credentials)
    # Pydantic's display trims input values. Render only validation locations and
    # messages, so the redactor never has to recognize a partial input credential.
    details = "\n".join(
        f"{'.'.join(map(str, item['loc'])) or 'spec'}: {item['msg']}"
        for item in exc.errors(include_input=False, include_context=False, include_url=False)
    )
    return safe_error(ValueError(details), credentials)


def _team_token_budgets(path: Path) -> tuple[Path, dict[str, tuple[str, Any]]]:
    """One team arm's task-level output totals from an export."""
    # Only token-matched plans need the export reader.
    from legion import evidence

    if path.is_dir():
        candidates = (path / "summary.json", path / "index.jsonl")
        source = next((file for file in candidates if file.is_file()), None)
    else:
        source = path if path.name in ("summary.json", "index.jsonl") and path.is_file() else None
    if source is None:
        raise ValueError(f"--match-tokens {path}: expected an export with summary.json or index.jsonl")
    if source.name == "index.jsonl":
        doc = evidence.summarize(evidence.load_paths([source]), draws=1)
    else:
        doc = json.loads(source.read_text())
    items = doc.get("per_task") if isinstance(doc, dict) else None
    arms = doc.get("arms", {}) if isinstance(doc, dict) else {}
    if not isinstance(items, list) or not isinstance(arms, dict) or any(
            not isinstance(row, dict) or not isinstance(row.get("arms"), dict) for row in items):
        raise ValueError(f"--match-tokens {source}: invalid task-level export summary")
    names = set(arms) | {name for row in items for name in row["arms"]}
    teams = set()
    for name in names:
        metadata = arms.get(name)
        kind = metadata.get("kind") if isinstance(metadata, dict) else None
        if kind == "team" or (kind in (None, name) and re.fullmatch(r"team(?:@\d+)?", name, re.IGNORECASE)):
            teams.add(name)
    if len(teams) != 1:
        raise ValueError(f"--match-tokens {source}: expected a single unambiguous team arm")
    team = next(iter(teams))
    budgets = {}
    for row in items:
        if team not in row["arms"]:
            continue
        task, metrics = row.get("task"), row["arms"][team]
        if not isinstance(task, str) or not task.rsplit("/", 1)[-1] or not isinstance(metrics, dict):
            raise ValueError(f"--match-tokens {source}: invalid task or team metrics")
        leaf = task.rsplit("/", 1)[-1]
        if leaf in budgets:
            raise ValueError(f"--match-tokens {source}: ambiguous task {leaf!r} ({budgets[leaf][0]!r}, {task!r})")
        budgets[leaf] = task, metrics.get("output_tokens")
    return source, budgets


def _match_cell_tokens(raw: dict, rendered: dict, budgets: dict[str, tuple[str, Any]]) -> None:
    task_spec = rendered.get("task")
    task = task_spec.get("selector") if isinstance(task_spec, dict) else None
    if not isinstance(task, str) or not task:
        raise ValueError("--match-tokens requires a single task.selector per sweep cell")
    match = budgets.get(task.rsplit("/", 1)[-1])
    if match is None or ("/" in task and task != match[0]):
        raise ValueError(f"--match-tokens: task {task!r} is missing from the team export")
    count = match[1]
    if type(count) not in (int, float) or not math.isfinite(count) or count <= 0:
        raise ValueError(f"--match-tokens: task {task!r} requires positive output_tokens")
    agents = rendered.get("agents")
    roles = agents.get("roles") if isinstance(agents, dict) else None
    role_loops = ([name for name, role in roles.items() if isinstance(role, dict) and role.get("loop") is not None]
                  if isinstance(roles, dict) else [])
    loop = roles[role_loops[0]]["loop"] if len(role_loops) == 1 else rendered.get("loop")
    if not isinstance(loop, dict) or not isinstance(loop.get("while"), dict):
        raise ValueError(f"--match-tokens: task {task!r} requires loop.while")  # noqa: TRY004
    final_spec = loop.get("final")
    final = final_spec.get("agent_output_tokens") if isinstance(final_spec, dict) else None
    if final is not None and (type(final) is not int or final < 1):
        raise ValueError(f"--match-tokens: task {task!r} has invalid loop.final.agent_output_tokens")
    target = raw["agents"]["roles"][role_loops[0]] if len(role_loops) == 1 else raw
    target["loop"]["while"]["agent_output_tokens"] = max(1, round(count) - (final or 0))


def make_plan(path: Path, *, profile: str | Path | None = None, secrets_file: Path | None = None,
              overrides: dict[str, Any] | None = None, match_tokens: Path | None = None) -> Plan:
    """Expand and validate a matrix without contacting a controller, Hub or scheduler."""
    profile = profile_path(profile)
    env = dict(os.environ)
    if profile is not None and not is_yaml(profile):
        env.update(read_env_file(profile))
    credentials = tuple(value for key, value in env.items()
                        if is_sensitive_env_key(key) and len(value) >= MIN_SECRET)
    if secrets_file is not None:
        try:
            file_values = read_file(secrets_file)
        except SecretsFileError as exc:
            raise ValueError(str(exc)) from None
        credentials += tuple(file_values.values())
        env.update(file_values)
    try:
        return _plan(path, profile, secrets_file, env, credentials, overrides or {}, match_tokens)
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError(_sweep_error(exc, credentials)) from None


def _plan(path: Path, profile: Path | None, secrets_file: Path | None,
          env: dict[str, str], credentials: tuple[str, ...], overrides: dict[str, Any],
          match_tokens: Path | None = None) -> Plan:
    if "name" in overrides:
        raise ValueError("--name: sweep assigns a unique name to each attempt")
    config_data = _yaml(path)
    if config_data.get('selector') is not None:
        config_data['selector'] = substitute(config_data['selector'], env)
    matrix = config_data.get('matrix')
    if isinstance(matrix, dict):
        # A shared axis file lets single-mode sweeps use the same pinned task list.
        config_data['matrix'] = {axis: _yaml(path.parent / choices) if isinstance(choices, str)
                                 else choices for axis, choices in matrix.items()}
    config = SweepConfig.model_validate(config_data)
    if config.selector:
        cache = Path(config.selector.cache)
        if cache.is_absolute() or not cache.parts or '..' in cache.parts or not config.selector.cache.strip():
            raise ValueError('selector.cache must be a relative file path inside the sweep root')
    source = (path.parent / config.spec).resolve()
    token_evidence, budgets = None, None
    if match_tokens is not None:
        match_tokens = match_tokens.expanduser().resolve()
        evidence_file, budgets = _team_token_budgets(match_tokens)
        token_evidence = evidence_file if match_tokens == source.parent else match_tokens
    excluded = tuple(p for p in (secrets_file, token_evidence) if p is not None)
    base = _yaml(source)
    base = overlay(base, config.overrides, delete_none=True)
    if is_yaml(profile):
        base = overlay(base, yaml_profile(profile, Spec))
    with tempfile.TemporaryDirectory() as temporary:
        stage = Path(temporary) / "experiment"
        rundir.copy_experiment(source.parent, stage, rundir.InitReport(),
                               need=source.name, exclude=excluded)
        source_hash = _tree_hash(stage)
    axes = sorted(config.matrix)
    for axis in axes:
        choices = config.matrix[axis]
        if not choices or any(not _LABEL.fullmatch(label) for label in (axis, *choices)):
            raise ValueError(f"matrix axis {axis!r} needs choices with simple labels")
    cells = []
    hashes: dict[tuple, str] = {}
    for values in itertools.product(*(sorted(config.matrix[axis]) for axis in axes)):
        labels = dict(zip(axes, values, strict=True))
        key = _digest(labels)[:12]
        raw = base
        for axis, label in labels.items():
            raw = overlay(raw, config.matrix[axis][label], delete_none=True)
        raw = overlay(raw, overrides, delete_none=True)
        # The actual attempt gets its own name, independent of any name in the base spec.
        raw = deepcopy({**raw, "name": f"sweep-{key}"})
        if budgets is not None:
            _match_cell_tokens(raw, substitute(raw, env), budgets)
        spec = Spec.model_validate(substitute(raw, env))
        dependencies = _bind_dependencies(raw, spec, source.parent, secrets_file)
        spec = Spec.model_validate(substitute(raw, env))
        if dependencies:
            paths = tuple(sorted(dependencies.items()))
            if paths not in hashes:
                with tempfile.TemporaryDirectory() as temporary:
                    _copy_dependencies(dependencies, Path(temporary), secrets_file)
                    hashes[paths] = _tree_hash(Path(temporary))
            dependency_hash = hashes[paths]
        else:
            dependency_hash = _digest({})
        roles = spec.roles()
        if budgets is not None and (len(roles) != 1 or next(iter(roles.values())).count != 1):
            raise ValueError(f"--match-tokens {labels}: each sweep cell must have one agent")
        if (spec.compute.kind != "slurm" or spec.spawn
                or any(role.ramp is not None or role.count == 0 for role in roles.values())):
            raise ValueError(f"{labels}: sweeps need a fixed-team Slurm spec")
        models = [spec.inference, *(role.inference for role in roles.values())]
        if any(inference and inference.hf_jobs for inference in models) and config.selector is None:
            raise ValueError(f"{labels}: provide existing inference endpoints for a sweep")
        if spec.type_loops().keys() != roles.keys() or not re.fullmatch(r"[0-9a-f]{40}", spec.task.revision):
            raise ValueError(f"{labels}: configure a loop and pin task.revision to a commit SHA")
        fingerprint = _digest([labels, spec.model_dump(mode="json"), source_hash, dependency_hash])
        cell = Cell(key, labels, raw, spec, fingerprint, dependencies, dependency_hash)
        if cell.agents < 1 or (config.max_agents is not None and cell.agents > config.max_agents):
            raise ValueError(f"{labels}: {cell.agents} agents do not fit the sweep's capacity")
        cells.append(cell)
    if len({cell.key for cell in cells}) != len(cells):
        raise ValueError("matrix cell keys collide")
    if config.selector:
        _selector_cells(config.selector, cells)
    fingerprint_config = config.model_dump()
    if config.selector is None:
        fingerprint_config.pop('selector')  # Existing sweeps retain their resume fingerprint.
    fingerprint = _digest([fingerprint_config, [c.fingerprint for c in cells],
                           hashlib.sha256(profile.read_bytes()).hexdigest() if profile else None])
    return Plan(config, source, cells, fingerprint, source_hash, credentials, deepcopy(overrides), token_evidence)


class SlurmExit(BaseModel):
    state: str
    exit_code: str

    @property
    def status(self) -> str:
        return self.state.split()[0].rstrip("+") if self.state else ""

    @property
    def completed(self) -> bool:
        return self.status == "COMPLETED" and self.exit_code == "0:0"


class WorkerAllocation(SlurmExit):
    job_id: str
    ended_at: str | None = None
    batch: list[SlurmExit] = Field(default_factory=list)

    def clean_cancellation(self, *, terminated_by_controller: bool = False) -> bool:
        return (self.status == "CANCELLED" and re.fullmatch(r"0:\d+", self.exit_code) is not None
                and len(self.batch) <= 1
                and all(step.completed or (step.status == "CANCELLED" and re.fullmatch(r"0:\d+", step.exit_code))
                        or (step.status == "FAILED" and (re.fullmatch(r"0:[1-9]\d*", step.exit_code)
                            or (terminated_by_controller and step.exit_code == f"{PREEMPT_EXIT}:0")))
                        for step in self.batch))


class Attempt(BaseModel):
    phase: Literal["preparing", "launching", "running", "draining",
                   "completed", "infrastructure_failure", "setup_failed"] = "preparing"
    started: float = Field(default_factory=time.time)
    workers: dict[str, str] = Field(default_factory=dict)
    agents: list[str] = Field(default_factory=list)
    placements: dict[str, list[str]] = Field(default_factory=dict)
    worker_accounting: dict[str, list[WorkerAllocation]] = Field(default_factory=dict)
    cleanup_started_at: float | None = None
    failure: str | None = None
    failure_detail: str | None = None
    failure_job_id: str | None = None
    failure_at: float | None = None
    selector_recorded: bool = Field(default=False, validation_alias=AliasChoices(
        "selector_recorded", "selection_recorded"))
    cancelled_peers: list[str] = Field(default_factory=list)
    note: str | None = None
    input_hash: str | None = None
    retry_at: float | None = None  # persisted so a driver restart honors Retry-After
    preparation_deadline: float | None = None
    preparation_failures: int = 0
    # the attempt's identity as legion.results reads it: the cell's run and this attempt's N
    run_id: str | None = None
    attempt: int | None = None
    stuck_ended: bool = False  # ended by stuck_timeout after every loop stopped (scoreable if verified)
    success: dict[str, str] | None = None  # the controller's accepted agent and Trial ID
    drained: bool = False  # worker release and drain completed
    checkpoint_files: int | None = None
    checkpoint_attempts: int = 0
    checkpoint_deadline: float | None = None
    checkpoint_retry_at: float | None = None
    checkpoint_blocked: bool = False
    selector_server_held: bool = False  # the controller must remain live until selection
    selector_server_jobs: list[str] = Field(default_factory=list)
    selector_servers_cancelled: list[str] = Field(default_factory=list)


    @property
    def checkpoint_pending(self) -> bool:
        return self.checkpoint_files is None and (
            self.checkpoint_deadline is not None or self.checkpoint_attempts > 0 or self.checkpoint_blocked
        )


class _TransientProviderSetup(ValueError):
    """The only failed init check was an exhausted transient provider probe."""


class _Paused(Exception):
    """The attempt's ownership or state needs to be reconciled before any new work."""


class _ControllerLost(Exception):
    """The attempt's controller died or stayed unreachable (infrastructure failure for this attempt)."""


class _HubSetupTransient(Exception):
    """A Hub failure before a new controller can have been submitted."""


def _load(run: Path) -> Attempt:
    return Attempt.model_validate_json((run / "attempt.json").read_text())


def _save(run: Path, attempt: Attempt) -> None:
    write_json(run / "attempt.json", attempt.model_dump())


def _check_stop(stop: Event, delay: float = 0) -> None:
    if stop.wait(delay):
        raise _Paused("driver stopped; resume this sweep to continue watching the attempt")


def _prepare(plan: Plan, cell: Cell, run: Path, profile: Path | None, secrets_file: Path | None,
             cache: rundir.InitCache) -> str:
    target = run / rundir.EXPERIMENT
    with tempfile.TemporaryDirectory(dir=run) as temporary:
        stage = Path(temporary) / rundir.EXPERIMENT
        rundir.copy_experiment(plan.source.parent, stage, rundir.InitReport(),
                               need=plan.source.name,
                               exclude=tuple(p for p in (secrets_file, plan.token_evidence) if p is not None))
        if _tree_hash(stage) != plan.source_hash:
            raise ValueError("experiment files changed since the sweep was planned")
        staged_deps = Path(temporary) / "dependencies"
        _copy_dependencies(cell.dependencies, staged_deps, secrets_file)
        if _tree_hash(staged_deps) != cell.dependency_hash:
            raise ValueError("external experiment files changed since the sweep was planned")
        if staged_deps.is_dir():
            shutil.copytree(staged_deps, stage, symlinks=True, dirs_exist_ok=True)
        (stage / "spec.yaml").write_text(yaml.safe_dump({**cell.raw, "name": run.name}, sort_keys=False))
        input_hash = _tree_hash(stage)
        if target.exists():
            if _tree_hash(target) != input_hash:
                raise ValueError("the staged experiment files changed since preparation")
        else:
            stage.rename(target)
    report = rundir.init(run, profile=None if is_yaml(profile) else profile, secrets_file=secrets_file, cache=cache)
    if failed := [c for c in report.checks if c.ok is False]:
        kind = ValueError
        if (len(failed) == 1 and failed[0].name == "providers" and failed[0].failures
                and all(cause.transient for cause in failed[0].failures)):
            kind = _TransientProviderSetup
        details = [line for check in failed if check.name == "providers" for line in check.lines]
        raise kind("legion init failed: " + ", ".join(c.name for c in failed)
                   + (" (" + " | ".join(details) + ")" if details else ""))
    _keep_exported(plan, cell, run, secrets_file)
    api = _client(run)
    spec = ops.read_spec(str(target / "spec.yaml"), api.env_files, task_cache=cache)
    ops.prepare_bucket(spec, ops.environment(api, api.env_files), cache=cache)
    return input_hash


def _keep_exported(plan: Plan, cell: Cell, run: Path, secrets_file: Path | None) -> None:
    """The spec's ${VAR}s this shell filled (`export VLLM_URL=...`) go to the attempt's run.env,
    so it reads the same offline (legion.results). Never a secret from the shell: not one the
    spec names (a key, a token, a world token), one with a secret-looking name or a value from
    the secrets file. cluster.env's and the secrets file's names keep their values (later wins);
    a value with a line break or a single quote is left out."""
    # deferred, as in rundir: the name pattern lives with the controller
    from legion.controller.localrun import SECRET_NAME

    cluster = run / rundir.CLUSTER_ENV
    # the plan's order: the shell, then the profile, then the secrets file
    later = {**(read_env_file(cluster) if cluster.is_file() else {}),
             **(read_file(secrets_file) if secrets_file is not None else {})}
    # as written, and as resolved (a templated name: `api_key_env: ${KEY_VAR:-MY_KEY}`). The
    # per-run tokens match SECRET_NAME; a Harbor spec's world is a resource (its token_env here)
    secret = {n for data in (cell.raw, cell.spec.model_dump(mode="json"))
              for n, _ in rundir.secret_names(data)}
    exported = {
        name: value for name in rundir.spec_keys(cell.raw)
        if (value := os.environ.get(name)) and name not in later and name not in secret
        and not SECRET_NAME.search(name) and value not in plan.credentials
        # a value run.env cannot hold as written (rundir._quote, read line by line): the jobs
        # source it with bash
        and "'" not in value and value.splitlines() == [value]}
    if exported:
        rundir.write_run_env(run / rundir.RUN_ENV, cell.raw, str(plan.source.parent), {},
                             rundir.InitReport(), exported)
    # Sweep attempts fail over via infrastructure_retries, never via Slurm controller requeue,
    # and the sweep releases each attempt itself: its controller's own release on idle is off
    # (docs/live.md; run.env is sourced last, so a profile cannot turn it back on)
    run_env = run / rundir.RUN_ENV
    have = read_env_file(run_env)
    if add := [line for k, line, profile in (("CTL_NO_REQUEUE", "CTL_NO_REQUEUE=1\n", later),
                                             ("LEGION_END_CHECK_S", "LEGION_END_CHECK_S=0\n", {}))
               if k not in profile and k not in have]:
        with run_env.open("a", encoding="utf-8") as handle:
            handle.writelines(add)
        run_env.chmod(0o600)


def _jobs_active(names: list[str]) -> bool:
    return bool(names and ops._state(",".join(names)))


def _control_jobs(run: Path) -> list[str]:
    return [ops._job_name(role, run) for role in ("controller", "world")]


def _attempt_worker_names(run: Path, attempt: Attempt) -> list[str]:
    records = run / "results" / run.name / results.WORKERS
    names = {path.name for path in records.iterdir() if path.is_dir()} if records.is_dir() else set()
    return sorted(names | attempt.workers.keys() | results._slurm_launches(run).keys()
                  | attempt.worker_accounting.keys())


def _teardown_attempt_jobs(
    run: Path, attempt: Attempt, stop: Event | None = None, *, timeout: float | None = None
) -> None:
    """Cancel every active Slurm job belonging to this attempt and confirm they have exited.
    Raises `ops.SpecError` if cancellation fails or `_Paused` if jobs remain active past
    `timeout`, so callers never settle an attempt (or launch a retry) while old jobs still run."""
    limit = _TEARDOWN_TIMEOUT if timeout is None else timeout
    if attempt.selector_server_held:
        _stop_managed_direct(run, attempt)
    for name in [*_control_jobs(run), *_attempt_worker_names(run, attempt)]:
        if _jobs_active([name]):
            ops._scancel(name)
    deadline = time.monotonic() + limit
    while True:
        names = [*_control_jobs(run), *_attempt_worker_names(run, attempt)]
        if not _jobs_active(names):
            return
        if time.monotonic() >= deadline:
            raise _Paused("attempt jobs have not finished cancelling; verify Slurm before retrying")
        if stop is not None:
            _check_stop(stop, _POLL)
        else:
            time.sleep(_POLL)


def _already_drained(run: Path, attempt: Attempt) -> bool:
    """True when `ops.down()` already shut down this attempt's controller cleanly."""
    if attempt.failure == "controller_lost":
        return False
    if attempt.checkpoint_pending:
        return False
    return attempt.drained or (
        not _jobs_active(_control_jobs(run))
        and not (run / "hosts" / "controller.host").is_file()
    )


def _client(run: Path) -> Client:
    # Sweep attempts always talk to their own controller and its generated token.
    env = {k: v for k, v in os.environ.items() if k not in {"LEGION_CURRENT", "LEGION_AGENT_TOKEN"}}
    return Client.for_run(str(run), env=env, need_host=False)


def _status(api: Client, run: Path) -> dict | None:
    if not api.answers():
        return None
    try:
        return api.swarm(run.name)["status"]
    except ClientError as exc:
        if exc.status != 404:
            raise
        return None


def _probe_status(api: Client, run: Path) -> dict | None:
    """Like `_status`, treating a transport-level connection error (`status is None`) as unreachable."""
    try:
        return _status(api, run)
    except ClientError as exc:
        if exc.status is None:
            return None
        raise


def _wait_controller_status(api: Client, run: Path, stop: Event, grace: float = _CONTROLLER_LOST_GRACE) -> dict | None:
    """Probe the controller; if unreachable while its Slurm job is still active, retry up to `grace` s."""
    status = _probe_status(api, run)
    if status is not None:
        return status
    controller = _control_jobs(run)[0]
    deadline = time.monotonic() + grace
    while _jobs_active([controller]) and time.monotonic() < deadline:
        _check_stop(stop, min(_POLL, max(0.0, deadline - time.monotonic())))
        status = _probe_status(_client(run), run)
        if status is not None:
            return status
    return None


def _running_status(api: Client, run: Path, stop: Event) -> dict:
    status = _wait_controller_status(api, run, stop)
    if status is None:
        controller = _control_jobs(run)[0]
        if not _jobs_active([controller]):
            raise _ControllerLost("the running controller job ended unexpectedly")
        raise _ControllerLost("the running controller remained unreachable")
    if status.get("generation", 1) != 1:
        raise _Paused("the running swarm has been edited outside the sweep")
    return status


def _launch(cell: Cell, run: Path, api: Client, fresh: bool, stop: Event,
            input_hash: str | None, cache: rundir.InitCache | None = None) -> None:
    """Reattach if the swarm exists. Retry create only on the same live controller."""
    if _status(api, run) is not None:
        return
    if not fresh:
        controller = _control_jobs(run)[0]
        deadline = time.monotonic() + ops.UP_WAIT_S
        while not api.answers():
            if not _jobs_active([controller]) or time.monotonic() >= deadline:
                raise _Paused("launch outcome unknown; reconcile the attempt's Slurm jobs before retrying")
            _check_stop(stop, _POLL)
            api = _client(run)
        if _status(api, run) is not None:
            return
        if not _jobs_active([controller]):
            raise _Paused("the original controller is no longer running; launch outcome unknown")
    _check_stop(stop)
    path = run / rundir.EXPERIMENT / "spec.yaml"
    if input_hash is None or _tree_hash(path.parent) != input_hash:
        raise _Paused("the staged experiment files changed since preparation")
    effective = Spec.model_validate(substitute(_yaml(path), ops.environment(api, api.env_files)))
    if effective.model_dump(exclude={"name"}) != cell.spec.model_dump(exclude={"name"}):
        raise _Paused("the attempt's resolved spec differs from the sweep plan")
    try:
        spec = ops.read_spec(str(path), api.env_files, task_cache=cache)
    except Exception as exc:
        if transient(exc):
            raise _HubSetupTransient(str(exc)) from exc
        raise
    if spec.swarm != run.name or sum(t.replicas for t in spec.types.values()) != cell.agents:
        raise _Paused("the compiled swarm does not match the attempt's name or agent reservation")
    try:
        ops.launch(api, spec, str(path), env_files=api.env_files, start_controller=fresh,
                   say=lambda _: _check_stop(stop), init_cache=cache)
    except ops.BucketPreparationError as exc:
        if transient(exc):
            raise _HubSetupTransient(str(exc)) from exc
        raise


def _clear_preparation(attempt: Attempt) -> None:
    attempt.retry_at = None
    attempt.preparation_deadline = None
    attempt.preparation_failures = 0


def _cached_cooldown(exc: BaseException) -> bool:
    return any(isinstance(cause, HubCooldown) and cause.cached for cause in _chain(exc))


def _attempt_retry_at(exc: BaseException, failures: int) -> float:
    deadline = retry_at(exc, failures)
    # A fresh failure also advances exponential backoff; cached callers share the original deadline.
    if any(isinstance(cause, HubCooldown) and not cause.cached for cause in _chain(exc)):
        deadline = max(deadline, time.time() + retry_delay(exc, failures))
    return deadline


def _retry_launch(plan, cell, run, api, fresh, stop, attempt, cache):
    attempt.preparation_deadline = time.time() + _PREP_TIMEOUT
    attempt.preparation_failures = 0
    while True:
        _check_stop(stop)
        if (attempt.preparation_failures >= _PREP_FAILURES
                or time.time() >= attempt.preparation_deadline):
            raise _Paused("Hub launch retry budget exhausted; reconcile this attempt")
        while attempt.retry_at and (remaining := attempt.retry_at - time.time()) > 0:
            if attempt.retry_at > attempt.preparation_deadline:
                raise _Paused("Hub Retry-After exceeds the launch retry deadline")
            _check_stop(stop, min(remaining, 60))
        try:
            _launch(cell, run, api, fresh, stop, attempt.input_hash, cache)
            _clear_preparation(attempt)
            return
        except _HubSetupTransient as exc:
            attempt.retry_at = _attempt_retry_at(exc, attempt.preparation_failures)
            if not _cached_cooldown(exc):
                attempt.preparation_failures += 1
            attempt.note = _sweep_error(exc, plan.credentials)
            _save(run, attempt)


def _remember(run: Path, attempt: Attempt, api: Client) -> None:
    crashed = replaced = False
    for worker in api.workers(run.name):
        crashed |= bool(worker["crashes"])
        name = worker["id"]
        if job := worker["job_id"]:
            replaced |= attempt.workers.setdefault(name, job) != job
        for agent in worker["agents"]:
            seen = attempt.placements.setdefault(agent, [])
            if name not in seen:
                seen.append(name)
            replaced |= len(seen) > 1
    attempt.agents = sorted(set(attempt.agents) | attempt.placements.keys())
    if not attempt.failure:
        if replaced:
            attempt.failure = "worker_replacement"
        elif crashed:
            attempt.failure = "worker_crash"
    _save(run, attempt)


def _finished(status: dict, agents: int) -> bool:
    return (
        status["agents_total"] == agents and not status["pending_prompts"]
        and all(
            row["loop"] and row["loop"]["state"] == "done"
            and row["agents_by_state"].get("idle", 0)
            + row["agents_by_state"].get("stuck", 0) == row["replicas"]
            for row in status["types"].values()
        )
    )


def _infra_stopped(api: Client, run: Path, status: dict) -> str | None:
    """The reason an agent was taken out of its loop for its worker's infrastructure
    (INFRA_STOP_REASONS: its Trials kept failing to start, e.g. `egress_probe_failed`), if one
    was. The per-agent rows are read only once a type reports an agent out of its loop."""
    if not any((t.get("loop") or {}).get("agents_done") for t in status["types"].values()):
        return None
    for loop in api.loops(run.name):
        for agent in (loop.get("per_agent") or {}).values():
            if agent.get("done_reason") in INFRA_STOP_REASONS:
                return agent["done_reason"]
    return None


def _loop_stopped_at(loop: dict | None) -> float | None:
    raw = (loop or {}).get("stopped_at")
    if not isinstance(raw, str) or not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    return (dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt).timestamp()


def _stuck_after_loop(status: dict, agents: int, now: float, bound: float) -> bool:
    """True once every type's loop has stopped (in `final` or `done`) for at least `bound` s,
    nothing is pending, and every agent is idle, stuck or still working in a turn (no unknown or
    dead workers): only a lingering/stuck turn is holding the run open."""
    if status["agents_total"] != agents or status["pending_prompts"]:
        return False
    types = list(status["types"].values())
    if not types:
        return False
    stopped_times: list[float] = []
    any_working = False
    any_final = False
    for row in types:
        loop = row.get("loop")
        if not loop or loop.get("state") not in ("final", "done"):
            return False
        stopped_at = _loop_stopped_at(loop)
        if stopped_at is None:
            return False
        stopped_times.append(stopped_at)
        by_state = row["agents_by_state"]
        idle = by_state.get("idle", 0)
        stuck = by_state.get("stuck", 0)
        working = by_state.get("working", 0)
        if idle + stuck + working != row["replicas"]:
            return False
        any_working |= working > 0
        any_final |= loop.get("state") == "final"
    return (any_working or any_final) and (now - max(stopped_times)) >= bound


def drain_wait(spec: SwarmSpec | None) -> float:
    """s a sweep waits for a run's release before it pauses: _DRAIN_TIMEOUT, at least the
    drain's grace for the tasks' verifiers (SwarmSpec.stop_grace) plus DRAIN_HEADROOM_S; the
    run's spec unknown (its controller's unreadable): _DRAIN_TIMEOUT."""
    if spec is None:
        return _DRAIN_TIMEOUT
    return max(_DRAIN_TIMEOUT, spec.stop_grace + DRAIN_HEADROOM_S)


def _checkpoint_delay(exc: ops.CheckpointError, failures: int) -> float:
    base = min(40.0, 20.0 * 2 ** (failures - 1))
    return max(base, server_delay(exc)) + random.uniform(0, base / 2)


def _checkpoint_controller_gone(api: Client, run: Path) -> bool:
    if api.answers():
        return False
    try:
        return not _jobs_active([_control_jobs(run)[0]])
    except (ops.SpecError, OSError):
        return False  # An unavailable Slurm view cannot disprove ownership.


def _checkpoint_attempt(api: Client, run: Path, attempt: Attempt, stop: Event,
                        credentials: tuple[str, ...]) -> bool:
    if attempt.checkpoint_files is not None:
        return True
    if attempt.checkpoint_deadline is None:
        attempt.checkpoint_deadline = time.time() + _CHECKPOINT_BUDGET
    while (attempt.checkpoint_attempts < _CHECKPOINT_ATTEMPTS
           and time.time() < attempt.checkpoint_deadline):
        if attempt.checkpoint_retry_at:
            wake = min(attempt.checkpoint_retry_at, attempt.checkpoint_deadline)
            while (remaining := wake - time.time()) > 0:
                _check_stop(stop, min(remaining, 60))
        _check_stop(stop)
        remaining = attempt.checkpoint_deadline - time.time()
        if remaining <= 0:
            break
        attempt.checkpoint_attempts += 1
        _save(run, attempt)
        try:
            attempt.checkpoint_files = ops.checkpoint(api, run.name, timeout=min(70, remaining))
        except ops.CheckpointError as exc:
            if _checkpoint_controller_gone(api, run):
                raise _ControllerLost("controller ended during checkpoint") from exc
            attempt.checkpoint_retry_at = time.time() + _checkpoint_delay(exc, attempt.checkpoint_attempts)
            attempt.note = _sweep_error(exc, credentials)
            _save(run, attempt)
        else:
            attempt.checkpoint_retry_at = attempt.note = None
            _save(run, attempt)
            return True
    if _checkpoint_controller_gone(api, run):
        raise _ControllerLost("controller ended during checkpoint recovery")
    attempt.checkpoint_blocked = True
    attempt.note = "checkpoint retry budget exhausted; resume the sweep to retry the same attempt" + (
        f" ({attempt.note})" if attempt.note else "")
    _save(run, attempt)
    return False


def _release_for_checkpoint(api: Client, run: Path, attempt: Attempt, stop: Event, *,
                            expected: int, select: bool) -> bool:
    status = _wait_controller_status(api, run, stop)
    if status is None:
        if _already_drained(run, attempt):
            if attempt.failure:
                attempt.cleanup_started_at = attempt.cleanup_started_at or 0.0
            return False
        raise _ControllerLost("draining controller is no longer reachable")
    live_spec = ops.live_spec(api, run.name)
    deadline = time.monotonic() + drain_wait(live_spec)

    def progress(_):
        _check_stop(stop)
        if time.monotonic() >= deadline:
            raise _Paused("workers are still draining; resume to check again")

    if attempt.failure or attempt.stuck_ended:
        _before_cleanup(run, attempt)
    if not status.get("released") and not attempt.success:
        api.stop(
            run.name,
            release=True,
            interrupt=bool(attempt.failure or attempt.stuck_ended),
            reason="stuck_agent" if attempt.stuck_ended and not attempt.failure else "sweep",
        )
    if ops.release_wait(api, run.name, progress=progress):
        attempt.failure = attempt.failure or "unsynced_workers"
        _save(run, attempt)
    if select and not attempt.failure:
        _verify_cohort(run, attempt, stop, expected, wait_for_controller=False)
        if not attempt.failure and not attempt.selector_recorded:
            try:
                if attempt.stuck_ended:
                    released = api.swarm(run.name)["status"]
                    if not released.get("released") or any(
                        (row.get("loop") or {}).get("state") != "done"
                        for row in released["types"].values() if row.get("replicas", 1)
                    ):
                        raise ClientError("selection requires release and finished loops", status=409)
                worker = next(iter(live_spec.types.values()), None) if live_spec else None
                result = api.finalize_selection(run.name, turn_timeout=worker.turn_timeout if worker else None)
                if not result.get("recorded"):
                    raise ClientError("the controller did not record selector calls", status=409)
                attempt.selector_recorded = True
            except ClientError as exc:
                # The controller checks release, loops, sync and the bucket's graded Trials.
                attempt.failure = "selector_incomplete" if exc.status == 409 else "selector_failed"
                attempt.failure_detail = exc.detail or str(exc)
            _save(run, attempt)
    return True


def _drain(run: Path, attempt: Attempt, stop: Event, *, expected: int, keep_servers: bool = False,
           select: bool = False, credentials: tuple[str, ...] = ()) -> bool:
    if attempt.checkpoint_blocked:
        return False
    if attempt.failure == "controller_lost":
        _cleanup_lost_controller(run, attempt, stop)
        return True
    if _already_drained(run, attempt):
        # A legacy open receipt may already have been torn down with a worker failure.
        if attempt.failure:
            attempt.cleanup_started_at = attempt.cleanup_started_at or 0.0
        return True
    api = _client(run)
    try:
        # A saved checkpoint attempt was written after worker release and selection.
        if (attempt.checkpoint_files is None and not attempt.checkpoint_pending
                and not _release_for_checkpoint(api, run, attempt, stop, expected=expected, select=select)):
            return True
        if not _checkpoint_attempt(api, run, attempt, stop, credentials):
            return False
        if keep_servers and not attempt.failure:
            attempt.selector_server_held = True
        elif attempt.selector_server_held:
            _release_selector_server(run, attempt, checkpoint_files=attempt.checkpoint_files)
        else:
            ops.down(api, run.name, checkpoint_files=attempt.checkpoint_files)
        attempt.drained = True
        _save(run, attempt)
        return True
    except _ControllerLost:
        _cleanup_lost_controller(run, attempt, stop)
        return True
    except ClientError as exc:
        if exc.status is not None:
            raise
        if _wait_controller_status(_client(run), run, stop) is None:
            _cleanup_lost_controller(run, attempt, stop)
            return True
        raise



def _accounting_rows(attempt: Attempt, names: list[str]) -> dict[str, list[WorkerAllocation]]:
    """Keep allocation identity separate from optional evidence from its exact batch step."""
    if not names:
        return {}
    since = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(attempt.started - 60))
    output = ops._slurm("sacct", "-X", "-n", "-P", "--user", getpass.getuser(), "--starttime", since,
                        "--name", ",".join(names), "--format", "JobName%128,JobIDRaw,State%40,ExitCode,End").stdout
    rows: dict[str, list[WorkerAllocation]] = {}
    for line in output.splitlines():
        parts = [part.strip() for part in line.split("|")]
        if len(parts) < 4:
            continue
        name, job, state, code = parts[:4]
        if name in names and job.isdecimal():
            row = WorkerAllocation(job_id=job, state=state, exit_code=code,
                                   ended_at=parts[4] if len(parts) > 4 else None)
            if row not in rows.setdefault(name, []):
                rows[name].append(row)

    # Query steps only for suspect allocations. With -X the cancelled parent can report
    # 0:0 even when its batch script returned EX_TEMPFAIL (75).
    batch_ids = {f"{job.job_id}.batch" for jobs in rows.values() for job in jobs
                 if job.status not in SCHEDULING | RUNNING and not job.completed}
    if batch_ids:
        try:
            output = ops._slurm("sacct", "-n", "-P", "--jobs", ",".join(sorted(batch_ids)),
                                "--format", "JobIDRaw,State%40,ExitCode").stdout
        except ops.SpecError:
            return rows  # optional corroboration, parent and records are still evidence
        steps: dict[str, list[SlurmExit]] = {}
        for line in output.splitlines():
            parts = [part.strip() for part in line.split("|")]
            if len(parts) >= 3 and parts[0] in batch_ids:
                step = SlurmExit(state=parts[1], exit_code=parts[2])
                if step not in steps.setdefault(parts[0], []):
                    steps[parts[0]].append(step)
        for jobs in rows.values():
            for job in jobs:
                job.batch = steps.get(f"{job.job_id}.batch", [])
    return rows


def _account_workers(run: Path, attempt: Attempt, stop: Event, *,
                     wait_for_controller: bool) -> dict[str, list[WorkerAllocation]]:
    """Wait for known allocations to settle and include records from slots the driver missed."""
    names = _attempt_worker_names(run, attempt)
    active = [*_control_jobs(run), *names] if wait_for_controller else names
    deadline = time.monotonic() + 60
    while _jobs_active(active):
        if time.monotonic() >= deadline:
            raise _Paused("attempt jobs have not finished draining")
        _check_stop(stop, _POLL)
    # Slurm's accounting DB can lag the queue after workers leave it.
    names = _attempt_worker_names(run, attempt)
    incarnations = results._incarnations(run / "results" / run.name / results.WORKERS)
    expected = dict(attempt.workers)
    for name, records in incarnations.items():
        if len(records) == 1 and records[0].recorded and (records[0].job_id or "").isdecimal():
            expected.setdefault(name, records[0].job_id)
    deadline = time.monotonic() + _ACCOUNTING_TIMEOUT
    while True:
        rows = _accounting_rows(attempt, names)
        if all(any(job.job_id == job_id and job.status not in SCHEDULING | RUNNING | {"", "UNKNOWN"}
                   for job in rows.get(name, ())) for name, job_id in expected.items()):
            return rows
        if time.monotonic() >= deadline:
            raise _Paused("worker accounting is incomplete; resume to reconcile the attempt")
        _check_stop(stop, _POLL)


_WORKER_CAUSES = ("worker_oom", "node_fail", "worker_memory_pressure", "worker_preempted", "worker_terminated")
_WORKER_SYMPTOMS = {"worker_crash", "worker_replacement", "worker_unavailable", "unsynced_workers",
                    "worker_accounting_failed", "worker_record_missing", "worker_exit_missing"}


def _cancelled_at(run: Path, job_id: str) -> float | None:
    try:
        return (run / "launch" / "cancelled" / job_id).stat().st_mtime
    except FileNotFoundError:
        return None


def _record_time(when: datetime | None) -> float | None:
    return (when if when.tzinfo else when.replace(tzinfo=UTC)).timestamp() if when else None


def _before_cancellation(run: Path, attempt: Attempt, job_id: str, observed: float | None) -> bool:
    # The controller may cancel a job after receiving its terminal heartbeat. A record
    # timestamp before the marker can identify the original exit.
    cutoffs = [t for t in (attempt.cleanup_started_at, _cancelled_at(run, job_id)) if t is not None]
    return not cutoffs or (observed is not None and observed < min(cutoffs))


def _diagnose_workers(run: Path, attempt: Attempt, rows: dict[str, list[WorkerAllocation]],
                      records: dict[str, list[results.Incarnation]]) -> None:
    """Promote concrete causes over controller symptoms and keep the earliest evidenced cause."""
    if attempt.failure and attempt.failure not in _WORKER_CAUSES and attempt.failure not in _WORKER_SYMPTOMS:
        return
    causes = []

    def add(cause: str, worker: str, job_id: str, detail: str, ended: float | None) -> None:
        causes.append((ended if ended is not None else math.inf, _WORKER_CAUSES.index(cause),
                       worker, job_id, cause, detail))

    tempfail_jobs = set()
    for worker, jobs in rows.items():
        for job in jobs:
            try:
                ended = datetime.fromisoformat(job.ended_at).timestamp() if job.ended_at else None
            except ValueError:
                ended = None
            exits = [job, *job.batch]
            states = {e.status for e in exits}
            tempfail = any(e.exit_code == f"{PREEMPT_EXIT}:0" for e in exits)
            if tempfail:
                tempfail_jobs.add((worker, job.job_id))
            detail = f"{job.state} {job.exit_code}"
            if job.batch:
                detail += " (batch: " + ", ".join(f"{e.state} {e.exit_code}" for e in job.batch) + ")"
            if "OUT_OF_MEMORY" in states:
                add("worker_oom", worker, job.job_id, detail, ended)
            elif "NODE_FAIL" in states:
                add("node_fail", worker, job.job_id, detail, ended)
            elif states & {"PREEMPTED", "REQUEUED"}:
                add("worker_preempted", worker, job.job_id, detail, ended)
            elif tempfail and _before_cancellation(
                run, attempt, job.job_id, ended + 1 if ended is not None else None
            ):
                # Slurm's End has second precision. A cancellation in the same second
                # cannot corroborate a preceding exit.
                add("worker_terminated", worker, job.job_id, detail, ended)

    for worker, launches in records.items():
        for record in launches:
            if not record.recorded or not (record.job_id or "").isdecimal() or record.worker not in (None, worker):
                continue
            job_id = record.job_id
            reason = record.preemption_reason
            # A preemption request can outlive a worker killed before its terminal write.
            pending = record.exit is None and (
                record.preempt_reason is not None or reason in {"SIGUSR1", "SIGTERM", "oom_kill"}
                or (reason == "memory" and (worker, job_id) in tempfail_jobs)
            )
            if record.exit != "preempted" and not pending:
                continue
            stamp = _record_time(record.preemption_requested_at)
            if reason != "oom_kill" and not _before_cancellation(run, attempt, job_id, stamp):
                continue
            cause = {"oom_kill": "worker_oom", "memory": "worker_memory_pressure",
                     "SIGUSR1": "worker_preempted"}.get(reason, "worker_terminated")
            add(cause, worker, job_id, f"incarnation {record.id} reported {record.exit or 'exit requested'}"
                + (f" ({reason})" if reason else ""), stamp)
    if causes:
        # Slurm End and the worker's timestamp can differ for the same exit. Classify that
        # allocation by its strongest evidence, then compare distinct allocations by time.
        by_job = {}
        for observation in sorted(causes, key=lambda item: (item[1], item)):
            key = observation[2:4]
            strongest = by_job.setdefault(key, observation)
            by_job[key] = (min(strongest[0], observation[0]), *strongest[1:])
        options = list(by_job.values())
        if attempt.failure in _WORKER_CAUSES:
            prior_rank = _WORKER_CAUSES.index(attempt.failure)
            prior_time = attempt.failure_at if attempt.failure_at is not None else math.inf
            # Refine the same job first, then compare it with late evidence from other
            # jobs. Require a timestamp on both sides before reordering different jobs.
            same_job = next((c for c in options if c[3] == attempt.failure_job_id), None)
            if same_job:
                stamp, rank, worker, job, cause, detail = same_job
                if stamp < prior_time:
                    attempt.failure_at = stamp
                if rank < prior_rank or (rank == prior_rank and stamp < prior_time):
                    attempt.failure = cause
                    attempt.failure_detail = f"{worker}, job {job}: {detail}"
            options = [c for c in options if c[3] != attempt.failure_job_id
                       and attempt.failure_at is not None and c[0] < attempt.failure_at]
        if options:
            stamp, _, worker, job, attempt.failure, detail = min(options)
            attempt.failure_at = stamp if math.isfinite(stamp) else None
            attempt.failure_job_id = job
            attempt.failure_detail = f"{worker}, job {job}: {detail}"


def _before_cleanup(run: Path, attempt: Attempt) -> None:
    """Save discoverable causes before initiating cancellation, including across resume."""
    if attempt.cleanup_started_at is not None:
        return
    records = results._incarnations(run / "results" / run.name / results.WORKERS)
    names = _attempt_worker_names(run, attempt)
    try:
        rows = _accounting_rows(attempt, names)
    except ops.SpecError:
        rows = attempt.worker_accounting  # cancellation must still proceed if sacct is unavailable
    _diagnose_workers(run, attempt, rows, records)
    attempt.worker_accounting = rows
    attempt.cleanup_started_at = time.time()
    _save(run, attempt)


def _cleanup_lost_controller(run: Path, attempt: Attempt, stop: Event) -> None:
    attempt.failure = attempt.failure or "controller_lost"
    attempt.checkpoint_blocked = False
    _save(run, attempt)
    _before_cleanup(run, attempt)
    _teardown_attempt_jobs(run, attempt, stop)


def _note_memory_drain(attempt: Attempt, records: dict[str, list[results.Incarnation]]) -> None:
    if attempt.failure != "worker_replacement":
        return
    for worker, launches in records.items():
        ids = {job.job_id for job in attempt.worker_accounting.get(worker, ())}
        first = attempt.workers.get(worker)
        if first:
            ids.add(first)
        if len(launches) > 1 or len(ids) > 1:
            for record in launches:
                if record.exit == "drained" and record.exit_reason == "memory":
                    info = f"{worker}, job {record.job_id}: drained for memory pressure before replacement"
                    if info not in (attempt.failure_detail or ""):
                        attempt.failure_detail = " / ".join(filter(None, (attempt.failure_detail, info)))
                    return


def _controller_terminated_peer(run: Path, worker: str, job: WorkerAllocation,
                                records: list[results.Incarnation]) -> bool:
    """A peer handled the controller's cancellation after an accepted win."""
    if job.status != "CANCELLED" or len(records) != 1:
        return False
    record = records[0]
    if (not record.recorded or record.worker not in (None, worker) or record.job_id != job.job_id
            or record.exit not in (None, "preempted") or record.preemption_reason != "SIGTERM"):
        return False
    cancelled = _cancelled_at(run, job.job_id)
    requested = _record_time(record.preempt_requested_at or record.exit_requested_at)
    return cancelled is not None and requested is not None and requested >= cancelled


def _verify_cohort(run: Path, attempt: Attempt, stop: Event, expected: int,
                   *, wait_for_controller: bool) -> None:
    rows = _account_workers(run, attempt, stop, wait_for_controller=wait_for_controller)
    # An older row can become temporarily unavailable. Retain it as evidence of a launch,
    # while requiring this query to corroborate clean allocation state.
    for name, jobs in rows.items():
        present = {job.job_id for job in jobs}
        older = [job for job in attempt.worker_accounting.get(name, ())
                 if job.job_id not in present or (job.status not in SCHEDULING | RUNNING and job not in jobs)]
        attempt.worker_accounting[name] = [*older, *jobs]
    evidence = results._slurm_artifacts(run, run.name)
    _diagnose_workers(run, attempt, attempt.worker_accounting, evidence.records)
    if attempt.failure:
        _note_memory_drain(attempt, evidence.records)
        _save(run, attempt)
        return

    ids = {name: {job.job_id for job in jobs} for name, jobs in attempt.worker_accounting.items()}
    for name, job in attempt.workers.items():
        ids.setdefault(name, set()).add(job)
    owners: dict[str, str] = {}
    cancelled_peers = set()
    terminated_peers = set()
    for name, job_ids in sorted(ids.items()):
        for job_id in job_ids:
            if owners.setdefault(job_id, name) != name:
                attempt.failure = "worker_identity_conflict"
                attempt.failure_detail = f"job {job_id} appears under multiple worker names"
                _save(run, attempt)
                return
    if attempt.success:
        winner = attempt.success["agent"]
        for name, jobs in rows.items():
            records = evidence.records.get(name, [])
            if (len(jobs) != 1 or name in attempt.placements.get(winner, ())
                    or any(winner in record.agents for record in records)):
                continue
            job = jobs[0]
            terminated = _controller_terminated_peer(run, name, job, records)
            if job.clean_cancellation(terminated_by_controller=terminated):
                cancelled_peers.add(name)
                if terminated:
                    terminated_peers.add(name)
    if failure := results._sweep_artifact_failure(
        evidence, ids, attempt.agents, expected, attempt.placements, attempt.success,
        cancelled_peers, terminated_peers
    ):
        attempt.failure, attempt.failure_detail = failure
    else:
        for name in sorted(ids.keys() | evidence.records.keys()):
            jobs = rows.get(name, [])
            observed = attempt.worker_accounting.get(name, [])
            if len(jobs) == 1 and all(
                job.completed or job.clean_cancellation(terminated_by_controller=name in terminated_peers)
                for job in observed
            ):
                continue
            attempt.failure = "worker_accounting_failed"
            attempt.failure_detail = (f"{name}: " + (", ".join(f"{j.job_id} {j.state} {j.exit_code}"
                                                               for j in jobs) or "no matching allocation"))
            break
    _note_memory_drain(attempt, evidence.records)
    if not attempt.failure:
        attempt.cancelled_peers = sorted(cancelled_peers)
        for name, jobs in rows.items():
            attempt.workers.setdefault(name, jobs[0].job_id)
        attempt.agents = sorted(set(attempt.agents) | {agent for records in evidence.records.values()
                                                     for record in records for agent in record.agents})
    _save(run, attempt)


def _recorded_selection(run: Path, agents: list[str]) -> bool:
    """Recover an in-run selector record from a retained run or the controller's bucket."""
    # Latency replay is needed only for a selector whose receipt was interrupted.
    from legion import latency

    def valid(path: Path) -> bool:
        try:
            header = latency.read_selector(path)[0]
        except (OSError, ValueError):
            return False
        selected = header.get("selected")
        if (set(header["after"]) != set(agents) or not selected
                or type(header.get("sources")) is not int or header["sources"] <= 0):
            return False
        trials = results._trials(run, run / "results" / run.name).get(selected["agent"], [])
        return bool(trials and trials[-1].name == selected["trial"] and trials[-1].outcome.completed)

    if (path := safe_file(run, latency.RECORD)) and valid(path):
        return True
    if (bucket := safe_file(run, "hosts/bucket_id")) is None:
        return False
    api = _client(run)
    env = ops.environment(api, api.env_files)
    store = rundir.bucket_store(bucket_url(bucket.read_text().strip()), env.get("HF_TOKEN") or None)
    remote = f"{run.name}/{latency.RECORD}"
    try:
        if store.first(remote) != remote:
            return False
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / latency.RECORD
            store.download([(remote, path)])
            return valid(path)
    except (HfHubHTTPError, httpx2.HTTPError, httpx2.StreamError, OSError):
        raise _Paused("could not read the saved in-run selection; resume to reconcile the attempt") from None


def _zero_job_preparation(run: Path, attempt: Attempt) -> bool:
    """Preparing is saved before launch. Check for conflicting ownership evidence on disk and Slurm."""
    try:
        return (attempt.phase == "preparing" and not attempt.workers and not attempt.selector_server_held
                and not _attempt_worker_names(run, attempt)
                and not (run / "hosts" / "controller.host").exists()
                and not _jobs_active(_control_jobs(run)))
    except (ops.SpecError, OSError):
        return False



def _run_attempt(plan: Plan, cell: Cell, run: Path, profile: Path | None, secrets_file: Path | None,
                 stop: Event, cache: rundir.InitCache) -> bool:
    """True if settled. False leaves the receipt at its current phase for reconciliation."""
    attempt = _load(run)
    try:
        fresh = attempt.phase == "preparing"
        if fresh:
            _check_stop(stop)
            if attempt.attempt and attempt.retry_at is None:
                previous = run.with_name(f"{run.name.rsplit('-r', 1)[0]}-r{attempt.attempt - 1}")
                if (previous / "attempt.json").is_file():
                    prior = _load(previous)
                    if prior.failure == "provider_preflight_transient":
                        attempt.retry_at = prior.retry_at
            attempt.preparation_deadline = time.time() + _PREP_TIMEOUT
            attempt.preparation_failures = 0
            _save(run, attempt)
            while True:
                _check_stop(stop)
                if (attempt.preparation_failures >= _PREP_FAILURES
                        or time.time() >= attempt.preparation_deadline):
                    attempt.note = "Hub preparation retry budget exhausted; resume the sweep to retry"
                    _save(run, attempt)
                    return False
                while attempt.retry_at and (remaining := attempt.retry_at - time.time()) > 0:
                    if attempt.retry_at > attempt.preparation_deadline:
                        attempt.note = "Hub Retry-After exceeds the preparation retry deadline"
                        _save(run, attempt)
                        return False
                    _check_stop(stop, min(remaining, 60))
                try:
                    attempt.input_hash = _prepare(plan, cell, run, profile, secrets_file, cache)
                    attempt.retry_at, attempt.note = None, None
                    break
                except Exception as exc:
                    if isinstance(exc, HubStopped):
                        raise _Paused("sweep stopped") from None
                    if transient(exc):
                        attempt.retry_at = _attempt_retry_at(exc, attempt.preparation_failures)
                        if not _cached_cooldown(exc):
                            attempt.preparation_failures += 1
                        attempt.note = _sweep_error(exc, plan.credentials)
                        _save(run, attempt)
                        _check_stop(stop)
                        continue
                    _check_stop(stop)
                    if not isinstance(exc, (OSError, TypeError, ValueError, ops.SpecError)):
                        raise
                    if isinstance(exc, _TransientProviderSetup) and _zero_job_preparation(run, attempt):
                        attempt.phase = "infrastructure_failure"
                        attempt.failure = "provider_preflight_transient"
                    else:
                        attempt.phase = "setup_failed"
                    _clear_preparation(attempt)
                    if attempt.failure == "provider_preflight_transient":
                        # The successor must get a fresh probe, not spend its retry on this cooldown.
                        attempt.retry_at = time.time() + rundir.PROVIDER_COOLDOWN_S
                    attempt.note = _sweep_error(exc, plan.credentials)
                    _save(run, attempt)
                    return True
            attempt.phase = "launching"
            _clear_preparation(attempt)
            attempt.started = time.time()
            _save(run, attempt)
        if attempt.phase == "launching":
            managed = any(block and block.hf_jobs for block in
                          [cell.spec.inference, *(r.inference for r in cell.spec.roles().values())])
            if plan.config.selector and managed:
                attempt.selector_server_held = True
                _save(run, attempt)
            try:
                _retry_launch(plan, cell, run, _client(run), fresh, stop, attempt, cache)
            except ops.SpecError as exc:
                controller = _control_jobs(run)[0]
                if (fresh and "ended before it came up" in str(exc)
                        and not _jobs_active([controller]) and not _client(run).answers()):
                    _cleanup_lost_controller(run, attempt, stop)
                    attempt.phase = "infrastructure_failure"
                    _clear_preparation(attempt)
                    attempt.note = None
                    _save(run, attempt)
                    return True
                raise
            if attempt.selector_server_held:
                attempt.selector_server_jobs = [r['job_id'] for r in _client(run).servers(run.name) if r.get('job_id')]
            attempt.phase = "running"
            _save(run, attempt)
        if plan.config.selector and cell.agents == 1 and attempt.phase == "running":
            from legion.selector_config import from_types
            resolved = from_types(_client(run).swarm(run.name)['spec'])
            if resolved is not None:
                write_json(run / 'selector-inference.json',
                           {'model': resolved[0], 'inference': resolved[1].model_dump(mode='json')})
        while attempt.phase == "running":
            _check_stop(stop)
            api = _client(run)
            try:
                status = _running_status(api, run, stop)
                _remember(run, attempt, api)
                success = status.get("success") if cell.spec.stop_on_success else None
                if isinstance(success, dict) and all(isinstance(success.get(k), str) and success[k]
                                                     for k in ("agent", "trial_id")):
                    attempt.success = {k: success[k] for k in ("agent", "trial_id")}
                finished = bool(attempt.success) or _finished(status, cell.agents)
                if not finished and _stuck_after_loop(
                    status, cell.agents, time.time(), plan.config.stuck_timeout
                ):
                    attempt.stuck_ended = True
                    finished = True
                if not attempt.failure:
                    if any(t["health"] == "launch_refused" for t in status["types"].values()):
                        attempt.failure = "worker_launch_refused"
                    elif any(t["health"] == "crashlooping" for t in status["types"].values()):
                        attempt.failure = "worker_unavailable"
                    elif infra := _infra_stopped(api, run, status):
                        attempt.failure = infra
                    elif not finished and time.time() - attempt.started > plan.config.run_timeout:
                        attempt.failure = "run_timeout"
                    elif status.get("released") and not finished:
                        attempt.failure = "released_before_completion"
                    elif finished and not attempt.success and any(
                        agent.get("done_reason") == "errors"
                        for loop in api.loops(run.name) for agent in (loop.get("per_agent") or {}).values()
                    ):
                        attempt.failure = "agent_execution_error"
            except _ControllerLost:
                attempt.failure = attempt.failure or "controller_lost"
                finished = False
            except ClientError as exc:
                if exc.status is None and _wait_controller_status(_client(run), run, stop) is None:
                    attempt.failure = attempt.failure or "controller_lost"
                    finished = False
                else:
                    raise
            if attempt.failure or finished:
                attempt.phase = "draining"
                _save(run, attempt)
            else:
                _check_stop(stop, _POLL)
        managed = any(block and block.hf_jobs for block in
                      [cell.spec.inference, *(r.inference for r in cell.spec.roles().values())])
        solo_cells = _selector_cells(plan.config.selector, plan.cells)[0] if plan.config.selector else []
        if not _drain(run, attempt, stop, expected=cell.agents,
                      keep_servers=bool(managed and cell in solo_cells and not attempt.failure),
                      select=cell.spec.selector is not None, credentials=plan.credentials):
            return True  # This cell still owns its controller and holds its slot.
        if attempt.failure != "controller_lost":
            _verify_cohort(run, attempt, stop, cell.agents, wait_for_controller=not attempt.selector_server_held)
        if not attempt.failure and cell.spec.selector is not None and not attempt.selector_recorded:
            attempt.selector_recorded = _recorded_selection(run, attempt.agents)
            if not attempt.selector_recorded:
                attempt.failure = "selector_incomplete"
                attempt.failure_detail = "no recorded in-run selection before controller shutdown"
        if attempt.failure and attempt.selector_server_held:
            _release_selector_server(run, attempt, checkpoint_files=attempt.checkpoint_files)
        if attempt.failure == "worker_launch_refused":
            attempt.phase = "setup_failed"
        else:
            attempt.phase = "infrastructure_failure" if attempt.failure else "completed"
        _clear_preparation(attempt)
        attempt.note = attempt.failure_detail
        if not attempt.failure and attempt.stuck_ended:
            attempt.note = "ended stuck agent(s) after loop stopped"
        _save(run, attempt)
        return True
    except Exception as exc:
        if isinstance(exc, HubStopped):
            exc = _Paused("sweep stopped")
        if not transient(exc) and not isinstance(exc, (_Paused, ClientError, ops.SpecError,
                                                        OSError, TypeError, ValueError)):
            raise
        if isinstance(exc, ClientError) and exc.status is None and attempt.selector_server_held:
            try:
                if _wait_controller_status(_client(run), run, stop) is None:
                    _cleanup_lost_controller(run, attempt, stop)
                    attempt.phase = 'infrastructure_failure'
                    _clear_preparation(attempt)
                    attempt.note = None
                    _save(run, attempt)
                    return True
            except (_Paused, ops.SpecError, OSError, TypeError, ValueError) as cleanup:
                exc = cleanup
        attempt.note = _sweep_error(exc, plan.credentials)
        _save(run, attempt)
        return False


def _attempts(root: Path, cell: Cell) -> list[Path]:
    return sorted((root / cell.key).glob("*/attempt.json"), key=lambda path: int(path.parent.name.rsplit("-r", 1)[1]))


def _rows(root: Path, plan: Plan) -> list[dict]:
    """One row per cell. `run_id` and each attempt's `attempt_id` are legion.results'."""
    sweep_id = json.loads((root / "sweep.json").read_text())["id"]
    rows = []
    for cell in plan.cells:
        attempts = []
        for path in _attempts(root, cell):
            run = path.parent
            attempt = _load(run)
            attempts.append({"run": str(run.relative_to(root)), "attempt_id": run.name,
                             "status": attempt.phase, "failure": attempt.failure,
                             "note": attempt.note,
                             **({"checkpoint_blocked": True} if attempt.checkpoint_blocked else {})})
        selected = attempts[-1] if attempts else {}
        artifacts = None
        if selected.get("status") == "completed":
            relative = Path(selected["run"])
            artifacts = str(relative / "results" / relative.name)
        rows.append({**cell.describe(), "run_id": f"sweep-{sweep_id}-{cell.key}",
                     "status": selected.get("status", "pending"),
                     "selected_attempt": selected.get("run"), "artifacts": artifacts, "attempts": attempts})
    return rows


def _write_rows(root: Path, plan: Plan) -> list[dict]:
    rows = _rows(root, plan)
    temporary = root / ".rows.jsonl.tmp"
    temporary.write_text("".join(json.dumps(row) + "\n" for row in rows))
    temporary.replace(root / "rows.jsonl")
    return rows


def _pending(root: Path, plan: Plan) -> list[tuple[Cell, Path | None, int]]:
    open_runs, new_runs = [], []
    for cell in plan.cells:
        paths = _attempts(root, cell)
        if not paths:
            new_runs.append((cell, None, 0))
            continue
        last = paths[-1].parent
        phase = _load(last).phase
        if phase in _OPEN:
            open_runs.append((cell, last, len(paths) - 1))
        elif phase == "infrastructure_failure" and len(paths) <= plan.config.infrastructure_retries:
            new_runs.append((cell, None, len(paths)))
    return open_runs + new_runs


def _reconcile(plan: Plan, cell: Cell, run: Path, stop: Event,
               cache: rundir.InitCache | None = None) -> str | None:
    """Check resumed receipts without admitting another job or waiting for them to finish.
    A running or draining attempt whose controller died is settled as `controller_lost` (its
    lingering Slurm jobs cancelled) so the sweep retries it instead of pausing."""
    attempt = _load(run)
    if attempt.phase == "preparing":
        return None  # This receipt was saved before any submission.
    try:
        api = _client(run)
        if attempt.phase == "launching":
            _retry_launch(plan, cell, run, api, False, stop, attempt, cache)
            attempt.phase = "running"
        if attempt.phase == "running":
            _running_status(_client(run), run, stop)
        if attempt.phase == "draining":
            if attempt.checkpoint_pending:
                if _checkpoint_controller_gone(api, run):
                    raise _ControllerLost("controller ended while checkpoint was pending")
                now = time.time()
                if attempt.checkpoint_blocked or (attempt.checkpoint_deadline or 0) <= now:
                    attempt.checkpoint_blocked = False
                    attempt.checkpoint_attempts = 0
                    attempt.checkpoint_deadline = now + _CHECKPOINT_BUDGET
                    attempt.note = None
                    _save(run, attempt)
                return None
            if attempt.failure == "controller_lost":
                raise _ControllerLost("the draining controller was lost")
            if (
                not _already_drained(run, attempt)
                and _wait_controller_status(api, run, stop) is None
                and not _already_drained(run, attempt)
            ):
                raise _ControllerLost("the draining controller is no longer reachable")
        attempt.note = None
    except _ControllerLost:
        try:
            _cleanup_lost_controller(run, attempt, stop)
        except (_Paused, ops.SpecError, OSError, TypeError, ValueError) as exc:
            attempt.note = _sweep_error(exc, plan.credentials)
            _save(run, attempt)
            return attempt.note
        attempt.phase = "infrastructure_failure"
        _clear_preparation(attempt)
        attempt.note = None
        _save(run, attempt)
        return None
    except Exception as exc:
        if isinstance(exc, HubStopped):
            exc = _Paused("sweep stopped")
        if not transient(exc) and not isinstance(exc, (_Paused, ClientError, ops.SpecError,
                                                        OSError, TypeError, ValueError)):
            raise
        attempt.note = _sweep_error(exc, plan.credentials)
    _save(run, attempt)
    return attempt.note


def abandon(plan: Plan, root: Path, attempt_ids: list[str], *, reason: str = "abandoned",
            say: Callable[[str], None] = print) -> list[dict]:
    """Cancel active Slurm jobs for one or more open attempts and mark them `abandoned`
    (`infrastructure_failure`), so the next `legion sweep` resumes cleanly and retries them."""
    root = root.resolve()
    if not (root / "sweep.json").is_file():
        raise ValueError(f"{root}: no sweep.json found")
    with (root / ".sweep.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"another sweep driver holds {root}") from None
        saved = json.loads((root / "sweep.json").read_text())
        if saved["fingerprint"] != plan.fingerprint:
            raise ValueError("the sweep inputs changed; use a new output directory")
        by_id: dict[str, Path] = {}
        for cell in plan.cells:
            for path in _attempts(root, cell):
                by_id[path.parent.name] = path.parent
        missing = [aid for aid in attempt_ids if aid not in by_id]
        if missing:
            raise ValueError(f"unknown attempt(s): {', '.join(missing)}")
        try:
            for aid in attempt_ids:
                run = by_id[aid]
                attempt = _load(run)
                if attempt.phase not in _OPEN:
                    raise ValueError(f"{aid}: attempt is already settled ({attempt.phase})")
                try:
                    if attempt.checkpoint_pending:
                        api = _client(run)
                        if api.answers():
                            try:
                                attempt.checkpoint_files = ops.checkpoint(api, run.name, timeout=70)
                            except ops.CheckpointError:
                                pass
                            else:
                                _save(run, attempt)
                        if attempt.checkpoint_pending:
                            say(f"{aid}: checkpoint unconfirmed. Abandoning discards uncheckpointed controller state.")
                    if attempt.selector_server_held and not attempt.checkpoint_pending:
                        _release_selector_server(run, attempt, checkpoint_files=attempt.checkpoint_files)
                    _teardown_attempt_jobs(run, attempt)
                except (_Paused, ops.SpecError, ClientError, OSError, ValueError) as exc:
                    attempt.note = _sweep_error(exc, plan.credentials)
                    _save(run, attempt)
                    raise ValueError(f"{aid}: {attempt.note}") from None
                attempt.phase = "infrastructure_failure"
                attempt.failure = "abandoned"
                attempt.checkpoint_blocked = False
                _clear_preparation(attempt)
                attempt.note = reason
                _save(run, attempt)
                say(f"{aid}: abandoned")
        finally:
            rows = _write_rows(root, plan)
        return rows



def _selector_credentials(plan: Plan, profile: Path | None, secrets_file: Path | None) -> tuple[str, ...]:
    env = dict(os.environ)
    if profile and not is_yaml(profile):
        env.update(read_env_file(profile))
    if secrets_file:
        env.update(read_file(secrets_file))
    blocks = []
    if plan.config.selector and plan.config.selector.inference:
        blocks.append(plan.config.selector.inference)
    for cell in plan.cells:
        blocks.append(cell.spec.inference)
        blocks.extend(role.inference for role in cell.spec.roles().values() if role.inference)
    secrets = [env[block.key_env] for block in blocks
               if block.key_env and env.get(block.key_env, '').strip()]
    return (*plan.credentials, *secrets, *(secret.strip() for secret in secrets))

def execute(plan: Plan, root: Path, *, profile: str | Path | None = None, secrets_file: Path | None = None,
            overrides: dict[str, Any] | None = None, say: Callable[[str], None] = print) -> list[dict]:
    """Resume in-flight attempts before spending slots on new ones."""
    if overrides is not None and overrides != plan.overrides:
        raise ValueError("sweep overrides differ from the planned overrides; create a new plan")
    profile = profile_path(profile)
    root = root.resolve()
    if root.is_relative_to(plan.source.parent):
        raise ValueError("place the sweep output outside the experiment folder")
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (root / ".sweep.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"another sweep driver holds {root}") from None
        manifest = root / "sweep.json"
        if manifest.exists():
            saved = json.loads(manifest.read_text())
            if saved["fingerprint"] != plan.fingerprint:
                raise ValueError("the sweep inputs changed; use a new output directory")
        else:
            saved = {"id": secrets.token_hex(4), "fingerprint": plan.fingerprint,
                     "cells": [cell.describe() for cell in plan.cells]}
            write_json(manifest, saved)
        credentials = _selector_credentials(plan, profile, secrets_file) if plan.config.selector else plan.credentials
        try:
            rows = _schedule(plan, root, saved["id"], profile, secrets_file, say)
            if plan.config.selector:
                try:
                    _run_selector(plan, root, rows, say, profile=profile, secrets_file=secrets_file)
                except (OSError, TypeError, ValueError, httpx.HTTPError, ops.SpecError, ClientError) as exc:
                    raise ValueError(_sweep_error(exc, credentials)) from None
            return rows
        finally:
            if plan.config.selector:
                _release_selector_servers(plan, root, credentials=credentials)


def _schedule(plan: Plan, root: Path, sweep_id: str, profile: Path | None, secrets_file: Path | None,
              say: Callable[[str], None]) -> list[dict]:
    stop = Event()
    cache = rundir.InitCache(stop=stop, sweep_id=sweep_id)
    active = {}
    pending = _pending(root, plan)
    reconciled_settled = False
    for cell, run, _ in pending:
        if run is None:
            break
        before = _load(run).phase
        if note := _reconcile(plan, cell, run, stop, cache):
            say(f"{run.name}: {note}")
            return _write_rows(root, plan)
        after = _load(run)
        if after.phase != before and after.phase not in _OPEN:
            say(f"{run.name}: {after.failure or after.phase}")
            reconciled_settled = True
    if reconciled_settled:
        _write_rows(root, plan)
        pending = _pending(root, plan)
    blocked = []
    resumable = []
    for item in pending:
        cell, run, _ = item
        attempt = _load(run) if run else None
        if attempt is not None and attempt.checkpoint_blocked:
            blocked.append(cell)
            say(f"{run.name}: {attempt.note}")
        else:
            resumable.append(item)
    pending = resumable
    with ThreadPoolExecutor(max_workers=plan.config.max_runs) as pool:
        try:
            while active or (pending and not stop.is_set()):
                while pending and not stop.is_set() and len(active) < plan.config.max_runs:
                    used = sum(item[0].agents for item in active.values()) + sum(cell.agents for cell in blocked)
                    room = plan.config.max_agents
                    occupied = len(active) + len(blocked)
                    cell, run, index = pending[0]
                    owns_slot = run is not None and _load(run).phase != "preparing"
                    if not owns_slot and (occupied >= plan.config.max_runs
                                          or (room is not None and used + cell.agents > room)):
                        break
                    pending.pop(0)
                    if run is None:
                        run_id = f"sweep-{sweep_id}-{cell.key}"
                        run = root / cell.key / f"{run_id}-r{index}"
                        run.mkdir(parents=True, exist_ok=True)
                        _save(run, Attempt(run_id=run_id, attempt=index))
                    say(f"{run.name}: {_load(run).phase}")
                    future = pool.submit(_run_attempt, plan, cell, run, profile, secrets_file, stop, cache)
                    active[future] = (cell, run, index)
                if not active:
                    break
                done, _ = wait(active, timeout=1, return_when=FIRST_COMPLETED)
                for future in done:
                    cell, run, index = active.pop(future)
                    attempt = _load(run)
                    say(f"{run.name}: {attempt.note if attempt.checkpoint_blocked else attempt.failure or attempt.note or attempt.phase}")
                    settled = future.result()
                    if attempt.checkpoint_blocked:
                        blocked.append(cell)
                    elif not settled:
                        stop.set()
                    elif attempt.phase == "infrastructure_failure" and index < plan.config.infrastructure_retries:
                        pending.append((cell, None, index + 1))
                    _write_rows(root, plan)
        except BaseException:
            stop.set()
            raise
        finally:
            stop.set()
    return _write_rows(root, plan)


def _run_selector(plan: Plan, root: Path, rows: list[dict], say: Callable[[str], None], *, profile: Path | None = None, secrets_file: Path | None = None) -> None:
    """Select verified solo candidates once all requested cells have settled."""
    # Only sweeps with selection need the evidence and selector modules.
    from legion import evidence, export
    from legion.selector import select
    from legion.selector_config import selector_timeout

    cfg = plan.config.selector
    solo_cells, _ = _selector_cells(cfg, plan.cells)
    by_cell = {row['cell']: row for row in rows}
    if any(by_cell[c.key]['status'] != 'completed' for c in solo_cells):
        say('selector: selected solo cells are incomplete; selection skipped')
        return
    def paths(cells):
        selected = []
        for cell in cells:
            relative = by_cell[cell.key]['selected_attempt']
            directory = export.safe_dir(root, relative) if isinstance(relative, str) else None
            if directory is None:
                raise ValueError(f'selector: unsafe or missing selected attempt {relative!r}')
            selected.append(directory)
        return selected
    solo_rows = evidence.load_paths(paths(solo_cells), selector_artifacts=cfg.artifact)
    first = solo_cells[0].spec
    roles = list(first.roles().values())
    if len(roles) != 1:
        raise ValueError('selector: solo cell must contain one role')
    role = roles[0]
    model = cfg.model or role.model or first.model
    inference = cfg.inference or role.inference or first.inference
    timeout = selector_timeout((role.workers and role.workers.turn_timeout) or first.workers.turn_timeout)
    for cell in solo_cells[1:]:
        other_roles = list(cell.spec.roles().values())
        if len(other_roles) != 1:
            raise ValueError('selector: solo cell must contain one role')
        other = other_roles[0]
        timeout = max(timeout, selector_timeout((other.workers and other.workers.turn_timeout)
                                                or cell.spec.workers.turn_timeout))
        if (cfg.model is None and (other.model or cell.spec.model) != model or
                cfg.inference is None and (other.inference or cell.spec.inference) != inference):
            raise ValueError('selector: solo cells disagree on model/inference; set selector overrides')
    # Prefer what the controller actually resolved, including a probed context window.
    recorded = [row.get('_selector_config') for row in solo_rows]
    if inference.hf_jobs is None and recorded and all(recorded):
        resolved = [(value[0], Inference.model_validate(value[1])) for value in recorded]
        if cfg.model is None and any(value[0] != resolved[0][0] for value in resolved):
            raise ValueError('selector: solo runs disagree on resolved model; set selector.model')
        if cfg.inference is None and any(value[1] != resolved[0][1] for value in resolved):
            raise ValueError('selector: solo runs disagree on resolved inference; set selector.inference')
        if cfg.model is None:
            model = resolved[0][0]
        if cfg.inference is None:
            inference = resolved[0][1]
    elif cfg.inference is None and recorded and all(recorded) and all(value[0] == model for value in recorded):
        # Managed servers: their URLs end with the runs, but the selector samples as the workers
        # did, with the sampling their controllers resolved (the Hub's defaults included).
        sampled = [Inference.model_validate(value[1]).sampling_params() for value in recorded]
        if any(value != sampled[0] for value in sampled[1:]):
            raise ValueError('selector: solo runs disagree on resolved sampling; set selector.inference')
        inference = inference.with_sampling(sampled[0])
    cache = root / cfg.cache
    if not cache.resolve().is_relative_to(root.resolve()) or cache.is_symlink():
        raise ValueError('selector.cache must be inside the sweep root without symlinks')
    env = dict(os.environ)
    if profile and not is_yaml(profile):
        env.update(read_env_file(profile))
    if secrets_file:
        env.update(read_file(secrets_file))
    solo_runs = evidence.runs(solo_rows, 1.0, selection=True)
    def calculate(options):
        return select(solo_runs, sizes=[cfg.size], seed=cfg.seed, **options)
    options = {'model': model, 'inference': inference, 'cache': cache, 'draws': cfg.draws, 'env': env,
               'timeout': timeout}
    from legion.selector import cache_config, cache_inference

    # A complete cache needs no endpoint or credentials, regardless of provider.
    if cache.is_file() and cache.stat().st_size > 0:
        cached_model, cached_inference = cache_config(cache)
        comparable = inference.model_copy(update={'context_window': cached_inference.context_window}) if inference.context_window is None else inference
        if cached_model == model and cache_inference(cached_inference, model) == cache_inference(comparable, model):
            try:
                calculate({'cache': cache, 'draws': cfg.draws, 'offline': True})
            except ValueError as exc:
                if 'missing selector draw' not in str(exc):
                    raise
                inference = comparable
                options['inference'] = inference
            else:
                say(f'selector cache: {cache}')
                return
    if inference.hf_jobs and not inference.urls:
        from legion.selector_config import from_types

        held = [path for path in paths(solo_cells) if _load(path).selector_server_held]
        live = []
        for path in held:
            api = _client(path)
            value = from_types(api.swarm(path.name)['spec'])
            if value is None:
                raise ValueError('selector: a retained solo server lacks resolved inference')
            ready = {item.get('url') for item in api.servers(path.name) if item.get('state') == 'ready'}
            urls = [url for url in value[1].endpoints if url in ready]
            if urls:
                live.append((value[0], value[1].model_copy(update={'urls': urls})))
        if cfg.model is None and any(value[0] != model for value in live):
            raise ValueError('selector: managed solo runs disagree on resolved model')
        live = [value for value in live if value[0] == model]
        def without_window(block):  # nor the sampling the solo runs' controllers resolved
            return cache_inference(block.model_copy(update={
                'context_window': None, 'temperature': None, 'top_p': None, 'top_k': None}))
        if cfg.inference is None and any(without_window(value[1]) != without_window(inference) for value in live):
            raise ValueError('selector: managed solo runs disagree on resolved inference')
        if cfg.inference is not None:
            live = [value for value in live if without_window(value[1]) == without_window(inference)]
        if live:
            if any(without_window(value[1]) != without_window(live[0][1]) for value in live[1:]):
                raise ValueError('selector: managed solo runs disagree on resolved inference')
            urls = list(dict.fromkeys(url for _, block in live for url in block.endpoints))
            windows = [block.context_window for _, block in live if block.context_window is not None]
            if inference.context_window is not None:
                windows.append(inference.context_window)
            # selector.inference keeps its own sampling and borrows only the servers and window;
            # without it the selector samples as the workers' controllers resolved
            base = live[0][1] if cfg.inference is None else inference
            resolved = base.model_copy(update={'urls': urls, 'context_window': min(windows) if windows else None})
            options['inference'] = resolved
            calculate(options)
        else:
            with _standalone_selector_server(root, model, inference, first.namespace, env, say) as resolved:
                options['inference'] = resolved
                calculate(options)
    else:
        calculate(options)
    say(f'selector cache: {root / cfg.cache}')


@contextmanager
def _standalone_selector_server(root: Path, model: str, inference: Inference, namespace: str,
                                env: dict[str, str], say: Callable[[str], None]):
    """Start a selector-only HF Jobs server, also reattaching after a driver restart."""
    from legion.controller.servers import Servers

    swarm = 'selector-' + hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:12]
    spec = SwarmSpec.model_validate({
        'swarm': swarm, 'compute': {'kind': 'local'}, 'namespace': namespace,
        'inference': inference.unpinned().model_dump(mode='json'),
        'types': {'selector': {'harness': 'harbor', 'harbor': {'task': {}, 'config': {}},
                               'model': model, 'replicas': 1}},
    })
    servers = Servers(env, label='serve')
    started = False
    failed = False
    try:
        def poll():
            servers.tick()
            return [row.model_dump(mode='json') for row in servers.status(swarm)]
        try:
            initial = servers.start(spec)
            started = any(r.job_id for r in initial)
            rows = ops.wait_servers(spec, [r.model_dump(mode='json') for r in initial], poll, say)
        except ops.SpecError as exc:
            raise ValueError('; '.join(exc.lines)) from None
        urls = [r['url'] for r in rows if r.get('url')]
        if not urls:
            raise ValueError('selector managed server did not provide an endpoint')
        yield inference.model_copy(update={'urls': urls})
    except BaseException:
        failed = True
        raise
    finally:
        try:
            deadline = time.monotonic() + _TEARDOWN_TIMEOUT
            while True:
                servers.stop(swarm)
                remaining = servers._jobs(swarm, spec)
                if remaining == [] or (remaining is None and not started):
                    break
                if remaining is None or time.monotonic() >= deadline:
                    raise ValueError(f'selector managed server cleanup not confirmed; inspect HF Jobs with serve={swarm}')
                time.sleep(1)
        except Exception:
            if started or not failed:
                raise



def _stop_managed_direct(run: Path, attempt: Attempt) -> None:
    """Reattach and cancel managed HF Jobs when the controller cannot be reached."""
    from legion import export
    from legion.controller.servers import Servers

    env = dict(os.environ)
    for name in ('cluster.env', 'run.env'):
        if path := export.safe_file(run, name):
            env.update(export.parse_env(path, strict=False))
    path = export.safe_file(run, 'experiment/spec.yaml')
    if path is None:
        raise ValueError(f'{run}: cannot reconcile managed servers without the staged spec')
    original = Spec.model_validate(substitute(_yaml(path), env))
    types = {}
    for name, role in original.roles().items():
        block = role.inference or original.inference
        if block.hf_jobs is not None:
            types[name] = {'harness': 'harbor', 'harbor': {'task': {}, 'config': {}},
                           'model': role.model or original.model, 'inference': block.unpinned().model_dump(mode='json'),
                           'replicas': 1}
    if not types:
        raise ValueError(f'{run}: staged spec has no managed server configuration')
    spec = SwarmSpec.model_validate({'swarm': run.name, 'compute': {'kind': 'local'},
                                    'namespace': original.namespace, 'types': types})
    servers = Servers(env, label='swarm')
    if not servers.reattach([spec]):
        raise ValueError(f'{run}: could not list managed servers for cleanup')
    deadline = time.monotonic() + _TEARDOWN_TIMEOUT
    while True:
        servers.stop(run.name)
        remaining = servers._jobs(run.name, spec)
        if remaining == []:
            break
        if remaining is None or time.monotonic() >= deadline:
            raise ValueError(f'{run}: managed server cancellation not confirmed; inspect HF Jobs')
        time.sleep(1)
    attempt.selector_servers_cancelled = sorted(set(attempt.selector_servers_cancelled) | set(attempt.selector_server_jobs))
    attempt.selector_server_held = False
    _save(run, attempt)

def _release_selector_server(run: Path, attempt: Attempt, *, checkpoint_files: int | None = None) -> None:
    """Cancel a retained server, keeping its controller if cancellation is uncertain."""
    api = _client(run)
    if not api.env.get('LEGION_URL'):
        _stop_managed_direct(run, attempt)
        _teardown_attempt_jobs(run, attempt)
        return
    try:
        before = api.servers(run.name)
        expected = set(attempt.selector_server_jobs) | {r['job_id'] for r in before if r.get('job_id')}
        stopped = api.stop_servers(run.name)
        after = api.servers(run.name)
    except ClientError as exc:
        if exc.status is not None:
            raise
        _stop_managed_direct(run, attempt)
        _teardown_attempt_jobs(run, attempt)
        return
    terminal = {r['job_id'] for r in after if r.get('job_id') and
                r.get('stage') in ('COMPLETED', 'CANCELED', 'ERROR', 'DELETED')}
    confirmed = set(attempt.selector_servers_cancelled) | set(stopped.get('cancelled') or []) | terminal
    if expected - confirmed:
        raise ValueError('managed server cancellation was not confirmed; controller retained for retry')
    attempt.selector_servers_cancelled = sorted(confirmed)
    _save(run, attempt)  # A failed controller shutdown must not lose confirmed cancellations.
    ops.down(api, run.name, checkpoint_files=checkpoint_files)
    attempt.selector_server_held = False
    _save(run, attempt)


def _release_selector_servers(plan: Plan, root: Path, *, credentials: tuple[str, ...] = ()) -> None:
    """Release retained managed servers before shutting down their controllers."""
    failures = []
    for cell in plan.cells:
        for path in _attempts(root, cell):
            run = path.parent
            attempt = _load(run)
            if not attempt.selector_server_held or attempt.checkpoint_blocked or (
                attempt.phase in _OPEN and not attempt.drained
            ):
                continue  # In-flight attempts retain their servers for resume or explicit abandon.
            try:
                _release_selector_server(run, attempt, checkpoint_files=attempt.checkpoint_files)
            except (ClientError, ops.SpecError, OSError, ValueError) as exc:
                failures.append(f'{run.name}: {_sweep_error(exc, (*plan.credentials, *credentials))}')
    if failures:
        raise ValueError('selector server cleanup failed; resume sweep to retry: ' + '; '.join(failures))
