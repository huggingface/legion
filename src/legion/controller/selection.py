"""Select among graded Trials after the workers have drained: a parallel run's independent
candidates, or a team's agents once its final round has ended. Each agent's latest Trial is one
candidate, read the same way in both modes (legion.selector.extract)."""
from __future__ import annotations

import hashlib
import tempfile
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from threading import Lock
from weakref import WeakValueDictionary

import httpx
import httpx2
from huggingface_hub.errors import HfHubHTTPError

from legion import latency, selector_config
from legion.buckets import bucket_url
from legion.controller.store import Store
from legion.harbor.results import safe_error
from legion.models import SwarmSpec
from legion.redact import safe_file
from legion.worker.sync import BucketStore, download_resilient


class SelectionError(ValueError):
    def __init__(self, detail: str, status: int = 502):
        super().__init__(detail)
        self.status = status


def planned_agents(spec: SwarmSpec) -> int:
    """A selector's fixed cohort: every agent of every type (one type in parallel mode)."""
    return sum(ts.replicas for ts in spec.types.values())


def drained_agents(store: Store, spec: SwarmSpec) -> dict[str, str]:
    """The full cohort once its loops have ended (a team's final round included) and the final
    sync has settled."""
    swarm = spec.swarm
    agents = {a["name"]: a["type"] for a in store.list_agents(swarm)}
    # A dormant type (no replicas, no agents) has no rounds to run, as in localrun.loops_settled.
    dormant = {name for name, ts in spec.types.items() if ts.replicas == 0 and name not in agents.values()}
    loops = {name: state for name, state in store.get_loops(swarm).items() if name not in dormant}
    if (not store.swarm_flags(swarm).get("released")
            or any(w["job_id"] for w in store.list_workers(swarm))
            or not loops or any(state["state"] != "done" for state in loops.values())
            or store.get_control(swarm, "unsynced")):
        raise SelectionError("selection requires finished loops and synced, drained workers", 409)
    if len(agents) != planned_agents(spec):
        raise SelectionError(f"selection requires every {spec.mode} agent", 409)
    return agents


def _evaluate(spec: SwarmSpec, agents: dict[str, Path], env: Mapping[str, str]) -> list[dict]:
    # Load the evidence and HTTP client only for a run with a selector.
    from legion import export, results, selector

    cfg = spec.selector
    model, inference, timeout = selector_config.for_run(spec)
    names = sorted(agents)
    candidates, trials = [], []
    for name in names:
        home = agents[name]
        root = export.safe_dir(home, "results")
        trial = max(export.subdirs(root), key=lambda p: export.trial_order(p.name), default=None)
        if (trial is None or safe_file(trial, "result.json") is None
                or not results._trial(home, trial).outcome.completed):
            raise SelectionError(f"{name}: no finished, graded Trial", 409)
        trials.append(trial.name)
        candidate = selector.extract(trial, None, cfg.artifact, sessions=export.safe_dir(home, "sessions"))
        candidates.append((candidate[0] or "[no output]", candidate[1]))

    # Hash the whole run name so identical attempt suffixes don't fix the order across a sweep.
    offset = int.from_bytes(hashlib.sha256(spec.swarm.encode()).digest()[:8], "big") % len(names)
    order = list(range(offset, len(names))) + list(range(offset))
    usage = []
    try:
        index = selector.choose([candidates[i] for i in order], model=model, inference=inference,
                                usage=usage, env=env, namespace=spec.namespace, timeout=timeout)
    except (ValueError, httpx.HTTPError, httpx.StreamError) as exc:
        raise SelectionError(safe_error(exc, [env.get(inference.key_env or "", "")])) from None
    winner = order[index] if index is not None else None
    header = {"format": latency.FORMAT, "agent": latency.SELECTOR, "after": names,
              "model": model, "sources": int(bool(usage)), "skipped": 0,
              "selected": {"agent": names[winner], "trial": trials[winner]} if winner is not None else None}
    if usage and usage[-1].get("fallback") and header["selected"] is not None:
        header["selected"]["fallback"] = usage[-1]["fallback"]
    header["attempts"] = [u["diagnostic"] for u in usage if "diagnostic" in u]
    # All calls follow the worker barrier, and a corrective call follows the first.
    ts = time.time()
    calls = []
    previous_prompt = 0
    for entry in usage:
        prompt, out = entry.get("prompt_tokens"), entry.get("completion_tokens")
        cached = entry.get("cached_prompt_tokens") or 0
        if type(prompt) is not int or type(out) is not int:
            header["skipped"] += 1
            continue
        new = latency.incremental_prefill(prompt, previous_prompt)
        previous_prompt = prompt
        calls.append({"type": "call", "ts": ts, "new": new,
                      "out": out or 0, "prompt_tokens": prompt, "cached_prompt_tokens": cached})
    return [header, *calls]


def local_selection(spec: SwarmSpec, workdir: Path, run_dir: Path, names: list[str],
                    env: Mapping[str, str]) -> None:
    """The local controller owns the Trials and records its selector in the run bundle."""
    summaries = _evaluate(spec, {name: workdir / "_harbor" / name / "pi" for name in names}, env)
    path = run_dir / latency.RECORD
    part = path.with_suffix(".tmp")
    part.write_text(latency.dumps(summaries))
    part.replace(path)


def _download(store: BucketStore, files: list[tuple[str, Path]]) -> None:
    if files:
        _, failed = download_resilient(store, files)
        if failed:
            raise SelectionError(f"could not download {len(failed)} selector evidence files")


def _stage_agent(store: BucketStore, prefix: str, home: Path, artifacts: list[str]) -> None:
    # The bucket contains every incarnation's Trials. Stage only files the extractor can read.
    from legion import export, selector

    paths = {Path(p[len(prefix):]): p for p in store.list(prefix) if p.startswith(prefix)}
    paths = {rel: p for rel, p in paths.items() if not rel.is_absolute() and ".." not in rel.parts}
    trials = {rel.parts[1] for rel in paths if len(rel.parts) >= 3 and rel.parts[0] == "results"}
    latest = max(trials, key=export.trial_order, default=None)
    if latest is None:
        return
    trial = Path("results") / latest
    evidence = {Path("agent/trajectory.json"), Path("verifier/grade.json"),
                Path("artifacts/app/answer.txt"), *selector.artifact_paths(artifacts)}
    files = []
    for rel, remote in paths.items():
        if not rel.is_relative_to(trial):
            continue
        path = rel.relative_to(trial)
        step_suffix = Path(*path.parts[2:]) if len(path.parts) > 2 and path.parts[0] == "steps" else None
        if path == Path("result.json") or path in evidence or step_suffix in evidence:
            files.append((remote, home / rel))
    _download(store, files)
    # Most Trials already carry ATIF and an answer. Fetch sessions only as a fallback.
    candidate, problem = selector.extract(home / trial, None, artifacts)
    if not candidate or not problem:
        session_roots = (Path("sessions"), trial / "agent/pi/sessions")
        _download(store, [(remote, home / rel) for rel, remote in paths.items()
                          if rel.suffix == ".jsonl" and any(rel.is_relative_to(d) for d in session_roots)])


class BucketSelection:
    """Serialize finalization of each released run, allowing different swarms to select concurrently."""

    def __init__(self, buckets: Callable[[str], BucketStore], env: Mapping[str, str]):
        self.buckets, self.env = buckets, env
        self._guard = Lock()
        self._locks: WeakValueDictionary[str, Lock] = WeakValueDictionary()

    def run(self, spec: SwarmSpec, agents: dict[str, str]) -> dict:
        with self._guard:
            lock = self._locks.setdefault(spec.swarm, Lock())
        try:
            with lock, tempfile.TemporaryDirectory() as temp:
                return self._run(spec, agents, Path(temp))
        except (HfHubHTTPError, httpx2.HTTPError, httpx2.StreamError, OSError, RuntimeError, ValueError) as exc:
            if isinstance(exc, SelectionError):
                raise
            raise SelectionError(safe_error(exc, [self.env.get("HF_TOKEN", "")])) from None

    def _run(self, spec: SwarmSpec, agents: dict[str, str], root: Path) -> dict:
        store = self.buckets(bucket_url(spec.bucket_id))
        remote = f"{spec.swarm}/{latency.RECORD}"
        record = root / latency.RECORD
        if store.first(remote) == remote:
            _download(store, [(remote, record)])
            saved = latency.read_selector(record)[0]
            if saved["after"] == sorted(agents) and saved.get("sources"):
                return saved
        homes = {name: root / name for name in agents}
        for name, role in agents.items():
            _stage_agent(store, f"{spec.swarm}/{role}/{name}/harness/", homes[name], spec.selector.artifact)
        lines = _evaluate(spec, homes, self.env)
        record.write_text(latency.dumps(lines))
        store.upload([(record, remote)])
        return lines[0]
