"""Select among independently graded Trials after the workers have drained."""
from __future__ import annotations

import logging
import tempfile
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from threading import Lock

from legion import latency, selector_config
from legion.buckets import bucket_url
from legion.harbor.results import safe_error
from legion.models import SwarmSpec
from legion.redact import safe_file
from legion.worker.sync import BucketStore

log = logging.getLogger(__name__)


def _evaluate(spec: SwarmSpec, agents: dict[str, Path], env: Mapping[str, str]) -> list[dict]:
    # Load the evidence and HTTP client only for a run with a selector.
    from legion import export, selector

    model, inference = selector_config.for_parallel_run(spec)
    names = sorted(agents)
    header = {"format": latency.FORMAT, "agent": latency.SELECTOR, "after": names,
              "model": model, "sources": 0, "skipped": 0, "selected": None}
    usage = []
    try:
        candidates, trials = [], []
        for name in names:
            home = agents[name]
            root = export.safe_dir(home, "results")
            trial = max(export.subdirs(root), key=lambda p: export.trial_order(p.name), default=None)
            result = export.load_json(safe_file(trial, "result.json")) if trial else None
            if (not isinstance(result, dict) or result.get("exception_info")
                    or not (result.get("verifier_result") or {}).get("rewards")):
                raise ValueError(f"{name}: no finished, graded Trial")
            trials.append(trial.name)
            candidates.append(selector.extract(trial, None, spec.selector.artifact,
                                               sessions=export.safe_dir(home, "sessions")))
        # Rotate assignment using the run name. The model sees neither grades nor agent IDs.
        offset = int.from_bytes(spec.swarm.encode(), "big") % len(names)
        order = list(range(offset, len(names))) + list(range(offset))
        index = selector.choose([candidates[i] for i in order], model=model, inference=inference,
                                usage=usage, env=env, namespace=spec.namespace)
        if index is not None:
            winner = order[index]
            header["selected"] = {"agent": names[winner], "trial": trials[winner]}
    except (OSError, ValueError) as exc:
        log.warning("%s: selection failed: %s", spec.swarm,
                    safe_error(exc, [env.get(inference.key_env or "", "")]))
    if header["selected"] is None:
        log.warning("%s: selector made no choice", spec.swarm)
    header["sources"] = int(bool(usage))
    # All calls follow the worker barrier, and a corrective call follows the first.
    ts = time.time()
    calls = []
    for entry in usage:
        prompt, out = entry.get("prompt_tokens"), entry.get("completion_tokens")
        cached = entry.get("cached_prompt_tokens") or 0
        if not all(type(n) is int for n in (prompt, cached, out)) or cached > prompt:
            header["skipped"] += 1
        calls.append({"type": "call", "ts": ts, "new": max(0, (prompt or 0) - cached),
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


class BucketSelection:
    """Serialize auto-finalization and explicit finalization of a released remote run."""

    def __init__(self, buckets: Callable[[str], BucketStore], env: Mapping[str, str]):
        self.buckets, self.env = buckets, env
        self.lock = Lock()

    def run(self, spec: SwarmSpec, agents: dict[str, str]) -> dict:
        store = self.buckets(bucket_url(spec.bucket_id))
        remote = f"{spec.swarm}/{latency.RECORD}"
        with self.lock, tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            record = root / latency.RECORD
            if store.first(remote) == remote:
                store.download([(remote, record)])
                return latency.read_summaries(record)[0][0]
            homes = {}
            files = []
            for name, role in agents.items():
                prefix = f"{spec.swarm}/{role}/{name}/harness/"
                home = homes[name] = root / name
                for file in store.list(prefix):
                    if not file.startswith(prefix):
                        continue
                    relative = Path(file[len(prefix):])
                    if (relative.is_absolute() or ".." in relative.parts or not relative.parts
                            or relative.parts[0] not in ("results", "sessions")):
                        continue
                    dest = home / relative
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    files.append((file, dest))
            if files:
                store.download(files)
            lines = _evaluate(spec, homes, self.env)
            record.write_text(latency.dumps(lines))
            store.upload([(record, remote)])
            return lines[0]
