"""`legion export --track`: the exported runs uploaded to a bucket laid out for comparing evals
(docs/export.md "Track evals"):

    <model org>/<model name>/<revision>/<benchmark>/<mode>/<timestamp>/

One leaf per config: the runs whose compiled specs match once the run name, the task selector and
the endpoint URLs are left out (a sweep's seeds and problems share a leaf, its arms with other
settings do not). A leaf holds the runs' exported jobs, their index.jsonl rows, manifest.json (the
compiled spec) and summary.json, uploaded last: a leaf without it is incomplete. A leaf is never
overwritten: its timestamp is its newest run's start, so the same runs make the same leaf (tracked
again, it is skipped) and a retried or new run makes a new one.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
import tempfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import legion
from legion import export, results
from legion.buckets import validate_track_url
from legion.specrender import read_env_file
from legion.worker.sync import HubBucketStore

DEFAULT = "hf://buckets/HuggingFaceSwarms/swarm-evals"
REVISION = "main"  # a spec names no model revision
THRESHOLD = 1.0  # a correct answer's reward, as legion.results' majority vote
UNSETTLED = export.UNSETTLED | {"pending"}  # a sweep cell's status before it has an outcome


def compiled(source: export.Source) -> dict | None:
    """The run's compiled spec: the controller's checkpoint (a bucket run), a local bundle's
    run.json, or a Slurm run's experiment/spec.yaml compiled here (offline); None: no spec."""
    if source.spec:
        return source.spec
    if (root := source.run_dir) is None:
        return None
    if (doc := results._bundle(root)) and doc.get("spec"):
        return doc["spec"]
    from legion.harbor.spec import Spec, compile_spec  # Harbor: only a Slurm run needs it

    env: dict[str, str] = {}
    for name in ("cluster.env", "run.env"):  # later wins, as legion.results reads them
        if path := export.safe_file(root, name):
            env |= read_env_file(path)
    if not (path := export.safe_file(root, "experiment/spec.yaml")):
        return None  # a sweep cell whose setup failed before staging its experiment
    spec = Spec.load(path, env)
    return compile_spec(spec, spec.task.model_dump(mode="json")).model_dump(
        mode="json", by_alias=True, exclude_none=True)


def _config(value):
    """The spec without what differs between a config's runs: endpoint URLs, task selectors."""
    if isinstance(value, dict):
        return {k: _config(v) for k, v in value.items() if k not in ("urls", "selector")}
    if isinstance(value, list):
        return [_config(v) for v in value]
    return value


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def describe(spec: dict) -> tuple[tuple[str, ...], dict]:
    """The leaf's path parts below the bucket (all but the timestamp), and the config fields
    summary.json records."""
    types = spec.get("types") or {}
    if not types:
        raise ValueError(f"{spec.get('swarm')}: the spec has no agent types, not tracked")
    first = types[min(types)]
    harbor = first.get("harbor") or {}
    task = (harbor.get("config") or {}).get("task") or {}  # harbor.task: the pinned record
    if not task.get("repo"):
        raise ValueError(f"{spec.get('swarm')}: no task repo to name the benchmark, not tracked")
    models = sorted({str(t.get("model") or "") for t in types.values()})
    if len(models) == 1:
        org, _, name = models[0].rpartition("/")
        model = (export.segment(org or "unknown"), export.segment(name))
    else:  # types of different models: one leaf per set of models
        model = ("mixed", _digest(models)[:8])
    counts = [int(t.get("replicas") or 0) for t in types.values()]
    loop = first.get("loop") or {}
    if spec.get("spawn") or not all(counts) or any(t.get("replicas_ramp") for t in types.values()):
        mode = "team@dynamic"  # spawned or ramped agents: no fixed team size
    elif sum(counts) > 1:
        mode = f"team@{sum(counts)}"
    else:  # re-prompted after every turn: forced to keep working
        mode = "solo-forced" if loop.get("every") == "turn_end" else "solo"
    repo = task["repo"].rstrip("/")
    benchmark = export.segment(repo.rsplit("/", 1)[-1])
    inference = ((first.get("resolved_model") or {}).get("inference") or first.get("inference")
                 or spec.get("inference") or {})
    loop_while = loop.get("while") or {}
    config = {
        "model_id": models[0] if len(models) == 1 else models,
        "backend": "vllm" if inference.get("api_format") == "vllm_chat_completions" or (
            inference.get("hf_jobs") and inference.get("api_format") == "openai_chat_completions")
        else inference.get("api_format"),
        "reasoning_effort": inference.get("reasoning_effort"),
        "context_length": inference.get("context_window"),
        "max_tokens": inference.get("max_tokens"),
        "dataset_path": repo.split("/datasets/", 1)[-1],
        "dataset_revision": task.get("revision"),
        "task": benchmark,
        "mode": mode,
        "agents": sum(counts),
        "agent_output_tokens": loop_while.get("agent_output_tokens"),
        "loop_until": loop_while.get("until"),
        "loop_max_rounds": loop_while.get("max_rounds"),
        "tools": sorted({tool for t in types.values()
                         for tool in ((t.get("harbor") or {}).get("config") or {}).get("tools") or []}),
        "message_board": any("message_board" in ((t.get("harbor") or {}).get("resources") or {})
                             for t in types.values()) or bool(spec.get("comms")),
        "inference_endpoint": inference.get("urls") or inference.get("hf_router")
        or inference.get("hf_jobs"),
        # the pinned task (harbor.task) is per problem: only its dataset commit is config
        "spec_digest": _digest(_config({
            **{k: v for k, v in spec.items() if k not in ("swarm", "track")},
            "types": {n: {**t, "harbor": {
                **{k: v for k, v in (t.get("harbor") or {}).items() if k != "task"},
                "task_commit": (((t.get("harbor") or {}).get("task") or {}).get("task")
                                or {}).get("git_commit_id")}} for n, t in types.items()}})),
    }
    return (*model, REVISION, benchmark, mode), config


def _stamp(when: datetime) -> str:
    """ISO 8601 in UTC to the millisecond, as the reference layout writes it."""
    when = when.astimezone(UTC)
    return when.strftime("%Y-%m-%dT%H:%M:%S.") + f"{when.microsecond // 1000:03d}"


def _started(source: export.Source, job: Path) -> datetime | None:
    """A sweep attempt's start (attempt.json), else the exported job's; None: not known."""
    receipt = export.load_json(export.safe_file(source.run_dir, "attempt.json")
                               if source.run_dir else None)
    if isinstance(receipt, dict) and isinstance(receipt.get("started"), int | float):
        return datetime.fromtimestamp(receipt["started"], UTC)
    started = datetime.fromisoformat(export.load_json(job / "result.json")["started_at"])
    return started if started.timestamp() else None  # the epoch: the export's "not known"


def check_settled(paths: list[str]) -> None:
    """Refuse a sweep root with a cell not settled yet, or a local run that has not ended."""
    for arg in paths:
        path = Path(arg)
        if arg.startswith("hf://") or not path.is_dir():
            continue
        if (rows := path / "rows.jsonl").is_file():
            for line in rows.read_text().splitlines():
                row = json.loads(line) if line.strip() else {}
                if line.strip() and row.get("status", "pending") in UNSETTLED:
                    raise ValueError(f"{path}: cell {row.get('axes')} is {row.get('status', 'pending')}"
                                     ": finish the sweep (or --abandon the attempt) first")
        elif results._bundle(path) and "the run has not ended" in results.load(path).reasons:
            raise ValueError(f"{path}: the run has not ended")
        elif (receipt := export.load_json(export.safe_file(path, "attempt.json"))) and \
                isinstance(receipt, dict) and receipt.get("phase") in UNSETTLED:
            raise ValueError(f"{path}: the attempt is {receipt['phase']}, not settled yet")
        # shortcut: a Slurm or bucket run has no end marker to check; track it after `legion stop`


def summary(rows: list[dict], times: list[tuple], config: dict, retried: int) -> dict:
    """The leaf's summary.json, in the eval tracker's schema: one sample per run. A run's score
    is its agents' majority vote on their latest Trials (maj@n; a solo run's is its reward), or
    their mean reward when an agent has no answer to vote with."""
    latest: dict[str, dict[str, dict]] = {}
    for row in rows:
        if row.get("trial"):
            mine = latest.setdefault(row["job"], {})
            if row["agent"] not in mine or export.trial_order(row["trial"]) > export.trial_order(
                    mine[row["agent"]]["trial"]):
                mine[row["agent"]] = row
    jobs = {row["job"] for row in rows}
    done = [list(agents.values()) for agents in latest.values() if all(
        r.get("run_outcome") in (None, "completed") and r.get("agent_outcome") in (None, "completed")
        and not r.get("exception_type") and isinstance(r.get("reward"), int | float)
        and math.isfinite(r["reward"]) for r in agents.values())]
    vote = any((r.get("answer") or "").strip() for run in done for r in run)
    from legion.ladder import vote_score  # the ladder's vote: answers compared canonically

    def score(run: list[dict]) -> float | None:
        if not vote:
            return statistics.fmean(r["reward"] for r in run)
        if any(r["reward"] >= THRESHOLD and not (r.get("answer") or "").strip() for r in run):
            return None  # a correct agent without an answer: unscored, as majority_vote
        try:
            return vote_score([(r["answer"], r["reward"] >= THRESHOLD) for r in run])
        except ValueError:  # one answer graded both right and wrong: no score
            return None

    scores = [s for s in map(score, done) if s is not None]

    def metric(name: str, reducer: str, values: list[float]) -> dict:
        return {"score_name": "reward", "scorer": "verifier", "reducer": reducer, "name": name,
                "value": statistics.fmean(values) if values else None, "params": {},
                "stderr": statistics.stdev(values) / math.sqrt(len(values))
                if len(values) > 1 else None}

    primary = metric("accuracy", f"maj@{config['agents']}", scores) if vote else \
        metric("reward", "mean", scores)
    means = [statistics.fmean(r["reward"] for r in run) for run in done]
    starts = [start for start, _ in times]
    ends = [datetime.fromisoformat(end) for _, end in times if end]
    ends = [end for end in ends if end.timestamp()]  # the epoch: an export's "not known"
    metadata = {
        "model_id": config["model_id"], "revision": REVISION, "backend": config["backend"],
        "reasoning_effort": config["reasoning_effort"], "temperature": None, "top_p": None,
        "top_k": None, "context_length": config["context_length"],
        "max_tokens": config["max_tokens"], "prompt_config": None,
        "dataset_path": config["dataset_path"], "dataset_revision": config["dataset_revision"],
        "dataset_config": None, "grader_model": None, "grader_reasoning_effort": None,
        "task": config["task"], "task_args": {}, "task_args_passed": {},
        "started_at": min(starts).isoformat() if starts else None,
        "completed_at": max(ends).isoformat() if ends else None,
        "status": "success" if len(done) == len(jobs) else "error",
        "total_samples": len(jobs), "scored_samples": len(scores), "completed_samples": len(done),
        "model_length_samples": None, "model_length_fraction": None, "truncated_samples": None,
        "truncated_fraction": None, "stop_reasons": None,
        "error_types": dict(Counter(r["exception_type"] for agents in latest.values()
                                    for r in agents.values() if r.get("exception_type"))),
        "retried_samples": retried,
        **{k: config[k] for k in ("mode", "arms", "spec_digest", "agents", "agent_output_tokens",
                                  "loop_until", "loop_max_rounds", "tools", "message_board",
                                  "inference_endpoint")},
    }
    return {"metadata": metadata, "primary_metric": primary,
            "metrics": [primary] + ([metric("reward", "mean", means)] if vote else [])}


def leaves(sources: list[export.Source], out: Path, rows: list[dict], url: str | None,
           skipped: list[str]) -> dict[tuple[str, str], dict]:
    """(bucket URL, leaf path) -> the leaf's sources, rows, times, spec and config. A sweep's
    attempts that are not their cell's selected one are left out; a run without a spec or a
    start time is added to `skipped`."""
    by_job: dict[str, list[dict]] = {}
    for row in rows:
        by_job.setdefault(row["job"], []).append(row)
    groups: dict[tuple, dict] = {}
    for source in sources:
        if source.selected is False:
            continue
        if source.status in UNSETTLED:
            raise ValueError(f"{source.name}: {source.status}, not tracked")
        job = export.job_name(source)
        if (spec := compiled(source)) is None or (started := _started(source, out / job)) is None:
            skipped.append(f"not tracked: {source.name} (no {'spec' if spec is None else 'start time'})")
            continue
        parts, config = describe(spec)
        bucket = url or spec.get("track") or DEFAULT
        group = groups.setdefault((bucket, parts, config["spec_digest"]), {
            "sources": [], "spec": spec, "config": config, "start": None})
        group["start"] = max(group["start"] or started, started)
        group["sources"].append((source, job, started))
    found: dict[tuple[str, str], dict] = {}
    for (bucket, parts, _), group in sorted(groups.items()):
        key = (bucket, "/".join((*parts, _stamp(group["start"]))))
        if key in found:
            raise ValueError(f"{key[1]}: two configs start in the same millisecond, not tracked")
        jobs = sorted(group["sources"], key=lambda s: s[1])
        group["config"]["arms"] = sorted({s.axes["arm"] for s, *_ in jobs if "arm" in s.axes})
        group["rows"] = [r for _, job, _ in jobs for r in by_job.get(job, [])]
        group["times"] = [(started, (export.load_json(out / job / "result.json") or {}).get(
            "finished_at")) for _, job, started in jobs]
        group["sources"] = [(s, job) for s, job, _ in jobs]
        group["runs"] = [[job, s.name, s.status] for s, job in group["sources"]]
        group["digest"] = _digest(group["runs"])
        found[key] = group
    return found


def _private(store: HubBucketStore) -> None:
    if not store.api.bucket_info(store.bucket_id).private:
        raise ValueError(f"{store.bucket_id} is public: track only to a private bucket")


def track(sources: list[export.Source], out: Path, rows: list[dict], secrets: export.Secrets,
          url: str | None = None, token: str | None = None) -> list[str]:
    """Upload each leaf of the exported runs in `out` (export() wrote it, `rows` its index), its
    summary.json last; a leaf already tracked is skipped, one taken by other runs refused.
    `url` (else each run's spec `track`, else DEFAULT) is the bucket, which must be private."""
    said: list[str] = []
    found = leaves(sources, out, rows, url, said)
    keep = secrets.with_values({v for g in found.values() for s, _ in g["sources"]
                                for v in export.run_secrets(s, secrets).values})
    stores: dict[str, HubBucketStore] = {}
    with tempfile.TemporaryDirectory() as tmp:
        for n, ((bucket, leaf), group) in enumerate(found.items()):
            validate_track_url(bucket)  # a malformed URL fails before any upload
            if bucket not in stores:
                stores[bucket] = HubBucketStore(bucket, token)
                _private(stores[bucket])
            store, local = stores[bucket], Path(tmp) / str(n)
            if store.first(f"{leaf}/summary.json") is not None:
                store.download([(f"{leaf}/summary.json", local / "old.json")])
                old = json.loads((local / "old.json").read_text()).get("legion") or {}
                if old.get("digest") != group["digest"]:
                    raise ValueError(f"{leaf}: tracked already with other runs, not overwritten")
                said.append(f"already tracked: {bucket}/{leaf}")
                continue
            retried = sum(bool(re.search(r"-r[1-9][0-9]*$", s.name)) for s, _ in group["sources"])
            export.put(local / "index.jsonl", "".join(json.dumps(r, default=str) + "\n"
                                                      for r in group["rows"]), keep)
            export.put(local / "manifest.json", json.dumps({
                "spec": group["spec"], "spec_digest": group["config"]["spec_digest"],
                "runs": group["runs"], "digest": group["digest"],
                "legion": legion.__version__}, indent=2), keep)
            export.put(local / "summary.json", json.dumps(
                summary(group["rows"], group["times"], group["config"], retried)
                | {"legion": {"digest": group["digest"]}}, indent=2, default=str), keep)
            if dirty := [p.name for p in local.iterdir() if keep.scrubber.found(p)]:
                raise ValueError(f"{leaf}: secrets remain in {dirty}, not tracked")
            files = [(p, f"{leaf}/{job}/{p.relative_to(out / job).as_posix()}")
                     for _, job in group["sources"]
                     for p in sorted((out / job).rglob("*")) if p.is_file()]
            store.upload(files + [(local / f, f"{leaf}/{f}") for f in ("index.jsonl",
                                                                         "manifest.json")])
            store.upload([(local / "summary.json", f"{leaf}/summary.json")])  # complete
            said.append(f"tracked: {bucket}/{leaf}")
        for store in stores.values():  # made public meanwhile
            _private(store)
    return said
