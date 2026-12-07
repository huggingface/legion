"""`legion export --track`: the exported runs uploaded to a bucket laid out for comparing evals
(docs/export.md "Track evals"):

    <model org>/<model name>/<revision>/<benchmark>/<mode>/<timestamp>/

One leaf per Legion arm (a sweep's `arm` axis) and config: the runs whose compiled specs match
once the run name, the task selector and the endpoint URLs are left out (an arm's problems share a
leaf). Its metrics are copied from what `legion results` computes. A leaf holds the runs' exported
jobs under runs/, their index.jsonl rows, manifest.json (the compiled spec) and summary.json,
uploaded last: a leaf without it is incomplete. A leaf is never
overwritten: its timestamp is its newest run's start, so the same runs make the same leaf (tracked
again, it is skipped) and a retried or new run makes a new one.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import legion
from legion import comparison, evidence, export, results
from legion.specrender import read_env_file
from legion.worker.sync import HubBucketStore

DEFAULT = "hf://buckets/HuggingFaceSwarms/swarm-evals"
REVISION = "main"  # a spec names no model revision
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


def _config(value, key: str | None = None):
    """The spec without what differs between a config's runs: endpoint URLs, task selectors."""
    if isinstance(value, dict):
        return {k: _config(v, k) for k, v in value.items()
                if k != "urls" and not (key == "task" and k == "selector")}
    if isinstance(value, list):
        return [_config(v) for v in value]
    return value


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def describe(spec: dict, planned: int | None = None) -> tuple[tuple[str, ...], dict]:
    """The leaf's path parts below the bucket (all but the timestamp), and the config fields
    summary.json records. `planned`: the run's planned agents, as its index rows give them."""
    types = spec.get("types") or {}
    if not types:
        raise ValueError(f"{spec.get('swarm')}: the spec has no agent types")
    first = types[min(types)]
    harbor = first.get("harbor") or {}
    task = (harbor.get("config") or {}).get("task") or {}  # harbor.task: the pinned record
    if not task.get("repo"):
        raise ValueError(f"{spec.get('swarm')}: no task repo to name the benchmark")
    models = sorted({str(t.get("model") or "") for t in types.values()})
    if len(models) == 1:
        org, _, name = models[0].rpartition("/")
        model = (export.segment(org or "unknown"), export.segment(name))
    else:  # types of different models: one leaf per set of models
        model = ("mixed", _digest(models)[:8])
    if planned is None and not spec.get("spawn"):  # as export.build_job counts them
        planned = sum(int(t.get("replicas") or 0) for t in types.values()) or None
    board = any("message_board" in ((t.get("harbor") or {}).get("resources") or {})
                for t in types.values()) or bool(spec.get("comms"))
    mode = spec.get("mode") or ("serial" if planned == 1 else "parallel" if planned and not board
                                else "team")  # a spec without `mode:`: as its agents run
    mode = "serial" if mode == "serial" else f"{mode}@{planned or 'dynamic'}"  # dynamic: spawned
    loop = first.get("loop") or {}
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
        "agents": planned,
        "agent_output_tokens": loop_while.get("agent_output_tokens"),
        "loop_until": loop_while.get("until"),
        "loop_max_rounds": loop_while.get("max_rounds"),
        "tools": sorted({tool for t in types.values()
                         for tool in ((t.get("harbor") or {}).get("config") or {}).get("tools") or []}),
        "message_board": board,
        "inference_endpoint": inference.get("urls") or inference.get("hf_router")
        or inference.get("hf_jobs"),
        # the pinned task (harbor.task) is per problem: only its dataset commit is config
        "spec_digest": _digest(_config({
            **{k: v for k, v in spec.items() if k != "swarm"},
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
        elif results._bundle(path) and results.load(path).ended_at is None:
            raise ValueError(f"{path}: the run has not ended")
        elif (receipt := export.load_json(export.safe_file(path, "attempt.json"))) and \
                isinstance(receipt, dict) and receipt.get("phase") in UNSETTLED:
            raise ValueError(f"{path}: the attempt is {receipt['phase']}, not settled yet")
        # shortcut: a Slurm or bucket run has no end marker to check; track it after `legion stop`


def scores(rows: list[dict]) -> tuple[dict | None, list[dict], int]:
    """The primary metric, every metric and the primary arm's task count of one arm's rows (as
    evidence.load_paths reads them), copied from what `legion results` computes on an export: its
    accuracy and reward summaries. The primary is the accuracy of the arm results takes as its
    default baseline."""
    rates = evidence.replay_rates(rows)
    accuracy = evidence.summarize(rows, **rates)
    metrics = [{"score_name": "reward", "scorer": "verifier", "reducer": arm, "name": name,
                "value": value[name]["mean"],
                "params": {"ci95": value[name]["ci95"], "tasks": value[name]["tasks"]},
                "stderr": None}  # results gives a bootstrap ci95, not a stderr
               for name, data in (("accuracy", accuracy),
                                  ("reward", evidence.summarize(rows, metric="reward", **rates)))
               for arm, value in data["arms"].items()]
    if not accuracy["arms"]:
        return None, metrics, 0
    head = comparison.default_baseline(accuracy["arms"])
    return (next(m for m in metrics if m["name"] == "accuracy" and m["reducer"] == head), metrics,
            accuracy["arms"][head]["tasks"])


def summary(rows: list[dict], scored: list[dict], times: list[tuple], config: dict) -> dict:
    """The leaf's summary.json, in the eval tracker's schema: `rows` its index rows, `scored` the
    same rows as `legion results` reads them."""
    primary, metrics, total = scores(scored)
    done = primary["params"]["tasks"] if primary else 0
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
        # a sample is a task, as legion results weights them; a scored one is completed
        "status": "success" if primary and done == total else "error",
        "total_samples": total, "scored_samples": done, "completed_samples": done,
        "model_length_samples": None, "model_length_fraction": None, "truncated_samples": None,
        "truncated_fraction": None, "stop_reasons": None,
        "error_types": dict(Counter(r["exception_type"] for r in rows if r.get("exception_type"))),
        "retried_samples": None,
        **{k: config[k] for k in ("mode", "arms", "spec_digest", "agents", "agent_output_tokens",
                                  "loop_until", "loop_max_rounds", "tools", "message_board",
                                  "inference_endpoint")},
    }
    return {"metadata": metadata, "primary_metric": primary, "metrics": metrics}


def leaves(sources: list[export.Source], out: Path, rows: list[dict],
           skipped: list[str]) -> dict[str, dict]:
    """Leaf path -> the leaf's sources, rows, times, spec and config. A sweep's attempts that are
    not their cell's selected one are left out; a run without a spec, a start time or a task repo
    is added to `skipped`."""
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
        try:
            parts, config = describe(spec, next(
                (r.get("planned_agents") for r in by_job.get(job, [])), None))
        except ValueError as e:
            skipped.append(f"not tracked: {e}")
            continue
        label = source.axes.get("arm")  # one leaf per arm, as legion results scores them
        group = groups.setdefault((parts, config["spec_digest"], label), {
            "sources": [], "spec": spec, "config": config, "start": None})
        group["start"] = max(group["start"] or started, started)
        group["sources"].append((source, job, started))
    found: dict[str, dict] = {}
    for (parts, _, label), group in sorted(groups.items(), key=lambda item: str(item[0])):
        key = "/".join((*parts, _stamp(group["start"])))
        if key in found:
            raise ValueError(f"{key}: two configs start in the same millisecond, not tracked")
        jobs = sorted(group["sources"], key=lambda s: s[1])
        group["config"]["arms"] = [label] if label is not None else []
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
          url: str | None = None) -> Iterator[str]:
    """Upload each leaf of the exported runs in `out` (export() wrote it, `rows` its index), its
    summary.json last; a leaf already tracked is skipped, one taken by other runs refused.
    `url` (else DEFAULT) is the bucket, which must be private. Yields a line per leaf as it goes,
    so the lines before a failure are still shown."""
    skipped: list[str] = []
    found = leaves(sources, out, rows, skipped)
    yield from skipped
    keep = secrets.with_values({v for g in found.values() for s, _ in g["sources"]
                                for v in export.run_secrets(s, secrets).values})
    scored = evidence.load_paths([out])  # as `legion results` reads an export
    bucket = url or DEFAULT
    store = HubBucketStore(bucket)
    _private(store)
    with tempfile.TemporaryDirectory() as tmp:
        for n, (leaf, group) in enumerate(found.items()):
            local = Path(tmp) / str(n)
            if store.first(f"{leaf}/summary.json") is not None:
                store.download([(f"{leaf}/summary.json", local / "old.json")])
                old = json.loads((local / "old.json").read_text()).get("legion") or {}
                if old.get("digest") != group["digest"]:
                    raise ValueError(f"{leaf}: tracked already with other runs, not overwritten")
                yield f"already tracked: {bucket}/{leaf}"
                continue
            jobs = {job for _, job in group["sources"]}
            export.put(local / "index.jsonl", "".join(json.dumps(r, default=str) + "\n"
                                                      for r in group["rows"]), keep)
            export.put(local / "manifest.json", json.dumps({
                "spec": group["spec"], "spec_digest": group["config"]["spec_digest"],
                "runs": group["runs"], "digest": group["digest"],
                "legion": legion.__version__}, indent=2), keep)
            export.put(local / "summary.json", json.dumps(
                summary(group["rows"], [r for r in scored if r["job"] in jobs], group["times"],
                        group["config"])
                | {"legion": {"digest": group["digest"]}}, indent=2, default=str), keep)
            if dirty := [p.name for p in local.iterdir() if keep.scrubber.found(p)]:
                raise ValueError(f"{leaf}: secrets remain in {dirty}, not tracked")
            files = [(p, f"{leaf}/runs/{job}/{p.relative_to(out / job).as_posix()}")
                     for _, job in group["sources"]
                     for p in sorted((out / job).rglob("*")) if p.is_file()]
            store.upload(files + [(local / f, f"{leaf}/{f}") for f in ("index.jsonl",
                                                                         "manifest.json")])
            store.upload([(local / "summary.json", f"{leaf}/summary.json")])  # complete
            yield f"tracked: {bucket}/{leaf}"
    _private(store)  # made public meanwhile
