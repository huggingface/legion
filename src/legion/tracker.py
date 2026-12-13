"""`legion export --push_to_hub`: the exported runs uploaded to a bucket laid out for comparing evals
(docs/export.md "Track evals"):

    <model org>/<model name>/<revision>/<benchmark>/<mode>/<timestamp>_<digest>/

One leaf per arm that `legion results` prints for the export (a parallel run's S1, Pass@k, ...
share one), its mode the runs' own `mode:`. Its metrics are copied from what `legion results`
computes. A leaf holds the runs' exported jobs under runs/, their index.jsonl rows,
manifest.json (the compiled specs) and summary.json, uploaded last: a leaf without it is
incomplete. A leaf is never
overwritten: its last part is its newest run's start and a digest of its runs and replay rates,
so the same runs keep their leaf name whatever Legion version exports them (tracked again, it is
skipped; refused if its runs ended later since), a retried or new run makes a new one, and two
exports of other runs or rates never share one, even run at once (bucket writes are not
transactional).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

from huggingface_hub import HfApi

import legion
from legion import evidence, export, results
from legion.buckets import bucket_url, resolve_bucket_id, validate_bucket_id
from legion.hub_retry import BucketBudget, bucket_budget
from legion.specrender import read_env_file
from legion.worker.sync import HubBucketStore

DEFAULT = "legion-evals"  # the bucket's name under HF_TOKEN's account, without --hub_bucket_id
EXPORT_BUCKET_TIMEOUT = 3600.0  # control-plane budget per exported leaf
EXPORT_BUCKET_REQUEST_TIMEOUT = 120.0  # cap a single control-plane request
REVISION = "main"  # the path's revision when the spec pins none (`inference.revision`; metadata: null)
UNSETTLED = export.UNSETTLED | {"pending"}  # a sweep cell's status before it has an outcome


def compiled(source: export.Source) -> tuple[dict | None, str | None]:
    """The run's compiled spec and where it came from: the controller's checkpoint (a bucket
    run), a local bundle's run.json, or a Slurm run's experiment/spec.yaml compiled here
    (offline, without the pinned task or tool bundle, with its staged folders' content hash as
    `legion launch` packs them); None: no spec."""
    if source.spec:
        return source.spec, "checkpoint"
    if (root := source.run_dir) is None:
        return None, None
    if (doc := results._bundle(root)) and doc.get("spec"):
        return doc["spec"], "run.json"
    import yaml

    from legion.harbor.spec import Spec, compile_spec, pack_folders  # Harbor: only Slurm needs it

    env: dict[str, str] = {}
    for name in ("cluster.env", "run.env"):  # later wins, as legion.results reads them
        if path := export.safe_file(root, name):
            env |= read_env_file(path)
    if not (path := export.safe_file(root, "experiment/spec.yaml")):
        return None, None  # a sweep cell whose setup failed before staging its experiment
    try:
        spec = Spec.load(path, env)
        folders = pack_folders(*(_staged(root, spec, f) for f in ("tools_dir", "resources_dir")))
        swarm = compile_spec(spec, spec.task.model_dump(mode="json"), folders=folders.version)
        return swarm.model_dump(mode="json", by_alias=True, exclude_none=True), "experiment/spec.yaml"
    # a failed attempt's spec, or folders outside the run or unreadable: skip its run, not all
    except (ValueError, OSError, yaml.YAMLError) as e:
        why = e.args[0][0][2] if isinstance(e, shutil.Error) else str(e)  # copytree's, per file
        raise ValueError(f"{source.name} (broken spec: {why.splitlines()[0]})") from e


def _staged(root: Path, spec, field: str) -> Path:
    """The spec's `field` folder, hashed into its spec_digest: legion's built-in one unless the
    spec sets it, and then only a folder inside the run, as export reads (a missing one is left
    out). Spec.load resolved the path, so a link out of the run lands outside it."""
    path, inside = getattr(spec, field), root.resolve()
    if path == type(spec).model_fields[field].default.resolve():
        return path
    if not (path.is_relative_to(inside)
            and (not path.exists() or export.safe_dir(root, path.relative_to(inside)))):
        raise ValueError(f"{field}: {path} is not a folder inside the run")
    return path


# what differs between a config's runs: endpoint URLs, board Spaces, and the paths of the folders
# a Slurm sweep stages per cell (their content hash, `harbor.folders`, stays in)
VOLATILE = ("urls", "space_id", "tools_dir", "resources_dir")


def _config(value, key: str | None = None):
    """The spec without what differs between a config's runs: VOLATILE keys and task selectors."""
    if isinstance(value, dict):
        return {k: _config(v, k) for k, v in value.items()
                if k not in VOLATILE and not (key == "task" and k == "selector")}
    if isinstance(value, list):
        return [_config(v) for v in value]
    return value


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _agree(fields: list[dict]) -> dict:
    """The fields as the dicts give them; one they disagree on is null."""
    return {k: v if all(f[k] == v for f in fields) else None for k, v in fields[0].items()}


def describe(spec: dict, planned: int | None) -> tuple[tuple[str, ...], dict]:
    """The leaf's path parts below the bucket (all but the timestamp), and the config fields
    summary.json records. `planned`: the run's planned agents, as its index rows give them."""
    types = spec.get("types") or {}
    if not types:
        raise ValueError(f"{spec.get('swarm')}: the spec has no agent types")
    if not spec.get("mode"):
        raise ValueError(f"{spec.get('swarm')}: the spec has no mode:")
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
    board = any("message_board" in ((t.get("harbor") or {}).get("resources") or {})
                for t in types.values()) or bool(spec.get("comms"))
    mode = "serial" if spec["mode"] == "serial" else f"{spec['mode']}@{planned or 'dynamic'}"
    repo = task["repo"].rstrip("/")
    name = (task.get("dataset") or repo).split("@")[0]  # a dataset is name@version
    benchmark = export.segment(name.rsplit("/", 1)[-1])

    def settings(t: dict) -> dict:  # one type's: null in the run's when its types disagree
        resolved = t.get("resolved_model") or {}
        inference = (resolved.get("inference") or t.get("inference")
                     or spec.get("inference") or {})
        loop_while = (t.get("loop") or {}).get("while") or {}
        return {
            "backend": "vllm" if inference.get("api_format") == "vllm_chat_completions" or (
                inference.get("hf_jobs") and inference.get("api_format") == "openai_chat_completions")
            else inference.get("api_format"),
            "reasoning_effort": inference.get("reasoning_effort"),
            # the window the servers serve, as the controller pins it, else the spec's
            "context_length": (t.get("resolved_model") or {}).get("context_window")
            or inference.get("context_window"),
            "max_tokens": inference.get("max_tokens"),
            "revision": inference.get("revision"),  # only as the spec pins it, never guessed
            # the sampling Pi sent, as the controller pinned it (the Hub's defaults included),
            # else the spec's
            **{k: resolved[k] if resolved.get(k) is not None else inference.get(k)
               for k in ("temperature", "top_p", "top_k")},
            "agent_output_tokens": loop_while.get("agent_output_tokens"),
            "loop_until": loop_while.get("until"),
            "loop_max_rounds": loop_while.get("max_rounds"),
            # the router or the HF Jobs servers legion starts; null for `urls`, which on Slurm
            # are the run's node addresses, not config
            "inference_endpoint": next(({k: inference[k]} for k in ("hf_router", "hf_jobs")
                                        if inference.get(k) is not None), None)}

    config = {
        "model_id": models[0] if len(models) == 1 else models,
        **_agree([settings(t) for t in types.values()]),
        "dataset_path": repo.split("/datasets/", 1)[-1],
        "dataset_revision": task.get("revision"),
        "dataset_config": task.get("dataset"),
        "task": benchmark,
        "mode": mode,
        "agents": planned,
        "stop_on_success": bool(spec.get("stop_on_success")),
        "tools": sorted({tool for t in types.values()
                         for tool in ((t.get("harbor") or {}).get("config") or {}).get("tools") or []}),
        "message_board": board,
        # the pinned task (harbor.task) is per problem: only its dataset commit is config
        "spec_digest": _digest(_config({
            **{k: v for k, v in spec.items() if k != "swarm"},
            "types": {n: {**t, "harbor": {
                **{k: v for k, v in (t.get("harbor") or {}).items() if k != "task"},
                "task_commit": (((t.get("harbor") or {}).get("task") or {}).get("task")
                                or {}).get("git_commit_id")}} for n, t in types.items()}})),
    }
    revision = export.segment(config["revision"]) if config["revision"] else REVISION
    return (*model, revision, benchmark, mode), config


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


def primary_arm(mode: str, label: str | None, names: set[str] = frozenset()) -> str | None:
    """The arm whose accuracy is a leaf's primary metric, by its mode: `serial`, `Pass@k` for
    parallel@k (every parallel run has it, races included), `Team@k`; None for another mode.
    `label`: the runs' sweep arm, which results puts before a parallel run's arms and in place
    of any other run's. `names`: the leaf's arms, as results names them; a spawned team's
    (team@dynamic) is the one Team@k of the agents it saw, None when there are several."""
    base, _, k = mode.partition("@")
    if base == "team" and k == "dynamic" and not label:
        teams = [n for n in names if n.startswith("Team@")]
        return teams[0] if len(teams) == 1 else None
    name = {"serial": "serial", "parallel": f"Pass@{k}", "team": f"Team@{k}"}.get(base)
    if not (name and label):
        return name
    if base != "parallel":
        return label
    return name if label == base else f"{label} {name}"


def scores(rows: list[dict], head: str) -> tuple[dict | None, list[dict], int, dict]:
    """The primary metric (the accuracy of arm `head`), every metric, the primary arm's task
    count and the token rates of a leaf's rows (as evidence.load_paths reads them), copied from
    what `legion results` computes on an export: its accuracy and reward summaries, and each
    arm's derived latency and token means."""
    rates = evidence.replay_rates(rows)
    accuracy = evidence.summarize(rows, **rates)
    reward = evidence.summarize(rows, metric="reward", **rates)
    metrics = [{"score_name": "reward", "scorer": "verifier", "reducer": arm, "name": name,
                "value": value[name]["mean"],
                "params": {"ci95": value[name]["ci95"], "tasks": value[name]["tasks"]}}
               for name, data in (("accuracy", accuracy), ("reward", reward))
               for arm, value in data["arms"].items()]
    # An arm's latency and tokens are the same by either metric; the reward-only arm (a parallel
    # run's Parallel@k) adds its own.
    costs = accuracy["arms"] | {arm: v for arm, v in reward["arms"].items() if arm not in accuracy["arms"]}
    metrics += [{"score_name": name, "scorer": "legion", "reducer": arm, "name": name,
                 "value": mean, "params": params}
                for arm, v in costs.items() for name, mean, params in (
                    ("latency_s", v["latency_s"]["mean"],
                     {k: v["latency_s"][k] for k in ("median", "ci95", "tasks")}),
                    ("output_tokens", v["tokens"]["output_mean"], {}),
                    ("total_tokens", v["tokens"]["total_mean"], {}))]
    if head not in accuracy["arms"]:
        return None, metrics, 0, accuracy["rates"]
    return (next(m for m in metrics if m["name"] == "accuracy" and m["reducer"] == head), metrics,
            accuracy["arms"][head]["tasks"], accuracy["rates"])


def summary(scored: list[dict], times: list[tuple], config: dict, head: str) -> dict:
    """The leaf's summary.json, in the eval tracker's schema: `scored` its index rows as
    `legion results` reads them, `head` the primary arm."""
    primary, metrics, total, rates = scores(scored, head)
    done = primary["params"]["tasks"] if primary else 0
    starts = [start for start, _ in times if start]
    ends = [datetime.fromisoformat(end) for _, end in times if end]
    ends = [end for end in ends if end.timestamp()]  # the epoch: an export's "not known"
    metadata = {
        **{k: config[k] for k in ("model_id", "revision", "backend", "reasoning_effort", "temperature",
                                  "top_p", "top_k", "context_length", "max_tokens",
                                  "dataset_path", "dataset_revision", "dataset_config", "task")},
        "started_at": min(starts).isoformat() if starts else None,
        "completed_at": max(ends).isoformat() if ends else None,
        # a sample is a task, as legion results weights them
        "status": "success" if primary and done == total else "error",
        "total_samples": total, "scored_samples": done, "rates": rates,
        **{k: config[k] for k in ("mode", "arms", "spec_digest", "agents", "agent_output_tokens",
                                  "loop_until", "loop_max_rounds", "tools", "message_board",
                                  "stop_on_success", "inference_endpoint")},
    }
    return {"metadata": metadata, "primary_metric": primary, "metrics": metrics}


def leaves(sources: list[export.Source], out: Path, rows: list[dict], scored: list[dict],
           skipped: list[str]) -> list[dict]:
    """Each leaf's path (but the digest track() adds), sources, rows, times, specs and config:
    one per arm `legion results` prints for the export (`scored`: its rows as results reads
    them), runs whose rows make several arms (a parallel run's S1, Pass@k, ...) joining them
    into one leaf. A sweep's attempts that are not their cell's selected one are left out. A run without a spec, `mode:` or task
    repo is added to `skipped`, and so is its arm, or an arm whose runs need two paths."""
    by_job: dict[str, list[dict]] = {}
    for row in rows:
        by_job.setdefault(row["job"], []).append(row)
    scored_by_job: dict[str, list[dict]] = {}
    for row in scored:
        scored_by_job.setdefault(row["job"], []).append(row)
    runs: dict[str, tuple] = {}  # job -> source, spec, its origin, path parts, config, start
    arms: list[tuple[set, list]] = []  # results' arm names -> their runs
    for source in sources:
        if source.selected is False:
            continue
        if source.status in UNSETTLED:
            raise ValueError(f"{source.name}: {source.status}, not tracked")
        job = export.job_name(source)
        names = set(evidence.summarize(scored_by_job.get(job, []), draws=1)["arms"])
        hit = [a for a in arms if a[0] & names]
        arms = [a for a in arms if a not in hit] + [
            (names.union(*(a[0] for a in hit)), [job, *(j for a in hit for j in a[1])])]
        try:
            spec, origin = compiled(source)
            if spec is None:
                raise ValueError(f"{source.name} (no spec)")
            parts, config = describe(spec, next(
                (r.get("planned_agents") for r in by_job.get(job, [])), None))
        except ValueError as e:
            skipped.append(f"not tracked: {e}")
            continue
        runs[job] = (source, spec, origin, parts, config, _started(source, out / job))
    empty = [jobs[0] for names, jobs in arms if not names and jobs[0] in runs]
    arms = [a for a in arms if a[0]]
    for job in empty:  # results scores none of its rows (no Trial ran): its path's arm, if one
        here = (runs[job][3], runs[job][0].axes.get("arm"))
        fit = [a for a in arms if any(j in runs and (runs[j][3], runs[j][0].axes.get("arm")) == here
                                      for j in a[1])]
        if len(fit) == 1:
            fit[0][1].append(job)
        else:
            skipped.append(f"not tracked: {runs[job][0].name} (no scored rows)")
    found: list[dict] = []
    for names, jobs in sorted(arms, key=lambda a: sorted(a[0])):
        label = ", ".join(sorted(names))
        if missing := [j for j in jobs if j not in runs]:
            skipped.append(f"not tracked: arm {label} (its run {missing[0]} is not tracked)")
            continue
        if len(paths := {runs[j][3] for j in jobs}) > 1:
            skipped.append(f"not tracked: arm {label} spans {sorted('/'.join(p) for p in paths)}"
                           ": export them separately")
            continue
        if not (starts := [runs[j][5] for j in jobs if runs[j][5]]):
            skipped.append(f"not tracked: arm {label} (no start time)")
            continue
        head = primary_arm((path := paths.pop())[-1], runs[jobs[0]][0].axes.get("arm"), names)
        if head not in names:
            skipped.append(f"not tracked: arm {label} (no primary arm {head + ' ' if head else ''}"
                           f"for {path[-1]})")
            continue
        jobs.sort()
        configs = [runs[j][4] for j in jobs]
        config = _agree(configs)  # a field the runs disagree on is null
        if pooled := sorted(k for k, v in config.items()
                            if v is None and any(c[k] is not None for c in configs)):
            skipped.append(f"note: arm {label} pools runs whose {', '.join(pooled)} differ (null)")
        found.append({
            "prefix": "/".join((*path, _stamp(max(starts)))), "head": head,
            "sources": [(runs[j][0], j) for j in jobs], "config": config | {"arms": sorted(names)},
            "rows": [r for j in jobs for r in by_job.get(j, [])],
            "times": [(runs[j][5], (export.load_json(out / j / "result.json") or {}).get(
                "finished_at")) for j in jobs],
            "specs": {runs[j][4]["spec_digest"]: runs[j][1] for j in jobs},
            "runs": [[j, runs[j][0].name, runs[j][0].status, runs[j][4]["spec_digest"],
                      runs[j][2]] for j in jobs]})
    return found


def check_bucket_id(bucket_id: str) -> str:
    """--hub_bucket_id as a spec's `bucket_id` takes it: `NS/NAME`, or a bare `NAME` under
    HF_TOKEN's account; no hf://buckets/ URL and no prefix inside the bucket."""
    message = (f"--hub_bucket_id {bucket_id!r}: give the bucket as NS/NAME or NAME, "
               "without hf://buckets/ or a prefix")
    try:
        if bucket_id:  # validate_bucket_id lets a spec's empty one mean "no bucket"
            return validate_bucket_id(bucket_id)
    except ValueError:
        pass
    raise ValueError(message)


def _private(store: HubBucketStore) -> None:
    if not store.api.bucket_info(store.bucket_id).private:
        raise ValueError(f"{store.bucket_id} is public: track only to a private bucket")


def bucket(bucket_id: str | None = None, token: str | None = None) -> HubBucketStore:
    """The tracker's bucket: `bucket_id` (NS/NAME, or NAME under HF_TOKEN's account), else
    <whoami>/legion-evals. It is created private when missing; a public one is refused."""
    qualified = resolve_bucket_id(check_bucket_id(DEFAULT if bucket_id is None else bucket_id), "", HfApi(token=token))
    store = HubBucketStore(bucket_url(qualified), token)
    store.api.create_bucket(qualified, private=True, exist_ok=True)  # an existing one: as it is
    _private(store)
    return store


def track(sources: list[export.Source], out: Path, rows: list[dict], secrets: export.Secrets,
          store: HubBucketStore) -> Iterator[str]:
    """Upload each leaf of the exported runs in `out` (export() wrote it, `rows` its index) to
    `store` (bucket() made it), its summary.json last; a leaf already tracked is skipped, one
    whose digest names other runs, or whose runs have ended later since, refused, one with no scored task skipped. Yields a line per
    leaf as it goes, so the lines before a failure are still shown."""
    skipped: list[str] = []
    scored = evidence.load_paths([out])  # as `legion results` reads an export
    found = leaves(sources, out, rows, scored, skipped)
    yield from skipped
    keep = secrets.with_values({v for g in found for s, _ in g["sources"]
                                for v in export.run_secrets(s, secrets).values})
    url = f"hf://buckets/{store.bucket_id}"
    _private(store)  # made public since bucket() checked it
    with tempfile.TemporaryDirectory() as tmp:
        for n, group in enumerate(found):
            local = Path(tmp) / str(n)
            jobs = {job for _, job in group["sources"]}
            doc = summary([r for r in scored if r["job"] in jobs], group["times"], group["config"],
                          group["head"])
            if not (done := doc["metadata"]["scored_samples"]):  # an empty leaf: nothing to compare
                yield (f"not tracked: arm {', '.join(group['config']['arms'])} ({done} scored "
                       f"tasks of {doc['metadata']['total_samples']})")
                continue
            # the runs and the rates their latency is at, not the bytes: a newer Legion, its
            # recompiled specs or other redactions export the same runs into the same leaf
            digest = _digest([r[:3] for r in group["runs"]] + [doc["metadata"]["rates"]])
            export.put(local / "manifest.json", json.dumps(
                {"specs": group["specs"], "runs": group["runs"], "legion": legion.__version__,
                 "digest": digest}, indent=2), keep)
            export.put(local / "summary.json", json.dumps(
                doc | {"legion": {"digest": digest}}, indent=2, default=str), keep)
            export.put(local / "index.jsonl", "".join(json.dumps(r, default=str) + "\n"
                                                      for r in group["rows"]), keep)
            files = [(p, f"runs/{job}/{p.relative_to(out / job).as_posix()}")
                     for _, job in group["sources"]
                     for p in sorted((out / job).rglob("*")) if p.is_file()]
            leaf = f"{group['prefix']}_{digest[:8]}"
            if store.first(f"{leaf}/summary.json") is not None:
                store.download([(f"{leaf}/summary.json", local / "old.json")])
                old = json.loads((local / "old.json").read_text())
                if (old.get("legion") or {}).get("digest") != digest:
                    raise ValueError(f"{leaf}: tracked already with other runs, not overwritten")
                if old["metadata"]["completed_at"] != doc["metadata"]["completed_at"]:  # resumed
                    raise ValueError(f"{leaf}: tracked before its runs' last trial ended, not "
                                     "overwritten: delete it to track them again")
                yield f"already tracked: {url}/{leaf}"
                continue
            if dirty := [p.name for p in local.iterdir() if keep.scrubber.found(p)]:
                raise ValueError(f"{leaf}: secrets remain in {dirty}, not tracked")
            with bucket_budget(BucketBudget(EXPORT_BUCKET_TIMEOUT, request_timeout=EXPORT_BUCKET_REQUEST_TIMEOUT)):
                store.upload([(p, f"{leaf}/{r}") for p, r in files] + [
                    (local / f, f"{leaf}/{f}") for f in ("index.jsonl", "manifest.json")])
            store.upload([(local / "summary.json", f"{leaf}/summary.json")])  # complete
            yield f"tracked: {url}/{leaf}"
    _private(store)  # made public meanwhile
