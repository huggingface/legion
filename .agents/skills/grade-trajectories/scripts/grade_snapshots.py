#!/usr/bin/env python3
"""Grade one Legion export's Git history with the original Harbor task verifier."""

import argparse
import asyncio
import hashlib
import json
import math
import re
import shlex
import shutil
import sys
import tempfile
import uuid
from bisect import bisect_left
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from harbor.agents.nop import NopAgent
from harbor.models.task.id import GitTaskId
from harbor.models.task.task import Task
from harbor.models.trial.config import TrialConfig
from harbor.trial.trial import Trial

from legion import latency
from legion.export import load_json
from legion.git_bundle import BUNDLE, git
from legion.harbor.envs import ENVIRONMENTS
from legion.harbor.results import safe_error, write_json
from legion.harbor.sources import ResolvedTask, download_task
from legion.harbor.verifier import VERIFIER
from legion.harbor.workspace_snapshots import (
    EXCLUDES,
    GIT_ENV,
    MAX_FILE_BYTES,
    PRIVATE_EXCLUDES,
    SNAPSHOT_REF,
)
from legion.redact import copy_scrubbed, safe_file
from legion.results import TRAJECTORY_FORMAT
from legion.secrets_file import secret_env

TEAM_REF = "refs/heads/main"
SHA = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")


@dataclass(frozen=True)
class Commit:
    sha: str
    timestamp: float


def sample(commits: list[Commit], count: int, spacing: str, started_at: float) -> list[Commit]:
    """Choose distinct tips near evenly spaced run times, with HEAD last."""
    if count < 1 or not commits or spacing not in ("time", "log-time"):
        raise ValueError("sampling requires commits, a positive count and a known spacing")
    head = commits[-1]
    available = sorted(commits[:-1], key=lambda c: c.timestamp)
    take = min(count, len(commits))
    if take == 1:
        return [head]
    if take == len(commits):
        return [*available, head]
    transform = math.log1p if spacing == "log-time" else float
    coordinates = [transform(max(0, c.timestamp - started_at)) for c in available]
    span = transform(max(0, available[-1].timestamp - started_at, head.timestamp - started_at))
    selected, low = [], 0
    for i in range(take - 1):
        target = span * i / (take - 1)
        high = len(available) - (take - 1 - i)
        right = min(bisect_left(coordinates, target, low, high + 1), high)
        best = min(range(max(low, right - 1), right + 1), key=lambda j: abs(coordinates[j] - target))
        selected.append(available[best])
        low = best + 1
    return [*selected, head]


def history(repo: Path, seed: str | None, pushes: list | None = None) -> tuple[list[Commit], str]:
    """A merge's first parent need never have been published on a team's main branch."""
    def query(*args):
        return git("-C", str(repo), *args, text=True, capture_output=True).stdout.splitlines()

    def log(ref, *args):
        for line in query("log", "--format=%H %ct", *args, ref):
            sha, timestamp = line.split()
            yield Commit(sha, int(timestamp))

    refs = query("for-each-ref", "--format=%(refname)")
    if TEAM_REF not in refs:
        if SNAPSHOT_REF not in refs:
            raise ValueError("bundle has no main or snapshots branch")
        return list(log(SNAPSHOT_REF, "--first-parent", "--reverse")), SNAPSHOT_REF

    head = next(log(TEAM_REF, "-1"))
    if seed is not None and not SHA.fullmatch(seed):
        raise ValueError("invalid team seed")
    if head.sha == seed:
        return [head], TEAM_REF
    if pushes is None:
        print("No push log. Sampling only the known seed and HEAD.", file=sys.stderr)
        initial = [next(log(seed, "-1"))] if seed else []
        return [*initial, head], TEAM_REF

    updates = {}
    for push in pushes:
        if push["accepted"] is True and (change := push["changed"].get(TEAM_REF)):
            old, new = change
            at = datetime.fromisoformat(push["at"])
            if at.tzinfo is None or not SHA.fullmatch(new) or (old is not None and not SHA.fullmatch(old)):
                raise ValueError("invalid main update in push history")
            updates[new] = old, at.timestamp()
    chain, sha = [], head.sha
    while sha in updates:
        previous, timestamp = updates.pop(sha)
        chain.append(Commit(sha, timestamp))
        sha = previous
    if not chain or (seed and sha != seed) or any(c.sha == sha for c in chain):
        raise ValueError("main push history does not connect HEAD to its seed")
    if sha:
        chain.append(next(log(sha, "-1")))
    return chain[::-1], TEAM_REF


def metadata(path: Path) -> dict:
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise TypeError(f"{path} must contain a JSON object")
    return data


def replay(job: Path, commits: list[Commit], summaries: list, started: float) -> dict:
    meta = metadata(job / "latency.json")
    rates = latency.recorded_rates(meta)
    path = safe_file(job, "board.jsonl")
    for trial in sorted(job.iterdir()):
        if path is not None:
            break
        path = safe_file(job, trial.name + "/artifacts/legion/board.jsonl")
    if meta.get("board") and path is None:
        raise ValueError("missing board.jsonl required by latency.json")
    board = latency.Board(path)
    if board.skipped or (meta.get("skipped") or {}).get("board.jsonl") or any(
            not math.isfinite(at) for _, at in board.messages.values()):
        raise ValueError("malformed board.jsonl evidence")
    ordered = sorted(commits, key=lambda c: c.timestamp)
    clocks = latency.summarize_at((c.timestamp for c in ordered), summaries, board, **rates)
    points = dict(zip(ordered, clocks, strict=True))
    return {
        "format": TRAJECTORY_FORMAT, "head": commits[-1].sha, **rates,
        "started_at": datetime.fromtimestamp(started, UTC).isoformat(),
        "latency_evidence": {
            "board": path is not None, "missing_sessions": meta.get("missing_sessions", []),
            "incomplete_agents": meta.get("incomplete_agents", []), "skipped": meta.get("skipped", {}),
        },
        "snapshots": [{"commit": c.sha, "timestamp": c.timestamp,
                       "wall_s": max(0, c.timestamp - started), **points[c]} for c in commits],
    }


def task_fingerprint(task: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(task.rglob("*")):
        if path.is_file() and ".git" not in path.relative_to(task).parts:
            digest.update(path.relative_to(task).as_posix().encode() + b"\0")
            with path.open("rb") as stream:
                digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def prepare(repo: Path, commit: str, seed: str | None, stage: Path):
    """Keep the checkout independent of other concurrent Trials and omit its Git plumbing."""
    tree = stage / "tree"
    git("clone", "--quiet", "--shared", "--no-checkout", str(repo), str(tree), capture_output=True)
    git("-C", str(tree), "checkout", "--quiet", "--detach", commit, capture_output=True)
    shutil.rmtree(tree / ".git")
    if seed:
        paths = git("-C", str(repo), "diff", "--name-only", "--no-renames", "--diff-filter=D",
                    "-z", seed, commit, "--", capture_output=True).stdout
        (stage / "paths").write_bytes(paths)


def solo_paths() -> str:
    """Match the recorder's selection. Image files beyond its scope must survive restore."""
    private = shlex.join(f":(exclude,glob)**/{p}{'**' if p.endswith('/') else ''}" for p in PRIVATE_EXCLUDES)
    return rf"""
        {GIT_ENV}
        git init -q --bare "$stage/repo"
        git --git-dir="$stage/repo" --work-tree="$PWD" ls-files -z --others --exclude-standard \
            {shlex.join("--exclude=" + p for p in EXCLUDES)} -- . {private} > "$stage/candidates"
        if [[ -e .git ]]; then
            git ls-files -z --cached -- . {private} >> "$stage/candidates" 2>/dev/null || :
        fi
        export LC_ALL=C
        find . -name .git -prune -o \( -type l -o -type f -size -{MAX_FILE_BYTES + 1}c \) \
            -printf '%P\0' | sort -zu > "$stage/eligible"
        sort -zu "$stage/candidates" | comm -z -12 - "$stage/eligible" > "$stage/paths"
    """


class SnapshotAgent(NopAgent):
    """Overlay a submission in a fresh task image without making a model call."""

    def __init__(self, *, repository, commit, workspace, ref, seed, **kwargs):
        super().__init__(**kwargs)
        self.workspace = PurePosixPath(workspace)
        if not self.workspace.is_absolute() or ".." in self.workspace.parts or len(self.workspace.parts) < 2:
            raise ValueError("workspace must be an absolute container path beneath /")
        self.repo, self.commit, self.seed, self.ref = Path(repository), commit, seed, ref

    async def run(self, instruction, environment, context):
        stage = f"/tmp/legion-grade-{uuid.uuid4().hex}"
        await environment.ensure_dirs([self.workspace, PurePosixPath(stage)])
        with tempfile.TemporaryDirectory() as folder:
            await asyncio.to_thread(prepare, self.repo, self.commit, self.seed, Path(folder))
            await environment.upload_dir(Path(folder), stage)
        # Only remove leaves. Never traverse image links or descend into a nested checkout.
        command = rf"""
            set -eo pipefail
            stage={stage}
            trap 'rm -rf -- "$stage"' EXIT
            cd -- {shlex.quote(str(self.workspace))}
            test "$(pwd -P)" != /
            {solo_paths() if self.ref == SNAPSHOT_REF else ""}
            if [[ -f "$stage/paths" ]]; then
                while IFS= read -r -d '' path; do
                    parent=$path
                    while [[ "$parent" == */* ]]; do
                        parent=${{parent%/*}}
                        if [[ -L "$parent" || -e "$parent/.git" ]]; then continue 2; fi
                    done
                    if [[ -L "$path" || -f "$path" ]]; then
                        rm -f -- "$path"
                        while [[ "$path" == */* ]]; do
                            path=${{path%/*}}
                            rmdir -- "$path" 2>/dev/null || break
                        done
                    fi
                done < "$stage/paths"
            fi
            cp -RP --remove-destination "$stage/tree/." .
        """
        result = await environment.exec("bash -c " + shlex.quote(command), timeout_sec=60)
        if result.return_code:
            raise RuntimeError(f"snapshot restore failed (exit {result.return_code})")


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


async def grade(sha, task, cache, args, restore):
    with tempfile.TemporaryDirectory() as tmp:
        config = TrialConfig(
            task={"path": task}, trials_dir=Path(tmp), trial_name=f"snapshot-{sha[:12]}-{uuid.uuid4().hex[:8]}",
            agent={"import_path": f"{__name__}:SnapshotAgent", "kwargs": {**restore, "commit": sha}},
            environment={"import_path": ENVIRONMENTS[args.engine]},
            verifier={"import_path": VERIFIER, "kwargs": {"secrets": args.verifier_secret}},
        )
        try:
            trial = await Trial.create(config)
            result = await trial.run()
            failure = result.exception_info or next(
                (step.exception_info for step in result.step_results or [] if step.exception_info), None)
            if failure:
                raise RuntimeError(f"{failure.exception_type}: {failure.exception_message}")
            rewards = result.verifier_result.rewards if result.verifier_result else None
            reward = (rewards or {}).get(args.reward_key)
            if not finite(reward):
                raise ValueError(f"verifier did not return a finite {args.reward_key!r}")
            return reward
        except Exception:
            source = config.trials_dir / config.trial_name
            try:
                await asyncio.to_thread(copy_scrubbed, source, cache / sha / source.name,
                                        ("trial.log", "result.json", "exception.txt", "verifier",
                                         "steps/*/verifier"), secret_env().values())
            except OSError as exc:
                print(f"{sha}: diagnostics not retained ({type(exc).__name__})", file=sys.stderr)
            raise


async def score(data, cache, args, manifest, restore):
    errors = data["grading_errors"] = {}
    pending = []
    for point in data["snapshots"]:
        sha = point["commit"]
        receipt = load_json(cache / f"{sha}.json")
        receipt = receipt if isinstance(receipt, dict) else {}
        point["reward"] = None
        if finite(receipt.get("reward")):
            point["reward"] = receipt["reward"]
        elif not args.retry_errors and receipt.get("status") == "error" and isinstance(receipt.get("error"), str):
            errors[sha] = receipt["error"]
        else:
            pending.append(point)
    if pending and not args.dry_run:
        cache.mkdir(parents=True, exist_ok=True)
        if args.task:
            task = args.task.resolve()
        else:
            pinned = ResolvedTask(GitTaskId.model_validate(manifest["task"]),
                                  manifest["registry_commit"], manifest["dataset"])
            task = await download_task(pinned, cache.parent / "tasks")
        environment = Task(task).config.environment
        if environment.os != "linux":
            raise ValueError("snapshot grading requires a Linux Harbor task")
        restore["workspace"] = restore["workspace"] or environment.workdir or "/workspace"
        workers = asyncio.Semaphore(args.workers)

        async def one(point):
            sha = point["commit"]
            async with workers:
                try:
                    point["reward"] = await grade(sha, task, cache, args, restore)
                    receipt = {"reward": point["reward"]}
                except Exception as exc:  # noqa: BLE001 - continue with the other snapshots
                    errors[sha] = safe_error(exc, secret_env().values())
                    print(f"{sha}: {errors[sha]}", file=sys.stderr)
                    receipt = {"status": "error", "error": errors[sha]}
                write_json(cache / f"{sha}.json", receipt)

        await asyncio.gather(*(one(point) for point in pending))
    data["complete"] = all(point["reward"] is not None for point in data["snapshots"])


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path, help="export job directory containing latency.jsonl")
    parser.add_argument("--bundle", type=Path, help=f"override the job's {BUNDLE}")
    parser.add_argument("--task", type=Path, help="override the pinned task with a Harbor task directory")
    parser.add_argument("--workspace", help="absolute workspace path in the task image")
    parser.add_argument("--max-snapshots", type=int, default=12)
    parser.add_argument("--spacing", choices=("time", "log-time"), default="time")
    parser.add_argument("--reward-key", default="reward")
    parser.add_argument("--verifier-secret", action="append", default=[], help="host variable name (repeatable)")
    parser.add_argument("--retry-errors", action="store_true", help="retry previously failed grades")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and cached grades")
    parser.add_argument("--workers", type=int, default=1, help="concurrent Harbor Trials on one node")
    parser.add_argument("--engine", choices=("docker", "podman"), default="podman")
    args = parser.parse_args(argv)
    if min(args.max_snapshots, args.workers) < 1:
        parser.error("--max-snapshots and --workers must be positive")
    return args


async def run(args) -> int:
    job = args.job.resolve()
    bundle = (args.bundle or job / BUNDLE).resolve()
    record = job / "latency.jsonl"
    if not bundle.is_file() or not record.is_file():
        raise ValueError("the job needs a Git bundle and latency.jsonl; see docs/export.md")
    summaries = latency.read_summaries(record)
    meta = metadata(job / "snapshot-task.json")
    manifest = meta.get("manifest")
    if args.task and not (args.task / "task.toml").is_file():
        raise ValueError("--task must contain task.toml")
    identity = task_fingerprint(args.task) if args.task else manifest
    commit = metadata(bundle.with_name("commit.json"))
    repository = metadata(bundle.with_name("repository.json"))
    seed = commit.get("seed_commit") or repository.get("seed_commit")
    pushes = repository.get("pushes")
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp) / "repo.git"
        git("clone", "--quiet", "--mirror", str(bundle), str(repo), capture_output=True)
        commits, ref = history(repo, seed, pushes)
        source = "first_parent"
        if ref == TEAM_REF:
            source = "seed_head" if pushes is None else "push_log"
            if pushes is not None and not seed and len(commits) > 1:
                seed = commits[0].sha
        started = meta.get("started_at")
        if started is None:
            started = min((row["ts"] for stream in summaries if stream[0]["agent"] != latency.SELECTOR
                           for row in stream[1:]), default=commits[0].timestamp)
        selected = sample(commits, args.max_snapshots, args.spacing, started)
        data = replay(job, selected, summaries, started) | {"ref": ref, "history": source}
        if not identity and not args.dry_run:
            raise ValueError("no pinned task in the export; provide --task")
        workspace = args.workspace or commit.get("workspace")
        key = json.dumps([3, identity, workspace, ref, seed, args.reward_key,
                          sorted(args.verifier_secret)], sort_keys=True)
        cache = job / ".snapshot-grades" / hashlib.sha256(key.encode()).hexdigest()
        restore = {"repository": str(repo), "ref": ref, "seed": seed if ref == TEAM_REF else None,
                   "workspace": workspace}
        await score(data, cache, args, manifest, restore)
        if args.dry_run:
            print(json.dumps(data, indent=2, allow_nan=False))
            return 0
        write_json(job / "trajectory.json", data)
        return int(not data["complete"])


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(run(options())))
    except Exception as exc:  # noqa: BLE001 - scrub all CLI failures
        sys.exit(f"grade_snapshots: {safe_error(exc, secret_env().values())}")
