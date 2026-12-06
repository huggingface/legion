"""Resolve Hub tasks through Harbor's registry or repository discovery: one for every agent,
or one per agent (pin_tasks); download them from the Hub (download_tasks); read how long their
verifiers may take (verify_waits)."""

import asyncio
import fcntl
import glob
import json
import os
import re
import shutil
import tempfile
import threading
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from harbor.constants import TASK_CACHE_DIR
from harbor.models.task.config import TaskConfig
from harbor.models.task.id import GitTaskId
from harbor.registry.client.git_repo import GitRepoRegistryClient, resolve_repo_source
from harbor.tasks.client import TaskClient
from huggingface_hub import constants, snapshot_download
from huggingface_hub.errors import HFValidationError
from huggingface_hub.utils import validate_repo_id

from legion.hub_retry import retry
from legion.secrets_file import secret_env

from .config import TaskSettings
from .verify import verify_seconds


@dataclass
class ResolvedTask:
    task_id: GitTaskId
    registry_commit: str
    dataset: str
    local_path: Path | None = None

    def manifest(self):
        return {
            "registry_commit": self.registry_commit,
            "dataset": self.dataset,
            "task": self.task_id.model_dump(mode="json"),
        }


dataset_cache = ContextVar("legion_dataset_cache", default=None)


async def _dataset(settings: TaskSettings):
    cache = dataset_cache.get()
    if cache is not None:
        key = (settings.repo, settings.revision, settings.dataset)
        return await asyncio.to_thread(cache.get, "dataset", key,
                                       lambda: retry(lambda: asyncio.run(_fetch_dataset(settings)), stop=cache.stop))
    return await _fetch_dataset(settings)


async def _fetch_dataset(settings: TaskSettings):
    """(the pinned registry commit, the dataset, its tasks)."""
    repo = resolve_repo_source(f"https://huggingface.co/datasets/{settings.repo}")
    repo.ref = settings.revision
    repo.resolved_sha = (
        settings.revision
        if re.fullmatch(r"[0-9a-fA-F]{40}", settings.revision)
        else None
    )
    client = GitRepoRegistryClient(repo)
    # Pin the repository before discovery; registry entries may pin another revision.
    commit = await client._get_resolved_sha()
    metadata = await client.get_dataset_metadata(settings.dataset or "")
    return commit, settings.dataset or f"{metadata.name}@{metadata.version}", metadata.task_ids


def _one(tasks, selector: str, hint: str = ""):
    matches = [task for task in tasks if fnmatchcase(task.get_name(), selector)]
    if len(matches) != 1:
        raise ValueError(f"Task selector {selector!r} must match exactly one task; matched "
                         f"{len(matches)}{hint if len(matches) > 1 else ''}")
    return matches[0]


async def _pin(task, commit: str, dataset: str) -> ResolvedTask:
    if not isinstance(task, GitTaskId):
        raise ValueError("The selected Hub entry must reference a Git task")
    # Resolve any entry-level branch/tag independently of the registry revision.
    task_repo = resolve_repo_source(task.git_url)
    task_repo.ref = task.git_commit_id or "HEAD"
    task_repo.resolved_sha = (
        task.git_commit_id
        if re.fullmatch(r"[0-9a-fA-F]{40}", task.git_commit_id or "")
        else None
    )
    task_commit = await GitRepoRegistryClient(task_repo)._get_resolved_sha()
    return ResolvedTask(task.model_copy(update={"git_commit_id": task_commit}), commit, dataset)


async def resolve_task(settings: TaskSettings) -> ResolvedTask:
    """A string selector's one task, for every agent."""
    if not isinstance(settings.selector, str):
        raise ValueError("a list of selectors (one task per agent) needs `legion launch`")
    commit, dataset, tasks = await _dataset(settings)
    hint = " (one task per agent: list one selector per agent)"
    return await _pin(_one(tasks, settings.selector, hint), commit, dataset)


async def pin_tasks(settings: TaskSettings, names: list[str]) -> dict:
    """The task manifest a spec runs: a string selector's one task, or, for a list, the first's
    with `tasks`, each agent's own by position: names[k] (`naming: consecutive-id` and one type,
    else empty) runs the task the k-th entry matches."""
    if isinstance(settings.selector, str):
        return (await resolve_task(settings)).manifest()
    if len(settings.selector) != len(names):
        raise ValueError(f"a list of {len(settings.selector)} selectors gives one task per agent: "
                         f"it needs naming: consecutive-id, no roles and agents.count: "
                         f"{len(settings.selector)}")
    commit, dataset, tasks = await _dataset(settings)
    picked = [_one(tasks, selector) for selector in settings.selector]
    if len({task.get_name() for task in picked}) < len(picked):
        raise ValueError("two selectors match the same task: each agent needs its own")
    pinned = [await _pin(task, commit, dataset) for task in picked]
    manifest = pinned[0].manifest()
    manifest["tasks"] = {name: task.manifest()["task"]
                         for name, task in zip(names, pinned, strict=True)}
    return manifest


_HUB_ORIGINS = {("https", "huggingface.co", 443), ("https", "hf.co", 443)}


def _origin(url) -> tuple[str, str, int | None] | None:
    try:
        port = {"https": 443, "http": 80}.get(url.scheme) if url.port is None else url.port
    except ValueError:  # a port that isn't one
        return None
    return (url.scheme, url.hostname, port) if url.hostname else None


def hub_dataset(git_url: str) -> str | None:
    """The repo id of a Hub dataset URL (https://huggingface.co/datasets/<org>/<name>, or hf.co,
    or the HF_ENDPOINT's host; with or without .git or a trailing /), or None for any other URL
    (Harbor downloads those with Git)."""
    url = urlsplit(git_url)
    endpoint = urlsplit(constants.ENDPOINT)
    origins = set(_HUB_ORIGINS)
    if endpoint.scheme in ("http", "https") and (origin := _origin(endpoint)) is not None:
        origins.add(origin)
    parts = url.path.split("/")[1:]
    if parts and parts[-1] == "":
        parts.pop()  # a trailing /
    if (url.username is not None or url.password is not None or url.query or url.fragment
            or _origin(url) not in origins or len(parts) != 3 or parts[0] != "datasets"):
        return None
    repo_id = f"{parts[1]}/{parts[2].removesuffix('.git')}"
    try:
        validate_repo_id(repo_id)
    except HFValidationError:
        return None
    return repo_id


def _task_path(task_id: GitTaskId) -> PurePosixPath:
    path = PurePosixPath(task_id.path.as_posix())
    if path.is_absolute() or not path.parts or {".", ".."} & set(path.parts):
        raise ValueError(f"Task path {task_id.path} must be a relative path in the repository")
    return path


def _target(task_id: GitTaskId, directory: Path) -> Path:
    """Where Harbor's TaskClient puts the task: <directory>/<hash of the task id>/<name>."""
    return directory / task_id.get_local_path().relative_to(TASK_CACHE_DIR)


def _done(target: Path) -> Path:
    """The marker, beside a task's download, that the Hub snapshot of it is complete. A target
    without one (Harbor's Git download, which could hold Git LFS pointers, or an interrupted
    one) is downloaded again."""
    return target.parent / f".{target.name}.legion-hub"


def _cached(target: Path) -> bool:
    return target.is_dir() and not target.is_symlink() and _done(target).is_file()


def _raise(error: OSError):
    raise error


def _task_in_snapshot(snapshot: Path, path: PurePosixPath) -> Path:
    """The task's folder in a cached snapshot (<cache>/<repo>/snapshots/<commit>), checked: real
    folders all the way, and its files regular files or the cache's links into its blobs (the
    repo's, or the cache-wide store huggingface_hub keeps Xet files in)."""
    blobs = [(snapshot / ".." / ".." / "blobs").resolve(),
             (snapshot / ".." / ".." / ".." / "blobs").resolve()]
    source = snapshot
    for part in path.parts:
        source /= part
        if source.is_symlink():
            raise ValueError(f"Task path {path} goes through a link in the snapshot")
    if not source.is_dir():
        raise FileNotFoundError(f"no {path}")
    for directory, dirs, files in source.walk(on_error=_raise):
        for entry in [directory / name for name in dirs + files]:
            if not entry.is_symlink():
                continue
            try:
                resolved = entry.resolve(strict=True)
            except (OSError, RuntimeError) as error:
                raise ValueError(f"Broken link in the task's snapshot: {entry}") from error
            if not (any(map(resolved.is_relative_to, blobs)) and resolved.is_file()):
                raise ValueError(f"Link outside the Hub cache's blobs in the task: {entry}")
    return source


def _place(source: Path, target: Path) -> None:
    """Copy a task's snapshot (its files, not the cache's links) to target, replacing what was
    there, then mark it done."""
    target.parent.mkdir(parents=True, exist_ok=True)
    _done(target).unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as staging:
        staged = Path(staging) / target.name
        # the files' contents: the cache's modes (read-only blobs and folders) stay behind
        shutil.copytree(source, staged, symlinks=False, copy_function=shutil.copyfile)
        for directory, _, _ in staged.walk():
            directory.chmod(directory.stat().st_mode | 0o700)
        if target.is_symlink() or target.is_file():
            target.unlink()
        elif target.exists():
            shutil.rmtree(target)
        staged.rename(target)
    _done(target).touch()


def _download_snapshot(repo_id: str, revision: str | None,
                       tasks: dict[PurePosixPath, list[Path]],
                       cancelled: threading.Event, placing: threading.Lock) -> None:
    """One snapshot of a dataset revision for all of its tasks, in the Hub cache (shared, and
    available offline once there); each task path's files go to its targets. Once cancelled,
    nothing more is placed."""
    snapshot = Path(snapshot_download(
        repo_id=repo_id, repo_type="dataset", revision=revision,
        allow_patterns=[f"{glob.escape(str(path))}/*" for path in tasks],
        token=secret_env().get("HF_TOKEN") or None))
    for path, targets in tasks.items():
        try:
            source = _task_in_snapshot(snapshot, path)
        except FileNotFoundError:
            raise FileNotFoundError(f"No task at {path} in dataset {repo_id} at "
                                    f"{revision or 'main'}") from None
        for target in targets:
            with placing:
                if cancelled.is_set():
                    return
                _place(source, target)


@asynccontextmanager
async def _locked(directory: Path):
    """Hold directory/.lock: workers sharing a sources directory download one at a time.
    Polled, so a cancelled wait leaves nothing behind."""
    directory.mkdir(parents=True, exist_ok=True)
    lock = os.open(directory / ".lock", os.O_RDWR | os.O_CREAT, 0o644)
    try:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                await asyncio.sleep(0.1)
        yield
    finally:
        os.close(lock)  # releases the lock


async def download_task(task: ResolvedTask, directory: Path) -> Path:
    return (await download_tasks([task], directory))[0]


async def download_tasks(tasks: list[ResolvedTask], directory: Path) -> list[Path]:
    """Download tasks into directory. A Hub dataset's tasks come from one snapshot per revision
    (huggingface_hub, which fetches Git LFS files as files); another repository's go through
    Harbor's TaskClient (Git). A pinned task downloaded before is reused."""
    hub: dict[tuple[str, str | None], dict[PurePosixPath, list[Path]]] = {}
    paths: dict[GitTaskId, Path] = {}
    other = []
    for task in tasks:
        task_id = task.task_id
        if (repo_id := hub_dataset(task_id.git_url)) is None:
            other.append(task_id)
        else:
            path = _task_path(task_id)
            paths[task_id] = target = _target(task_id, directory)
            revision = task_id.git_commit_id or None
            hub.setdefault((repo_id, revision), {}).setdefault(path, [])
            if target not in hub[(repo_id, revision)][path]:
                hub[(repo_id, revision)][path].append(target)
    async with _locked(directory):
        for (repo_id, revision), targets in hub.items():
            if re.fullmatch(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}", revision or ""):
                targets = {path: stale for path, places in targets.items()
                           if (stale := [t for t in places if not _cached(t)])}
            if targets:
                await _in_thread(_download_snapshot, repo_id, revision, targets)
        if other:
            downloaded = await TaskClient().download_tasks(other, output_dir=directory)
            paths.update(zip(other, downloaded.paths, strict=True))
    for task in tasks:
        task.local_path = paths[task.task_id]
    return [task.local_path for task in tasks]


async def _in_thread(download, *args) -> None:
    """Run a snapshot download in a thread. If this is cancelled the thread runs on, so stop it
    placing tasks, and wait for a placement under way, before the caller releases its lock."""
    cancelled, placing = threading.Event(), threading.Lock()
    try:
        await asyncio.to_thread(download, *args, cancelled, placing)
    except BaseException:
        cancelled.set()
        with placing:  # at most one task's copy
            pass
        raise



def _hub_tomls(repo_id: str, revision: str | None, paths: list[PurePosixPath]) -> dict:
    """One snapshot of a Hub dataset revision holding just its tasks' task.toml files (the Hub
    cache keeps them): task path -> TaskConfig."""
    snapshot = Path(snapshot_download(
        repo_id=repo_id, repo_type="dataset", revision=revision,
        allow_patterns=[f"{glob.escape(str(path))}/task.toml" for path in paths],
        token=secret_env().get("HF_TOKEN") or None))
    out = {}
    for path in paths:
        toml = snapshot / path / "task.toml"
        if not toml.is_file():
            raise FileNotFoundError(f"No task.toml at {path} in dataset {repo_id} at "
                                    f"{revision or 'main'}")
        out[path] = TaskConfig.model_validate_toml(toml.read_text(encoding="utf-8"))
    return out


async def task_configs(task_ids: list[GitTaskId]) -> list[TaskConfig]:
    """Pinned tasks' task.toml, in order: a Hub dataset's in one snapshot per revision (just
    those files), another repository's through one Harbor download (Git) into a scratch
    directory."""
    hub: dict[tuple[str, str | None], list[PurePosixPath]] = {}
    other = []
    for task_id in task_ids:
        if (repo_id := hub_dataset(task_id.git_url)) is None:
            other.append(task_id)
        else:
            hub.setdefault((repo_id, task_id.git_commit_id or None), []).append(
                _task_path(task_id))
    groups = list(hub.items())
    found = await asyncio.gather(*(asyncio.to_thread(_hub_tomls, repo, revision, paths)
                                   for (repo, revision), paths in groups))
    configs = {}
    for ((repo, revision), _), tomls in zip(groups, found, strict=True):
        configs.update({(repo, revision, path): c for path, c in tomls.items()})
    downloaded = {}
    if other:
        with tempfile.TemporaryDirectory() as directory:
            result = await TaskClient().download_tasks(other, output_dir=Path(directory))
            for task_id, path in zip(other, result.paths, strict=True):
                downloaded[id(task_id)] = TaskConfig.model_validate_toml(
                    (path / "task.toml").read_text(encoding="utf-8"))
    return [downloaded[id(t)] if id(t) in downloaded else
            configs[(hub_dataset(t.git_url), t.git_commit_id or None, _task_path(t))]
            for t in task_ids]


async def verify_waits(manifest: dict) -> dict[str, float]:
    """How long Harbor may take to grade a Trial of the manifest's task (`verify_seconds`;
    one task per agent: the longest), and the part of it in the agent's own environment:
    `verify_wait` and `agent_env_wait` for the manifest (`HarborSpec`)."""
    ids = [manifest["task"], *(manifest.get("tasks") or {}).values()]
    unique = list({json.dumps(t, sort_keys=True): t for t in ids}.values())
    configs = await task_configs([GitTaskId.model_validate(t) for t in unique])
    return {"verify_wait": max(verify_seconds(c) for c in configs),
            "agent_env_wait": max(verify_seconds(c, agent_env=True) for c in configs)}
