"""Resolve Hub tasks through Harbor's registry or repository discovery: one for every agent,
or one per agent (pin_tasks); download them from the Hub (download_tasks)."""

import asyncio
import fcntl
import glob
import os
import re
import shutil
import tempfile
from contextlib import asynccontextmanager
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from harbor.constants import TASK_CACHE_DIR
from harbor.models.task.id import GitTaskId
from harbor.registry.client.git_repo import GitRepoRegistryClient, resolve_repo_source
from harbor.tasks.client import TaskClient
from huggingface_hub import constants, snapshot_download

from legion.secrets_file import secret_env

from .config import TaskSettings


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


async def _dataset(settings: TaskSettings):
    """(the pinned registry commit, the dataset, its tasks)."""
    repo = resolve_repo_source(settings.repo)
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


def hub_dataset(git_url: str) -> str | None:
    """The repo id of a Hub dataset URL (https://huggingface.co/datasets/<org>/<name>, with or
    without .git or a trailing /), or None for any other URL."""
    url = urlsplit(git_url)
    parts = [part for part in url.path.split("/") if part]
    hosts = {"huggingface.co", urlsplit(constants.ENDPOINT).hostname}
    if (url.scheme != "https" or url.hostname not in hosts or url.query or url.fragment
            or len(parts) != 3 or parts[0] != "datasets"):
        return None
    name = parts[2].removesuffix(".git")
    return f"{parts[1]}/{name}" if name else None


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
    return target.parent / ".legion-hub"


def _place(source: Path, target: Path) -> None:
    """Copy a task's snapshot to target, replacing what was there."""
    for directory, dirs, files in source.walk():
        for name in dirs + files:
            if (directory / name).is_symlink():
                raise ValueError(f"Task files must not be symlinks: {directory / name}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as staging:
        staged = Path(staging) / target.name
        shutil.copytree(source, staged)
        if target.is_symlink() or target.is_file():
            target.unlink()
        elif target.exists():
            shutil.rmtree(target)
        staged.rename(target)
    _done(target).touch()


def _download_snapshot(repo_id: str, revision: str | None,
                       tasks: dict[PurePosixPath, list[Path]], directory: Path) -> None:
    """One snapshot of a dataset revision for all of its tasks: each task path's files go to
    its targets."""
    with tempfile.TemporaryDirectory(dir=directory, prefix=".snapshot-") as staging:
        root = Path(staging).resolve()
        snapshot_download(repo_id=repo_id, repo_type="dataset", revision=revision,
                          allow_patterns=[f"{glob.escape(str(path))}/*" for path in tasks],
                          local_dir=root, token=secret_env().get("HF_TOKEN") or None)
        for path, targets in tasks.items():
            source = root / path
            if not source.resolve().is_relative_to(root):
                raise ValueError(f"Task path {path} leaves the repository")
            if source.is_symlink() or not source.is_dir():
                raise FileNotFoundError(f"No task at {path} in dataset {repo_id} at "
                                        f"{revision or 'main'}")
            for target in targets:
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
    other = [task.task_id for task in tasks if hub_dataset(task.task_id.git_url) is None]
    async with _locked(directory):
        for task in tasks:
            task_id = task.task_id
            if (repo_id := hub_dataset(task_id.git_url)) is None:
                continue
            task.local_path = target = _target(task_id, directory)
            pinned = re.fullmatch(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}", task_id.git_commit_id or "")
            if pinned and target.is_dir() and _done(target).exists():
                continue
            targets = hub.setdefault((repo_id, task_id.git_commit_id), {})
            same_path = targets.setdefault(_task_path(task_id), [])
            if target not in same_path:
                same_path.append(target)
        for (repo_id, revision), targets in hub.items():
            await asyncio.to_thread(_download_snapshot, repo_id, revision, targets, directory)
        if other:
            downloaded = await TaskClient().download_tasks(other, output_dir=directory)
            paths = dict(zip(other, downloaded.paths, strict=True))
            for task in tasks:
                if task.task_id in paths:
                    task.local_path = paths[task.task_id]
    return [task.local_path for task in tasks]
