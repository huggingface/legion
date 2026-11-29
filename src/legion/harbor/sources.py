"""Resolve Hub tasks through Harbor's registry or repository discovery: one for every agent,
or one per agent (pin_tasks)."""

import asyncio
import fcntl
import os
import re
import shutil
import stat
from contextlib import asynccontextmanager
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

from harbor.models.task.id import GitTaskId
from harbor.registry.client.git_repo import GitRepoRegistryClient, resolve_repo_source
from harbor.tasks.client import TaskClient, TaskDownloadConfig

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


# A Git LFS pointer file (spec v1, github.com/git-lfs/git-lfs/blob/main/docs/spec.md): at most
# 1024 bytes, `version` first, the other keys sorted, every line ending in a newline (git-lfs
# also reads CRLF, which a checkout's eol conversion can give it).
_LFS_POINTER_SIZE = 1024
_LFS_POINTER = re.compile(
    rb"version https://(?:git-lfs|hawser)\.github\.com/spec/v1\r?\n"
    rb"(?:ext-[0-9]-[0-9a-z]+ sha256:[0-9a-f]{64}\r?\n)*"
    rb"oid sha256:[0-9a-f]{64}\r?\n"
    rb"size [0-9]+\r?\n")

# What `git lfs install` configures, for the clone: without it Git checks LFS files out as
# their pointers.
_LFS_FILTER = {"filter.lfs.clean": "git-lfs clean -- %f",
               "filter.lfs.smudge": "git-lfs smudge -- %f",
               "filter.lfs.process": "git-lfs filter-process",
               "filter.lfs.required": "true"}


class LfsPointerError(RuntimeError):
    """A task file is still a Git LFS pointer, not the file it points to."""


def _is_pointer(path: Path) -> bool:
    """path is a regular file (not followed through a symlink) holding a Git LFS pointer."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:  # a symlink, or gone
        return False
    with open(fd, "rb") as file:
        if not stat.S_ISREG(os.fstat(fd).st_mode):  # never read a FIFO or a device
            return False
        data = file.read(_LFS_POINTER_SIZE + 1)
    return len(data) <= _LFS_POINTER_SIZE and _LFS_POINTER.fullmatch(data) is not None


def lfs_pointers(root: Path) -> list[Path]:
    """The regular files under root (symlinks not followed) that hold Git LFS pointers."""
    if root.is_symlink():
        return []
    return sorted(directory / name for directory, _, files in root.walk()
                  for name in files if _is_pointer(directory / name))


def _pointer_error(pointers: list[str], why: str) -> LfsPointerError:
    more = f" and {len(pointers) - 5} more" if len(pointers) > 5 else ""
    return LfsPointerError(f"{why}; Git LFS pointers would be task data: "
                           f"{', '.join(pointers[:5])}{more}")


async def _git(repo: Path, *args: str, input: bytes = b"", config: dict[str, str] | None = None,
               skip_smudge: bool = True) -> bytes:
    """git in repo, with literal pathspecs; skip_smudge=False lets the LFS filter fetch."""
    env = {**os.environ, "GIT_LITERAL_PATHSPECS": "1"}
    if not skip_smudge:
        env.pop("GIT_LFS_SKIP_SMUDGE", None)
    options = [arg for key, value in (config or {}).items() for arg in ("-c", f"{key}={value}")]
    process = await asyncio.create_subprocess_exec(
        "git", *options, *args, cwd=repo, env=env, stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    stdout, stderr = await process.communicate(input)
    if process.returncode:
        raise RuntimeError(f"git {args[0]} failed: {stderr.decode(errors='replace').strip()}")
    return stdout


class _TaskClient(TaskClient):
    """Harbor's TaskClient, materializing Git LFS files whatever Git's LFS configuration.

    Harbor 0.25.0 runs `git lfs pull` only when the checkout's root .gitattributes names the LFS
    filter, but its sparse checkout holds just the task paths, and it ignores the pull's status.
    So with smudging off (GIT_LFS_SKIP_SMUDGE=1, or no `git lfs install`) a task kept its pointer
    files (#174). This hook runs after each checkout instead: the task files whose attributes
    (read from the index, root .gitattributes included) name the LFS filter and that hold a
    pointer are checked out again by exact path with the filter configured in the clone and
    smudging on, and any that stay pointers fail the download."""

    async def _pull_lfs_files(self, repo_dir: Path,
                              task_download_configs: list[TaskDownloadConfig]) -> None:
        pointers = await self._lfs_pointers(repo_dir, task_download_configs)
        if not pointers:
            return
        if shutil.which("git-lfs") is None:
            raise _pointer_error(pointers, "git-lfs is not on PATH")
        for key, value in _LFS_FILTER.items():  # for Harbor's later checkouts in this clone too
            await self._run_git("git", "config", "--local", key, value, cwd=repo_dir)
        for pointer in pointers:
            (repo_dir / pointer).unlink()
        try:  # git checks a missing file out again (smudged); one git-lfs process fetches all
            await _git(repo_dir, "checkout", "HEAD", "--pathspec-from-file=-",
                       "--pathspec-file-nul", input=b"\0".join(p.encode() for p in pointers),
                       config={"lfs.fetchinclude": "", "lfs.fetchexclude": ""},  # the host's
                       skip_smudge=False)
        except RuntimeError as error:
            raise _pointer_error(pointers, str(error)) from error
        if left := [p for p in pointers if await asyncio.to_thread(_is_pointer, repo_dir / p)]:
            raise _pointer_error(left, "the LFS checkout left them unmaterialized")

    async def _lfs_pointers(self, repo_dir: Path,
                            task_download_configs: list[TaskDownloadConfig]) -> list[str]:
        """The task files the LFS filter applies to that hold a pointer."""
        sources = []
        for config in task_download_configs:
            source = config.source_path.as_posix()
            # a path through a symlink is Harbor's to reject (as it does, when it copies)
            if not any((repo_dir / Path(*config.source_path.parts[:i])).is_symlink()
                       for i in range(1, len(config.source_path.parts) + 1)):
                sources.append(source)
        if not sources:
            return []
        files = await _git(repo_dir, "ls-files", "-z", "--", *sources)
        if not files:
            return []
        attributes = (await _git(repo_dir, "check-attr", "--cached", "-z", "--stdin", "filter",
                                 input=files)).split(b"\0")
        # -z output: path, attribute, value, ... for each path
        lfs = [path.decode() for path, value in zip(attributes[0::3], attributes[2::3],
                                                    strict=False) if value == b"lfs"]
        return [p for p in lfs if await asyncio.to_thread(_is_pointer, repo_dir / p)]


@asynccontextmanager
async def _locked(directory: Path):
    """Hold directory/.lock: workers sharing a sources directory download one at a time (Harbor
    replaces a task's directory in place). Polled, so a cancelled wait leaves nothing behind."""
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


def _verified(task_path: Path) -> Path:
    """The marker, beside a task's download (Harbor's <output_dir>/<id hash>/<name>), that its
    LFS files were materialized: older downloads may hold pointers."""
    return task_path.parent / ".legion-lfs"


async def download_tasks(tasks: list[ResolvedTask], directory: Path) -> list[Path]:
    """Download tasks, with their Git LFS files: Harbor clones each repository once for all of
    its tasks. A cached download from before LFS files were materialized is checked, and
    downloaded again if it holds pointers."""
    ids = [task.task_id for task in tasks]
    async with _locked(directory):
        downloaded = await _TaskClient().download_tasks(ids, output_dir=directory)
        unverified = [r.path for r in downloaded.results
                      if r.cached and not _verified(r.path).exists()]
        if any([await asyncio.to_thread(lfs_pointers, path) for path in unverified]):
            downloaded = await _TaskClient().download_tasks(ids, output_dir=directory,
                                                            overwrite=True)
        for result in downloaded.results:
            _verified(result.path).touch()
    for task, result in zip(tasks, downloaded.results, strict=True):
        task.local_path = result.path
    return [task.local_path for task in tasks]
