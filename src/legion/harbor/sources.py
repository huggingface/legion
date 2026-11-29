"""Resolve Hub tasks through Harbor's registry or repository discovery: one for every agent,
or one per agent (pin_tasks)."""

import asyncio
import re
import shutil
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
# 1024 bytes, `version` first, the other keys sorted, every line ending in "\n".
_LFS_POINTER_SIZE = 1024
_LFS_POINTER = re.compile(
    rb"version https://(?:git-lfs|hawser)\.github\.com/spec/v1\n"
    rb"(?:ext-[0-9]-[0-9a-z]+ sha256:[0-9a-f]{64}\n)*"
    rb"oid sha256:[0-9a-f]{64}\n"
    rb"size [0-9]+\n")


# What `git lfs install` configures: without it `git lfs pull` fetches but skips the checkout
# ("Git LFS is not installed for this repository") and still exits 0.
_LFS_FILTER = ("-c", "filter.lfs.clean=git-lfs clean -- %f",
               "-c", "filter.lfs.smudge=git-lfs smudge -- %f",
               "-c", "filter.lfs.process=git-lfs filter-process",
               "-c", "filter.lfs.required=true")


class LfsPointerError(RuntimeError):
    """A task file is still a Git LFS pointer, not the file it points to."""


def lfs_pointers(root: Path) -> list[Path]:
    """The regular files under root (symlinks not followed) that are Git LFS pointers."""
    found = []
    for directory, _, files in root.walk():
        for name in files:
            path = directory / name
            if (not path.is_symlink() and path.stat().st_size <= _LFS_POINTER_SIZE
                    and _LFS_POINTER.fullmatch(path.read_bytes())):
                found.append(path)
    return sorted(found)


def _pointer_error(pointers: list[Path], root: Path, why: str) -> LfsPointerError:
    names = ", ".join(str(p.relative_to(root)) for p in pointers[:5])
    more = f" and {len(pointers) - 5} more" if len(pointers) > 5 else ""
    return LfsPointerError(f"{why}; Git LFS pointers would be task data: {names}{more}")


class _TaskClient(TaskClient):
    """Harbor's TaskClient, materializing Git LFS files whatever Git's LFS configuration.

    Harbor 0.25.0 runs `git lfs pull` only when the checkout's root .gitattributes names the LFS
    filter, but its sparse checkout holds just the task paths, and it ignores the pull's status.
    So with smudging off (GIT_LFS_SKIP_SMUDGE=1, or no `git lfs install`) a task kept its pointer
    files (#174). This pulls, with the LFS filter configured, whenever a task path holds a
    pointer (`git lfs pull` finds them from the commit's tree, not from .gitattributes), and
    fails when the pull does or leaves one."""

    async def _pull_lfs_files(self, repo_dir: Path,
                              task_download_configs: list[TaskDownloadConfig]) -> None:
        sources = [config.source_path.as_posix() for config in task_download_configs]
        pointers = [p for source in sources for p in lfs_pointers(repo_dir / source)]
        if not pointers:
            return
        if shutil.which("git-lfs") is None:
            raise _pointer_error(pointers, repo_dir, "git-lfs is not on PATH")
        process = await asyncio.create_subprocess_exec(
            "git", *_LFS_FILTER, "lfs", "pull",
            "--include=" + ",".join(f"{source}/**" for source in sources),
            cwd=repo_dir, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        _, stderr = await process.communicate()
        if process.returncode:
            raise _pointer_error(pointers, repo_dir, f"git lfs pull failed "
                                 f"({stderr.decode(errors='replace').strip()})")
        if left := [p for source in sources for p in lfs_pointers(repo_dir / source)]:
            raise _pointer_error(left, repo_dir, "git lfs pull left them unmaterialized")


async def download_task(task: ResolvedTask, directory: Path) -> Path:
    return (await download_tasks([task], directory))[0]


async def download_tasks(tasks: list[ResolvedTask], directory: Path) -> list[Path]:
    """Download tasks, with their Git LFS files: Harbor clones each repository once for all of
    its tasks. A cached download that kept LFS pointers is downloaded again."""
    ids = [task.task_id for task in tasks]
    downloaded = await _TaskClient().download_tasks(ids, output_dir=directory)
    if any(result.cached and lfs_pointers(result.path) for result in downloaded.results):
        downloaded = await _TaskClient().download_tasks(ids, output_dir=directory, overwrite=True)
    for task, result in zip(tasks, downloaded.results, strict=True):
        if pointers := lfs_pointers(result.path):
            raise _pointer_error(pointers, result.path, f"task {task.task_id.get_name()}")
        task.local_path = result.path
    return [task.local_path for task in tasks]
