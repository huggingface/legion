"""Git LFS files in pinned task downloads (#174): Harbor's sparse checkout has no root
.gitattributes, so with smudging off its tasks kept LFS pointers. A local LFS repository over
file:// (git-lfs reads its objects directly), with no global LFS config and smudging off."""

import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from harbor.models.task.id import GitTaskId

from legion.harbor import sources

pytestmark = pytest.mark.skipif(not (shutil.which("git") and shutil.which("git-lfs")),
                                reason="needs git and git-lfs")

ARCHIVE = bytes(range(256)) * 20  # binary, over the 1024-byte pointer limit
# Text that starts like a pointer but is not one: a task file to leave alone.
NOT_A_POINTER = b"version https://git-lfs.github.com/spec/v1\nsee the docs\n"


def git(*args, cwd):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout.strip()


@pytest.fixture
def no_lfs_config(tmp_path, monkeypatch):
    """Git with no global or system config (no `git lfs install`) and smudging off."""
    empty = tmp_path / "gitconfig"
    empty.touch()
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_LFS_SKIP_SMUDGE", "1")
    monkeypatch.setenv("GIT_TERMINAL_PROMPT", "0")


@pytest.fixture
def repo(tmp_path, no_lfs_config):
    """A dataset repo whose tasks/sharing/tests/runtime.tar.gz is LFS-tracked: (repo, commit)."""
    repo = tmp_path / "dataset"
    repo.mkdir()
    git("init", "-q", "-b", "main", cwd=repo)
    git("lfs", "install", "--local", cwd=repo)  # the repo's own clean filter, to commit
    git("config", "user.name", "t", cwd=repo)
    git("config", "user.email", "t@example.com", cwd=repo)
    git("lfs", "track", "*.tar.gz", cwd=repo)
    task = repo / "tasks" / "sharing"
    (task / "tests").mkdir(parents=True)
    (task / "tests" / "runtime.tar.gz").write_bytes(ARCHIVE)
    (task / "task.toml").write_text("[agent]\n")
    (task / "NOTES.md").write_bytes(NOT_A_POINTER)
    (repo / "tasks" / "other").mkdir()
    (repo / "tasks" / "other" / "task.toml").write_text("[agent]\n")
    git("add", "-A", cwd=repo)
    git("commit", "-q", "-m", "tasks", cwd=repo)
    assert git("lfs", "ls-files", "-n", cwd=repo) == "tasks/sharing/tests/runtime.tar.gz"
    return repo, git("rev-parse", "HEAD", cwd=repo)


def resolved(repo: Path, commit: str) -> sources.ResolvedTask:
    task = GitTaskId(git_url=repo.as_uri(), git_commit_id=commit, path=Path("tasks/sharing"))
    return sources.ResolvedTask(task, commit, "dataset@1")


def lfs_object(repo: Path) -> Path:
    oid = hashlib.sha256(ARCHIVE).hexdigest()
    return repo / ".git" / "lfs" / "objects" / oid[:2] / oid[2:4] / oid


async def test_lfs_files_are_materialized_with_smudging_off(repo, tmp_path):
    path = await sources.download_task(resolved(*repo), tmp_path / "sources")
    assert (path / "tests" / "runtime.tar.gz").read_bytes() == ARCHIVE
    assert (path / "NOTES.md").read_bytes() == NOT_A_POINTER
    assert sources.lfs_pointers(path) == []


async def test_an_unfetchable_lfs_object_fails_the_download(repo, tmp_path):
    lfs_object(repo[0]).unlink()
    with pytest.raises(sources.LfsPointerError,
                       match=r"(?s)git lfs pull failed .*tasks/sharing/tests/runtime\.tar\.gz"):
        await sources.download_task(resolved(*repo), tmp_path / "sources")


async def test_missing_git_lfs_fails_the_download(repo, tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"  # git alone on PATH
    bin_dir.mkdir()
    (bin_dir / "git").symlink_to(shutil.which("git"))
    monkeypatch.setenv("PATH", str(bin_dir))
    with pytest.raises(sources.LfsPointerError, match="git-lfs is not on PATH"):
        await sources.download_task(resolved(*repo), tmp_path / "sources")


async def test_a_cached_download_with_pointers_is_downloaded_again(repo, tmp_path):
    directory = tmp_path / "sources"
    path = await sources.download_task(resolved(*repo), directory)
    archive = path / "tests" / "runtime.tar.gz"
    pointer = git("cat-file", "blob", f"{repo[1]}:tasks/sharing/tests/runtime.tar.gz",
                  cwd=repo[0]) + "\n"
    archive.write_text(pointer)  # as an earlier legion left it
    assert sources.lfs_pointers(path) == [archive]
    assert await sources.download_task(resolved(*repo), directory) == path
    assert archive.read_bytes() == ARCHIVE


OID = "a" * 64


@pytest.mark.parametrize(("content", "pointer"), [
    (f"version https://git-lfs.github.com/spec/v1\noid sha256:{OID}\nsize 390049\n", True),
    (f"version https://hawser.github.com/spec/v1\noid sha256:{OID}\nsize 1\n", True),
    (f"version https://git-lfs.github.com/spec/v1\next-0-foo sha256:{OID}\n"
     f"oid sha256:{OID}\nsize 1\n", True),
    (f"version https://git-lfs.github.com/spec/v1\noid sha256:{OID}\nsize 1", False),
    (f"version https://git-lfs.github.com/spec/v1\noid sha256:{OID.upper()}\nsize 1\n", False),
    (f"version https://git-lfs.github.com/spec/v1\noid sha256:{OID[:-1]}\nsize 1\n", False),
    (f"version https://git-lfs.github.com/spec/v1\noid sha256:{OID}\nsize many\n", False),
    (f"oid sha256:{OID}\nversion https://git-lfs.github.com/spec/v1\nsize 1\n", False),
    (f"version https://git-lfs.github.com/spec/v1\noid sha256:{OID}\nsize 1\nmore\n", False),
    ("version https://git-lfs.github.com/spec/v1\n"  # over 1024 bytes
     + "".join(f"ext-{i}-foo sha256:{OID}\n" for i in range(10)) * 2
     + f"oid sha256:{OID}\nsize 1\n", False),
    (NOT_A_POINTER.decode(), False),
])
def test_only_lfs_pointer_files_are_pointers(tmp_path, content, pointer):
    (tmp_path / "file").write_text(content)
    os.symlink("file", tmp_path / "link")  # links are not followed
    assert sources.lfs_pointers(tmp_path) == ([tmp_path / "file"] if pointer else [])
