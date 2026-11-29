"""Git LFS files in pinned task downloads (#174): Harbor's sparse checkout has no root
.gitattributes, so with smudging off its tasks kept LFS pointers. Local LFS repositories over
file:// (git-lfs reads their objects directly, and the server allows partial clones, as Harbor
asks for), with no global LFS config and smudging off."""

import asyncio
import hashlib
import json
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
TEAM = bytes(reversed(range(256))) * 30
OID = "a" * 64
# Pointer text a task ships as plain data (not LFS-tracked): delivered as it is.
FIXTURE = f"version https://git-lfs.github.com/spec/v1\noid sha256:{OID}\nsize 3\n".encode()
TASK = {"tests/runtime.tar.gz": ARCHIVE, "environment/team/runtime.tar.gz": TEAM,
        "task.toml": b"[agent]\n", "fixtures/pointer.txt": FIXTURE}


def git(*args, cwd):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout.strip()


@pytest.fixture
def gitconfig(tmp_path, monkeypatch):
    """Git with no global or system config (no `git lfs install`) and smudging off: the global
    config file, for a test to add to."""
    config = tmp_path / "gitconfig"
    config.touch()
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_LFS_SKIP_SMUDGE", "1")
    monkeypatch.setenv("GIT_TERMINAL_PROMPT", "0")
    return config


class Dataset:
    """A dataset repository whose *.tar.gz files are LFS-tracked."""

    def __init__(self, root: Path):
        self.root = root
        root.mkdir()
        git("init", "-q", "-b", "main", cwd=root)
        git("lfs", "install", "--local", cwd=root)  # the repo's own clean filter, to commit
        for key, value in [("user.name", "t"), ("user.email", "t@example.com"),
                           ("uploadpack.allowFilter", "true"),
                           ("uploadpack.allowAnySHA1InWant", "true")]:
            git("config", key, value, cwd=root)
        git("lfs", "track", "*.tar.gz", cwd=root)

    def commit(self, files: dict[str, bytes]) -> str:
        for name, data in files.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_bytes(data)
        git("add", "-A", cwd=self.root)
        git("commit", "-q", "-m", "tasks", cwd=self.root)
        return git("rev-parse", "HEAD", cwd=self.root)

    def task(self, commit: str, path: str = "tasks/sharing") -> sources.ResolvedTask:
        task = GitTaskId(git_url=self.root.as_uri(), git_commit_id=commit, path=Path(path))
        return sources.ResolvedTask(task, commit, "dataset@1")


@pytest.fixture
def dataset(tmp_path, gitconfig):
    """A dataset with the sharing task (two LFS archives) and another task: (dataset, commit)."""
    data = Dataset(tmp_path / "dataset")
    files = {f"tasks/sharing/{name}": data for name, data in TASK.items()}
    commit = data.commit({**files, "tasks/other/task.toml": b"[agent]\n"})
    assert git("ls-files", ":(attr:filter=lfs)", cwd=data.root).split() == [
        "tasks/sharing/environment/team/runtime.tar.gz", "tasks/sharing/tests/runtime.tar.gz"]
    return data, commit


def assert_task(path: Path, files: dict[str, bytes] = TASK):
    for name, data in files.items():
        assert (path / name).read_bytes() == data, name


async def test_lfs_files_are_materialized_with_smudging_off(dataset, tmp_path):
    path = await sources.download_task(dataset[0].task(dataset[1]), tmp_path / "sources")
    assert_task(path)
    assert sources.lfs_pointers(path) == [path / "fixtures" / "pointer.txt"]


async def test_a_partial_clone_fetches_only_what_the_task_needs(dataset, tmp_path,
                                                                monkeypatch):
    """Harbor clones other hosts with --filter=blob:none: materializing the task's LFS files
    doesn't fetch the rest of the commit's blobs one by one."""
    data, _ = dataset
    commit = data.commit({f"tasks/other/{i}.txt": f"{i}\n".encode() for i in range(40)})
    trace = tmp_path / "trace.json"
    monkeypatch.setenv("GIT_TRACE2_EVENT", str(trace))
    path = await sources.download_task(data.task(commit), tmp_path / "sources")
    assert_task(path)
    events = [json.loads(line) for line in trace.read_text().splitlines()]
    fetches = [e for e in events if e.get("event") == "cmd_name" and e.get("name") == "fetch"]
    assert 1 <= len(fetches) < 10  # Harbor's fetch of the commit, and a few lazy ones


async def test_tasks_at_two_commits_of_one_repository(dataset, tmp_path):
    """One clone checks out both commits: the LFS filter it configured stays for the second
    checkout, so the first's materialized files don't block it."""
    data, first = dataset
    changed = {"tests/runtime.tar.gz": ARCHIVE[::-1]}
    second = data.commit({f"tasks/sharing/{n}": d for n, d in changed.items()})
    paths = await sources.download_tasks([data.task(first), data.task(second)],
                                         tmp_path / "sources")
    assert_task(paths[0])
    assert_task(paths[1], {**TASK, **changed})


async def test_awkward_task_paths_and_a_host_fetchexclude(tmp_path, gitconfig):
    """Files are checked out by exact path: a comma or a leading space in the task path, or
    the host's lfs.fetchexclude, doesn't change what is fetched."""
    gitconfig.write_text("[lfs]\n\tfetchexclude = *\n")
    data = Dataset(tmp_path / "dataset")
    name = "tasks/ odd,name"
    commit = data.commit({f"{name}/tests/runtime.tar.gz": ARCHIVE,
                          "tasks/odd/tests/runtime.tar.gz": TEAM})
    path = await sources.download_task(data.task(commit, name), tmp_path / "sources")
    assert (path / "tests" / "runtime.tar.gz").read_bytes() == ARCHIVE


async def test_an_unfetchable_lfs_object_fails_the_download(dataset, tmp_path):
    oid = hashlib.sha256(ARCHIVE).hexdigest()
    (dataset[0].root / ".git" / "lfs" / "objects" / oid[:2] / oid[2:4] / oid).unlink()
    with pytest.raises(sources.LfsPointerError,
                       match=r"(?s)git checkout failed.*tasks/sharing/tests/runtime\.tar\.gz"):
        await sources.download_task(dataset[0].task(dataset[1]), tmp_path / "sources")


async def test_missing_git_lfs_fails_the_download(dataset, tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"  # git alone on PATH
    bin_dir.mkdir()
    (bin_dir / "git").symlink_to(shutil.which("git"))
    monkeypatch.setenv("PATH", str(bin_dir))
    with pytest.raises(sources.LfsPointerError, match="git-lfs is not on PATH"):
        await sources.download_task(dataset[0].task(dataset[1]), tmp_path / "sources")


async def test_a_cached_download_with_pointers_is_downloaded_again(dataset, tmp_path):
    directory = tmp_path / "sources"
    path = await sources.download_task(dataset[0].task(dataset[1]), directory)
    archive = path / "tests" / "runtime.tar.gz"
    inode = archive.stat().st_ino  # its pointer-text fixture doesn't make it stale
    assert await sources.download_task(dataset[0].task(dataset[1]), directory) == path
    assert archive.stat().st_ino == inode
    pointer = git("cat-file", "blob", f"{dataset[1]}:tasks/sharing/tests/runtime.tar.gz",
                  cwd=dataset[0].root) + "\n"
    archive.write_text(pointer)  # as an earlier legion left it, unmarked
    (path.parent / ".legion-lfs").unlink()
    assert archive in sources.lfs_pointers(path)
    assert await sources.download_task(dataset[0].task(dataset[1]), directory) == path
    assert_task(path)
    assert archive.stat().st_ino != inode


async def test_concurrent_downloads_into_one_directory(dataset, tmp_path):
    """Local workers share one sources directory: their downloads take turns."""
    task = dataset[0].task(dataset[1])
    paths = await asyncio.gather(*[sources.download_task(task, tmp_path / "sources")
                                   for _ in range(4)])
    assert len(set(paths)) == 1
    assert_task(paths[0])


async def test_a_task_path_through_a_symlink_is_left_to_harbor(tmp_path, gitconfig):
    outside = tmp_path / "outside"
    outside.mkdir()
    os.mkfifo(outside / "fifo")  # never read
    data = Dataset(tmp_path / "dataset")
    (data.root / "tasks").mkdir()
    (data.root / "tasks" / "evil").symlink_to(outside)
    commit = data.commit({"tasks/other/task.toml": b"[agent]\n"})
    with pytest.raises(ValueError, match="must not contain symlinks"):
        await sources.download_task(data.task(commit, "tasks/evil"), tmp_path / "sources")


@pytest.mark.parametrize(("content", "pointer"), [
    (f"version https://git-lfs.github.com/spec/v1\noid sha256:{OID}\nsize 390049\n", True),
    (f"version https://hawser.github.com/spec/v1\noid sha256:{OID}\nsize 1\n", True),
    (f"version https://git-lfs.github.com/spec/v1\r\noid sha256:{OID}\r\nsize 1\r\n", True),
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
    ("version https://git-lfs.github.com/spec/v1\nsee the docs\n", False),
])
def test_only_lfs_pointer_files_are_pointers(tmp_path, content, pointer):
    (tmp_path / "file").write_text(content, newline="")
    (tmp_path / "link").symlink_to("file")  # links are not followed
    os.mkfifo(tmp_path / "fifo")  # nor FIFOs read
    assert sources.lfs_pointers(tmp_path) == ([tmp_path / "file"] if pointer else [])
