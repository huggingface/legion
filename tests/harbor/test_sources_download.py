"""Task downloads (sources.download_tasks): a Hub dataset's tasks from a huggingface_hub
snapshot of the pinned revision, so Git LFS files arrive as files (#174); other repositories
through Harbor's TaskClient. The Hub is faked: a local snapshot_download over in-memory
revisions, filtered with huggingface_hub's own allow_patterns matching."""

import asyncio
import shutil
import subprocess
from pathlib import Path

import pytest
from harbor.models.task.id import GitTaskId
from huggingface_hub.utils import filter_repo_objects

from legion.harbor import sources

REPO = "HuggingFaceSwarms/collaborative-intelligence-benchmark"
URL = f"https://huggingface.co/datasets/{REPO}"
FIRST, SECOND = "1" * 40, "2" * 40
ARCHIVE = bytes(range(256)) * 20  # what an LFS file holds, not its pointer
TEAM = bytes(reversed(range(256))) * 30
POINTER = (f"version https://git-lfs.github.com/spec/v1\noid sha256:{'a' * 64}\n"
           f"size {len(ARCHIVE)}\n").encode()
SHARING = {"tests/runtime.tar.gz": ARCHIVE, "environment/team/runtime.tar.gz": TEAM,
           "task.toml": b"[agent]\n"}


def files(task: str, contents: dict[str, bytes]) -> dict[str, bytes]:
    return {f"{task}/{name}": data for name, data in contents.items()}


class Hub:
    """snapshot_download over {(repo_id, revision): {path: bytes}}, recording its calls."""

    def __init__(self, revisions):
        self.revisions = revisions
        self.calls = []

    def __call__(self, repo_id, *, repo_type, revision, allow_patterns, local_dir, token):
        self.calls.append({"repo_id": repo_id, "repo_type": repo_type, "revision": revision,
                           "allow_patterns": allow_patterns, "token": token})
        repo = self.revisions[(repo_id, revision)]
        links = [name for name, data in repo.items() if isinstance(data, Path)]
        for name in {*filter_repo_objects(repo, allow_patterns=allow_patterns), *links}:
            path = Path(local_dir) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(repo[name], Path):  # a link: what a hostile snapshot might hold
                path.symlink_to(repo[name])
            else:
                path.write_bytes(repo[name])
        (Path(local_dir) / ".cache" / "huggingface").mkdir(parents=True)  # as the real one
        return str(local_dir)


@pytest.fixture
def hub(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    hub = Hub({(REPO, FIRST): {**files("tasks/sharing", SHARING),
                               **files("tasks/other", {"task.toml": b"[agent]\n"}),
                               "README.md": b"# CIB\n"},
               (REPO, SECOND): files("tasks/sharing", {**SHARING, "task.toml": b"[v2]\n"})})
    monkeypatch.setattr(sources, "snapshot_download", hub)
    return hub


def task(path="tasks/sharing", commit=FIRST, url=URL) -> sources.ResolvedTask:
    return sources.ResolvedTask(GitTaskId(git_url=url, git_commit_id=commit, path=Path(path)),
                                commit or "d" * 40, "cib@1")


def tree(path: Path) -> dict[str, bytes]:
    return {str(p.relative_to(path)): p.read_bytes() for p in sorted(path.rglob("*"))
            if p.is_file()}


@pytest.mark.parametrize(("url", "repo_id"), [
    (URL, REPO),
    (f"{URL}.git", REPO),
    (f"{URL}/", REPO),
    (f"{URL}.git/", REPO),
    ("https://huggingface.co/datasets/org/name", "org/name"),
    (f"http://huggingface.co/datasets/{REPO}", None),
    (f"https://github.com/{REPO}.git", None),
    (f"https://huggingface.co/{REPO}", None),  # a model
    (f"https://huggingface.co/spaces/{REPO}", None),
    (f"{URL}/tree/main", None),
    (f"{URL}?x=1", None),
    ("https://huggingface.co/datasets/org/.git", None),
    ("https://huggingface.co.evil.com/datasets/org/name", None),
    ("file:///tmp/dataset", None),
])
def test_hub_dataset_urls(url, repo_id):
    assert sources.hub_dataset(url) == repo_id


async def test_a_hub_task_is_its_snapshot_at_the_pinned_revision(hub, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_x")
    path = await sources.download_task(task(), tmp_path / "sources")
    assert tree(path) == SHARING  # the LFS archives' contents, and nothing else of the repo
    assert hub.calls == [{"repo_id": REPO, "repo_type": "dataset", "revision": FIRST,
                          "allow_patterns": ["tasks/sharing/*"], "token": "hf_x"}]
    # Harbor's TaskClient layout: <directory>/<hash of the task id>/<name>
    assert path.name == "sharing" and path.parent.parent == tmp_path / "sources"
    assert [p.name for p in (tmp_path / "sources").iterdir() if p.name.startswith(".")] == [
        ".lock"]  # no snapshot left behind


async def test_one_snapshot_per_revision_for_a_batch(hub, tmp_path):
    tasks = [task(), task("tasks/other"), task(commit=SECOND), task()]
    paths = await sources.download_tasks(tasks, tmp_path / "sources")
    assert [c["revision"] for c in hub.calls] == [FIRST, SECOND]
    assert hub.calls[0]["allow_patterns"] == ["tasks/sharing/*", "tasks/other/*"]
    assert hub.calls[1]["allow_patterns"] == ["tasks/sharing/*"]
    assert tree(paths[0]) == SHARING
    assert tree(paths[1]) == {"task.toml": b"[agent]\n"}
    assert tree(paths[2]) == {**SHARING, "task.toml": b"[v2]\n"}
    assert paths[3] == paths[0]
    assert [t.local_path for t in tasks] == paths


async def test_a_pinned_download_is_reused_and_an_unpinned_one_is_not(hub, tmp_path):
    hub.revisions[(REPO, None)] = hub.revisions[(REPO, FIRST)]
    for _ in range(2):
        await sources.download_tasks([task(), task(commit=None)], tmp_path / "sources")
    assert [c["revision"] for c in hub.calls] == [FIRST, None, None]


async def test_a_download_from_before_the_snapshots_is_replaced(hub, tmp_path):
    """Harbor's Git download of the same task, with an LFS pointer for an archive (#174), has
    no marker: it is downloaded again."""
    directory = tmp_path / "sources"
    stale = directory / task().task_id.get_local_path().relative_to(sources.TASK_CACHE_DIR)
    (stale / "tests").mkdir(parents=True)
    (stale / "tests" / "runtime.tar.gz").write_bytes(POINTER)
    (stale / "leftover").write_text("x")
    assert await sources.download_task(task(), directory) == stale
    assert tree(stale) == SHARING


async def test_glob_characters_in_a_task_path_match_only_themselves(hub, tmp_path):
    hub.revisions[(REPO, FIRST)] = {**files("tasks/[a]*", {"task.toml": b"odd\n"}),
                                    **files("tasks/a", {"task.toml": b"plain\n"})}
    path = await sources.download_task(task("tasks/[a]*"), tmp_path / "sources")
    assert hub.calls[0]["allow_patterns"] == ["tasks/[[]a][*]/*"]
    assert tree(path) == {"task.toml": b"odd\n"}


async def test_a_missing_task_path_fails(hub, tmp_path):
    with pytest.raises(FileNotFoundError, match=f"No task at tasks/nope in dataset {REPO}"):
        await sources.download_task(task("tasks/nope"), tmp_path / "sources")


@pytest.mark.parametrize(("link", "error"), [("tasks/sharing/escape", "must not be symlinks"),
                                             ("tasks/sharing", "leaves the repository")])
async def test_links_in_a_snapshot_are_rejected(hub, tmp_path, link, error):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret").write_text("x")
    repo = hub.revisions[(REPO, FIRST)]
    if link == "tasks/sharing":  # the task folder itself, leaving the snapshot
        hub.revisions[(REPO, FIRST)] = {"tasks/sharing": outside}
    else:
        repo[link] = outside / "secret"
    with pytest.raises(ValueError, match=error):
        await sources.download_task(task(), tmp_path / "sources")


async def test_concurrent_downloads_into_one_directory_take_turns(hub, tmp_path):
    """Local workers share one sources directory: the first downloads, the rest reuse it."""
    paths = await asyncio.gather(*[sources.download_task(task(), tmp_path / "sources")
                                   for _ in range(4)])
    assert len(set(paths)) == 1 and len(hub.calls) == 1
    assert tree(paths[0]) == SHARING


def git_repo(root: Path) -> str:
    """A local Git repository with tasks/local: its commit."""
    (root / "tasks" / "local").mkdir(parents=True)
    (root / "tasks" / "local" / "task.toml").write_text("[local]\n")
    for args in (["init", "-q", "-b", "main"], ["add", "-A"],
                 ["-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "t"]):
        subprocess.run(["git", *args], cwd=root, check=True)
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True,
                          capture_output=True, text=True).stdout.strip()


@pytest.mark.skipif(not shutil.which("git"), reason="needs git")
async def test_other_repositories_go_through_harbor(hub, tmp_path, monkeypatch):
    """A non-Hub repository (here a local Git one) downloads with Harbor's TaskClient, in a
    batch with a Hub task, each result in its task's place."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    local = task("tasks/local", git_repo(tmp_path / "repo"), (tmp_path / "repo").as_uri())
    paths = await sources.download_tasks([local, task()], tmp_path / "sources")
    assert tree(paths[0]) == {"task.toml": b"[local]\n"}
    assert tree(paths[1]) == SHARING
    assert [c["revision"] for c in hub.calls] == [FIRST]
