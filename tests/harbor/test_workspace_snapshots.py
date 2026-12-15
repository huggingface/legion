import asyncio
import shutil

import pytest
from harbor.environments.base import ExecResult

from legion.git_bundle import git
from legion.harbor import workspace_snapshots
from legion.harbor.repo_checkpoint import RepoCheckpoint
from legion.harbor.workspace_snapshots import MAX_FILE_BYTES, SNAPSHOT_REF, WorkspaceSnapshots

pytestmark = pytest.mark.skipif(not shutil.which("git") or not shutil.which("bash"),
                                reason="snapshots use Bash and Git in the sandbox")


class ShellSandbox:
    """Run the actual commands locally, with a private directory for the sandbox's /tmp."""

    def __init__(self, workspace):
        self.workspace = workspace

    def local(self, path):
        return path.replace("/tmp/legion-snapshots-", str(self.workspace.parent / "legion-snapshots-"))

    async def exec(self, command, timeout_sec):
        proc = await asyncio.create_subprocess_shell(self.local(command), cwd=self.workspace,
                                                     stdout=asyncio.subprocess.PIPE)
        try:
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout_sec)
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
        return ExecResult(return_code=proc.returncode, stdout=stdout.decode())

    async def upload_file(self, source, target):
        shutil.copyfile(source, self.local(target))

    async def download_file(self, source, target):
        shutil.copyfile(self.local(source), target)


def history(bundle, path="code"):
    repo = bundle.parent / "check.git"
    git("clone", "-q", "--mirror", str(bundle), str(repo))
    commits = git("-C", str(repo), "rev-list", SNAPSHOT_REF, text=True, capture_output=True)
    return [git("-C", str(repo), "show", f"{sha}:{path}", capture_output=True).stdout
            for sha in commits.stdout.splitlines()]


async def test_snapshot_selection_and_final_commit_preserve_agent_index(tmp_path):
    workspace = tmp_path / "workspace"
    git("init", "-q", str(workspace))
    (workspace / ".gitignore").write_text("ignored\ntracked\n")
    (workspace / "tracked").write_text("image")
    (workspace / "executable").write_bytes(b"reference")
    git("-C", str(workspace), "add", "-f", "tracked", "executable")
    index = (workspace / ".git/index").read_bytes()
    for name in ("ignored", ".env", "target/build", "src/.venv/cache", "src/executable", "new\nfile"):
        (workspace / name).parent.mkdir(exist_ok=True, parents=True)
        (workspace / name).write_text("data")
    with (workspace / "large").open("wb") as file:
        file.truncate(MAX_FILE_BYTES + 1)
    git("init", "-q", str(workspace / "nested"))
    (workspace / "nested/uncommitted").write_text("data")
    bundle = tmp_path / "repository.bundle"
    sandbox = ShellSandbox(workspace)
    snapshots = WorkspaceSnapshots(0.05, bundle, set, exclude=["executable"])
    snapshots.start(sandbox)
    try:
        async with asyncio.timeout(10):
            while not bundle.is_file():
                await asyncio.sleep(0.01)
        (workspace / "tracked").unlink()
        (workspace / "executable").write_bytes(b"rebuilt")
        (workspace / "code").write_text("final")
    finally:
        await snapshots.finish(sandbox)
    assert (workspace / ".git/index").read_bytes() == index
    repo = tmp_path / "repo.git"
    git("clone", "-q", "--mirror", str(bundle), str(repo))
    names = git("-C", str(repo), "ls-tree", "-rz", "--name-only", SNAPSHOT_REF, capture_output=True)
    assert names.stdout.split(b"\0") == [b".gitignore", b"code", b"new\nfile", b"src/executable", b""]
    assert not git("-C", str(repo), "rev-list", SNAPSHOT_REF, "--", "executable",
                   capture_output=True).stdout
    first = git("-C", str(repo), "rev-list", "--max-parents=0", SNAPSHOT_REF, capture_output=True, text=True)
    assert git("-C", str(repo), "show", f"{first.stdout.strip()}:tracked", capture_output=True).stdout == b"image"


async def test_preemption_round_trip_and_truncated_checkpoint(tmp_path):
    stored = tmp_path / "shared" / "snapshots.bundle"
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    (first / "code").write_text("before")
    sandbox = ShellSandbox(first)
    one = WorkspaceSnapshots(0.05, tmp_path / "one.bundle", set, checkpoint=RepoCheckpoint(path=stored))
    one.start(sandbox)
    try:
        async with asyncio.timeout(10):
            while not stored.is_file():
                await asyncio.sleep(0.01)
    finally:
        await one.cancel()

    (second / "code").write_text("replacement")
    two = WorkspaceSnapshots(600, tmp_path / "two.bundle", set, checkpoint=RepoCheckpoint(path=stored))
    other = ShellSandbox(second)
    two.start(other)
    await two.finish(other)
    # A stale node must extend the replacement's history. A local-only tail must survive too.
    async def restart(value, checkpoint):
        (first / "code").write_text(value)
        recorder = WorkspaceSnapshots(600, one.bundle, set, checkpoint=checkpoint)
        recorder.start(sandbox)
        await recorder.finish(sandbox)

    await restart("back", one.checkpoint)
    await restart("local", None)
    await restart("published", one.checkpoint)
    stored.write_bytes(stored.read_bytes()[:-32])
    await restart("recovered", one.checkpoint)
    assert history(stored) == [b"recovered", b"published", b"local", b"back", b"replacement", b"before"]


async def test_rejected_or_stalled_final_snapshot_keeps_last_good_bundle(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    sandbox = ShellSandbox(workspace)
    bundle = tmp_path / "repository.bundle"
    token = "test-secret-value"
    snapshots = WorkspaceSnapshots(600, bundle, lambda: {token})
    for content in ("saved", token):
        (workspace / "code").write_text(content)
        snapshots.start(sandbox)
        await snapshots.finish(sandbox)

    class StalledSandbox(ShellSandbox):
        async def exec(self, command, timeout_sec):
            await asyncio.sleep(5)

    monkeypatch.setattr(workspace_snapshots, "FINISH_TIMEOUT", 0.1)
    stalled = StalledSandbox(workspace)
    snapshots.start(stalled)
    async with asyncio.timeout(1):
        await snapshots.finish(stalled)
    assert snapshots.task is None
    assert history(bundle) == [b"saved"]
