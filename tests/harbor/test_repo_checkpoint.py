"""Durability through real Git HTTP pushes and loss of the serving process/workdir."""

import asyncio
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from legion.harbor.builtin.resources import gateway, local_repo
from legion.harbor.repo_checkpoint import RepoCheckpoint
from legion.worker.main import ControllerClient, Worker, WorkerConfig

from ..worker_fakes import MemoryStore
from . import test_local_repo
from .test_local_repo import (
    AGENTS,
    agent_env,
    git_out,
    make_seed,
    portable_tools,
    workspace_tool,
)

team = test_local_repo.team

# A separate process so SIGKILL bypasses every shutdown/export path, as NODE_FAIL does.
SERVER = """
import asyncio, json, sys
from pathlib import Path
from legion.harbor.builtin.resources import gateway, local_repo
from legion.harbor.repo_checkpoint import RepoCheckpoint

async def main():
    state, snapshot, options = sys.argv[1:]
    repo = local_repo.Resource(json.loads(options), state_dir=Path(state), agents=[], secrets=[])
    repo.checkpoint_store = RepoCheckpoint(path=Path(snapshot))
    await repo.start()
    gw = gateway.Resource({'port': 0}, state_dir=Path(state) / 'gateway', agents=[], secrets=[])
    gw.git = repo
    await gw.start()
    token = gw.bind('agent-001')['env']['LEGION_LOCAL_REPO_TOKEN']
    print(json.dumps({'url': gw.url + '/git/repo.git', 'token': token}), flush=True)
    await asyncio.Event().wait()

asyncio.run(main())
"""


@pytest.fixture
def serving_process(tmp_path):
    processes = []

    def start(state, snapshot, options):
        log = (tmp_path / f"server-{len(processes)}.log").open("w")
        p = subprocess.Popen([sys.executable, "-c", SERVER, str(state), str(snapshot),
                              json.dumps(options)], stdout=subprocess.PIPE, stderr=log,
                             text=True)
        processes.append((p, log))
        # Gateway.start prints its address before the JSON handshake.
        assert p.stdout.readline().startswith("Gateway:"), log.name
        info = json.loads(p.stdout.readline())
        return p, info["url"], info["token"]

    yield start
    for p, log in processes:
        if p.poll() is None:
            p.kill()
        p.wait(timeout=10)
        p.stdout.close()
        log.close()


@pytest.mark.parametrize("seeded", [False, True])
def test_push_survives_node_loss_with_history_refs_and_subsequent_pushes(
        tmp_path, serving_process, seeded):
    options = {"workspace": "/app"}
    if seeded:
        options.update(seed_repository=str(tmp_path / "seed"),
                       seed_commit=make_seed(tmp_path / "seed", {"source.py": "pass\n"}))
    snapshot, state = tmp_path / "durable" / "repo.tar", tmp_path / "lost-node"
    process, url, token = serving_process(state, snapshot, options)
    assert snapshot.is_file()  # missing checkpoint initializes and saves even the empty seed
    header = f"http.extraHeader=X-World-Token: {token}"
    work = tmp_path / "checkout"
    git_out("-c", header, "clone", url, str(work))
    seed = git_out("-C", str(work), "rev-parse", "HEAD")
    for i in range(2):
        (work / "answer.txt").write_text(f"answer {i}\n")
        git_out("-C", str(work), "add", "answer.txt")
        git_out("-C", str(work), "commit", "-m", f"Iteration {i}")
        git_out("-c", header, "-C", str(work), "push", "origin", "main")
        # Read the latest checkpoint before any shutdown; every acknowledged push is durable.
        with tarfile.open(snapshot) as archive:
            bundle = tmp_path / "latest.bundle"
            bundle.write_bytes(archive.extractfile("repository.bundle").read())
        assert git_out("bundle", "list-heads", str(bundle), "refs/heads/main").split()[0] == (
            git_out("-C", str(work), "rev-parse", "HEAD"))
    git_out("-C", str(work), "switch", "-c", "experiment")
    git_out("-C", str(work), "commit", "--allow-empty", "-m", "Branch")
    # Tags cannot be pushed by policy, but checkpoint/restore must retain any existing refs.
    git_out("-C", str(state / "repo.git"), "tag", "seed", seed)
    git_out("-c", header, "-C", str(work), "push", "origin", "experiment")
    before = local_repo.refs(state / "repo.git")
    history = git_out("-C", str(state / "repo.git"), "log", "--all", "--format=%H %s")
    process.kill()
    process.wait(timeout=10)
    shutil.rmtree(state)
    if seeded:
        shutil.rmtree(tmp_path / "seed")  # restore does not require the original seed path
    _, url, token = serving_process(tmp_path / "replacement", snapshot, options)
    restored = tmp_path / "replacement" / "repo.git"
    assert local_repo.refs(restored) == before
    assert git_out("-C", str(restored), "log", "--all", "--format=%H %s") == history
    assert git_out("-C", str(restored), "show", "main:answer.txt") == "answer 1"
    pushes = [json.loads(line) for line in (tmp_path / "replacement" / "pushes.jsonl")
              .read_text().splitlines()]
    assert len(pushes) == 3 and all(p["accepted"] for p in pushes)
    fresh = tmp_path / "fresh-agent"
    header = f"http.extraHeader=X-World-Token: {token}"
    git_out("-c", header, "clone", url, str(fresh))
    git_out("-C", str(fresh), "commit", "--allow-empty", "-m", "After replacement")
    git_out("-c", header, "-C", str(fresh), "push", "origin", "main")
    assert git_out("-C", str(restored), "log", "-1", "--format=%s") == "After replacement"


async def test_bucket_checkpoint_and_new_workspace_adoption(tmp_path, team):
    resource, url, _, seed, as_agent = await team(None)
    bucket = MemoryStore()
    checkpoint = RepoCheckpoint(bucket=bucket, key="run/_resources/local_repo/checkpoint.tar")
    resource.checkpoint_store = checkpoint
    work = tmp_path / "checkout"
    await as_agent(AGENTS[0], "clone", url, str(work))
    (work / "answer.txt").write_text("recovered\n")
    git_out("-C", str(work), "add", "answer.txt")
    git_out("-C", str(work), "commit", "-m", "Published")
    await as_agent(AGENTS[0], "-C", str(work), "push", "origin", "main")
    assert bucket.uploads == [[checkpoint.key], [checkpoint.key]]  # baseline, then the push
    replacement = local_repo.Resource({"workspace": "/app"}, state_dir=tmp_path / "replacement",
                                      agents=[], secrets=[])
    replacement.checkpoint_store = checkpoint
    gw = gateway.Resource({"port": 0}, state_dir=tmp_path / "new-gateway", agents=[], secrets=[])
    gw.git = replacement
    try:
        await replacement.start()
        await gw.start()
        token = gw.bind(AGENTS[1])["env"]["LEGION_LOCAL_REPO_TOKEN"]
        portable = portable_tools(tmp_path)
        env, folder = agent_env(tmp_path, portable, replacement, f"{gw.url}/git/repo.git",
                                {AGENTS[1]: token}, AGENTS[1], {})
        assert (await workspace_tool(portable, env, "attach"))["head"] == seed
        assert (await workspace_tool(portable, env, "sync"))["ok"]
        assert (folder / "answer.txt").read_text() == "recovered\n"
        assert local_repo.refs(replacement.repository) == local_repo.refs(resource.repository)
    finally:
        await gw.stop()
        await replacement.stop()


@pytest.mark.parametrize("contents", [b"not a tar", b""])
async def test_corrupt_checkpoint_never_reseeds_or_overwrites(tmp_path, contents):
    path = tmp_path / "checkpoint.tar"
    path.write_bytes(contents)
    resource = local_repo.Resource({"workspace": "/app"}, state_dir=tmp_path / "state",
                                   agents=[], secrets=[])
    resource.checkpoint_store = RepoCheckpoint(path=path)
    with pytest.raises(RuntimeError, match="checkpoint is corrupt; refusing to reseed"):
        await resource.start()
    assert path.read_bytes() == contents
    assert not (resource.state_dir / "initial.json").exists()


def test_atomic_write_failure_preserves_previous_checkpoint(tmp_path, monkeypatch):
    path, source = tmp_path / "durable" / "checkpoint.tar", tmp_path / "new.tar"
    checkpoint = RepoCheckpoint(path=path)
    source.write_bytes(b"old complete snapshot")
    checkpoint.save(source)
    source.write_bytes(b"new complete snapshot")
    replace = os.replace

    def fail(source, destination):
        assert path.read_bytes() == b"old complete snapshot"
        assert Path(source).read_bytes() == b"new complete snapshot"
        raise OSError("simulated failed atomic rename")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="atomic rename"):
        checkpoint.save(source)
    assert path.read_bytes() == b"old complete snapshot"
    monkeypatch.setattr(os, "replace", replace)
    checkpoint.save(source)
    assert path.read_bytes() == b"new complete snapshot"


class UnavailableBucket(MemoryStore):
    unavailable = False

    def upload(self, files):
        if self.unavailable:
            raise OSError("bucket unavailable")
        super().upload(files)


async def test_storage_failure_withholds_push_success_and_keeps_good_snapshot(tmp_path, team):
    resource, url, _, _, as_agent = await team(None)
    bucket = UnavailableBucket()
    resource.checkpoint_store = RepoCheckpoint(bucket=bucket, key="checkpoint.tar")
    await resource.checkpoint()
    previous = bucket.files["checkpoint.tar"]
    work = tmp_path / "checkout"
    await as_agent(AGENTS[0], "clone", url, str(work))
    git_out("-C", str(work), "commit", "--allow-empty", "-m", "Push during outage")
    bucket.unavailable = True
    push = await as_agent(AGENTS[0], "-C", str(work), "push", "origin", "main", check=False)
    assert push.returncode != 0
    assert bucket.files["checkpoint.tar"] == previous
    bucket.unavailable = False
    # Git may have updated refs before storage failed. Even an up-to-date retry (no POST)
    # checkpoints them before advertising the refs, rather than trusting a stale dirty bit.
    await as_agent(AGENTS[0], "-C", str(work), "push", "origin", "main")
    assert bucket.files["checkpoint.tar"] != previous


async def test_concurrent_pushes_checkpoint_all_branches(tmp_path, team):
    resource, url, _, _, as_agent = await team(None)
    checkpoint = RepoCheckpoint(bucket=MemoryStore(), key="repo.tar")
    resource.checkpoint_store = checkpoint
    pushes = []
    for i, name in enumerate(AGENTS):
        work = tmp_path / name
        await as_agent(name, "clone", url, str(work))
        git_out("-C", str(work), "switch", "-c", f"feature-{i}")
        git_out("-C", str(work), "commit", "--allow-empty", "-m", name)
        pushes.append(as_agent(name, "-C", str(work), "push", "origin", f"feature-{i}"))
    await asyncio.gather(*pushes)
    replacement = local_repo.Resource({"workspace": "/app"}, state_dir=tmp_path / "replacement",
                                      agents=[], secrets=[])
    replacement.checkpoint_store = checkpoint
    try:
        await replacement.start()
        assert local_repo.refs(replacement.repository) == local_repo.refs(resource.repository)
        assert len(local_repo.refs(replacement.repository)) == 3
    finally:
        await replacement.stop()


async def test_invalid_bundle_is_rejected_without_losing_checkpoint(tmp_path):
    path = tmp_path / "checkpoint.tar"
    with tarfile.open(path, "w") as archive:
        for name, content in {"repository.bundle": b"broken bundle",
                              "initial.json": b'{"initial_commit": "bad"}',
                              "pushes.jsonl": b""}.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
    previous = path.read_bytes()
    resource = local_repo.Resource({"workspace": "/app"}, state_dir=tmp_path / "state",
                                   agents=[], secrets=[])
    resource.checkpoint_store = RepoCheckpoint(path=path)
    with pytest.raises(RuntimeError, match="checkpoint is corrupt"):
        await resource.start()
    assert path.read_bytes() == previous
    assert not (resource.state_dir / "initial.json").exists()


@pytest.mark.parametrize("storage", ["shared", "bucket", "local"])
async def test_worker_selects_durable_storage_and_revokes_stale_writer(tmp_path, monkeypatch, storage):
    monkeypatch.delenv("LEGION_RESULTS_DIR", raising=False)
    if storage == "shared":
        monkeypatch.setenv("LEGION_RESULTS_DIR", str(tmp_path / "results"))
        monkeypatch.setenv("SWARM", "run")
    cfg = WorkerConfig.from_env({"LEGION_URL": "http://controller", "LEGION_TOKEN": "test",
                                 "WORKER_ID": "worker", "SWARM": "run", "TYPE": "agent",
                                 "DEADLINE": "2030-01-01T00:00:00Z", "WORK_ROOT": str(tmp_path),
                                 "BUCKET_ID": "ns/bucket" if storage != "local" else ""})
    client = ControllerClient(cfg.url, cfg.token)
    try:
        worker = Worker(cfg, client)
        checkpoint = worker.harbor.repo_checkpoint
        if storage == "local":
            assert checkpoint is None
        elif storage == "shared":
            assert checkpoint.path == tmp_path / "results/run/_checkpoints/local_repo.tar"
            assert checkpoint.bucket is None  # shared Slurm storage needs no Hub round-trip
            source = tmp_path / "snapshot.tar"
            source.write_bytes(b"complete snapshot")
            checkpoint.save(source)
            await worker.abandon("replaced")
            source.write_bytes(b"stale snapshot")
            with pytest.raises(RuntimeError, match="replaced worker"):
                checkpoint.save(source)
            assert checkpoint.path.read_bytes() == b"complete snapshot"
        else:
            assert checkpoint.path is None
            assert checkpoint.bucket.bucket_id == "ns/bucket"
            assert checkpoint.key == "run/_resources/local_repo/checkpoint.tar"
    finally:
        await client.aclose()
