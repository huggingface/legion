"""Durability through real Git HTTP pushes and loss of the serving process/workdir."""

import asyncio
import dataclasses
import fcntl
import io
import json
import os
import selectors
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import httpx
import pytest

from legion.harbor.builtin.resources import gateway, local_repo
from legion.harbor.repo_checkpoint import RepoCheckpoint
from legion.worker.main import ControllerClient, Worker, WorkerConfig

from ..repo_checkpoint_fakes import DiskBucket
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


async def assert_reaped(pid):
    deadline = time.monotonic() + 2
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        assert time.monotonic() < deadline, f"storage child {pid} was not reaped"
        await asyncio.sleep(0.01)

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
        # Read bytes with a deadline; TextIO.readline can wait forever on a partial line.
        output = b""
        deadline = time.monotonic() + 15
        with selectors.DefaultSelector() as selector:
            selector.register(p.stdout, selectors.EVENT_READ)
            while output.count(b"\n") < 2:
                remaining = deadline - time.monotonic()
                assert remaining > 0 and selector.select(remaining), log.name
                assert len(output) < 65536, "unexpectedly large server handshake"
                chunk = os.read(p.stdout.fileno(), 4096)
                assert chunk, Path(log.name).read_text()
                output += chunk
        lines = output.decode().splitlines()
        assert lines[0].startswith("Gateway:"), log.name
        info = json.loads(lines[1])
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
    bucket = DiskBucket(tmp_path / "bucket")
    checkpoint = RepoCheckpoint(bucket=bucket, key="run/_resources/local_repo/checkpoint.tar")
    resource, url, _, seed, as_agent = await team(None, checkpoint=checkpoint)
    work = tmp_path / "checkout"
    await as_agent(AGENTS[0], "clone", url, str(work))
    (work / "answer.txt").write_text("recovered\n")
    git_out("-C", str(work), "add", "answer.txt")
    git_out("-C", str(work), "commit", "-m", "Published")
    await as_agent(AGENTS[0], "-C", str(work), "push", "origin", "main")
    assert bucket.uploads == [[checkpoint.key], [checkpoint.key]]  # startup seed, then push
    replacement = local_repo.Resource({"workspace": "/app"}, state_dir=tmp_path / "replacement",
                                      agents=[], secrets=[])
    replacement.checkpoint_store = checkpoint
    gw = gateway.Resource({"port": 0}, state_dir=tmp_path / "new-gateway", agents=[], secrets=[])
    gw.git = replacement
    try:
        await replacement.start()
        assert bucket.uploads == [[checkpoint.key], [checkpoint.key]]  # restore uploads nothing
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
    with pytest.raises(RuntimeError, match="checkpoint is corrupt or incompatible; refusing to reseed"):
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


async def test_storage_failure_withholds_push_success_and_keeps_good_snapshot(tmp_path, team, caplog):
    bucket = DiskBucket(tmp_path / "bucket")
    resource, url, _, _, as_agent = await team(
        None, checkpoint=RepoCheckpoint(bucket=bucket, key="checkpoint.tar"))
    await resource.checkpoint()
    previous = bucket.files["checkpoint.tar"]
    work = tmp_path / "checkout"
    await as_agent(AGENTS[0], "clone", url, str(work))
    git_out("-C", str(work), "commit", "--allow-empty", "-m", "Push during outage")
    bucket.unavailable = True
    push = await as_agent(AGENTS[0], "-C", str(work), "push", "origin", "main", check=False)
    assert push.returncode != 0 and "503" in push.stderr
    assert "503 repository checkpoint failed; retry the push" in caplog.text
    assert "Exception in ASGI application" not in caplog.text
    assert bucket.files["checkpoint.tar"] == previous
    bucket.unavailable = False
    # Git may have updated refs before storage failed. Even an up-to-date retry (no POST)
    # checkpoints them before advertising the refs, rather than trusting a stale dirty bit.
    await as_agent(AGENTS[0], "-C", str(work), "push", "origin", "main")
    assert bucket.files["checkpoint.tar"] != previous


async def test_concurrent_pushes_checkpoint_all_branches(tmp_path, team):
    checkpoint = RepoCheckpoint(bucket=DiskBucket(tmp_path / "bucket"), key="repo.tar")
    resource, url, _, _, as_agent = await team(None, checkpoint=checkpoint)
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
                              "pushes.jsonl": b"",
                              "checkpoint.json": b'{"version": 1, "run_identity": null, "generation": 1}'}.items():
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


def test_return_to_an_earlier_node_restores_newer_durable_state(tmp_path, serving_process):
    snapshot = tmp_path / "durable.tar"
    options = {"workspace": "/app"}
    a, _, _ = serving_process(tmp_path / "node-a", snapshot, options)
    a.kill()
    a.wait(timeout=10)
    b, url, token = serving_process(tmp_path / "node-b", snapshot, options)
    work = tmp_path / "checkout"
    header = f"http.extraHeader=X-World-Token: {token}"
    git_out("-c", header, "clone", url, str(work))
    git_out("-C", str(work), "commit", "--allow-empty", "-m", "Acknowledged on B")
    git_out("-c", header, "-C", str(work), "push", "origin", "main")
    latest = git_out("-C", str(work), "rev-parse", "HEAD")
    b.kill()
    b.wait(timeout=10)
    serving_process(tmp_path / "node-a", snapshot, options)
    assert git_out("-C", str(tmp_path / "node-a/repo.git"), "rev-parse", "main") == latest
    with tarfile.open(snapshot) as archive:
        bundle = tmp_path / "latest.bundle"
        bundle.write_bytes(archive.extractfile("repository.bundle").read())
    assert git_out("bundle", "list-heads", str(bundle), "refs/heads/main").split()[0] == latest


@pytest.mark.parametrize("mismatch", ["seed", "run", "marker"])
async def test_incompatible_checkpoint_never_installs_over_local_state(tmp_path, mismatch):
    snapshot = tmp_path / "checkpoint.tar"
    original = local_repo.Resource({"workspace": "/app"}, state_dir=tmp_path / "original",
                                   agents=[], secrets=[])
    original.checkpoint_store = RepoCheckpoint(path=snapshot, identity="launch-a")
    await original.start()
    await original.stop()
    if mismatch == "marker":
        with tarfile.open(snapshot) as archive:
            contents = {member.name: archive.extractfile(member).read() for member in archive}
        marker = json.loads(contents["initial.json"])
        marker["run_identity"] = "inconsistent-run"
        contents["initial.json"] = json.dumps(marker).encode()
        with tarfile.open(snapshot, "w") as archive:
            for name, data in contents.items():
                member = tarfile.TarInfo(name)
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
    previous = snapshot.read_bytes()
    options = {"workspace": "/app"}
    if mismatch == "seed":
        seed = tmp_path / "other-seed"
        options |= {"seed_repository": str(seed), "seed_commit": make_seed(seed, {"x": "x"})}
    state = tmp_path / "existing"
    local = local_repo.Resource(options, state_dir=state, agents=[], secrets=[])
    await local.start()
    await local.stop()
    initial = (state / "initial.json").read_bytes()
    before = local_repo.refs(state / "repo.git")
    restored = local_repo.Resource(options, state_dir=state, agents=[], secrets=[])
    restored.checkpoint_store = RepoCheckpoint(
        path=snapshot, identity="launch-b" if mismatch == "run" else "launch-a")
    message = "belongs to another run" if mismatch == "run" else "checkpoint is corrupt or incompatible"
    with pytest.raises(RuntimeError, match=message) as error:
        await restored.start()
    if mismatch == "run":
        assert str(snapshot) in str(error.value) and "back up and remove only this checkpoint" in str(error.value)
    assert (state / "initial.json").read_bytes() == initial
    assert local_repo.refs(state / "repo.git") == before
    assert snapshot.read_bytes() == previous


async def test_invalid_seed_is_refused_before_checkpointing(tmp_path):
    seed = tmp_path / "seed"
    seed.mkdir()
    git_out("-C", str(seed), "init", "--bare", "-b", "main")
    tree = local_repo.git(seed, "hash-object", "-w", "-t", "tree", "--stdin", input=b"").stdout.strip()
    commit = b"tree " + tree + (b"\nauthor test <test@invalid> 1000000000 +99999\n"
                                b"committer test <test@invalid> 1000000000 +0000\n\nbad timezone\n")
    sha = local_repo.git(seed, "hash-object", "--literally", "-w", "-t", "commit", "--stdin", input=commit)
    sha = sha.stdout.decode().strip()
    git_out("-C", str(seed), "update-ref", "refs/heads/main", sha)
    resource = local_repo.Resource({"workspace": "/app", "seed_repository": str(seed),
                                    "seed_commit": sha}, state_dir=tmp_path / "state",
                                   agents=[], secrets=[])
    resource.checkpoint_store = RepoCheckpoint(path=tmp_path / "checkpoint.tar")
    with pytest.raises(ValueError, match="seed failed Git validation:.*badTimezone"):
        await resource.start()
    assert not resource.checkpoint_store.path.exists()
    assert not (resource.state_dir / "initial.json").exists()


@pytest.mark.parametrize("writable", [True, False])
async def test_stop_checkpoints_external_ref_changes_only_when_writable(tmp_path, writable):
    bucket = DiskBucket(tmp_path / "bucket")
    resource = local_repo.Resource({"workspace": "/app"}, state_dir=tmp_path / "state",
                                   agents=[], secrets=[])
    resource.checkpoint_store = RepoCheckpoint(bucket=bucket, key="repo.tar")
    await resource.start()
    before = bucket.files["repo.tar"]
    git_out("-C", str(resource.repository), "update-ref", "refs/heads/side", resource.seed_commit)
    resource.checkpoint_store.writable = writable
    await resource.stop()
    assert len(bucket.uploads) == (2 if writable else 1)
    assert (bucket.files["repo.tar"] != before) is writable
    if writable:
        restored = local_repo.Resource({"workspace": "/app"}, state_dir=tmp_path / "replacement",
                                       agents=[], secrets=[])
        restored.checkpoint_store = RepoCheckpoint(bucket=bucket, key="repo.tar")
        try:
            await restored.start()
            assert "refs/heads/side" in local_repo.refs(restored.repository)
        finally:
            await restored.stop()


async def test_checkpoint_generation_prevents_older_upload_overwrite(tmp_path):
    checkpoint = RepoCheckpoint(path=tmp_path / "durable.tar")
    newer, older = tmp_path / "new.tar", tmp_path / "old.tar"
    newer.write_bytes(b"newer snapshot")
    older.write_bytes(b"older snapshot")
    await checkpoint.publish(newer, 2, deadline=time.monotonic() + 10)
    await checkpoint.publish(older, 1, deadline=time.monotonic() + 10)
    assert checkpoint.path.read_bytes() == b"newer snapshot"


async def test_slow_storage_does_not_hold_push_lock_and_is_killed_at_deadline(tmp_path, team):
    bucket = DiskBucket(tmp_path / "bucket")
    resource, url, _, _, as_agent = await team(
        None, checkpoint=RepoCheckpoint(bucket=bucket, key="repo.tar"))
    work = tmp_path / "checkout"
    await as_agent(AGENTS[0], "clone", url, str(work))
    git_out("-C", str(work), "commit", "--allow-empty", "-m", "New refs")
    previous = bucket.files["repo.tar"]
    (bucket.root / "delay").write_text("10")
    (bucket.root / "started").unlink()
    git_out("-C", str(resource.repository), "update-ref", "refs/heads/extra", resource.seed_commit)
    pending = asyncio.create_task(resource.checkpoint(deadline=time.monotonic() + 3))
    deadline = time.monotonic() + 2.5
    while not (bucket.root / "started").exists():
        assert time.monotonic() < deadline
        await asyncio.sleep(0.02)
    child = int((bucket.root / "started").read_text())
    # A real receive-pack and both hooks must proceed while the snapshot upload is blocked.
    await asyncio.to_thread(git_out, "-c", f"core.hooksPath={resource.hooks}", "-C", str(work),
                            "push", str(resource.repository), "HEAD:refs/heads/parallel")
    with pytest.raises(TimeoutError):
        await pending
    await assert_reaped(child)
    assert bucket.files["repo.tar"] == previous
    (bucket.root / "delay").unlink()
    await resource.checkpoint()
    assert bucket.files["repo.tar"] != previous


async def test_push_lock_wait_has_a_deadline(tmp_path, team):
    resource, _, _, _, _ = await team(None, checkpoint=RepoCheckpoint(path=tmp_path / "repo.tar"))
    with (resource.state_dir / "push.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(TimeoutError):
            await resource.checkpoint(deadline=time.monotonic() + 0.1)
    await resource.checkpoint()


async def test_checkpoint_load_retries_transient_bucket_errors(tmp_path):
    bucket = DiskBucket(tmp_path / "bucket")
    (bucket.root / "load-failures").write_text("2")
    resource = local_repo.Resource({"workspace": "/app"}, state_dir=tmp_path / "state",
                                   agents=[], secrets=[])
    resource.checkpoint_store = RepoCheckpoint(bucket=bucket, key="repo.tar")
    try:
        await resource.start()
        assert (bucket.root / "load-failures").read_text() == "0"
        assert "repo.tar" in bucket.files
    finally:
        await resource.stop()


@pytest.mark.parametrize("failure", ["storage", "timeout"])
async def test_receive_advertisement_checkpoint_failures_return_503(tmp_path, team, monkeypatch,
                                                                 caplog, failure):
    bucket = DiskBucket(tmp_path / "bucket")
    resource, url, tokens, _, _ = await team(
        None, checkpoint=RepoCheckpoint(bucket=bucket, key="repo.tar"))
    git_out("-C", str(resource.repository), "update-ref", "refs/heads/dirty", resource.seed_commit)
    if failure == "storage":
        bucket.unavailable = True
    else:
        (bucket.root / "delay").write_text("10")
        monkeypatch.setattr(gateway, "GIT_TIMEOUT", 0.5)
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            response = await client.get(url + "/info/refs", params={"service": "git-receive-pack"},
                                        headers={"X-World-Token": tokens[AGENTS[0]]})
        assert response.status_code == 503
        assert response.json()["error"]["message"] == "repository checkpoint failed; retry the push"
        assert response.headers["retry-after"] == "1"
        assert "503 repository checkpoint failed; retry the push" in caplog.text
        assert "Exception in ASGI application" not in caplog.text
    finally:
        bucket.unavailable = False
        (bucket.root / "delay").unlink(missing_ok=True)


@pytest.mark.parametrize("end", ["cancel", "revoke"])
async def test_inflight_storage_client_is_reaped_on_cancellation_or_revocation(tmp_path, end):
    bucket = DiskBucket(tmp_path / "bucket")
    checkpoint = RepoCheckpoint(bucket=bucket, key="repo.tar")
    snapshot = tmp_path / "snapshot.tar"
    snapshot.write_bytes(b"good snapshot")
    await checkpoint.publish(snapshot, 1, deadline=time.monotonic() + 10)
    snapshot.write_bytes(b"pending snapshot")
    (bucket.root / "delay").write_text("10")
    (bucket.root / "started").unlink()
    pending = asyncio.create_task(checkpoint.publish(snapshot, 2, deadline=time.monotonic() + 10))
    try:
        deadline = time.monotonic() + 5
        while not (bucket.root / "started").exists():
            assert time.monotonic() < deadline
            await asyncio.sleep(0.02)
        child = int((bucket.root / "started").read_text())
        if end == "cancel":
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
        else:
            checkpoint.writable = False
            with pytest.raises(RuntimeError):
                await pending
        await assert_reaped(child)
        assert bucket.files["repo.tar"] == b"good snapshot"
        (bucket.root / "delay").unlink()
        if end == "cancel":
            await checkpoint.publish(snapshot, 3, deadline=time.monotonic() + 10)
            assert bucket.files["repo.tar"] == b"pending snapshot"
        else:
            with pytest.raises(RuntimeError, match="replaced worker"):
                await checkpoint.publish(snapshot, 3, deadline=time.monotonic() + 10)
    finally:
        if not pending.done():
            pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)


@pytest.mark.parametrize("legacy", [False, True])
async def test_missing_durable_copy_never_adopts_local_state_from_another_run(tmp_path, legacy, caplog):
    state, snapshot = tmp_path / "state", tmp_path / "repo.tar"
    first = local_repo.Resource({"workspace": "/app"}, state_dir=state, agents=[], secrets=[])
    first.checkpoint_store = RepoCheckpoint(path=snapshot, identity="first-launch")
    await first.start()
    old_commit = git_out("-C", str(first.repository), "commit-tree", "main^{tree}", "-p", "main",
                         "-m", "pre-upgrade work")
    git_out("-C", str(first.repository), "update-ref", "refs/heads/old-run", old_commit)
    await first.stop()
    snapshot.unlink()
    if legacy:
        marker = json.loads((state / "initial.json").read_text())
        marker.pop("run_identity")
        (state / "initial.json").write_text(json.dumps(marker))
    (state / "pushes.jsonl").write_text("old run push log\n")
    (state / "quota.json").write_text("old quota state")
    second = local_repo.Resource({"workspace": "/app"}, state_dir=state, agents=[], secrets=[])
    second.checkpoint_store = RepoCheckpoint(path=snapshot, identity="new-launch")
    try:
        await second.start()
        assert snapshot.is_file()
        assert local_repo.refs(second.repository) == {"refs/heads/main": second.seed_commit}
        assert not (state / "pushes.jsonl").exists()
        assert json.loads((state / "quota.json").read_text())["pending"] == {}
        saved, = state.glob("discarded-*")
        assert git_out("-C", str(saved / "repo.git"), "rev-parse", "old-run") == old_commit
        assert json.loads((saved / "initial.json").read_text())["initial_commit"] == first.seed_commit
        assert (saved / "pushes.jsonl").read_text() == "old run push log\n"
        assert (saved / "quota.json").read_text() == "old quota state"
        assert "Moved local_repo state from another run" in caplog.text and str(saved) in caplog.text
    finally:
        await second.stop()


async def test_worker_checkpoint_identity_survives_replacement_but_not_a_new_run(tmp_path, monkeypatch):
    monkeypatch.delenv("LEGION_RESULTS_DIR", raising=False)
    cfg = WorkerConfig.from_env({"LEGION_URL": "http://controller", "LEGION_TOKEN": "launch-token",
                                 "WORKER_ID": "worker", "SWARM": "run", "TYPE": "agent",
                                 "DEADLINE": "2030-01-01T00:00:00Z", "WORK_ROOT": str(tmp_path),
                                 "BUCKET_ID": "ns/bucket", "LEGION_RUN_ID": "launch-id"})
    client = ControllerClient(cfg.url, cfg.token)
    try:
        first = Worker(cfg, client).harbor.repo_checkpoint
        replacement = Worker(dataclasses.replace(cfg, incarnation="next-node"), client).harbor.repo_checkpoint
        rotated = Worker(dataclasses.replace(cfg, token="rotated-token"), client).harbor.repo_checkpoint
        new_run = Worker(dataclasses.replace(cfg, run_id="fresh-launch-id"), client).harbor.repo_checkpoint
        assert first.identity and first.identity == replacement.identity == rotated.identity
        assert first.identity != new_run.identity
    finally:
        await client.aclose()


@pytest.mark.parametrize("durable", [False, True])
async def test_warning_level_seed_history_remains_usable(tmp_path, durable):
    seed = tmp_path / "seed"
    make_seed(seed, {"old.txt": "legacy"})
    blob = git_out("-C", str(seed), "rev-parse", "HEAD:old.txt")
    raw_tree = b"0100644 old.txt\0" + bytes.fromhex(blob)
    tree = local_repo.git(seed, "hash-object", "--literally", "-w", "-t", "tree", "--stdin",
                          input=raw_tree).stdout.strip()
    raw_commit = b"tree " + tree + (b"\nauthor test <test@invalid> 1000000000 +0000\n"
                                   b"committer test <test@invalid> 1000000000 +0000\n\nlegacy\n")
    sha = local_repo.git(seed, "hash-object", "--literally", "-w", "-t", "commit", "--stdin",
                         input=raw_commit).stdout.decode().strip()
    git_out("-C", str(seed), "update-ref", "refs/heads/main", sha)
    assert "zeroPaddedFilemode" in local_repo.git(seed, "fsck", "--full").stderr.decode()
    options = {"workspace": "/app", "seed_repository": str(seed), "seed_commit": sha}
    resource = local_repo.Resource(options, state_dir=tmp_path / "state", agents=[], secrets=[])
    if durable:
        resource.checkpoint_store = RepoCheckpoint(path=tmp_path / "repo.tar")
    await resource.start()
    await resource.stop()
    if durable:
        restored = local_repo.Resource(options, state_dir=tmp_path / "replacement", agents=[], secrets=[])
        restored.checkpoint_store = RepoCheckpoint(path=tmp_path / "repo.tar")
        try:
            await restored.start()
            assert git_out("-C", str(restored.repository), "rev-parse", "main") == sha
        finally:
            await restored.stop()


async def test_receive_pack_timeout_is_not_reported_as_checkpoint_failure(tmp_path, team,
                                                                        monkeypatch, caplog):
    resource, url, _, _, as_agent = await team(
        None, checkpoint=RepoCheckpoint(path=tmp_path / "repo.tar"))
    work = tmp_path / "checkout"
    await as_agent(AGENTS[0], "clone", url, str(work))
    git_out("-C", str(work), "commit", "--allow-empty", "-m", "waiting for hook")
    (Path(resource.hooks) / "pre-receive").write_text("#!/bin/sh\nsleep 3\nexit 1\n")
    monkeypatch.setattr(gateway, "GIT_TIMEOUT", 0.5)
    result = await as_agent(AGENTS[0], "-C", str(work), "push", "origin", "main", check=False)
    assert result.returncode and "503" in result.stderr
    assert "push timed out; retry the push" in caplog.text
    assert "repository checkpoint failed" not in caplog.text


async def test_cancelled_shared_disk_write_cleans_its_staging_directory(tmp_path):
    checkpoint = RepoCheckpoint(path=tmp_path / "shared" / "repo.tar")
    previous = tmp_path / "previous.tar"
    previous.write_bytes(b"complete checkpoint")
    await checkpoint.publish(previous, 1, deadline=time.monotonic() + 10)
    blocked = tmp_path / "blocked.tar"
    os.mkfifo(blocked)
    with pytest.raises(TimeoutError):
        await checkpoint.publish(blocked, 2, deadline=time.monotonic() + 0.5)
    assert checkpoint.path.read_bytes() == b"complete checkpoint"
    assert list(checkpoint.path.parent.glob("*.tmp")) == []


async def test_old_shared_disk_staging_is_swept_without_touching_recent_work(tmp_path):
    checkpoint = RepoCheckpoint(path=tmp_path / "shared" / "repo.tar")
    checkpoint.path.parent.mkdir()
    old = checkpoint.path.parent / "tmp-orphan.tmp"
    recent = checkpoint.path.parent / ".repo.tar.active.tmp"
    for folder in (old, recent):
        folder.mkdir()
        (folder / "snapshot.tar").write_bytes(b"partial")
    os.utime(old, (time.time() - 1000, time.time() - 1000))
    checkpoint.path.write_bytes(b"good")
    destination = tmp_path / "download.tar"
    assert await checkpoint.transfer("load", destination, deadline=time.monotonic() + 10)
    assert destination.read_bytes() == b"good" and not old.exists()
    assert recent.is_dir()


@pytest.mark.parametrize(("status", "text_only"), [(429, False), (403, False), (403, True)])
async def test_bucket_retry_after_and_redacted_status(tmp_path, status, text_only):
    bucket = DiskBucket(tmp_path / "bucket")
    (bucket.root / "status").write_text(str(status))
    if text_only:
        (bucket.root / "status-in-text").touch()
    (bucket.root / "retry-after").write_text("1")
    (bucket.root / "load-failures").write_text("1" if status == 429 else "2")
    checkpoint = RepoCheckpoint(bucket=bucket, key="repo.tar")
    started = time.monotonic()
    if status == 429:
        assert not await checkpoint.transfer("load", tmp_path / "download.tar", deadline=started + 10)
        assert time.monotonic() - started >= 1
        assert (bucket.root / "load-failures").read_text() == "0"
    else:
        with pytest.raises(RuntimeError, match="HTTP 403") as error:
            await checkpoint.transfer("load", tmp_path / "download.tar", deadline=started + 10)
        assert "must-not-leak" not in str(error.value) and "https://" not in str(error.value)
        assert (bucket.root / "load-failures").read_text() == "1"  # permanent errors are not retried


@pytest.mark.skipif(os.geteuid() == 0, reason="permission failure requires an unprivileged user")
async def test_undeletable_staging_does_not_block_checkpoint_io(tmp_path, caplog):
    checkpoint = RepoCheckpoint(path=tmp_path / "shared" / "repo.tar")
    checkpoint.path.parent.mkdir()
    checkpoint.path.write_bytes(b"good")
    stale = checkpoint.path.parent / ".repo.tar.undeletable.tmp"
    stale.mkdir()
    (stale / "snapshot.tar").write_bytes(b"partial")
    os.utime(stale, (time.time() - 1000, time.time() - 1000))
    stale.chmod(0o500)
    try:
        downloaded = tmp_path / "download.tar"
        assert await checkpoint.transfer("load", downloaded, deadline=time.monotonic() + 10)
        assert downloaded.read_bytes() == b"good"
        downloaded.write_bytes(b"new complete snapshot")
        await checkpoint.publish(downloaded, 1, deadline=time.monotonic() + 10)
        assert checkpoint.path.read_bytes() == b"new complete snapshot"
        assert stale.is_dir() and "Cannot remove stale local_repo staging" in caplog.text
    finally:
        stale.chmod(0o700)


async def test_start_sweeps_stale_node_scratch_but_retains_recent_work_and_backups(tmp_path):
    state = tmp_path / "state"
    state.mkdir()
    stale, recent, saved = state / "tmp-old", state / "tmp-recent", state / "discarded-previous"
    for folder in (stale, recent, saved):
        folder.mkdir()
        (folder / "repository.bundle").write_bytes(b"scratch or backup")
    os.utime(stale, (time.time() - 1000, time.time() - 1000))
    outside = tmp_path / "outside"
    outside.mkdir()
    (state / "tmp-symlink").symlink_to(outside, target_is_directory=True)
    resource = local_repo.Resource({"workspace": "/app"}, state_dir=state, agents=[], secrets=[])
    try:
        await resource.start()
        assert not stale.exists() and recent.is_dir() and saved.is_dir()
        assert outside.is_dir() and (state / "tmp-symlink").is_symlink()
    finally:
        await resource.stop()
