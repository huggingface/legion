"""`legion launch` starts what serves the run when no controller answers (`ops.up`), and `legion
stop --release` ends it after a verified checkpoint (`ops.down`): Slurm with fake sbatch /
squeue / scancel on PATH, HF Jobs with a fake HfApi, the controller in process."""

from __future__ import annotations

import getpass
import math
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from legion import cli, ops
from legion.client import Client
from legion.controller.api import create_app
from legion.models import SwarmSpec
from legion.ops import SpecError, read_spec
from legion.rundir import SLURM_SCRIPTS

from .conftest import TOKEN, make_spec, wire, write_spec

runner = CliRunner()
MANIFEST = {"world_api": "v1", "name": "w", "version": "1", "tools": [{"name": "act"}]}
ME = getpass.getuser()


def _commands(tmp_path: Path) -> tuple[Path, Path]:
    """Fake sbatch/squeue/scancel and their call log. `jobs` holds `<job name> <state>` lines;
    squeue keeps listing ended jobs, as the real one does for a few minutes."""
    bin_, calls, jobs = tmp_path / "bin", tmp_path / "calls", tmp_path / "jobs"
    bin_.mkdir()
    jobs.write_text("")
    scripts = {
        "sbatch": f"""echo "sbatch $*" >> {calls}
echo "$2 RUNNING" >> {jobs}
echo Submitted batch job 1""",
        "squeue": f"""echo "squeue $*" >> {calls}
awk -v n="$5" '$1 == n {{print $2}}' {jobs}""",
        # a cancelled job, or a world signalled for its clean stop, ends at once
        "scancel": f"""echo "scancel $*" >> {calls}
sed -i "s/^${{@: -1}} .*/${{@: -1}} CANCELLED/" {jobs}""",
    }
    for name, body in scripts.items():
        (bin_ / name).write_text(f"#!/bin/bash\n{body}\n")
        (bin_ / name).chmod(0o755)
    return bin_, calls


def _log(calls: Path) -> list[str]:
    return [x for x in calls.read_text().splitlines() if not x.startswith("squeue")]


@pytest.fixture
def slurm_run(tmp_path, monkeypatch, store):
    """A run directory (as `legion init` leaves it) whose spec has a world command, the fake
    Slurm commands on PATH and the controller in process (its world faked)."""
    bin_, calls = _commands(tmp_path)
    monkeypatch.setenv("PATH", f"{bin_}:{os.environ['PATH']}")
    run = tmp_path / "run"
    for sub in ("hosts", "logs", "experiment"):
        (run / sub).mkdir(parents=True)
    shutil.copytree(SLURM_SCRIPTS, run / "slurm")
    (run / "run.env").write_text(f"LEGION_TOKEN={TOKEN}\nWORLD_CPUS=8\n")
    spec = make_spec().model_dump(mode="json", exclude_none=True)
    spec["compute"] = {"kind": "slurm"}
    spec["world"] = {"command": ["{python}", "-m", "legion.world", "serve", "w:W"],
                     "url": "http://world.invalid:8000", "token_env": "WT"}
    f = run / "experiment" / "spec.yaml"
    f.write_text(yaml.safe_dump(spec))

    def checkpoint() -> int:  # the controller's StateSync.push, faked: logged in order
        with calls.open("a") as out:
            out.write("checkpoint\n")
        if (tmp_path / "bucket-down").exists():
            raise OSError("bucket 503")
        return 3

    world = httpx.MockTransport(lambda req: httpx.Response(200, json=MANIFEST))
    app = create_app(store, TOKEN, checkpoint=checkpoint, secret_source={"WT": "s"},
                     world_transport=world, loop_interval=0)
    wire(monkeypatch, app)
    # a controller answers once its job wrote hosts/controller.host
    monkeypatch.setattr(Client, "answers",
                        lambda self: (run / "hosts" / "controller.host").is_file())
    real_workers = Client.workers

    def workers(self, swarm):  # the release's drain: logged in order
        with calls.open("a") as out:
            out.write("drain\n")
        return real_workers(self, swarm)

    monkeypatch.setattr(Client, "workers", workers)
    return SimpleNamespace(run=run, spec_file=str(f), calls=calls, tmp=tmp_path,
                           jobs=tmp_path / "jobs")


def _start_jobs_on_first_poll(monkeypatch, run: Path) -> list[str]:
    """The submitted jobs come up while `up` waits: their host files appear at its first poll."""
    polls: list[str] = []

    def poll(_s):
        polls.append("poll")
        (run / "hosts" / "world.host").write_text("node-w:8000\n")
        (run / "hosts" / "controller.host").write_text("node-c:7999\n")

    monkeypatch.setattr(ops, "_sleep", poll)
    return polls


def test_launch_starts_controller_and_world_waits_then_creates_and_release_ends_both(
        slurm_run, monkeypatch, store):
    r = slurm_run
    api = Client.for_run(r.run, need_host=False)
    polls = _start_jobs_on_first_poll(monkeypatch, r.run)
    said: list[str] = []
    done = ops.launch(api, read_spec(r.spec_file, api.env_files), r.spec_file,
                      env_files=api.env_files, preflight=False, say=said.append)
    assert done["up"] == {"jobs": {"world": "legion-world-run", "controller": "legion-ctl-run"},
                          "url": "http://node-c:7999"}
    assert polls == ["poll"] and any("waiting for the world and controller" in s for s in said)
    assert done["status"]["swarm"] == "demo" and store.get_swarm("demo") is not None  # created
    world, ctl = _log(r.calls)
    assert world == (f"sbatch -J legion-world-run -o {r.run}/logs/%x-%j.out -c 8 "
                     f"{r.run}/slurm/world.sbatch {r.run}")
    assert ctl == (f"sbatch -J legion-ctl-run -o {r.run}/logs/%x-%j.out "
                   f"{r.run}/slurm/controller.sbatch {r.run}")

    # stop --release: drain, checkpoint, the world's clean stop, then cancel what still runs
    r.calls.write_text("")
    res = runner.invoke(cli.app, ["--run", str(r.run), "stop", "demo", "--release"])
    assert res.exit_code == 0, res.output
    assert _log(r.calls) == ["drain", "checkpoint",
                             f"scancel --signal=TERM --batch -u {ME} -n legion-world-run",
                             f"scancel -u {ME} -n legion-ctl-run"]  # the world ended on SIGTERM
    assert "ended legion-world-run" in res.output and "ended legion-ctl-run" in res.output
    assert [p.name for p in (r.run / "hosts").iterdir()] == ["bucket_id"]
    assert (r.run / "hosts" / "bucket_id").read_text() == "ns/sh\n"

    # launch on the released run: the infrastructure comes back, the swarm resumes
    r.calls.write_text("")
    api = Client.for_run(r.run, need_host=False)
    _start_jobs_on_first_poll(monkeypatch, r.run)
    done = ops.launch(api, read_spec(r.spec_file, api.env_files), r.spec_file,
                      env_files=api.env_files)
    assert [x.split()[2] for x in _log(r.calls)] == ["legion-world-run", "legion-ctl-run"]
    assert "resumed" in done and "status" not in done
    assert "released" not in store.swarm_flags("demo")


def test_a_failed_final_checkpoint_is_reported_and_nothing_is_cancelled(slurm_run, monkeypatch):
    r = slurm_run
    api = Client.for_run(r.run, need_host=False)
    _start_jobs_on_first_poll(monkeypatch, r.run)
    ops.launch(api, read_spec(r.spec_file, api.env_files), r.spec_file, preflight=False)
    (r.tmp / "bucket-down").write_text("")
    r.calls.write_text("")
    res = runner.invoke(cli.app, ["--run", str(r.run), "stop", "demo", "--release"])
    assert res.exit_code == 1
    assert "final checkpoint failed: error 500" in res.output and "bucket 503" in res.output
    assert "nothing was ended" in res.output
    assert _log(r.calls) == ["drain", "checkpoint"]  # no scancel: the controller keeps its state
    assert "legion-ctl-run RUNNING" in r.jobs.read_text()


def test_a_pending_world_is_cancelled_not_signalled(slurm_run, monkeypatch):
    r = slurm_run
    api = Client.for_run(r.run, need_host=False)
    _start_jobs_on_first_poll(monkeypatch, r.run)
    ops.launch(api, read_spec(r.spec_file, api.env_files), r.spec_file, preflight=False)
    r.jobs.write_text("legion-world-run PENDING\nlegion-ctl-run RUNNING\n")  # requeued, waiting
    r.calls.write_text("")
    assert ops.stop(api, "demo", release=True)["down"]["ended"] == ["legion-world-run",
                                                                    "legion-ctl-run"]
    assert _log(r.calls) == ["drain", "checkpoint", f"scancel -u {ME} -n legion-world-run",
                             f"scancel -u {ME} -n legion-ctl-run"]


def test_launch_waits_for_a_queued_job_instead_of_submitting_another(slurm_run, monkeypatch):
    r = slurm_run
    r.jobs.write_text("legion-world-run PENDING\nlegion-ctl-run PENDING\n")  # from a launch
    api = Client.for_run(r.run, need_host=False)
    _start_jobs_on_first_poll(monkeypatch, r.run)
    done = ops.launch(api, read_spec(r.spec_file, api.env_files), r.spec_file, preflight=False)
    assert done["up"]["jobs"] == {"world": "legion-world-run", "controller": "legion-ctl-run"}
    assert _log(r.calls) == []  # no sbatch


def test_a_job_that_ends_before_it_comes_up_fails_the_launch(slurm_run, monkeypatch):
    r = slurm_run
    api = Client.for_run(r.run, need_host=False)
    monkeypatch.setattr(ops, "_sleep", lambda s: pytest.fail("no wait for a dead job"))
    (r.calls.parent / "bin" / "sbatch").write_text(  # submitted, then failed (still listed)
        f"#!/bin/bash\necho \"$2 FAILED\" >> {r.jobs}\n")
    with pytest.raises(SpecError, match=r"job legion-world-run ended before it came up"):
        ops.launch(api, read_spec(r.spec_file, api.env_files), r.spec_file, preflight=False)


def test_checkpoint_route(store):
    def push(fail: str) -> int:
        if fail:
            raise OSError(fail)
        return 2

    for checkpoint, code, body in ((None, 409, "no state sync"), (lambda: push(""), 200, "2"),
                                   (lambda: push("bucket 503"), 500, "bucket 503")):
        with TestClient(create_app(store, TOKEN, checkpoint=checkpoint),
                        headers={"Authorization": f"Bearer {TOKEN}"}) as c:
            r = c.post("/checkpoint")
            assert r.status_code == code and body in r.text


# ----------------------------------------------------------------- HF Jobs


class FakeHf:
    """HfApi's job calls; a job runs until cancelled. `log` is shared with the checkpoint."""

    def __init__(self, log: list[str]):
        self.log, self.jobs, self.kwargs = log, {}, None

    def whoami(self):
        return {"name": "ns"}

    def create_bucket(self, bucket_id, *, private, exist_ok):
        assert bucket_id == "ns/sh" and private and exist_ok

    def list_jobs(self, labels, namespace):
        return [SimpleNamespace(id=j, status=SimpleNamespace(stage=s))
                for j, s in self.jobs.items() if s == "RUNNING"]

    def run_job(self, **kw):
        self.kwargs = kw
        self.log.append("run_job")
        self.jobs["job1"] = "RUNNING"
        return SimpleNamespace(id="job1")

    def cancel_job(self, job_id, namespace):
        self.log.append(f"cancel_job {job_id} {namespace}")
        self.jobs[job_id] = "CANCELED"

    def inspect_job(self, job_id, namespace):
        return SimpleNamespace(status=SimpleNamespace(stage=self.jobs[job_id]))


def test_hf_jobs_launch_starts_the_controller_job_and_release_or_delete_cancels_it(
        tmp_path, monkeypatch, store, tick):
    log: list[str] = []
    hf = FakeHf(log)
    monkeypatch.setattr(ops, "_hf_api", lambda env: hf)
    monkeypatch.setattr(ops, "_sleep", lambda s: None)
    app = create_app(store, TOKEN, checkpoint=lambda: log.append("checkpoint") or 1)
    wire(monkeypatch, app)
    monkeypatch.setattr(Client, "answers", lambda self: "job1" in hf.jobs)
    env = {"LEGION_TOKEN": TOKEN, "HF_TOKEN": "hf", "ANTHROPIC_API_KEY": "sk",
           "LEGION_WHEEL_URL": "hf://buckets/ns/legion/dist/abc/legion.whl"}
    api = Client(env)
    f = write_spec(tmp_path / "spec.yaml", make_spec())
    done = ops.launch(api, read_spec(f), f, preflight=False)
    assert done["up"] == {"jobs": {"controller": "job1"}, "url": "https://job1--7860.hf.jobs"}
    assert api.env["LEGION_URL"] == "https://job1--7860.hf.jobs" and "status" in done
    kw = hf.kwargs
    assert kw["network_group"] == "legion" and kw["namespace"] == "ns"  # jobdeploy's default
    assert sorted(kw["secrets"]) == ["ANTHROPIC_API_KEY", "HF_TOKEN", "LEGION_TOKEN"]
    assert kw["env"]["LEGION_STATE_URL"] == "hf://buckets/ns/legion/controller/legion"
    assert kw["timeout"] == "48h"  # no loop `until` to bound the run

    log.clear()
    hf.jobs["other"] = "RUNNING"  # another run's controller in the same (default) group
    cancel, hf.cancel_job = hf.cancel_job, lambda **kw: None  # a cancel that does not take
    monkeypatch.setattr(ops, "STOP_WAIT_S", 0)
    with pytest.raises(SpecError, match="hf jobs cancel job1"):  # never reported as ended
        ops.stop(api, "demo", release=True)
    hf.cancel_job = cancel
    log.clear()
    out = ops.stop(api, "demo", release=True)  # the job LEGION_URL names ends, not the group's
    assert log == ["checkpoint", "cancel_job job1 ns"] and hf.jobs["other"] == "RUNNING"
    assert out["down"] == {"checkpoint": 1, "ended": ["controller job job1"]}

    hf.jobs["job1"] = "RUNNING"  # `legion launch` resumed it (the fake keeps the job id)
    log.clear()
    monkeypatch.setattr(ops, "_sleep", lambda s: tick())  # the controller drops the swarm
    res = runner.invoke(cli.app, ["stop", "demo", "--delete", "--yes"],
                        env={**env, "LEGION_URL": api.env["LEGION_URL"]})
    assert res.exit_code == 0, res.output
    assert log == ["checkpoint", "cancel_job job1 ns"] and store.get_swarm("demo") is None
    assert "ended controller job job1" in res.output and "released" not in res.output


def test_the_controller_job_timeout_follows_the_loops_until():
    def spec(**loop):
        return make_spec(researcher={"loop": {"prompt": "p", "every": "turn_end", **loop}})

    s = spec(**{"while": {"until": "2h"}})  # until + the drain grace + 1 h, in minutes
    assert ops.controller_timeout(s) == f"{math.ceil((7200 + s.stop_grace + 3600) / 60)}m"
    assert ops.controller_timeout(spec(**{"while": {"max_rounds": 3}})) == "48h"  # no until
    assert ops.controller_timeout(spec(**{"while": {"until": "90h"}})) == "2880m"  # 48 h at most


def test_a_controller_with_no_job_a_local_one_or_one_with_other_swarms_is_kept(api, tmp_path, store, clock):
    f = write_spec(tmp_path / "spec.yaml", make_spec())
    ops.launch(api, read_spec(f), f, preflight=False)
    assert ops.stop(api, "demo", release=True)["down"]["kept"].startswith("no job of this run")
    api.env = {**api.env, "LEGION_URL": "https://job9--7860.hf.jobs"}
    store.put_swarm(make_spec("other"), clock().timestamp())
    assert ops.down(api, "demo") == {"kept": "it also serves other"}
    local = SwarmSpec.model_validate({**make_spec("loc").model_dump(mode="json"),
                                      "compute": "local"})
    store.put_swarm(local, clock().timestamp())  # release frees a local run's workers only
    assert ops.down(api, "loc")["kept"].startswith("a local run keeps its controller")


def test_launch_hold_starts_the_jobs_held_and_creates_or_resumes_nothing(slurm_run, monkeypatch, store):
    r = slurm_run
    api = Client.for_run(r.run, need_host=False)
    _start_jobs_on_first_poll(monkeypatch, r.run)
    ops.launch(api, read_spec(r.spec_file, api.env_files), r.spec_file, preflight=False)
    with pytest.raises(SpecError, match="already serves this run"):  # its controller answers
        ops.launch(api, read_spec(r.spec_file), r.spec_file, hold=True)
    assert ops.stop(api, "demo", release=True)["down"]["ended"]
    r.calls.write_text("")
    api = Client.for_run(r.run, need_host=False)
    _start_jobs_on_first_poll(monkeypatch, r.run)
    done = ops.launch(api, read_spec(r.spec_file, api.env_files), r.spec_file, hold=True)
    assert [x.split()[2] for x in _log(r.calls)] == ["legion-world-run", "legion-ctl-run"]
    assert (r.run / "controller.hold").is_file()  # controller.sbatch: LEGION_HOLD_ON_START=1
    assert set(done["held"]["held"]["types"]) == set(store.get_swarm("demo")["spec"].types)
    assert "resumed" not in done and "status" not in done
    assert store.swarm_flags("demo")["released"]  # still released: `legion launch` lifts it
