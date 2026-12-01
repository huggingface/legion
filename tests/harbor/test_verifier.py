"""legion.harbor.verifier, built through Harbor's factory as a Trial builds it, on legion's docker
and podman environments over a fake subprocess: a task's `[verifier.env]` `${NAME}` reads the
worker's value only for the spec's `task.secrets`, once; those values stay out of every argv,
out of os.environ and out of the Trial's files and errors."""

import asyncio
import itertools
import json
import os
import threading
import time
import traceback
from types import SimpleNamespace

import pytest
from harbor.environments.base import ExecResult
from harbor.environments.docker import docker
from harbor.environments.factory import EnvironmentFactory
from harbor.models.task.task import Task
from harbor.models.trial.config import EnvironmentConfig as TrialEnvironmentConfig
from harbor.models.trial.config import VerifierConfig
from harbor.models.trial.paths import TrialPaths
from harbor.models.trial.result import ExceptionInfo
from harbor.utils.env import resolve_env_vars
from harbor.verifier import verifier as harbor_verifier
from harbor.verifier.factory import VerifierFactory
from harbor.verifier.verifier import RewardFileNotFoundError, VerifierOutputParseError

from legion import redact, secrets_file
from legion.harbor import verifier as verifier_module
from legion.harbor.envs import ENVIRONMENTS
from legion.harbor.results import safe_error
from legion.harbor.verifier import VERIFIER, Verifier, scrub, scrub_trial, secret_values

TASK_TOML = """\
version = "1.0"

[environment]
docker_image = "python:3.12"

[verifier]
timeout_sec = 60.0
EXTRA
[verifier.env]
JUDGE_API_KEY = "${JUDGE_API_KEY:-}"
JUDGE = "${HF_INFERENCE_TOKEN}"
GRADER = "${GRADER_PASS}"
JUDGE_MODEL = "${JUDGE_MODEL:-kimi}"
OPTIONAL = "${OPTIONAL:-}"
PLAIN = "x"
"""
# the worker's own credentials, which no task reads: a Slurm worker's secrets file holds some,
# an HF Jobs or local worker's os.environ the others
WORKER = {"LEGION_TOKEN": "s3cret-legion", "LEGION_WORLD_ADMIN_TOKEN": "s3cret-admin",
          "HF_TOKEN": "s3cret-hub", "E2B_API_KEY": "s3cret-e2b"}
# a task that tries to read them, directly and through a nested default
GREEDY = "".join(f'LEAK_{n} = "${{{n}:-}}"\n' for n in WORKER) + (
    'NESTED = "${UNSET:-${HF_TOKEN}}"\n')
SECRETS = ["JUDGE_API_KEY", "HF_INFERENCE_TOKEN", "GRADER_PASS"]  # the spec's task.secrets
VALUES = {"JUDGE_API_KEY": "s3cret-judge", "HF_INFERENCE_TOKEN": "s3cret-inference",
          "GRADER_PASS": "s3cret-grader"}


def task_dir(root, env="", extra=""):
    d = root / "task"
    (d / "tests").mkdir(parents=True)
    (d / "environment").mkdir()
    (d / "task.toml").write_text(TASK_TOML.replace("EXTRA", extra) + env)
    (d / "instruction.md").write_text("Solve it.\n")
    (d / "tests" / "test.sh").write_text("#!/bin/sh\necho 1 > /logs/verifier/reward.txt\n")
    return d


@pytest.fixture
def worker(monkeypatch, tmp_path):
    """A worker without the test's names; `slurm(values)` gives it a Slurm worker's 0600
    secrets file (worker.sbatch), `environ(values)` an HF Jobs or local worker's env."""
    for name in [*VALUES, *WORKER, "JUDGE_MODEL", "OPTIONAL", "UNSET"]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(secrets_file, "_secrets", {})

    def slurm(values):
        f = tmp_path / "secrets"
        f.write_text("".join(f"{k}={v}\n" for k, v in values.items()))
        f.chmod(0o600)
        secrets_file.load({secrets_file.SECRETS_FILE_ENV: str(f)})

    def environ(values):
        for k, v in values.items():
            monkeypatch.setenv(k, v)

    return SimpleNamespace(slurm=slurm, environ=environ)


def container_env(argv, env):
    """What a `compose exec` gives the container: `-e NAME=value`, or a bare `-e NAME` from the
    compose process's env."""
    out = {}
    for flag, item in itertools.pairwise(argv):
        if flag == "-e":
            name, eq, value = item.partition("=")
            out[name] = value if eq else env[name]
    return out


def judge(trial_paths, env):
    """The test script: a reward, and the keys it got echoed to its stdout."""
    trial_paths.reward_text_path.write_text("1")
    trial_paths.test_stdout_path.write_text(
        f"judge key {env.get('JUDGE_API_KEY')} grader {env.get('GRADER')}\n")


def verifier(monkeypatch, root, backend="podman", secrets=SECRETS, env="", extra="",
             script=judge, positional=False, trial_dir=None):
    """legion's verifier on legion's `backend` environment, both as a Trial builds them (the
    agent's env names off argv), on a fake subprocess; the list gets each call's (argv, env).
    The test script's exec runs `script(trial_paths, its container env)`. The task goes in
    `root`, the Trial in `trial_dir` (default: `root/trial`)."""
    root.mkdir(parents=True, exist_ok=True)
    trial_paths = TrialPaths(trial_dir or root / "trial")
    trial_paths.mkdir()
    runs = []

    async def spawn(*argv, env=None, **kw):
        runs.append((argv, env))
        if "PLAIN=x" in argv:  # the test script's exec, as the container would run it
            assert not set(secrets_file._secrets) & set(os.environ)
            script(trial_paths, container_env(argv, env))
        return SimpleNamespace(argv=argv, returncode=0, communicate=communicate)

    async def communicate():  # podman's `ps` for its `podman cp` of /logs/verifier (unmounted)
        return b"c1\ts-main-1\n", b""

    async def collect(self, process, **kw):
        return ExecResult(stdout="", stderr="", return_code=0)

    monkeypatch.setattr(docker.asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(docker.DockerEnvironment, "_collect_buffered_output", collect)
    monkeypatch.setattr(docker.DockerEnvironment, "_collect_streamed_output", collect)
    task = Task(task_dir(root, env, extra))
    environment = EnvironmentFactory.create_environment_from_config(
        TrialEnvironmentConfig(type=backend, import_path=ENVIRONMENTS[backend],
                               kwargs={"secret_names": ["HF_INFERENCE_TOKEN"]}),
        environment_dir=task.paths.environment_dir, environment_name="t", session_id="s",
        trial_paths=trial_paths, task_env_config=task.config.environment)
    if positional:  # as Harbor's own Verifier may be built
        return Verifier(task, trial_paths, environment, secrets=list(secrets)), runs
    v = VerifierFactory.create_verifier_from_config(
        VerifierConfig(import_path=VERIFIER, kwargs={"secrets": list(secrets)}),
        task=task, trial_paths=trial_paths, environment=environment)
    assert isinstance(v, Verifier)
    return v, runs


def script_env(runs):
    (env,) = [container_env(argv, env) for argv, env in runs if "PLAIN=x" in argv]
    return env


def trial_text(trial_paths):
    return "".join(p.read_text() for p in trial_paths.trial_dir.rglob("*") if p.is_file())


@pytest.mark.parametrize("backend", ["docker", "podman"])
@pytest.mark.parametrize("compute", ["slurm", "hf-jobs"])
async def test_verifier_env_reads_only_the_task_secrets(worker, monkeypatch, tmp_path, backend,
                                                        compute):
    """Each `${NAME}` in `task.secrets` resolves from the worker (a Slurm worker's secrets file;
    an HF Jobs or local worker's os.environ), in the verifier's exec only: by name on the command
    line and redacted in the verifier's files, a name Harbor doesn't think sensitive
    (GRADER_PASS) included. The worker's own tokens never resolve, LEGION_* even when listed,
    nor through a nested default; os.environ gets nothing."""
    if compute == "slurm":
        worker.slurm(VALUES | {"LEGION_TOKEN": WORKER["LEGION_TOKEN"]})
        worker.environ({k: v for k, v in WORKER.items() if k != "LEGION_TOKEN"})
    else:
        worker.environ(VALUES | WORKER)
    v, runs = verifier(monkeypatch, tmp_path, backend, [*SECRETS, "LEGION_TOKEN"], env=GREEDY)
    result = await v.verify()
    assert result.rewards == {"reward": 1.0}
    for argv, _ in runs:
        assert not any("s3cret" in arg for arg in argv), argv
    env = script_env(runs)
    assert (env["JUDGE_API_KEY"], env["JUDGE"], env["GRADER"]) == (
        "s3cret-judge", "s3cret-inference", "s3cret-grader")
    assert {k: v for k, v in env.items() if k.startswith("LEAK_")} == {
        f"LEAK_{n}": "" for n in WORKER}
    assert env["NESTED"] == "${HF_TOKEN}"  # a default is a literal: no second pass
    assert (env["JUDGE_MODEL"], env["OPTIONAL"], env["PLAIN"]) == ("kimi", "", "x")
    assert v.trial_paths.test_stdout_path.read_text() == (
        "judge key [redacted] grader [redacted]\n")
    if compute == "slurm":
        assert not set(VALUES) & set(os.environ)
    assert sorted(secret_values(v.trial_paths.trial_dir)) == sorted(VALUES.values())
    # the same Trial dir however a caller spells it
    (tmp_path / "link").symlink_to(v.trial_paths.trial_dir)
    for spelling in (v.trial_paths.trial_dir / ".." / "trial", tmp_path / "link"):
        assert secret_values(spelling) == secret_values(v.trial_paths.trial_dir)
    # Harbor's own resolution, outside the verifier (its Trial's scrub), still reads os.environ
    assert harbor_verifier.resolve_env_vars({"A": "${HF_TOKEN}"}) == resolve_env_vars(
        {"A": "${HF_TOKEN}"}) == {"A": "s3cret-hub"}


async def test_a_setting_keeps_the_tasks_default_and_a_listed_one_is_a_secret(
        worker, monkeypatch, tmp_path):
    """JUDGE_MODEL set on the worker keeps the task's default unless the spec lists it; listed,
    it is a secret, redacted in the Trial's files, and one shorter than 8 characters (which
    would mangle them) is refused before the test script runs."""
    worker.environ(VALUES | {"JUDGE_MODEL": "other-judge"})

    def script(trial_paths, env):
        judge(trial_paths, env)
        (trial_paths.verifier_dir / "judgment.json").write_text(
            json.dumps({"model": env["JUDGE_MODEL"]}))

    v, runs = verifier(monkeypatch, tmp_path / "default", script=script)
    await v.verify()
    assert script_env(runs)["JUDGE_MODEL"] == "kimi"
    v, runs = verifier(monkeypatch, tmp_path / "listed", secrets=[*SECRETS, "JUDGE_MODEL"],
                       script=script)
    await v.verify()
    assert script_env(runs)["JUDGE_MODEL"] == "other-judge"
    assert json.loads((v.trial_paths.verifier_dir / "judgment.json").read_text()) == {
        "model": "[redacted]"}
    for value, length in [("gpt", 3), ("  gpt     ", 3), (" " * 12, 0)]:  # blanks don't count
        worker.environ({"JUDGE_MODEL": value})
        v, runs = verifier(monkeypatch, tmp_path / f"short{length}{len(value)}",
                           secrets=[*SECRETS, "JUDGE_MODEL"])
        with pytest.raises(ValueError, match=f"JUDGE_MODEL's value has {length} non-blank"):
            await v.verify()
        assert not [argv for argv, _ in runs if "PLAIN=x" in argv]


@pytest.mark.parametrize("pad", [0, 1, 7, 13, 30, 45, 50])
def test_scrub_uses_legion_redact_across_pieces_and_forms(tmp_path, monkeypatch, caplog, pad):
    """scrub() is legion.redact's: a secret whose prefix is another secret, across the boundary
    of the pieces a file is read in (pad 45, 50: the prefix before it, the tail after), is
    replaced whole; so are an error's `{value!r}` inside a JSON string, a value with a `'`
    inside a single-quoted repr, and a multi-byte character split across pieces. A file whose
    name leaves no room for a temporary file's is still scrubbed. A file too large to scrub is
    deleted without being read to its end, never kept unscrubbed."""
    monkeypatch.setattr(redact, "CHUNK", 64)
    short, long = "s3cret_prefix", "s3cret_prefix_EXTRA_TAIL_999"
    quoted, single = "k3y'with\"quotes\\ü", "my's3cret123"
    said = repr(f'say "{single}"')  # 'say "my\'s3cret123"'
    body = (b"x" * pad + long.encode() + b" " + short.encode() + "é".encode() * 40
            + json.dumps({"exception_message": f"bad {quoted!r}"}).encode() + b"\n"
            + said.encode() + json.dumps(said).encode() + b"\n")
    (tmp_path / "big.log").write_bytes(body)
    (tmp_path / ("n" * 250)).write_text(f"key {long}")
    scrub(tmp_path, [short, long, quoted, single])
    redacted = repr('say "[redacted]"')
    assert (tmp_path / "big.log").read_bytes() == (
        b"x" * pad + b"[redacted] [redacted]" + "é".encode() * 40
        + json.dumps({"exception_message": "bad '[redacted]'"}).encode() + b"\n"
        + redacted.encode() + json.dumps(redacted).encode() + b"\n")
    assert (tmp_path / ("n" * 250)).read_text() == "key [redacted]"
    huge = tmp_path / "huge" / "huge.log"  # its own folder: only it is over the limit
    huge.parent.mkdir()
    huge.write_bytes(b"x" * 64 + long.encode())
    monkeypatch.setenv("LEGION_REDACT_MAX_BYTES", "32")
    scrub(huge.parent, [long])
    assert not huge.exists() and list(huge.parent.iterdir()) == []
    assert "too large" in caplog.text and long not in caplog.text


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes any file")
def test_a_file_too_large_in_a_folder_not_the_workers_is_emptied(tmp_path, monkeypatch, caplog):
    """A file too large to scrub whose folder the worker can't write is emptied in place (and
    said so once done); one it can't write either is left, said so, and never called emptied."""
    folder = tmp_path / "root"
    folder.mkdir()
    for name in ("mine.log", "theirs.log"):
        (folder / name).write_bytes(b"x" * 64 + b"s3cret_prefix_EXTRA")
    (folder / "theirs.log").chmod(0o444)
    folder.chmod(0o555)
    monkeypatch.setenv("LEGION_REDACT_MAX_BYTES", "32")
    try:
        scrub(folder, ["s3cret_prefix_EXTRA"])
    finally:
        folder.chmod(0o755)
    assert (folder / "mine.log").read_bytes() == b""
    assert b"s3cret" in (folder / "theirs.log").read_bytes()
    assert "mine.log emptied" in caplog.text and "theirs.log emptied" not in caplog.text
    assert "theirs.log keeps a verifier secret" in caplog.text


async def test_a_cancelled_verify_still_finishes_its_scrub(worker, monkeypatch, tmp_path):
    """verify() cancelled (a timeout) while it scrubs its files: the scrub runs to its end, then
    the cancellation is raised."""
    started, real = threading.Event(), verifier_module.scrub

    def slow(root, values):
        started.set()
        time.sleep(0.3)
        real(root, values)

    worker.environ(VALUES)
    monkeypatch.setattr(verifier_module, "scrub", slow)
    v, _ = verifier(monkeypatch, tmp_path)
    task = asyncio.create_task(v.verify())
    await asyncio.to_thread(started.wait, 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert v.trial_paths.test_stdout_path.read_text() == "judge key [redacted] grader [redacted]\n"


@pytest.mark.parametrize("listed", [True, False])
async def test_a_missing_secret_fails_as_in_harbor(worker, monkeypatch, tmp_path, listed):
    """A `${NAME}` without a default that resolves to nothing (listed but not held, or held but
    not listed) raises Harbor's ValueError before the test script runs."""
    held = VALUES if not listed else {k: v for k, v in VALUES.items() if k != "HF_INFERENCE_TOKEN"}
    worker.slurm(held)
    secrets = SECRETS if listed else ["JUDGE_API_KEY", "GRADER_PASS"]
    v, runs = verifier(monkeypatch, tmp_path, secrets=secrets)
    with pytest.raises(ValueError, match="'HF_INFERENCE_TOKEN' not found") as e:
        await v.verify()
    assert ("task.secrets" in str(e.value)) is not listed
    assert not [argv for argv, _ in runs if "PLAIN=x" in argv]


def bad_reward(trial_paths, env):
    """A judge that fails with its key in its output and in a reward Harbor can't parse."""
    trial_paths.test_stdout_path.write_text(f"calling the judge with {env['JUDGE_API_KEY']}\n")
    trial_paths.reward_json_path.write_text(json.dumps({"reward": env["JUDGE_API_KEY"]}))


def no_reward(trial_paths, env):
    trial_paths.test_stdout_path.write_text(f"judge key {env['JUDGE_API_KEY']}: HTTP 401\n")


@pytest.mark.parametrize(("script", "error"), [(bad_reward, VerifierOutputParseError),
                                               (no_reward, RewardFileNotFoundError)])
async def test_a_failed_verifier_leaves_no_secret(worker, monkeypatch, tmp_path, script, error):
    """A verifier that fails still has its files redacted. An error quoting the key lands in
    the Trial's log, exception and result after verify() returns: scrub_trial redacts them once
    the Trial has ended, and secret_values the error legion reports."""
    worker.environ(VALUES)
    v, _ = verifier(monkeypatch, tmp_path, script=script)
    with pytest.raises(error) as e:
        await v.verify()
    paths = v.trial_paths
    assert "s3cret" not in trial_text(paths)
    # what Harbor's Trial writes next (_record_exception, _finalize, its log)
    paths.exception_message_path.write_text("".join(traceback.format_exception(e.value)))
    paths.result_path.write_text(ExceptionInfo.from_exception(e.value).model_dump_json())
    paths.log_path.write_text(f"verification failed: {e.value!r}\n")
    quoted = "s3cret-judge" in str(e.value)
    assert quoted == (error is VerifierOutputParseError)
    assert scrub_trial(paths.trial_dir) == ["s3cret-inference", "s3cret-grader", "s3cret-judge"]
    assert "s3cret" not in trial_text(paths)
    assert "s3cret" not in safe_error(e.value, secret_values(paths.trial_dir))
    assert ("[redacted]" in paths.exception_message_path.read_text()) is quoted


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes any file")
async def test_files_the_worker_cannot_write_do_not_break_the_scrub(worker, monkeypatch,
                                                                    tmp_path, caplog):
    """A read-only file (a test script's 0444 output) is replaced by a scrubbed copy, and a
    writable one in a folder the worker can't write is rewritten in place. A read-only one in
    such a folder (a container's root-owned output, before Harbor's stop hands it back) is left,
    with a warning, and verify() still returns its result; once the folder is the worker's
    again, scrub_trial redacts it. A binary file is scrubbed too (legion.redact)."""
    def script(trial_paths, env):
        judge(trial_paths, env)
        trial_paths.test_stdout_path.chmod(0o444)
        owned = trial_paths.verifier_dir / "root"
        owned.mkdir()
        (owned / "out.txt").write_text(f"key {env['JUDGE_API_KEY']}\n")
        (owned / "out.txt").chmod(0o444)
        (owned / "mine.txt").write_text(f"key {env['JUDGE_API_KEY']}\n")  # writable: in place
        owned.chmod(0o555)
        (trial_paths.verifier_dir / "blob.bin").write_bytes(b"\0" + env["JUDGE_API_KEY"].encode())

    worker.environ(VALUES)
    v, _ = verifier(monkeypatch, tmp_path, script=script)
    paths = v.trial_paths
    owned = paths.verifier_dir / "root"
    try:
        assert (await v.verify()).rewards == {"reward": 1.0}
        assert paths.test_stdout_path.read_text() == "judge key [redacted] grader [redacted]\n"
        assert "s3cret-judge" in (owned / "out.txt").read_text()
        assert (owned / "mine.txt").read_text() == "key [redacted]\n"
        assert "keeps a verifier secret" in caplog.text and "s3cret" not in caplog.text
    finally:
        owned.chmod(0o755)
    scrub_trial(paths.trial_dir)
    assert (owned / "out.txt").read_text() == "key [redacted]\n"
    assert (paths.verifier_dir / "blob.bin").read_bytes() == b"\0[redacted]"


def uploads(runs):
    """The calls that copy the tests into the container."""
    return [argv for argv, _ in runs if "cp" in argv and any("/tests" in a for a in argv)]


@pytest.mark.parametrize("positional", [False, True])
async def test_a_separate_verifier_with_bundled_tests_uploads_none(worker, monkeypatch,
                                                                   tmp_path, positional):
    """Harbor's factory drops `skip_tests_upload` for an import_path verifier: a separate
    verifier whose image bundles the tests (`[verifier.environment] docker_image`) must not
    upload them, while a shared one does. Built with Harbor's positional arguments too."""
    worker.environ(VALUES)
    extra = 'environment_mode = "separate"\n\n[verifier.environment]\ndocker_image = "judge:1"\n'
    v, runs = verifier(monkeypatch, tmp_path / "separate", extra=extra, positional=positional)
    await v.verify()
    assert not uploads(runs) and script_env(runs)["JUDGE"] == "s3cret-inference"
    v, runs = verifier(monkeypatch, tmp_path / "shared", positional=positional)
    await v.verify()
    assert uploads(runs)
