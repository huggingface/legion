"""legion.harbor.verifier, built through Harbor's factory as a Trial builds it, on legion's docker
and podman environments over a fake subprocess: a task's `[verifier.env]` `${NAME}` reads the
worker's secrets file, the secret values stay out of every argv, out of os.environ and out of
the verifier's files."""

import os
from types import SimpleNamespace

import pytest
from harbor.environments.base import ExecResult
from harbor.environments.docker import docker
from harbor.environments.factory import EnvironmentFactory
from harbor.models.task.task import Task
from harbor.models.trial.config import EnvironmentConfig as TrialEnvironmentConfig
from harbor.models.trial.config import VerifierConfig
from harbor.models.trial.paths import TrialPaths
from harbor.verifier.factory import VerifierFactory

from legion import secrets_file
from legion.harbor.envs import ENVIRONMENTS
from legion.harbor.verifier import VERIFIER, Verifier

TASK_TOML = """\
version = "1.0"

[environment]
docker_image = "python:3.12"

[verifier]
timeout_sec = 60.0

[verifier.env]
JUDGE_API_KEY = "${JUDGE_API_KEY:-}"
JUDGE = "${HF_INFERENCE_TOKEN}"
GRADER = "${GRADER_PASS}"
JUDGE_MODEL = "${JUDGE_MODEL:-kimi}"
PLAIN = "x"
"""


def task_dir(tmp_path):
    d = tmp_path / "task"
    (d / "tests").mkdir(parents=True)
    (d / "environment").mkdir()
    (d / "task.toml").write_text(TASK_TOML)
    (d / "instruction.md").write_text("Solve it.\n")
    (d / "tests" / "test.sh").write_text("#!/bin/sh\necho 1 > /logs/verifier/reward.txt\n")
    return d


def load_secrets(tmp_path, monkeypatch, text):
    """A Slurm worker's start (worker.sbatch): its secrets in a 0600 file, not os.environ."""
    for name in ("JUDGE_API_KEY", "HF_INFERENCE_TOKEN", "GRADER_PASS", "JUDGE_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(secrets_file, "_secrets", {})
    f = tmp_path / "secrets"
    f.write_text(text)
    f.chmod(0o600)
    secrets_file.load({secrets_file.SECRETS_FILE_ENV: str(f)})


def verifier(monkeypatch, tmp_path, backend="podman"):
    """legion's verifier on legion's `backend` environment, both as a Trial builds them (the
    agent's env names off argv), on a fake subprocess; the list gets each call's (argv, env).
    The test script's call writes the reward and echoes the judge key to its stdout."""
    trial_paths = TrialPaths(tmp_path / "trial")
    trial_paths.mkdir()
    runs = []

    async def spawn(*argv, env=None, **kw):
        runs.append((argv, env))
        if "PLAIN=x" in argv:  # the test script's exec, as the container would run it
            assert not secrets_file.names() & set(os.environ)
            trial_paths.reward_text_path.write_text("1")
            trial_paths.test_stdout_path.write_text(f"judge key {env.get('JUDGE_API_KEY')}\n")
        return SimpleNamespace(argv=argv, returncode=0, communicate=communicate)

    async def communicate():  # podman's `ps` for its `podman cp` of /logs/verifier (unmounted)
        return b"c1\ts-main-1\n", b""

    async def collect(self, process, **kw):
        return ExecResult(stdout="", stderr="", return_code=0)

    monkeypatch.setattr(docker.asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(docker.DockerEnvironment, "_collect_buffered_output", collect)
    monkeypatch.setattr(docker.DockerEnvironment, "_collect_streamed_output", collect)
    task = Task(task_dir(tmp_path))
    environment = EnvironmentFactory.create_environment_from_config(
        TrialEnvironmentConfig(type=backend, import_path=ENVIRONMENTS[backend],
                               kwargs={"secret_names": ["HF_INFERENCE_TOKEN"]}),
        environment_dir=task.paths.environment_dir, environment_name="t", session_id="s",
        trial_paths=trial_paths, task_env_config=task.config.environment)
    v = VerifierFactory.create_verifier_from_config(
        VerifierConfig(import_path=VERIFIER, kwargs={"secrets": ["GRADER_PASS"]}),
        task=task, trial_paths=trial_paths, environment=environment)
    assert isinstance(v, Verifier)
    return v, runs


def script_run(runs):
    (run,) = [(argv, env) for argv, env in runs if "PLAIN=x" in argv]
    return run


@pytest.mark.parametrize("backend", ["docker", "podman"])
async def test_verifier_env_reads_the_workers_secrets_file(monkeypatch, tmp_path, backend):
    """Each `${NAME}` the worker holds resolves, in the verifier's exec only: the secrets (a
    sensitive name, a key whose own name is not, the spec's `task.secrets`) go by name on the
    command line and are redacted in the verifier's files; os.environ never gets them."""
    load_secrets(tmp_path, monkeypatch, "JUDGE_API_KEY=s3cret-judge\n"
                 "HF_INFERENCE_TOKEN=s3cret-inference\nGRADER_PASS=s3cret-grader\n")
    v, runs = verifier(monkeypatch, tmp_path, backend)
    result = await v.verify()
    assert result.rewards == {"reward": 1.0}
    for argv, _ in runs:
        assert not any("s3cret" in arg for arg in argv), argv
    argv, env = script_run(runs)
    assert (env["JUDGE_API_KEY"], env["JUDGE"], env["GRADER"]) == (
        "s3cret-judge", "s3cret-inference", "s3cret-grader")
    for name in ("JUDGE_API_KEY", "JUDGE", "GRADER"):
        assert name in argv
    assert "JUDGE_MODEL=kimi" in argv and "PLAIN=x" in argv  # not secrets: as Harbor passes them
    assert v.trial_paths.test_stdout_path.read_text() == "judge key [REDACTED]\n"
    assert not {"JUDGE_API_KEY", "HF_INFERENCE_TOKEN", "GRADER_PASS"} & set(os.environ)


async def test_a_missing_secret_fails_as_in_harbor(monkeypatch, tmp_path):
    """A `${NAME}` without a default that no source holds raises Harbor's ValueError before the
    test script runs."""
    load_secrets(tmp_path, monkeypatch, "JUDGE_API_KEY=s3cret-judge\n")
    v, runs = verifier(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="HF_INFERENCE_TOKEN"):
        await v.verify()
    assert not [argv for argv, _ in runs if "PLAIN=x" in argv]
