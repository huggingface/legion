"""Exercise registry credentials at the Compose boundary, with a fake container engine."""

import base64
import json
import os
import stat
import sys
from pathlib import Path

import pytest
from harbor.environments import podman
from harbor.environments.factory import EnvironmentFactory
from harbor.models.task.config import EnvironmentConfig
from harbor.models.trial.config import EnvironmentConfig as TrialEnvironmentConfig
from harbor.models.trial.paths import TrialPaths

from legion.harbor.envs import ENVIRONMENTS, Podman
from legion.harbor.registry_auth import compose_auth

IMAGE = "cr.hf.co/my-org/private-task:v1"
TOKEN = "hf_test_registry_secret"
ENCODED = base64.b64encode(f"oauth2:{TOKEN}".encode()).decode()
OTHER = {"other.example": {"auth": "dXNlcjpwYXNz"}}


@pytest.mark.parametrize("backend", ["docker", "podman"])
@pytest.mark.parametrize("source", ["Dockerfile", "prebuilt", "no token", "failed build"])
async def test_registry_credentials_reach_the_engine(monkeypatch, tmp_path, backend, source):
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("DOCKER_CONFIG", raising=False)
    monkeypatch.delenv("REGISTRY_AUTH_FILE", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    if source != "no token":
        monkeypatch.setenv("HF_TOKEN", TOKEN)
    build = source in ("Dockerfile", "failed build")
    env_dir = tmp_path / "environment"
    env_dir.mkdir()
    if build:
        (env_dir / "Dockerfile").write_text(f"FROM {IMAGE}\n")
    auth_dir = tmp_path / ".docker"
    auth_dir.mkdir()
    original = auth_dir / "config.json"
    original.write_text(json.dumps({"auths": OTHER}))
    if backend == "docker":
        monkeypatch.setenv("DOCKER_CONFIG", str(auth_dir))
    elif source == "no token":
        monkeypatch.setenv("REGISTRY_AUTH_FILE", str(original))

    log_file = tmp_path / "engine.jsonl"
    binary = tmp_path / backend
    binary.write_text(f"""#!{sys.executable}
import json, os, stat, sys
from pathlib import Path

args = sys.argv[1:]
if args[:1] == ["--version"]:
    print("podman version 4.9.3")
    sys.exit()
if args == ["compose", "up", "--help"]:
    print("usage: podman-compose")
    sys.exit()
if args[0] in ("info", "inspect") and any(field in args for field in ("{{{{.Os}}}}", "{{{{.OSType}}}}")):
    print("linux")
    sys.exit()
if args[0] == "ps" and "json" in args:
    print("[]")
authfile = os.getenv("REGISTRY_AUTH_FILE")
if not authfile and os.getenv("DOCKER_CONFIG"):
    authfile = str(Path(os.environ["DOCKER_CONFIG"]) / "config.json")
data = dict(args=args, has_token="HF_TOKEN" in os.environ, authfile=authfile)
if authfile:
    path = Path(authfile)
    data.update(auths=json.loads(path.read_text())["auths"], mode=stat.S_IMODE(path.stat().st_mode))
with open({str(log_file)!r}, "a") as log:
    print(json.dumps(data), file=log)
if {source == "failed build"!r} and "build" in args:
    # Simulate a client including credentials in its error output.
    print({TOKEN!r}, {ENCODED!r}, file=sys.stderr)
    sys.exit(1)
""")
    binary.chmod(0o755)
    if backend == "podman":
        # Resolve against the fake Podman CLI; Compose itself is Legion's pinned provider.
        Podman.runtime.cache_clear()
        podman.PodmanEnvironment.runtime.cache_clear()
    try:
        env = EnvironmentFactory.create_environment_from_config(
            TrialEnvironmentConfig(type=backend, import_path=ENVIRONMENTS[backend]),
            environment_dir=env_dir, environment_name="private-task", session_id="registry",
            trial_paths=TrialPaths(tmp_path / "trial"),
            task_env_config=EnvironmentConfig(docker_image=None if build else IMAGE),
        )
        try:
            if source == "failed build":
                with pytest.raises(RuntimeError) as error:
                    await env.start(force_build=False)
                assert TOKEN not in str(error.value) and ENCODED not in str(error.value)
                assert "[redacted] [redacted]" in str(error.value)
            else:
                await env.start(force_build=False)
        finally:
            await env.stop(delete=False)
    finally:
        if backend == "podman":
            Podman.runtime.cache_clear()
            podman.PodmanEnvironment.runtime.cache_clear()

    calls = [json.loads(line) for line in log_file.read_text().splitlines()]
    if backend == "docker":
        startup = [c for c in calls if any(cmd in c["args"] for cmd in ("build", "up"))]
    elif build:
        startup = [c for c in calls if c["args"][0] == "build"]
    else:
        startup = [c for c in calls if c["args"][0] in ("create", "run") and IMAGE in c["args"]]
    assert startup
    for call in startup:
        assert not call["has_token"] and TOKEN not in str(call["args"])
        if source == "no token":
            assert call["authfile"] == str(original) and call["auths"] == OTHER
            continue
        assert call["auths"] == OTHER | {"cr.hf.co": {"auth": ENCODED}}
        assert call["mode"] == 0o600
        assert not Path(call["authfile"]).parent.exists()
    assert json.loads(original.read_text()) == {"auths": OTHER}
    for path in env_dir.rglob("*"):
        if path.is_file():
            assert TOKEN not in path.read_text() and ENCODED not in path.read_text()


@pytest.mark.parametrize("podman", [True, False])
def test_existing_cr_credentials_take_priority(tmp_path, podman):
    dest = tmp_path / "temporary"
    dest.mkdir()
    config = tmp_path / "config.json"
    source = {"auths": OTHER | {"cr.hf.co": {"identitytoken": "existing-login"}}}
    config.write_text(json.dumps(source))
    env = {"REGISTRY_AUTH_FILE": str(config)} if podman else {"DOCKER_CONFIG": str(tmp_path)}
    assert compose_auth(dest, TOKEN, env, podman=podman) == {}
    assert not list(dest.iterdir())
    assert json.loads(config.read_text()) == source


def test_docker_preserves_helpers_and_uses_the_file_when_the_default_helper_has_no_token(
    monkeypatch, tmp_path
):
    docker = tmp_path / "docker"
    docker.mkdir()
    (docker / "cli-plugins").mkdir()
    dest = tmp_path / "temporary"
    dest.mkdir()
    source = {"auths": OTHER, "credsStore": "test-store",
              "credHelpers": {"mirror.example": "another-store"}, "currentContext": "custom"}
    config = docker / "config.json"
    config.write_text(json.dumps(source))
    env = {"DOCKER_CONFIG": str(docker), "PATH": f"{tmp_path}:{os.environ['PATH']}"}
    helper = tmp_path / "docker-credential-test-store"
    helper.write_text('#!/bin/sh\nread -r registry\n[ "$registry" = cr.hf.co ] || exit 2\n'
                      'printf \'{"Secret": "existing-login"}\\n\'\n')
    helper.chmod(0o755)
    monkeypatch.setenv("PATH", env["PATH"])
    assert compose_auth(dest, TOKEN, env, podman=False) == {}

    helper.write_text("#!/bin/sh\nexit 1\n")
    assert compose_auth(dest, TOKEN, env, podman=False) == {"DOCKER_CONFIG": str(dest)}
    assert json.loads((dest / "config.json").read_text()) == source | {
        "auths": OTHER | {"cr.hf.co": {"auth": ENCODED}},
        "credHelpers": {"mirror.example": "another-store", "cr.hf.co": ""},
    }
    assert stat.S_IMODE((dest / "config.json").stat().st_mode) == 0o600
    assert (dest / "cli-plugins").resolve() == docker / "cli-plugins"
    assert json.loads(config.read_text()) == source


def test_bad_registry_config_does_not_echo_its_contents(tmp_path):
    auth = tmp_path / "auth.json"
    auth.write_bytes(TOKEN.encode() + b"\xff")
    with pytest.raises(RuntimeError, match="Cannot read registry credentials") as error:
        compose_auth(tmp_path, TOKEN, {"REGISTRY_AUTH_FILE": str(auth)}, podman=True)
    assert TOKEN not in str(error.value)
