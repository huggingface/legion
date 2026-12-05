"""Exercise registry credentials at the Compose boundary, with a fake container engine."""

import asyncio
import base64
import json
import os
import shlex
import stat
import sys
import tempfile
from pathlib import Path

import pytest
from harbor.environments import podman
from harbor.environments.factory import EnvironmentFactory
from harbor.models.task.config import EnvironmentConfig
from harbor.models.trial.config import EnvironmentConfig as TrialEnvironmentConfig
from harbor.models.trial.paths import TrialPaths

from legion.harbor import registry_auth
from legion.harbor.envs import ENVIRONMENTS, Podman
from legion.harbor.registry_auth import compose_auth

IMAGE = "cr.hf.co/my-org/private-task:v1"
TOKEN = "hf_test_registry_secret"
ENCODED = base64.b64encode(f"oauth2:{TOKEN}".encode()).decode()
OTHER = {"other.example": {"auth": "dXNlcjpwYXNz"}}


@pytest.mark.parametrize("frontend", ["docker", "podman", "podman-v2"])
@pytest.mark.parametrize("source", ["Dockerfile", "prebuilt", "no token", "blank token", "failed build"])
async def test_registry_credentials_reach_the_engine(monkeypatch, tmp_path, frontend, source):
    backend = "docker" if frontend == "docker" else "podman"
    native_podman = frontend == "podman"
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("DOCKER_CONFIG", raising=False)
    monkeypatch.delenv("REGISTRY_AUTH_FILE", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    if source != "no token":
        value = "" if source == "blank token" else TOKEN
        monkeypatch.setenv("HF_TOKEN", f"  {value}\n")
    token_absent = source in ("no token", "blank token")
    build = source in ("Dockerfile", "failed build")
    env_dir = tmp_path / "environment"
    env_dir.mkdir()
    if build:
        (env_dir / "Dockerfile").write_text(f"FROM {IMAGE}\n")
    auth_dir = tmp_path / ".docker"
    auth_dir.mkdir()
    original = auth_dir / "config.json"
    original.write_text(json.dumps({"auths": OTHER}))
    if not native_podman:
        monkeypatch.setenv("DOCKER_CONFIG", str(auth_dir))
    elif token_absent:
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
    print({"usage: podman-compose" if native_podman else "--detach"!r})
    sys.exit()
if args[0] in ("info", "inspect") and any(field in args for field in ("{{{{.Os}}}}", "{{{{.OSType}}}}")):
    print("linux")
    sys.exit()
if args[0] == "ps" and "json" in args:
    print("[]")
authfile = os.getenv("REGISTRY_AUTH_FILE") if {native_podman!r} else None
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
        # Resolve against the fake Podman CLI, using the real provider when it is podman-compose.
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
    if not native_podman:
        startup = [c for c in calls if any(cmd in c["args"] for cmd in ("build", "up"))]
    elif build:
        startup = [c for c in calls if c["args"][0] == "build"]
    else:
        startup = [c for c in calls if c["args"][0] in ("create", "run") and IMAGE in c["args"]]
    assert startup
    for call in startup:
        assert not call["has_token"] and TOKEN not in str(call["args"])
        if token_absent:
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
    (docker / "ca.pem").write_text("test CA")
    (docker / "cert.pem").write_text("test certificate")
    (docker / "key.pem").write_text("test private key")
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
    for name in ("ca.pem", "cert.pem", "key.pem"):
        assert (dest / name).resolve() == docker / name
    assert json.loads(config.read_text()) == source


def test_bad_registry_config_does_not_echo_its_contents(tmp_path):
    auth = tmp_path / "auth.json"
    auth.write_bytes(TOKEN.encode() + b"\xff")
    with pytest.raises(RuntimeError, match="Cannot read registry credentials") as error:
        compose_auth(tmp_path, TOKEN, {"REGISTRY_AUTH_FILE": str(auth)}, podman=True)
    assert TOKEN not in str(error.value)


@pytest.mark.parametrize("podman", [True, False])
def test_null_registry_maps_are_empty(tmp_path, podman):
    original = tmp_path / "config.json"
    original.write_text('{"auths": null, "credHelpers": null}')
    dest = tmp_path / "temporary"
    dest.mkdir()
    env = {"REGISTRY_AUTH_FILE": str(original)} if podman else {"DOCKER_CONFIG": str(tmp_path)}
    result = compose_auth(dest, TOKEN, env, podman=podman)
    path = Path(result["REGISTRY_AUTH_FILE"]) if podman else Path(result["DOCKER_CONFIG"]) / "config.json"
    assert json.loads(path.read_text())["auths"] == {"cr.hf.co": {"auth": ENCODED}}


@pytest.mark.parametrize("location", ["explicit", "home", "runtime"])
def test_compose_v2_adopts_the_existing_podman_login(tmp_path, location):
    home, runtime = tmp_path / "home", tmp_path / "xdg-runtime"
    docker = home / ".docker"
    docker.mkdir(parents=True)
    (docker / "config.json").write_text(json.dumps({"auths": OTHER, "currentContext": "podman"}))
    env = {"HOME": str(home), "XDG_RUNTIME_DIR": str(runtime)}
    if location == "explicit":
        path = tmp_path / "auth.json"
        env["REGISTRY_AUTH_FILE"] = str(path)
    elif location == "home":
        path = home / ".config/containers/auth.json"
    else:
        path = runtime / "containers/auth.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    login = {"identitytoken": "podman-login"}
    path.write_text(json.dumps({"auths": {"HTTPS://CR.HF.CO/v2/": login}}))
    dest = tmp_path / "temporary"
    dest.mkdir()
    assert compose_auth(dest, TOKEN, env, podman=True, compose_v2=True) == {"DOCKER_CONFIG": str(dest)}
    config = json.loads((dest / "config.json").read_text())
    assert config["auths"] == OTHER | {"cr.hf.co": login}
    assert config["currentContext"] == "podman"
    assert json.loads(path.read_text())["auths"] == {"HTTPS://CR.HF.CO/v2/": login}


def test_legacy_hf_helper_key_is_kept_as_the_effective_login(tmp_path):
    helper = tmp_path / "docker-credential-test-store"
    helper.write_text('#!/bin/sh\nread -r registry\n[ "$registry" = cr.hf.co ] || exit 2\n'
                      'printf \'{"Secret": "existing-login"}\\n\'\n')
    helper.chmod(0o755)
    docker = tmp_path / "docker"
    docker.mkdir()
    config = {"auths": OTHER, "credHelpers": {"http://CR.HF.CO/v2/": "test-store",
                                             "mirror.example": "another-store"}}
    (docker / "config.json").write_text(json.dumps(config))
    dest = tmp_path / "temporary"
    dest.mkdir()
    env = {"DOCKER_CONFIG": str(docker), "PATH": f"{tmp_path}:{os.environ['PATH']}"}
    assert compose_auth(dest, TOKEN, env, podman=False) == {"DOCKER_CONFIG": str(dest)}
    assert json.loads((dest / "config.json").read_text()) == {
        "auths": OTHER, "credHelpers": {"cr.hf.co": "test-store", "mirror.example": "another-store"}}


@pytest.mark.parametrize("helper", [42, "invalid/name", r"invalid\name", "invalid\0name"])
def test_invalid_hf_helper_name_is_never_executed(monkeypatch, tmp_path, helper):
    original = tmp_path / "config.json"
    original.write_text(json.dumps({"credHelpers": {"https://cr.hf.co/v2/": helper}}))
    dest = tmp_path / "temporary"
    dest.mkdir()

    def fail(*args, **kwargs):
        pytest.fail("Invalid credential helper reached subprocess.run")

    monkeypatch.setattr(registry_auth.subprocess, "run", fail)
    assert compose_auth(dest, TOKEN, {"DOCKER_CONFIG": str(tmp_path)}, podman=False) == {
        "DOCKER_CONFIG": str(dest)}
    assert json.loads((dest / "config.json").read_text()) == {
        "auths": {"cr.hf.co": {"auth": ENCODED}}, "credHelpers": {}}


async def test_cancelled_start_cleans_auth_after_credential_helper_exits(monkeypatch, tmp_path):
    docker = tmp_path / "docker-config"
    docker.mkdir()
    (docker / "config.json").write_text('{"credsStore": "waiting"}')
    ready, release = tmp_path / "ready", tmp_path / "release"
    helper = tmp_path / "docker-credential-waiting"
    helper.write_text(f"#!/bin/sh\nread -r registry\ntouch {shlex.quote(str(ready))}\n"
                      f"while [ ! -e {shlex.quote(str(release))} ]; do sleep 0.01; done\nexit 1\n")
    helper.chmod(0o755)
    engine = tmp_path / "docker"
    engine.write_text('#!/bin/sh\n[ "$1" != info ] || echo linux\n')
    engine.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setenv("DOCKER_CONFIG", str(docker))
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    loop = asyncio.get_running_loop()
    dirs = asyncio.Queue()

    class RecordedDirectory(tempfile.TemporaryDirectory):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if kwargs.get("prefix") == "legion-registry-":
                loop.call_soon_threadsafe(dirs.put_nowait, Path(self.name))

    monkeypatch.setattr(tempfile, "TemporaryDirectory", RecordedDirectory)
    env_dir = tmp_path / "environment"
    env_dir.mkdir()
    env = EnvironmentFactory.create_environment_from_config(
        TrialEnvironmentConfig(type="docker", import_path=ENVIRONMENTS["docker"]),
        environment_dir=env_dir, environment_name="cancel", session_id="cancel",
        trial_paths=TrialPaths(tmp_path / "trial"), task_env_config=EnvironmentConfig(docker_image=IMAGE),
    )
    start = asyncio.create_task(env.start(force_build=False))
    try:
        async with asyncio.timeout(4):
            path = await dirs.get()
            while not ready.exists():
                await asyncio.sleep(0.01)
            start.cancel()
            with pytest.raises(asyncio.CancelledError):
                await start
            assert path.is_dir()
            release.touch()
            while path.exists():
                await asyncio.sleep(0.01)
    finally:
        release.touch()
        await env.stop(delete=False)
