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
    runtime_auth = None
    expected_auths = OTHER | {"cr.hf.co": {"auth": ENCODED}}
    if native_podman and source == "prebuilt" and sys.platform == "linux":
        runtime_auth = tmp_path / "runtime/containers/auth.json"
        runtime_auth.parent.mkdir(parents=True)
        runtime_other = {"runtime.example": {"auth": "cnVudGltZTpwYXNz"}}
        prior_auths = runtime_other | {"cr.hf.co": {"auth": "b2F1dGgyOm9sZC10b2tlbg=="}}
        runtime_auth.write_text(json.dumps({"auths": prior_auths}))
        expected_auths |= runtime_other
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
        assert call["auths"] == expected_auths
        assert call["mode"] == 0o600
        assert not Path(call["authfile"]).parent.exists()
    assert json.loads(original.read_text()) == {"auths": OTHER}
    if runtime_auth:
        assert json.loads(runtime_auth.read_text()) == {"auths": prior_auths}
    for path in env_dir.rglob("*"):
        if path.is_file():
            assert TOKEN not in path.read_text() and ENCODED not in path.read_text()


def test_docker_preserves_other_helpers_and_uses_the_file_for_hf(tmp_path):
    docker = tmp_path / "docker"
    docker.mkdir()
    (docker / "cli-plugins").mkdir()
    (docker / "ca.pem").write_text("test CA")
    (docker / "cert.pem").write_text("test certificate")
    (docker / "key.pem").write_text("test private key")
    dest = tmp_path / "temporary"
    dest.mkdir()
    helpers = {"mirror.example": "another-store"}
    source = {
        "auths": OTHER | {"HTTPS://CR.HF.CO/v2/": {"identitytoken": "legacy-login"},
                          "cr.hf.co/my-org": {"identitytoken": "scoped-login"}},
        "credsStore": "test-store",
        "credHelpers": helpers | {"cr.hf.co": "test-store", "http://cr.hf.co/v1/": "legacy-store"},
        "currentContext": "custom",
    }
    config = docker / "config.json"
    config.write_text(json.dumps(source))
    env = {"DOCKER_CONFIG": str(docker)}
    assert compose_auth(dest, TOKEN, env, podman=False) == {"DOCKER_CONFIG": str(dest)}
    assert json.loads((dest / "config.json").read_text()) == source | {
        "auths": OTHER | {"cr.hf.co": {"auth": ENCODED}},
        "credHelpers": helpers | {"cr.hf.co": ""},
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


@pytest.mark.parametrize("error", [PermissionError, NotADirectoryError])
def test_unreadable_default_auth_is_skipped(tmp_path, monkeypatch, error):
    config = tmp_path / ".config/containers/auth.json"
    docker = tmp_path / ".docker/config.json"
    docker.parent.mkdir()
    docker.write_text(json.dumps({"auths": OTHER}))
    read_text = Path.read_text

    def read(path, *args, **kwargs):
        if path == config:
            raise error(path)
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    env = {"HOME": str(tmp_path), "XDG_RUNTIME_DIR": str(tmp_path / "runtime")}
    result = compose_auth(tmp_path, TOKEN, env, podman=True)
    assert json.loads(Path(result["REGISTRY_AUTH_FILE"]).read_text())["auths"] == (
        OTHER | {"cr.hf.co": {"auth": ENCODED}})
    with pytest.raises(RuntimeError, match="Cannot read registry credentials"):
        compose_auth(tmp_path, TOKEN, env | {"REGISTRY_AUTH_FILE": str(config)}, podman=True)
