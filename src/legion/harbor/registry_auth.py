"""Host-only credentials for the Hugging Face OCI registry.

Podman reads REGISTRY_AUTH_FILE. Docker and Compose V2 (including the provider
for Podman) read DOCKER_CONFIG/config.json.
"""

from __future__ import annotations

import base64
import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path

REGISTRY = "cr.hf.co"
REGISTRY_USERNAME = "oauth2"


def basic_auth(token: str) -> str:
    return base64.b64encode(f"{REGISTRY_USERNAME}:{token}".encode()).decode("ascii")


def _read(path: Path, *, explicit: bool = False, legacy: bool = False) -> dict:
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
        if legacy:
            config = {"auths": config}
        if not isinstance(config, dict):
            raise ValueError
        for key in ("auths", "credHelpers"):
            if config.get(key) is None:
                config.pop(key, None)
            elif not isinstance(config[key], dict):
                raise ValueError
        return config
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        if not explicit and isinstance(exc, (PermissionError, NotADirectoryError)):
            return {}
        # JSON and Unicode exceptions can quote parts of the input.
        raise RuntimeError(f"Cannot read registry credentials from {path}") from None


def _home(env: Mapping[str, str]) -> Path:
    return Path(env["HOME"]) if env.get("HOME") else Path.home()


def _docker_dir(env: Mapping[str, str]) -> Path:
    return Path(env.get("DOCKER_CONFIG") or _home(env) / ".docker").absolute()


def _podman_config(env: Mapping[str, str]) -> dict:
    if path := env.get("REGISTRY_AUTH_FILE"):
        return _read(Path(path), explicit=True)
    docker = _docker_dir(env) / "config.json"
    if env.get("DOCKER_CONFIG"):
        return _read(docker, explicit=True)

    # An explicit authfile replaces Podman's default search. Bring along the credentials
    # it would have found in its other files, with the runtime file taking precedence.
    home = _home(env)
    xdg_config = Path(env.get("XDG_CONFIG_HOME") or home / ".config") / "containers/auth.json"
    if sys.platform == "linux":
        runtime = env.get("XDG_RUNTIME_DIR")
        default = (Path(runtime) / "containers/auth.json" if runtime
                   else Path(f"/run/containers/{os.getuid()}/auth.json"))
    else:
        default = home / ".config/containers/auth.json"
    merged: dict = {"auths": {}, "credHelpers": {}}
    for config in (_read(home / ".dockercfg", legacy=True), _read(docker),
                   _read(xdg_config), _read(default)):
        auths = {key: value for key, value in config.get("auths", {}).items()
                 if _has_auth(value)}
        for registry in auths:
            merged["credHelpers"].pop(registry, None)
        merged["auths"].update(auths)
        merged["credHelpers"].update(config.get("credHelpers", {}))
    return merged


def _has_auth(entry) -> bool:
    return isinstance(entry, dict) and bool(entry.get("auth") or entry.get("identitytoken"))


def _registry_host(key: str) -> str:
    return key.lower().removeprefix("https://").removeprefix("http://").partition("/")[0]


def _without_hf(entries: dict) -> dict:
    return {key: value for key, value in entries.items() if _registry_host(key) != REGISTRY}


def _write_auth(path: Path, config: dict, token: str, *, docker: bool = False) -> None:
    config["auths"] = _without_hf(config.get("auths", {}))
    config["auths"][REGISTRY] = {"auth": basic_auth(token)}
    helpers = _without_hf(config.get("credHelpers", {}))
    if docker and config.get("credsStore"):
        # An empty registry-specific helper selects Docker's file store for this registry.
        helpers[REGISTRY] = ""
    if helpers or "credHelpers" in config:
        config["credHelpers"] = helpers
    # The caller owns the private directory. Create exclusively, with the final mode.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as out:
        json.dump(config, out)


def write_podman_auth(path: Path, token: str, env: Mapping[str, str]) -> None:
    """Write a private Podman authfile with the worker's Hub token."""
    _write_auth(path, _podman_config(env), token)


def compose_auth(directory: Path, token: str, env: Mapping[str, str], *, podman: bool) -> dict[str, str]:
    """Prepare a temporary config override for a single Compose subprocess."""
    if podman:
        path = directory / "auth.json"
        write_podman_auth(path, token, env)
        return {"REGISTRY_AUTH_FILE": str(path)}

    original = _docker_dir(env)
    explicit = bool(env.get("DOCKER_CONFIG"))
    config = _read(original / "config.json", explicit=explicit)

    # Docker looks up TLS files, CLI plugins, contexts and Buildx state next to config.json.
    try:
        entries = list(original.iterdir())
    except FileNotFoundError:
        entries = []
    except (PermissionError, NotADirectoryError):
        if explicit:
            raise
        entries = []
    for entry in entries:
        if entry.name != "config.json":
            (directory / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
    _write_auth(directory / "config.json", config, token, docker=True)
    return {"DOCKER_CONFIG": str(directory)}


if __name__ == "__main__":
    try:
        if token := sys.stdin.read().strip():
            write_podman_auth(Path(sys.argv[1]), token, os.environ)
    except (OSError, RuntimeError) as exc:
        sys.exit(str(exc))
