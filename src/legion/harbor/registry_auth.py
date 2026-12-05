"""Host-only credentials for the Hugging Face OCI registry.

Podman reads REGISTRY_AUTH_FILE. Docker and Compose V2 (including the provider
for Podman) read DOCKER_CONFIG/config.json.
"""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

REGISTRY = "cr.hf.co"
REGISTRY_USERNAME = "oauth2"


def basic_auth(token: str) -> str:
    return base64.b64encode(f"{REGISTRY_USERNAME}:{token}".encode()).decode("ascii")


def _read(path: Path, *, legacy: bool = False) -> dict:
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
    except (OSError, ValueError):
        # JSON and Unicode exceptions can quote parts of the input.
        raise RuntimeError(f"Cannot read registry credentials from {path}") from None


def _write(path: Path, config: dict) -> None:
    # The caller owns the private directory. Create exclusively, with the final mode.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as out:
        json.dump(config, out)


def _home(env: Mapping[str, str]) -> Path:
    return Path(env["HOME"]) if env.get("HOME") else Path.home()


def _docker_dir(env: Mapping[str, str]) -> Path:
    return Path(env.get("DOCKER_CONFIG") or _home(env) / ".docker").absolute()


def _podman_config(env: Mapping[str, str]) -> dict:
    if path := env.get("REGISTRY_AUTH_FILE"):
        return _read(Path(path))
    docker = _docker_dir(env) / "config.json"
    if env.get("DOCKER_CONFIG"):
        return _read(docker)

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


def _helper_has_auth(helper: object, env: Mapping[str, str]) -> bool:
    if not isinstance(helper, str) or not re.fullmatch(r"[A-Za-z0-9._-]+", helper):
        return False
    try:
        result = subprocess.run(
            [f"docker-credential-{helper}", "get"], input=f"{REGISTRY}\n",
            env={key: value for key, value in env.items() if key != "HF_TOKEN"},
            capture_output=True, text=True, timeout=5, check=False)
        return result.returncode == 0 and bool(json.loads(result.stdout).get("Secret"))
    except (OSError, ValueError, AttributeError, subprocess.TimeoutExpired):
        return False


def _hf_login(config: dict, env: Mapping[str, str], *, docker: bool) -> tuple[str, str | dict] | None:
    """Find an existing registry-wide login, including legacy URL keys."""
    helpers = config.get("credHelpers", {})
    if REGISTRY in helpers:
        candidates = [helpers[REGISTRY]]
    else:
        candidates = [value for key, value in helpers.items() if _registry_host(key) == REGISTRY]
        if docker:
            candidates.append(config.get("credsStore"))
    for helper in candidates:
        if _helper_has_auth(helper, env):
            return "credHelpers", helper

    auths = config.get("auths", {})
    if _has_auth(entry := auths.get(REGISTRY)):
        return "auths", entry
    for key, entry in auths.items():
        # Bare paths in Podman auths scope a credential to their namespace/repository.
        if (_registry_host(key) == REGISTRY and _has_auth(entry)
                and (key.lower().startswith(("http://", "https://"))
                     or key.lower().rstrip("/") == REGISTRY)):
            return "auths", entry
    return None


def _without_hf(entries: dict) -> dict:
    return {key: value for key, value in entries.items() if _registry_host(key) != REGISTRY}


def _with_hf_auth(config: dict, token: str, env: Mapping[str, str], *, docker: bool,
                  podman_fallback: bool = False) -> bool:
    """Use an existing login or add the HF token. Return whether the config changed."""
    login = _hf_login(config, env, docker=docker)
    if login is None and podman_fallback:
        # Compose V2 sends Docker credentials to the Podman API. Bring across the
        # existing Podman login so Compose can use it too.
        login = _hf_login(_podman_config(env), env, docker=False)
    field, credential = login or ("auths", {"auth": basic_auth(token)})

    helpers = config.get("credHelpers", {})
    default = config.get("credsStore") if docker else None
    active_helper = helpers.get(REGISTRY, default)
    has_alias = any(key != REGISTRY and _registry_host(key) == REGISTRY for key in helpers)
    current = active_helper if field == "credHelpers" else (
        None if active_helper else config.get("auths", {}).get(REGISTRY))
    if current == credential and not has_alias:
        return False

    config["credHelpers"] = _without_hf(helpers)
    if field == "auths" and default:
        # An empty registry-specific helper selects Docker's file store for this registry.
        config["credHelpers"][REGISTRY] = ""
    config.setdefault(field, {})[REGISTRY] = credential
    return True


def write_podman_auth(path: Path, token: str, env: Mapping[str, str]) -> None:
    """Create a Slurm job's authfile in its private Podman directory."""
    config = _podman_config(env)
    config["auths"] = _without_hf(config.get("auths", {}))
    if "credHelpers" in config:
        config["credHelpers"] = _without_hf(config["credHelpers"])
    config["auths"][REGISTRY] = {"auth": basic_auth(token)}
    _write(path, config)


def compose_auth(directory: Path, token: str, env: Mapping[str, str], *, podman: bool,
                 compose_v2: bool = False) -> dict[str, str]:
    """Prepare a temporary config override for a single Compose subprocess."""
    if podman and not compose_v2:
        config = _podman_config(env)
        if not _with_hf_auth(config, token, env, docker=False):
            return {}
        path = directory / "auth.json"
        _write(path, config)
        return {"REGISTRY_AUTH_FILE": str(path)}

    original = _docker_dir(env)
    config = _read(original / "config.json")
    if not _with_hf_auth(config, token, env, docker=True, podman_fallback=podman):
        return {}

    # Docker looks up TLS files, CLI plugins, contexts and Buildx state next to config.json.
    if original.is_dir():
        for entry in original.iterdir():
            if entry.name != "config.json" and entry != directory:
                (directory / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
    _write(directory / "config.json", config)
    return {"DOCKER_CONFIG": str(directory)}


if __name__ == "__main__":
    try:
        if token := sys.stdin.read().strip():
            write_podman_auth(Path(sys.argv[1]), token, os.environ)
    except (OSError, RuntimeError) as exc:
        sys.exit(str(exc))
