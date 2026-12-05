"""Host-only credentials for the Hugging Face OCI registry.

Podman reads REGISTRY_AUTH_FILE. Docker and Compose V2 (including the provider
for Podman) read DOCKER_CONFIG/config.json.
"""

from __future__ import annotations

import base64
import json
import os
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
        if not isinstance(config, dict) or any(
            not isinstance(config.get(key, {}), dict) for key in ("auths", "credHelpers")
        ):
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


def _docker_dir(env: Mapping[str, str]) -> Path:
    return Path(env.get("DOCKER_CONFIG") or Path.home() / ".docker").absolute()


def _podman_config(env: Mapping[str, str]) -> dict:
    if path := env.get("REGISTRY_AUTH_FILE"):
        return _read(Path(path))
    docker = _docker_dir(env) / "config.json"
    if env.get("DOCKER_CONFIG"):
        return _read(docker)

    # An explicit authfile replaces Podman's default search. Bring along the credentials
    # it would have found in its other files, with the runtime file taking precedence.
    home = Path.home()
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


def _helper_has_auth(helper: str, env: Mapping[str, str]) -> bool:
    try:
        result = subprocess.run(
            [f"docker-credential-{helper}", "get"], input=f"{REGISTRY}\n",
            env={key: value for key, value in env.items() if key != "HF_TOKEN"},
            capture_output=True, text=True, timeout=5, check=False)
        return result.returncode == 0 and bool(json.loads(result.stdout).get("Secret"))
    except (OSError, ValueError, AttributeError, subprocess.TimeoutExpired):
        return False


def _with_hf_auth(config: dict, token: str, env: Mapping[str, str], *, docker: bool) -> bool:
    """Add fallback HF credentials in place. Return whether the config changed."""
    auths = config.setdefault("auths", {})
    helpers = config.get("credHelpers", {})
    helper = helpers.get(REGISTRY, config.get("credsStore") if docker else None)
    if helper:
        if _helper_has_auth(helper, env):
            return False
        if docker:
            # An empty registry-specific helper selects the file store for this registry.
            config.setdefault("credHelpers", {})[REGISTRY] = ""
        else:
            helpers.pop(REGISTRY, None)
    elif any(
        _has_auth(value) and (key == REGISTRY or key.rstrip("/") == f"https://{REGISTRY}")
        for key, value in auths.items()
    ):
        return False

    auths[REGISTRY] = {"auth": basic_auth(token)}
    return True


def write_podman_auth(path: Path, token: str, env: Mapping[str, str]) -> None:
    """Create a Slurm job's authfile in its private Podman directory."""
    config = _podman_config(env)
    auths = config.get("auths", {})
    config["auths"] = {key: value for key, value in auths.items()
                       if key.removeprefix("https://").partition("/")[0] != REGISTRY}
    config.get("credHelpers", {}).pop(REGISTRY, None)
    config["auths"][REGISTRY] = {"auth": basic_auth(token)}
    _write(path, config)


def compose_auth(directory: Path, token: str, env: Mapping[str, str], *, podman: bool) -> dict[str, str]:
    """Prepare a temporary config override for a single Compose subprocess."""
    if podman:
        config = _podman_config(env)
        if not _with_hf_auth(config, token, env, docker=False):
            return {}
        path = directory / "auth.json"
        _write(path, config)
        return {"REGISTRY_AUTH_FILE": str(path)}

    original = _docker_dir(env)
    config = _read(original / "config.json")
    if not _with_hf_auth(config, token, env, docker=True):
        return {}

    # Docker looks up its CLI plugins, contexts and Buildx state next to config.json.
    for name in ("cli-plugins", "contexts", "buildx"):
        if (original / name).exists():
            (directory / name).symlink_to(original / name, target_is_directory=True)
    _write(directory / "config.json", config)
    return {"DOCKER_CONFIG": str(directory)}


if __name__ == "__main__":
    try:
        if token := sys.stdin.read().strip():
            write_podman_auth(Path(sys.argv[1]), token, os.environ)
    except (OSError, RuntimeError) as exc:
        sys.exit(str(exc))
