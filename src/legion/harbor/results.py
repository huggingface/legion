"""Atomic manifests, redacted errors and the agent's files read on the host."""

import json
import os
import stat
from datetime import datetime, timezone
from pathlib import Path


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


OUTPUT_CAP = 64 << 20  # bytes of a turn's output file read (hf-sandbox's own output cap)


def open_agent_file(path: Path, root: Path):
    """`path` opened for reading (binary) when it is a regular file inside `root`, else None.
    The agent writes `root` (its logs dir, mounted from the sandbox), and a link it plants
    there (to /proc/self/environ, say) resolves on this host: no link is followed (O_NOFOLLOW,
    and the opened file's own path where /proc has it, close the race after the checks), and
    no FIFO or device is read."""
    try:
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            return None
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return None
    opened = Path(f"/proc/self/fd/{fd}")
    if not stat.S_ISREG(os.fstat(fd).st_mode) or (
            opened.exists() and not opened.resolve().is_relative_to(root.resolve())):
        os.close(fd)
        return None
    return os.fdopen(fd, "rb")


def read_agent_text(path: Path) -> str | None:
    """The agent's file `path` (a turn's output, in its logs dir) as text, at most OUTPUT_CAP
    bytes; None when it is missing or not a regular file of that dir (open_agent_file)."""
    if (file := open_agent_file(path, path.parent)) is None:
        return None
    with file:
        return file.read(OUTPUT_CAP).decode("utf-8", errors="replace")


def safe_error(exc: BaseException, secrets=()):
    env_secrets = {
        value
        for key, value in os.environ.items()
        if len(value) >= 8 and any(name in key.upper() for name in ("TOKEN", "SECRET", "API_KEY"))
    }
    values = env_secrets | {s for s in secrets if s}
    # as written; as repr() and ascii() write it, also inside a single-quoted repr (a `'`
    # escaped); each JSON-escaped, ASCII or not (an error quoting a value, read from
    # result.json): legion.redact's forms, without importing it (this module runs inside
    # Trials' tool bundles, without Harbor)
    quoted = {q for s in values for q in (repr(s)[1:-1], ascii(s)[1:-1], repr('"' + s)[2:-1],
                                           ascii('"' + s)[2:-1])}
    redactions = values | quoted | {json.dumps(s, ensure_ascii=a)[1:-1]
                                    for s in values | quoted for a in (True, False)}
    message = str(exc)
    for secret in sorted(redactions, key=len, reverse=True):
        message = message.replace(secret, "[redacted]")
    return f"{type(exc).__name__}: {message}"[:2000]
