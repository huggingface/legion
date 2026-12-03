"""Atomic manifests, redacted errors and the agent's files read on the host."""

import json
import logging
import os
import stat
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger(__name__)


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
    there (to /proc/self/environ, say) resolves on this host: the path is opened one component
    at a time from `root`, each with O_NOFOLLOW, so no link is followed at any level (nor
    swapped in between a check and the open), and no FIFO or device is read."""
    try:
        *folders, name = path.relative_to(root).parts
        fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
        for part in folders:
            parent, fd = fd, -1
            try:
                fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
            finally:
                os.close(parent)
        parent, fd = fd, -1
        try:
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        finally:
            os.close(parent)
        if stat.S_ISREG(os.fstat(fd).st_mode):
            return os.fdopen(fd, "rb")
        os.close(fd)
    except (OSError, ValueError):
        pass
    return None


def read_agent_text(path: Path) -> str | None:
    """The agent's file `path` (a turn's output, in its logs dir) as text, at most OUTPUT_CAP
    bytes; None when it is missing or not a regular file of that dir (open_agent_file)."""
    if (file := open_agent_file(path, path.parent)) is None:
        return None
    with file:
        if (size := os.fstat(file.fileno()).st_size) > OUTPUT_CAP:
            log.warning("%s: %d bytes, read only the first %d", path, size, OUTPUT_CAP)
        return file.read(OUTPUT_CAP).decode("utf-8", errors="replace")


def safe_error(exc: BaseException, secrets=(), *, limit: int | None = 2000):
    env_secrets = {
        value
        for key, value in os.environ.items()
        if len(value) >= 8 and value.strip() and any(name in key.upper() for name in ("TOKEN", "SECRET", "API_KEY"))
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
    result = f"{type(exc).__name__}: {message}"
    return result if limit is None else result[:limit]
