"""Atomic manifests and redacted errors."""

import json
import os
from datetime import datetime, timezone
from pathlib import Path


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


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
