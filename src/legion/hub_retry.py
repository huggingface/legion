"""Bounded retries for transient errors from Hub initialization requests."""

import math
import random
import re
import subprocess
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

import httpx
from huggingface_hub.utils import httpx as hf_httpx


def _chain(exc: BaseException):
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        yield exc
        exc = exc.__cause__ or exc.__context__


def transient(exc: BaseException) -> bool:
    for cause in _chain(exc):
        response = getattr(cause, "response", None)
        status = getattr(response, "status_code", None)
        if isinstance(status, int):
            return status == 429 or 500 <= status <= 599
        # hf_xet can turn the CAS HTTP response into an exception without a response object.
        if isinstance(cause, (ConnectionError, RuntimeError)) and (match := re.search(
                r"HTTP status (?:client|server) error \((\d{3})\b", str(cause), re.IGNORECASE)):
            status = int(match[1])
            return status == 429 or 500 <= status <= 599
        if isinstance(cause, (httpx.TransportError, hf_httpx.TransportError, ConnectionError,
                              TimeoutError, subprocess.TimeoutExpired)):
            return True
        if isinstance(cause, subprocess.CalledProcessError):
            stderr = cause.stderr or cause.output or b""
            if isinstance(stderr, bytes):
                stderr = stderr.decode("utf-8", errors="replace")
            if re.search(r"requested URL returned error: (?:429|5\d\d)\b|could not resolve host|"
                         r"failed to connect|connection (?:timed out|reset)|operation timed out|"
                         r"remote end hung up unexpectedly", stderr, re.IGNORECASE):
                return True
    return False


def retry_delay(exc: BaseException, attempt: int) -> float:
    """The capped exponential delay, never shorter than the server's Retry-After."""
    delay = min(30.0, 0.25 * 2 ** min(attempt, 7))
    response = next((r for cause in _chain(exc) if (r := getattr(cause, "response", None)) is not None), None)
    header = (getattr(response, "headers", None) or {}).get("Retry-After")
    if header:
        try:
            value = float(header)
        except ValueError:
            try:
                date = parsedate_to_datetime(header)
                if date.tzinfo is None:
                    date = date.replace(tzinfo=UTC)
                value = (date - datetime.now(UTC)).total_seconds()
            except (TypeError, ValueError, OverflowError):
                value = 0
        if math.isfinite(value):
            delay = max(delay, value)
    return delay + random.uniform(0, min(1.0, delay * 0.1))


def retry(call, *, stop=None):
    for attempt in range(4):
        try:
            if stop is not None and stop.is_set():
                raise InterruptedError("sweep stopped")
            return call()
        except Exception as exc:
            if not transient(exc) or attempt == 3:
                raise
            delay = retry_delay(exc, attempt)
            # Do not violate a long Retry-After; leave it to the caller to reschedule.
            if delay > 30:
                raise
            if stop is not None:
                if stop.wait(delay):
                    raise InterruptedError("sweep stopped") from exc
            else:
                time.sleep(delay)
