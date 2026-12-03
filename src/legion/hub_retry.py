"""Bounded retries for transient errors from Hub initialization requests."""

import math
import re
import subprocess
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

import httpx
import httpx2


def _chain(exc: BaseException):
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        yield exc
        exc = exc.__cause__ or exc.__context__


def transient(exc: BaseException) -> bool:
    for cause in _chain(exc):
        response = getattr(cause, "response", None)
        if response is not None:
            return response.status_code == 429 or 500 <= response.status_code <= 599
        if isinstance(cause, (httpx.TransportError, httpx2.TransportError, ConnectionError, TimeoutError)):
            return True
        if isinstance(cause, subprocess.CalledProcessError):
            stderr = cause.stderr or b""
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
    header = response.headers.get("Retry-After") if response is not None else None
    if header:
        try:
            value = float(header)
        except ValueError:
            try:
                value = (parsedate_to_datetime(header) - datetime.now(UTC)).total_seconds()
            except (TypeError, ValueError, OverflowError):
                value = 0
        if math.isfinite(value):
            delay = max(delay, value)
    return delay


def retry(call):
    for attempt in range(4):
        try:
            return call()
        except Exception as exc:
            if not transient(exc) or attempt == 3:
                raise
            delay = retry_delay(exc, attempt)
            # Do not violate a long Retry-After; leave it to the caller to reschedule.
            if delay > 30:
                raise
            time.sleep(delay)
