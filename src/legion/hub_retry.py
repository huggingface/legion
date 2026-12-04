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


class HubStopped(Exception):
    """Sweep cancellation while waiting for Hub work."""


class HubCooldown(Exception):
    """A shared absolute retry deadline, without a shared exception object."""

    def __init__(self, retry_at: float, detail: str, *, cached: bool = False):
        super().__init__(detail)
        self.retry_at = retry_at
        self.cached = cached


def _chain(exc: BaseException):
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        yield exc
        exc = exc.__cause__ if exc.__cause__ is not None else (
            None if exc.__suppress_context__ else exc.__context__)


def transient(exc: BaseException) -> bool:
    causes = list(_chain(exc))
    if any(isinstance(cause, HubStopped) for cause in causes):
        return False
    for cause in causes:
        if isinstance(cause, HubCooldown):
            return True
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
    cooldown = next((cause for cause in _chain(exc) if isinstance(cause, HubCooldown)), None)
    if cooldown is not None:
        remaining = max(0.0, cooldown.retry_at - time.time())
        return remaining if cooldown.cached else max(remaining, _base_delay(exc, attempt))
    delay = _base_delay(exc, attempt)
    return delay + random.uniform(0, min(1.0, delay * 0.1))


def retry_at(exc: BaseException, attempt: int) -> float:
    """Return the shared deadline exactly, or a new deadline for an uncached failure."""
    cooldown = next((cause for cause in _chain(exc) if isinstance(cause, HubCooldown)), None)
    return cooldown.retry_at if cooldown is not None else time.time() + retry_delay(exc, attempt)


def _base_delay(exc: BaseException, attempt: int) -> float:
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
    return delay


def retry(call, *, stop=None):
    for attempt in range(4):
        try:
            if stop is not None and stop.is_set():
                raise HubStopped("sweep stopped")
            return call()
        except Exception as exc:
            if any(isinstance(cause, HubCooldown) for cause in _chain(exc)) or not transient(exc) or attempt == 3:
                raise
            delay = retry_delay(exc, attempt)
            # Do not violate a long Retry-After; leave it to the caller to reschedule.
            if _base_delay(exc, attempt) > 30:
                raise
            if stop is not None:
                if stop.wait(delay):
                    raise HubStopped("sweep stopped") from None
            else:
                time.sleep(delay)
