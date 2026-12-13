"""Bounded retries for transient errors from Hub initialization requests."""

import logging
import math
import random
import re
import subprocess
import time
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from functools import wraps
from threading import Event, Lock, Thread

import httpx
from huggingface_hub.utils import httpx as hf_httpx
from huggingface_hub.utils import parse_ratelimit_headers

log = logging.getLogger(__name__)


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
    if any(isinstance(cause, (HubStopped, BucketDeadline)) for cause in causes):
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
    return max(delay, server_delay(exc))


def jittered_delay(exc: BaseException, attempt: int, *, base: float = 1.0) -> float:
    """Full jitter over the exponential window, starting at the server's earliest retry."""
    return server_delay(exc) + random.uniform(0, min(30.0, base * 2 ** min(attempt, 7)))


def sync_interval(interval: float, *, initial: bool = False) -> float:
    factor = random.uniform(0.1, 1.0) if initial else random.uniform(1.0, 1.1)
    return interval * factor


def server_delay(exc: BaseException) -> float:
    causes = list(_chain(exc))
    forwarded = max((delay for cause in causes
                     if isinstance(delay := getattr(cause, "retry_after", None), (int, float))
                     and math.isfinite(delay)), default=0.0)
    response = next((r for cause in causes if (r := getattr(cause, "response", None)) is not None), None)
    headers = getattr(response, "headers", None) or {}
    header = headers.get("Retry-After")
    limit = parse_ratelimit_headers(headers) if getattr(response, "status_code", None) == 429 else None
    delay = max(forwarded, float(limit.reset_in_seconds + 1) if limit and limit.remaining == 0 else 0.0)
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


DEFAULT_BUCKET_TIMEOUT = 60.0


class BucketDeadline(TimeoutError):
    """The operation exhausted its control-plane or shutdown deadline."""


XET_STALL_TIMEOUT = 120.0


class BucketBudget:
    """A monotonic control-plane deadline, or a hard deadline for shutdown.

    Staging and native transfers pause an ordinary deadline. Overlapping
    transfers share one pause. The stop event and the native stall timer
    stay active throughout a transfer. An optional request timeout caps each
    control-plane HTTP request independently of the total budget.
    """

    def __init__(self, timeout: float = DEFAULT_BUCKET_TIMEOUT, stop=None, *, hard: bool = False,
                 request_timeout: float | None = None):
        self.ends = time.monotonic() + timeout
        self.stop = stop
        self.hard = hard
        self.request_timeout = request_timeout
        self._lock = Lock()
        self._paused_at = 0.0
        self._paused = 0

    def remaining(self) -> float:
        if self.stop is not None and self.stop.is_set():
            raise BucketDeadline("bucket operation stopped")
        with self._lock:
            now = self._paused_at if self._paused else time.monotonic()
            left = self.ends - now
        if left <= 0:
            raise BucketDeadline("bucket deadline expired")
        return left

    @contextmanager
    def transfer(self):
        """Exclude local copies and data-plane work from a soft budget."""
        self.remaining()
        if self.hard:
            yield
            return
        with self._lock:
            if not self._paused:
                self._paused_at = time.monotonic()
            self._paused += 1
        try:
            yield
        finally:
            with self._lock:
                self._paused -= 1
                if not self._paused:
                    self.ends += time.monotonic() - self._paused_at

    def sleep(self, seconds: float) -> None:
        if seconds >= self.remaining():
            raise BucketDeadline("bucket retry would exceed its deadline")
        if self.stop is None:
            time.sleep(seconds)
        elif self.stop.wait(seconds):
            raise BucketDeadline("bucket operation stopped")
        self.remaining()


_bucket_budget: ContextVar[BucketBudget | None] = ContextVar("bucket_budget", default=None)


@contextmanager
def bucket_budget(budget=None, *, stop=None):
    active = _bucket_budget.get()
    if budget is None and active is not None:
        yield active
    else:
        active = budget or BucketBudget(stop=stop)
        token = _bucket_budget.set(active)
        try:
            yield active
        finally:
            _bucket_budget.reset(token)


def bucket_retry(call, budget: BucketBudget, *, retryable=transient):
    for attempt in range(4):
        budget.remaining()
        try:
            value = call()
        except Exception as exc:
            if attempt == 3 or not retryable(exc):
                raise
            delay = jittered_delay(exc, attempt)
            if delay >= budget.remaining():
                raise  # preserve HTTP status / Retry-After for the caller
            budget.sleep(delay)
        else:
            return value


def _bucket_http(original):
    @wraps(original)
    def call(*args, **kwargs):
        if (budget := _bucket_budget.get()) is None:
            return original(*args, **kwargs)
        remaining = budget.remaining()
        if budget.request_timeout is not None:
            remaining = min(remaining, budget.request_timeout)
        timeout = kwargs.get("timeout")
        kwargs["timeout"] = min(timeout, remaining) if isinstance(timeout, (int, float)) else remaining
        kwargs["max_retries"] = 0
        return original(*args, **kwargs)
    return call


@contextmanager
def _xet_group(group, budget: BucketBudget):
    """Abort only this group on shutdown, a hard deadline or a native stall."""
    done = Event()
    failure = []

    def watch():
        progress = None
        stall_at = time.monotonic() + XET_STALL_TIMEOUT
        while not done.is_set():
            try:
                remaining = budget.remaining()
                if not budget.hard:
                    report = group.progress()
                    shard = report.shard
                    current = (report.total_bytes_completed, report.total_transfer_bytes_completed,
                               shard.total_shard_bytes_upload_completed if shard else 0,
                               shard.total_shard_validation_entries_completed if shard else 0,
                               shard.total_shards_completed if shard else 0)
                    if current != progress:
                        progress = current
                        stall_at = time.monotonic() + XET_STALL_TIMEOUT
                    remaining = stall_at - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("Xet transfer stalled")
            except TimeoutError as exc:
                failure.append(exc)
                try:
                    group.abort()
                except Exception:
                    log.exception("could not abort Xet transfer")
                return
            done.wait(min(0.1 if budget.stop is not None else 1.0, remaining))

    with budget.transfer():
        thread = Thread(target=watch, daemon=True)
        thread.start()
        try:
            with group as transfer:
                yield transfer
        finally:
            done.set()
            thread.join()
            if failure:
                raise failure[0]


class _BucketXetSession:
    def __init__(self, session, budget: BucketBudget):
        self.session = session
        self.budget = budget

    def new_upload_commit(self, **kwargs):
        self.budget.remaining()
        return _xet_group(self.session.new_upload_commit(**kwargs), self.budget)

    def new_file_download_group(self, **kwargs):
        self.budget.remaining()
        return _xet_group(self.session.new_file_download_group(**kwargs), self.budget)


def _bucket_xet(original):
    @wraps(original)
    def session():
        native = original()
        if (budget := _bucket_budget.get()) is not None:
            return _BucketXetSession(native, budget)
        return native
    return session


_sdk_lock = Lock()
_sdk_scoped = False


def scope_bucket_sdk() -> None:
    """The pinned SDK has no per-call backoff/transfer budget on its public bucket API.

    Scope the SDK's existing HTTP and Xet boundaries to Legion bucket calls. Other
    callers in this process keep the SDK defaults, including clients on other threads.
    """
    from huggingface_hub import hf_api
    from huggingface_hub.utils import _http, _pagination, _xet

    global _sdk_scoped
    with _sdk_lock:
        if not _sdk_scoped:
            for module in (hf_api, _pagination, _http):
                module.http_backoff = _bucket_http(module.http_backoff)
            _xet.get_xet_session = _bucket_xet(_xet.get_xet_session)
            _sdk_scoped = True
