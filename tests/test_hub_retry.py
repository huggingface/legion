import subprocess
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from threading import Event

import pytest
from huggingface_hub.utils import httpx as hf_httpx

from legion import hub_retry


@pytest.fixture(autouse=True)
def no_jitter(monkeypatch):
    monkeypatch.setattr(hub_retry.random, "uniform", lambda a, b: 0)


def test_retry_after_and_permanent_errors(monkeypatch):
    delays = []
    monkeypatch.setattr(hub_retry.time, "sleep", delays.append)
    request = hf_httpx.Request("GET", "https://example.invalid")
    calls = []

    def limited():
        calls.append(1)
        if len(calls) < 3:
            response = hf_httpx.Response(429, headers={"Retry-After": "2"}, request=request)
            raise hf_httpx.HTTPStatusError("rate limited", request=request, response=response)
        return "ok"

    assert hub_retry.retry(limited) == "ok"
    assert delays == [2, 2]
    response = hf_httpx.Response(403, request=request)
    with pytest.raises(hf_httpx.HTTPStatusError):
        hub_retry.retry(lambda: response.raise_for_status())
    assert delays == [2, 2]


def test_retry_is_bounded(monkeypatch):
    delays = []
    monkeypatch.setattr(hub_retry.time, "sleep", delays.append)
    request = hf_httpx.Request("GET", "https://example.invalid")
    with pytest.raises(hf_httpx.ConnectError):
        hub_retry.retry(lambda: (_ for _ in ()).throw(hf_httpx.ConnectError("offline", request=request)))
    assert delays == [0.25, 0.5, 1.0]


def test_retry_after_above_bound_does_not_retry_early(monkeypatch):
    delays = []
    monkeypatch.setattr(hub_retry.time, "sleep", delays.append)
    request = hf_httpx.Request("GET", "https://example.invalid")
    response = hf_httpx.Response(429, headers={"Retry-After": "90"}, request=request)
    with pytest.raises(hf_httpx.HTTPStatusError):
        hub_retry.retry(lambda: response.raise_for_status())
    assert delays == []


def test_retry_stops_before_call_or_during_backoff():
    stop = Event()
    stop.set()
    calls = []
    with pytest.raises(hub_retry.HubStopped):
        hub_retry.retry(lambda: calls.append(1), stop=stop)
    assert not calls

    stop.clear()
    request = hf_httpx.Request("GET", "https://example.invalid")

    def interrupted():
        stop.set()
        raise hf_httpx.ConnectError("offline", request=request)

    with pytest.raises(hub_retry.HubStopped):
        hub_retry.retry(interrupted, stop=stop)


@pytest.mark.parametrize(("status", "retryable"), [
    (401, False), (403, False), (404, False), (429, True), (500, True), (503, True),
])
def test_http_error_classification(status, retryable):
    request = hf_httpx.Request("GET", "https://example.invalid")
    response = hf_httpx.Response(status, request=request)
    error = hf_httpx.HTTPStatusError("request failed", request=request, response=response)
    assert hub_retry.transient(error) is retryable


def test_wrapped_hub_error_retains_retry_after():
    request = hf_httpx.Request("GET", "https://example.invalid")
    response = hf_httpx.Response(429, headers={"Retry-After": "90"}, request=request)
    error = RuntimeError("download failed")
    error.__cause__ = hf_httpx.HTTPStatusError("rate limited", request=request, response=response)
    assert hub_retry.transient(error)
    assert hub_retry.retry_delay(error, 0) == 90


@pytest.mark.parametrize("naive", [False, True])
def test_retry_after_http_date_and_invalid_header(naive, monkeypatch):
    request = hf_httpx.Request("GET", "https://example.invalid")
    fixed = datetime(2030, 1, 1, tzinfo=UTC)

    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed

    monkeypatch.setattr(hub_retry, "datetime", FixedDatetime)
    date = fixed + timedelta(seconds=90)
    header = date.strftime("%a %b %d %H:%M:%S %Y") if naive else format_datetime(date, usegmt=True)
    response = hf_httpx.Response(429, headers={"Retry-After": header}, request=request)
    error = hf_httpx.HTTPStatusError("limited", request=request, response=response)
    assert hub_retry.retry_delay(error, 0) == 90
    response.headers["Retry-After"] = "invalid"
    assert hub_retry.retry_delay(error, 0) == 0.25


@pytest.mark.parametrize(("stderr", "retryable"), [
    (b"fatal: The requested URL returned error: 429", True),
    (b"fatal: The requested URL returned error: 503", True),
    (b"fatal: The requested URL returned error: 403", False),
    (b"fatal: Could not resolve host: example.invalid", True),
])
def test_git_task_fetch_failures(stderr, retryable):
    error = subprocess.CalledProcessError(128, ["git", "fetch"], stderr=stderr)
    assert hub_retry.transient(error) is retryable


def test_git_timeout_and_merged_output_are_transient():
    assert hub_retry.transient(subprocess.TimeoutExpired(["git", "fetch"], 1))
    error = subprocess.CalledProcessError(128, ["git", "fetch"],
                                         output=b"fatal: The requested URL returned error: 429")
    assert hub_retry.transient(error)


@pytest.mark.parametrize(("status", "retryable"), [(404, False), (429, True), (503, True)])
def test_xet_http_error_without_response(status, retryable):
    error = ConnectionError(f"Network error: HTTP status client error ({status} error)")
    assert hub_retry.transient(error) is retryable


def test_retry_after_thirty_is_not_rejected_by_jitter(monkeypatch):
    monkeypatch.setattr(hub_retry.random, "uniform", lambda a, b: b)
    sleeps, calls = [], []
    monkeypatch.setattr(hub_retry.time, "sleep", sleeps.append)
    request = hf_httpx.Request("GET", "https://example.invalid")
    response = hf_httpx.Response(429, headers={"Retry-After": "30"}, request=request)

    def once():
        calls.append(1)
        if len(calls) == 1:
            response.raise_for_status()
        return "ok"

    assert hub_retry.retry(once) == "ok"
    assert sleeps == [31.0]


def test_stop_never_inherits_transient_cause():
    try:
        raise TimeoutError("offline")
    except TimeoutError as exc:
        stopped = hub_retry.HubStopped("sweep stopped")
        stopped.__cause__ = exc
    assert not hub_retry.transient(stopped)


def test_wrapped_cooldown_uses_exact_deadline_and_backoff(monkeypatch):
    monkeypatch.setattr(hub_retry.time, "time", lambda: 100.0)
    fresh = hub_retry.HubCooldown(100.25, "offline")
    wrapped = RuntimeError("wrapper")
    wrapped.__cause__ = fresh
    assert hub_retry.retry_at(wrapped, 3) == 100.25
    assert hub_retry.retry_delay(wrapped, 3) == 2.0
    cached = hub_retry.HubCooldown(101.0, "offline", cached=True)
    assert hub_retry.retry_delay(cached, 3) == 1.0
    calls = []

    def fail():
        calls.append(1)
        raise wrapped

    with pytest.raises(RuntimeError):
        hub_retry.retry(fail)
    assert calls == [1]


def test_suppressed_context_and_nested_stop_are_not_transient():
    try:
        raise TimeoutError("offline")
    except TimeoutError:
        try:
            raise ValueError("bad spec") from None
        except ValueError as error:
            assert not hub_retry.transient(error)
    wrapper = RuntimeError("wrapped stop")
    wrapper.__cause__ = hub_retry.HubStopped("stopped")
    assert not hub_retry.transient(wrapper)


def test_bucket_retry_uses_one_budget_and_full_jitter(monkeypatch):
    now = 0.0
    waits = []

    def sleep(delay):
        nonlocal now
        waits.append(delay)
        now += delay

    monkeypatch.setattr(hub_retry.time, "monotonic", lambda: now)
    monkeypatch.setattr(hub_retry.time, "sleep", sleep)
    monkeypatch.setattr(hub_retry.random, "uniform", lambda low, high: low + (high - low) * 0.5)
    request = hf_httpx.Request("POST", "https://example.invalid")
    response = hf_httpx.Response(429, headers={"Retry-After": "2"}, request=request)
    budget = hub_retry.BucketBudget(6)

    def send():
        nonlocal now
        now += 0.75  # transfer time
        response.raise_for_status()

    now += 1  # queued before the first request
    with pytest.raises(hf_httpx.HTTPStatusError):
        hub_retry.bucket_retry(send, budget)
    assert waits == [2.5]  # next Retry-After plus jitter would use the remaining budget
    assert now == 5.0


def test_bucket_http_caps_requests_and_retries_within_total_budget(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(hub_retry.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(hub_retry.time, "sleep", lambda delay: now.__setitem__(0, now[0] + delay))
    monkeypatch.setattr(hub_retry.random, "uniform", lambda low, high: 0.5)
    budget = hub_retry.BucketBudget(3600, request_timeout=120)
    timeouts = []

    @hub_retry._bucket_http
    def request(**kwargs):
        timeouts.append(kwargs["timeout"])
        assert kwargs["max_retries"] == 0
        if len(timeouts) == 1:
            now[0] += kwargs["timeout"]
            raise hf_httpx.ReadTimeout("stalled")
        return "ok"

    with hub_retry.bucket_budget(budget):
        assert hub_retry.bucket_retry(request, budget) == "ok"
        assert timeouts == [120, 120]
        assert now[0] == 120.5
        assert request(timeout=30) == "ok"
        assert timeouts[-1] == 30
        now[0] = 3590
        assert request() == "ok"
        assert timeouts[-1] == 10
        now[0] = 3600
        with pytest.raises(hub_retry.BucketDeadline):
            request()


def test_xet_deadline_aborts_its_group_and_waits_for_ownership_to_end():
    done = Event()

    class NativeTransfer:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            assert done.wait(2)

        def abort(self):
            done.set()

    budget = hub_retry.BucketBudget(0.02, hard=True)
    with pytest.raises(hub_retry.BucketDeadline), hub_retry._xet_group(NativeTransfer(), budget):
        pass
    assert done.is_set()
    with pytest.raises(TimeoutError):
        budget.remaining()


def test_staging_and_progressing_xet_do_not_consume_the_control_budget(monkeypatch):
    from dataclasses import dataclass

    clock = [0.0]
    monkeypatch.setattr(hub_retry.time, "monotonic", lambda: clock[0])
    budget = hub_retry.BucketBudget(60)
    clock[0] += 3

    with budget.transfer():  # staging a large workdir
        clock[0] += 100
        assert budget.remaining() == 57

    @dataclass
    class Progress:
        total_bytes_completed: int
        total_transfer_bytes_completed: int
        shard: None = None

    class Transfer:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def progress(self):
            return Progress(int(clock[0]), int(clock[0]))

        def abort(self):
            pytest.fail("a progressing transfer must not be aborted at the HTTP deadline")

    with hub_retry._xet_group(Transfer(), budget):
        clock[0] += 90
        assert budget.remaining() == 57
    assert budget.remaining() == 57
    clock[0] += 58
    with pytest.raises(hub_retry.BucketDeadline):
        budget.remaining()
