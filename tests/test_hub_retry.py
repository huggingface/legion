import subprocess

import httpx2
import pytest

from legion import hub_retry


def test_retry_after_and_permanent_errors(monkeypatch):
    delays = []
    monkeypatch.setattr(hub_retry.time, "sleep", delays.append)
    request = httpx2.Request("GET", "https://example.invalid")
    calls = []

    def limited():
        calls.append(1)
        if len(calls) < 3:
            response = httpx2.Response(429, headers={"Retry-After": "2"}, request=request)
            raise httpx2.HTTPStatusError("rate limited", request=request, response=response)
        return "ok"

    assert hub_retry.retry(limited) == "ok"
    assert delays == [2, 2]
    response = httpx2.Response(403, request=request)
    with pytest.raises(httpx2.HTTPStatusError):
        hub_retry.retry(lambda: response.raise_for_status())
    assert delays == [2, 2]


def test_retry_is_bounded(monkeypatch):
    delays = []
    monkeypatch.setattr(hub_retry.time, "sleep", delays.append)
    request = httpx2.Request("GET", "https://example.invalid")
    with pytest.raises(httpx2.ConnectError):
        hub_retry.retry(lambda: (_ for _ in ()).throw(httpx2.ConnectError("offline", request=request)))
    assert delays == [0.25, 0.5, 1.0]


def test_retry_after_above_bound_does_not_retry_early(monkeypatch):
    delays = []
    monkeypatch.setattr(hub_retry.time, "sleep", delays.append)
    request = httpx2.Request("GET", "https://example.invalid")
    response = httpx2.Response(429, headers={"Retry-After": "90"}, request=request)
    with pytest.raises(httpx2.HTTPStatusError):
        hub_retry.retry(lambda: response.raise_for_status())
    assert delays == []


@pytest.mark.parametrize(("status", "retryable"), [
    (401, False), (403, False), (404, False), (429, True), (500, True), (503, True),
])
def test_http_error_classification(status, retryable):
    request = httpx2.Request("GET", "https://example.invalid")
    response = httpx2.Response(status, request=request)
    error = httpx2.HTTPStatusError("request failed", request=request, response=response)
    assert hub_retry.transient(error) is retryable


def test_wrapped_hub_error_retains_retry_after():
    request = httpx2.Request("GET", "https://example.invalid")
    response = httpx2.Response(429, headers={"Retry-After": "90"}, request=request)
    error = RuntimeError("download failed")
    error.__cause__ = httpx2.HTTPStatusError("rate limited", request=request, response=response)
    assert hub_retry.transient(error)
    assert hub_retry.retry_delay(error, 0) == 90


@pytest.mark.parametrize(("stderr", "retryable"), [
    (b"fatal: The requested URL returned error: 429", True),
    (b"fatal: The requested URL returned error: 503", True),
    (b"fatal: The requested URL returned error: 403", False),
    (b"fatal: Could not resolve host: example.invalid", True),
])
def test_git_task_fetch_failures(stderr, retryable):
    error = subprocess.CalledProcessError(128, ["git", "fetch"], stderr=stderr)
    assert hub_retry.transient(error) is retryable
