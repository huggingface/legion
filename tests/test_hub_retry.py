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
