"""Bounded retries for transient errors from Hub initialization requests."""

import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

import httpx
import httpx2


def transient(exc: BaseException) -> bool:
    response = getattr(exc, "response", None)
    if response is not None:
        return response.status_code == 429 or 500 <= response.status_code <= 599
    return isinstance(exc, (httpx.TransportError, httpx2.TransportError, ConnectionError, TimeoutError))


def retry(call):
    for attempt in range(4):
        try:
            return call()
        except Exception as exc:
            if not transient(exc) or attempt == 3:
                raise
            response = getattr(exc, "response", None)
            header = response.headers.get("Retry-After") if response is not None else None
            delay = 0.25 * 2 ** attempt
            if header:
                try:
                    delay = max(delay, float(header))
                except ValueError:
                    try:
                        date = parsedate_to_datetime(header)
                        delay = max(delay, (date - datetime.now(UTC)).total_seconds())
                    except (TypeError, ValueError, OverflowError):
                        pass
            # Do not violate a long Retry-After; leave it to the caller to reschedule.
            if delay > 30:
                raise
            time.sleep(delay)
