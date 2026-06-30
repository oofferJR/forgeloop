"""Tiny retry helper for flaky network calls.

Wraps a zero-arg callable, retrying only on *transient* errors (connection drops, timeouts,
HTTP 429/5xx). Non-transient errors (bad request, auth, parse) re-raise immediately. Backoff is
deterministic exponential (no jitter) so tests are reproducible."""
from __future__ import annotations

import time
from typing import Callable, TypeVar

T = TypeVar("T")

# HTTP status codes we treat as worth retrying.
_RETRY_STATUS = {429, 500, 502, 503, 504}


def _status_of(exc: BaseException) -> int | None:
    """Best-effort extraction of an HTTP status code from common exception shapes."""
    for attr in ("code", "status", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    # urllib.error.HTTPError stores it on .code; requests on .response.status_code
    resp = getattr(exc, "response", None)
    if resp is not None:
        val = getattr(resp, "status_code", None)
        if isinstance(val, int):
            return val
    return None


def is_transient(exc: BaseException) -> bool:
    """True if the error looks worth retrying (connection/timeout/429/5xx)."""
    status = _status_of(exc)
    if status is not None:
        return status in _RETRY_STATUS
    # Stdlib urllib raises URLError (covers timeouts/connection refused); socket.timeout too.
    name = type(exc).__name__.lower()
    if "timeout" in name or "connection" in name:
        return True
    try:
        import urllib.error

        if isinstance(exc, urllib.error.URLError):
            return True
    except Exception:  # pragma: no cover
        pass
    try:
        import requests  # type: ignore

        if isinstance(exc, (requests.ConnectionError, requests.Timeout)):
            return True
    except Exception:
        pass
    return False


def with_retries(fn: Callable[[], T], attempts: int = 3, base_delay: float = 0.5) -> T:
    """Call `fn`, retrying transient failures with exponential backoff (base_delay * 2**i)."""
    if attempts < 1:
        raise ValueError(f"attempts must be >= 1, got {attempts}")
    last: BaseException | None = None
    for i in range(attempts):
        try:
            return fn()
        except BaseException as exc:  # noqa: BLE001 - we re-raise unless transient
            if not is_transient(exc):
                raise
            last = exc
            if i < attempts - 1:
                time.sleep(base_delay * (2 ** i))
    # last is set because the loop ran at least once (attempts >= 1) and every iteration that
    # reached here raised a transient error; guard anyway so a logic slip surfaces clearly.
    if last is None:  # pragma: no cover - defensive
        raise RuntimeError(f"with_retries: no result and no error after {attempts} attempts")
    raise last
