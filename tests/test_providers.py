"""Standalone tests for the OpenAI-compatible provider and the retry helper.

No network, no deps, no API key: the transport is monkeypatched. Runnable as
`python tests/test_providers.py` (exits non-zero on failure) and pytest-discoverable."""
from __future__ import annotations

import contextlib
import json
import sys
import urllib.request
from io import BytesIO
from pathlib import Path

# Make the package importable when run as a plain script from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from forgeloop.providers.openai_compatible import OpenAICompatibleProvider  # noqa: E402
from forgeloop.providers.retry import with_retries  # noqa: E402


class _FakeHTTPResponse:
    """Minimal stand-in for the object urllib.request.urlopen returns (context manager)."""

    def __init__(self, payload: dict):
        self._buf = BytesIO(json.dumps(payload).encode("utf-8"))

    def read(self):
        return self._buf.read()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _RawHTTPResponse:
    """urlopen stand-in that returns arbitrary raw bytes (for malformed-body tests)."""

    def __init__(self, raw: bytes):
        self._raw = raw

    def read(self):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@contextlib.contextmanager
def _requests_absent():
    """Force the provider's stdlib-urllib path by making `import requests` raise ImportError."""
    sentinel = object()
    saved = sys.modules.get("requests", sentinel)
    sys.modules["requests"] = None  # None in sys.modules -> ImportError on `import requests`
    try:
        yield
    finally:
        if saved is sentinel:
            sys.modules.pop("requests", None)
        else:
            sys.modules["requests"] = saved


def test_urllib_happy_path_when_requests_absent():
    """With `requests` unavailable, the stdlib urllib path must parse a valid body."""
    canned = {
        "choices": [{"message": {"content": "hi"}}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 3},
    }
    calls = {"n": 0}

    def fake_urlopen(req, timeout=None):
        calls["n"] += 1
        return _RawHTTPResponse(json.dumps(canned).encode("utf-8"))

    orig = urllib.request.urlopen
    urllib.request.urlopen = fake_urlopen
    try:
        with _requests_absent():
            prov = OpenAICompatibleProvider(model="m", base_url="http://x/v1")
            resp = prov.complete("S", "U")
    finally:
        urllib.request.urlopen = orig
    assert resp.text == "hi", resp.text
    assert calls["n"] == 1, calls["n"]
    print("PASS test_urllib_happy_path_when_requests_absent")


def test_urllib_malformed_json_raises_clear_error():
    """A 200 OK with a non-JSON body -> clear ValueError, and NOT retried (non-transient)."""
    calls = {"n": 0}

    def fake_urlopen(req, timeout=None):
        calls["n"] += 1
        return _RawHTTPResponse(b"{not valid json")

    orig = urllib.request.urlopen
    urllib.request.urlopen = fake_urlopen
    try:
        with _requests_absent():
            prov = OpenAICompatibleProvider(model="m", base_url="http://x/v1")
            try:
                prov.complete("S", "U")
            except ValueError as e:
                assert "not valid JSON" in str(e), str(e)
            else:
                raise AssertionError("expected ValueError for a malformed JSON body")
    finally:
        urllib.request.urlopen = orig
    assert calls["n"] == 1, f"malformed body must not be retried, got {calls['n']} calls"
    print("PASS test_urllib_malformed_json_raises_clear_error")


def test_urllib_bad_utf8_raises_clear_error():
    """A non-UTF-8 body -> clear ValueError mentioning UTF-8 (not a bare UnicodeDecodeError)."""
    def fake_urlopen(req, timeout=None):
        return _RawHTTPResponse(b"\xff\xfe\xff\xfe")

    orig = urllib.request.urlopen
    urllib.request.urlopen = fake_urlopen
    try:
        with _requests_absent():
            prov = OpenAICompatibleProvider(model="m", base_url="http://x/v1")
            try:
                prov.complete("S", "U")
            except ValueError as e:
                assert "UTF-8" in str(e), str(e)
            else:
                raise AssertionError("expected ValueError for a non-UTF-8 body")
    finally:
        urllib.request.urlopen = orig
    print("PASS test_urllib_bad_utf8_raises_clear_error")


def test_request_construction_and_parsing():
    """The provider must build a correct OpenAI request and parse content + usage + cost."""
    captured = {}

    canned = {
        "choices": [{"message": {"role": "assistant", "content": '{"files": {}, "notes": "ok"}'}}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
    }

    def fake_urlopen(req, timeout=None):
        # req is a urllib.request.Request; capture URL, headers, and body.
        captured["url"] = req.full_url
        captured["method"] = req.get_method()
        captured["timeout"] = timeout
        captured["headers"] = {k.lower(): v for k, v in req.header_items()}
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return _FakeHTTPResponse(canned)

    # Force the urllib path even if `requests` is installed, by patching both possibilities.
    orig_urlopen = urllib.request.urlopen
    urllib.request.urlopen = fake_urlopen

    # If requests is importable, patch its post so the provider doesn't actually use it.
    requests_mod = None
    orig_post = None
    try:
        import requests as requests_mod  # type: ignore

        orig_post = requests_mod.post

        class _FakeRequestsResp:
            def __init__(self, payload):
                self._p = payload

            def raise_for_status(self):
                return None

            def json(self):
                return self._p

        def fake_post(url, data=None, headers=None, timeout=None):
            captured["url"] = url
            captured["method"] = "POST"
            captured["timeout"] = timeout
            captured["headers"] = {k.lower(): v for k, v in (headers or {}).items()}
            captured["body"] = json.loads(data.decode("utf-8"))
            return _FakeRequestsResp(canned)

        requests_mod.post = fake_post
    except ImportError:
        pass

    try:
        prov = OpenAICompatibleProvider(
            model="qwen2.5-coder-7b",
            base_url="http://localhost:8000/v1/",  # trailing slash should be normalized
            api_key="sk-test",
            max_tokens=256,
            temperature=0.0,
            price_in=0.1,
            price_out=0.2,
        )
        resp = prov.complete("SYS", "USER")
    finally:
        urllib.request.urlopen = orig_urlopen
        if requests_mod is not None and orig_post is not None:
            requests_mod.post = orig_post

    # URL: trailing slash on base_url must not double up.
    assert captured["url"] == "http://localhost:8000/v1/chat/completions", captured["url"]
    assert captured["method"] == "POST"
    assert captured["timeout"] == 120
    assert captured["headers"].get("authorization") == "Bearer sk-test"
    assert captured["headers"].get("content-type") == "application/json"

    body = captured["body"]
    assert body["model"] == "qwen2.5-coder-7b"
    assert body["max_tokens"] == 256
    assert body["temperature"] == 0.0
    assert body["messages"] == [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "USER"},
    ], body["messages"]

    # Response parsing.
    assert resp.text == '{"files": {}, "notes": "ok"}'
    assert resp.model == "qwen2.5-coder-7b"
    assert resp.input_tokens == 1000
    assert resp.output_tokens == 500
    # cost = (1000*0.1 + 500*0.2) / 1e6 = (100 + 100)/1e6 = 0.0002
    assert abs(resp.cost_usd - 0.0002) < 1e-9, resp.cost_usd
    print("PASS test_request_construction_and_parsing")


class _Boom(Exception):
    """A transient-looking error (name contains 'connection')."""


class _ConnectionBoom(Exception):
    pass


def test_with_retries_retries_then_succeeds():
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        if calls["n"] < 3:
            raise _ConnectionBoom("temporary connection reset")
        return "ok"

    # base_delay tiny so the test is fast; deterministic sleeps.
    out = with_retries(fn, attempts=3, base_delay=0.0)
    assert out == "ok"
    assert calls["n"] == 3, calls["n"]
    print("PASS test_with_retries_retries_then_succeeds")


def test_with_retries_gives_up_then_raises():
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        raise _ConnectionBoom("still down")

    try:
        with_retries(fn, attempts=3, base_delay=0.0)
    except _ConnectionBoom:
        assert calls["n"] == 3, calls["n"]
        print("PASS test_with_retries_gives_up_then_raises")
    else:
        raise AssertionError("expected _ConnectionBoom to be re-raised after exhausting attempts")


def test_with_retries_non_transient_raises_immediately():
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        raise ValueError("bad request - do not retry")

    try:
        with_retries(fn, attempts=3, base_delay=0.0)
    except ValueError:
        assert calls["n"] == 1, calls["n"]
        print("PASS test_with_retries_non_transient_raises_immediately")
    else:
        raise AssertionError("expected ValueError to propagate without retry")


def test_with_retries_http_5xx_is_transient():
    calls = {"n": 0}

    class _HTTPErr(Exception):
        def __init__(self):
            self.status_code = 503

    def fn():
        calls["n"] += 1
        if calls["n"] < 2:
            raise _HTTPErr()
        return "recovered"

    out = with_retries(fn, attempts=3, base_delay=0.0)
    assert out == "recovered"
    assert calls["n"] == 2
    print("PASS test_with_retries_http_5xx_is_transient")


def test_malformed_response_raises_clear_error():
    """A 200 OK with empty/malformed choices must raise a clear ValueError, not IndexError."""
    prov = OpenAICompatibleProvider(model="m", base_url="http://x/v1")

    for bad in ({}, {"choices": []}, {"choices": [{"message": {}}]}):
        prov._post = lambda payload, _b=bad: _b  # type: ignore[assignment]
        try:
            prov.complete("S", "U")
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for malformed response: {bad}")
    print("PASS test_malformed_response_raises_clear_error")


def test_with_retries_rejects_zero_attempts():
    """attempts<1 must fail loudly with ValueError, not AssertionError/RuntimeError."""
    try:
        with_retries(lambda: "x", attempts=0)
    except ValueError:
        print("PASS test_with_retries_rejects_zero_attempts")
    else:
        raise AssertionError("expected ValueError for attempts=0")


def main() -> int:
    test_request_construction_and_parsing()
    test_urllib_happy_path_when_requests_absent()
    test_urllib_malformed_json_raises_clear_error()
    test_urllib_bad_utf8_raises_clear_error()
    test_with_retries_retries_then_succeeds()
    test_with_retries_gives_up_then_raises()
    test_with_retries_non_transient_raises_immediately()
    test_with_retries_http_5xx_is_transient()
    test_malformed_response_raises_clear_error()
    test_with_retries_rejects_zero_attempts()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
