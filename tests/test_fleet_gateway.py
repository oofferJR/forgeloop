"""Batch-14: the fleet gateway (forgeloop/fleet/gateway/server.py).

**No llama.cpp, no model, no GPU, no outbound network.** The upstream is a twenty-line stdlib HTTP
server bound to an ephemeral loopback port that can be told to stream on a gate, to sleep, to die
mid-response, or to report a GGUF path as its model id. Everything else in these tests is a real
socket to a real :class:`Gateway`, because the properties under test are properties of the wire and
asserting them against an in-process handler call would prove considerably less.

Five things are being defended here, and each corresponds to a specific way a local-model gateway
goes wrong in the wild:

1. **It streams.** The only assertion that distinguishes a streaming proxy from a buffering one is
   that the client holds a chunk *while the upstream has provably not finished producing the
   response*. Comparing response bodies proves nothing at all — a buffering proxy returns identical
   bytes and turns a model that speaks in 200 ms into a UI that hangs for thirty seconds. So the
   fake upstream blocks on an event after its first frame and sets a second event when it finishes,
   and the test asserts on the ordering of those two facts. Everything else about streaming
   (``Content-Type`` relayed, chunked framing, the terminator withheld on a broken stream) is
   checked on the same wire.

2. **It cannot be turned into a forward proxy.** A request body naming another URL, an absolute-form
   request line, ``CONNECT``, a path outside the allowlist: all refused, and the recording transport
   proves what was actually dialed rather than trusting that the routing code looked careful.

3. **It authenticates the way the SDKs do.** Bearer and ``x-api-key`` accepted, query strings
   refused *out loud*, one identical 401 body for every reason a key can fail, and the envelope
   shaped so the SDK on the other end renders "invalid api key" instead of a JSON parse error.

4. **Revocation is live.** The point of putting a gateway in front of a server that already has
   ``--api-key`` is that llama-server reads its keys once at startup. A revoked key must stop
   working on the very next request, with no restart — asserted directly.

5. **A failure is an answer.** Upstream down is a 502, upstream silent is a 504, over capacity is a
   503, a client that vanishes mid-stream leaves no upstream connection open and prints no
   traceback. The failure this gateway must never produce is a hang, so every failure path is
   asserted to produce a status code quickly.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import socket
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple

import pytest

from forgeloop.fleet.gateway import server as G
from forgeloop.fleet.gateway.server import Gateway, GatewayError, UpstreamResponse

#: Nothing in this suite may take longer than this. A gateway test that hangs is a gateway test that
#: is testing the exact defect it exists to catch, so every socket gets a deadline.
TIMEOUT_S = 10.0


# =============================================================================================
# The fake upstream
# =============================================================================================
@dataclass
class UpstreamConfig:
    """Knobs for the fake llama-server, all inert by default."""

    #: Blocks the streaming handler after its FIRST frame until the test releases it. This is what
    #: makes "the client had bytes before the upstream finished" an observable fact.
    gate: Optional[threading.Event] = None
    #: Set by the handler when it has finished writing a response body.
    finished: threading.Event = field(default_factory=threading.Event)
    #: Seconds to sleep before answering at all — the wedged-server case, for the 504.
    delay_s: float = 0.0
    #: Close the connection mid-body instead of terminating it properly.
    die_midstream: bool = False
    #: How many SSE frames a streaming response emits in total.
    stream_chunks: int = 6
    #: Padding bytes per frame. Used only by the disconnect test, where the point is to push more
    #: data at a departed client than any socket send buffer can absorb, so the write provably fails
    #: rather than disappearing into the kernel and leaving the relay none the wiser.
    pad_bytes: int = 0
    #: What ``GET /v1/models`` reports. A real llama-server reports the path it was given.
    model_ids: Tuple[str, ...] = (r"C:\Users\someone\.forgeloop\fleet\models\Qwen3-4B-Q4_K_M.gguf",)
    #: Status to answer everything with, for the "upstream refuses" paths.
    status: int = 200

    requests: List[Dict[str, Any]] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def record(self, method: str, path: str, headers: Dict[str, str], body: bytes) -> None:
        with self.lock:
            self.requests.append({"method": method, "path": path, "headers": headers, "body": body})

    @property
    def count(self) -> int:
        with self.lock:
            return len(self.requests)

    def last(self) -> Dict[str, Any]:
        with self.lock:
            return dict(self.requests[-1])


class _FakeUpstreamHandler(BaseHTTPRequestHandler):
    """Enough of llama-server's OpenAI surface to exercise every path the gateway has."""

    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:  # silence: stderr is asserted on
        return

    @property
    def cfg(self) -> UpstreamConfig:
        return self.server.cfg  # type: ignore[attr-defined]

    def _body(self) -> bytes:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        return self.rfile.read(length) if length > 0 else b""

    def do_GET(self) -> None:
        self._serve("GET")

    def do_POST(self) -> None:
        self._serve("POST")

    def _serve(self, method: str) -> None:
        cfg = self.cfg
        body = self._body()
        cfg.record(method, self.path, {k.lower(): v for k, v in self.headers.items()}, body)
        cfg.finished.clear()
        if cfg.delay_s:
            time.sleep(cfg.delay_s)
        try:
            if cfg.status != 200:
                self._json(cfg.status, {"error": {"message": "upstream says no"}})
            elif self.path == "/v1/models":
                self._json(200, {"object": "list", "data": [
                    {"id": mid, "object": "model", "created": 1} for mid in cfg.model_ids
                ]})
            elif self.path in ("/v1/chat/completions", "/v1/completions", "/v1/embeddings"):
                if self._wants_stream(body):
                    self._stream()
                else:
                    self._json(200, {
                        "id": "cmpl-fake", "object": "chat.completion", "model": "fake",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"},
                                     "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
                    })
            else:
                self._json(404, {"error": {"message": "no such upstream route"}})
        finally:
            cfg.finished.set()

    @staticmethod
    def _wants_stream(body: bytes) -> bool:
        try:
            return bool(json.loads(body.decode("utf-8")).get("stream"))
        except Exception:
            return False

    def _json(self, status: int, payload: Dict[str, Any]) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
        self.wfile.flush()

    def _stream(self) -> None:
        """Chunked SSE, exactly the way llama.cpp's httplib emits it, with a gate after frame one."""
        cfg = self.cfg
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def emit(payload: bytes) -> None:
            frame = b"data: " + payload + b"\n\n"
            self.wfile.write(b"%x\r\n" % len(frame) + frame + b"\r\n")
            self.wfile.flush()

        def delta(index: int) -> bytes:
            payload = {
                "id": "cmpl-fake", "object": "chat.completion.chunk", "model": "fake",
                "choices": [{"index": 0, "delta": {"content": f"tok{index} "}}],
            }
            if cfg.pad_bytes:
                payload["pad"] = "x" * cfg.pad_bytes
            return json.dumps(payload).encode("utf-8")

        emit(delta(0))
        if cfg.gate is not None:
            cfg.gate.wait(timeout=TIMEOUT_S)
        if cfg.die_midstream:
            self.close_connection = True
            try:
                self.connection.close()
            except OSError:
                pass
            return
        for index in range(1, max(1, cfg.stream_chunks)):
            emit(delta(index))
        emit(b"[DONE]")
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    """``socketserver`` prints a traceback per connection error; the disconnect test reads stderr.

    The fake upstream WILL take a broken pipe every time the gateway hangs up on it, which is the
    correct behaviour under test. Its noise must not be mistaken for the gateway's."""

    def handle_error(self, request: Any, client_address: Any) -> None:
        return


class FakeUpstream:
    """A real HTTP server on a real ephemeral loopback port. Started and stopped by a fixture."""

    def __init__(self) -> None:
        self.cfg = UpstreamConfig()
        self._httpd = _QuietThreadingHTTPServer(("127.0.0.1", 0), _FakeUpstreamHandler)
        self._httpd.daemon_threads = True
        self._httpd.cfg = self.cfg  # type: ignore[attr-defined]
        self.port = int(self._httpd.server_address[1])
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever,
                                        kwargs={"poll_interval": 0.02}, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        try:
            self._httpd.shutdown()
        finally:
            self._httpd.server_close()


# =============================================================================================
# The fake keystore
# =============================================================================================
@dataclass
class FakeKeyRecord:
    key_id: str
    name: str = ""


class FakeKeyStore:
    """A keystore with the shape the gateway asks for and the discipline the real one must have.

    It stores SHA-256 hashes, never plaintext, and compares with :func:`hmac.compare_digest` — not
    because these tests could detect the difference, but because a test double that models the
    insecure version of a contract is how the insecure version gets copied into production."""

    def __init__(self) -> None:
        self._hashes: Dict[str, FakeKeyRecord] = {}

    @staticmethod
    def _digest(key: str) -> str:
        return hashlib.sha256(key.encode("utf-8")).hexdigest()

    def issue(self, key_id: str = "") -> str:
        key = "fl-" + secrets.token_urlsafe(32)
        self._hashes[self._digest(key)] = FakeKeyRecord(key_id=key_id or f"k{len(self._hashes)+1}")
        return key

    def revoke(self, key: str) -> None:
        self._hashes.pop(self._digest(key), None)

    def verify(self, presented: str) -> Optional[FakeKeyRecord]:
        wanted = self._digest(presented)
        for stored, record in self._hashes.items():
            if hmac.compare_digest(stored, wanted):
                return record
        return None

    def active_count(self) -> int:
        return len(self._hashes)


# =============================================================================================
# A recording transport — the proof of what was actually dialed
# =============================================================================================
class _BytesBody:
    """The minimum an :class:`UpstreamResponse` needs: ``read1`` and ``close``."""

    def __init__(self, payload: bytes) -> None:
        self._buf = bytes(payload)

    def read1(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = len(self._buf)
        out, self._buf = self._buf[:size], self._buf[size:]
        return out

    def close(self) -> None:
        self._buf = b""


class RecordingTransport:
    """An :class:`~forgeloop.fleet.gateway.server.Upstream` that answers canned bytes and remembers.

    The whole point is the ``calls`` list: it makes "no URL from the request reached the outbound
    call" a thing a test can look at directly rather than infer."""

    def __init__(self, payload: bytes = b'{"ok":true}', status: int = 200) -> None:
        self.payload = payload
        self.status = status
        self.calls: List[Dict[str, Any]] = []

    def open(self, method: str, path: str, *, body: Optional[bytes] = None,
             headers: Optional[Dict[str, str]] = None, connect_timeout_s: float = 0.0,
             read_timeout_s: float = 0.0) -> UpstreamResponse:
        self.calls.append({"method": method, "path": path, "body": body,
                           "headers": dict(headers or {})})
        return UpstreamResponse(
            status=self.status, reason="OK",
            headers=(("content-type", "application/json"),
                     ("content-length", str(len(self.payload)))),
            _raw=_BytesBody(self.payload),
        )


# =============================================================================================
# A raw HTTP client — needed because http.client buffers where these tests must not
# =============================================================================================
class Raw:
    """A socket and a deadline. ``http.client.read`` would hide exactly what is under test."""

    def __init__(self, host: str, port: int, timeout: float = TIMEOUT_S) -> None:
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.settimeout(timeout)
        self.buf = b""

    def send(self, method: str, path: str, *, headers: Optional[Dict[str, str]] = None,
             body: bytes = b"", raw_line: str = "") -> None:
        line = raw_line or f"{method} {path} HTTP/1.1"
        head = [line, "Host: 127.0.0.1", "Connection: close"]
        for name, value in (headers or {}).items():
            head.append(f"{name}: {value}")
        if body:
            head.append(f"Content-Length: {len(body)}")
        self.sock.sendall(("\r\n".join(head) + "\r\n\r\n").encode("utf-8") + body)

    def read_until(self, marker: bytes, timeout: float = TIMEOUT_S) -> bytes:
        deadline = time.monotonic() + timeout
        while marker not in self.buf:
            if time.monotonic() > deadline:
                raise AssertionError(f"never saw {marker!r}; have {self.buf[:400]!r}")
            self.sock.settimeout(max(0.05, deadline - time.monotonic()))
            try:
                piece = self.sock.recv(65536)
            except socket.timeout:
                continue
            if not piece:
                raise AssertionError(f"connection closed before {marker!r}; have {self.buf[:400]!r}")
            self.buf += piece
        return self.buf

    def read_all(self, timeout: float = TIMEOUT_S) -> bytes:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.sock.settimeout(max(0.05, deadline - time.monotonic()))
            try:
                piece = self.sock.recv(65536)
            except socket.timeout:
                break
            if not piece:
                break
            self.buf += piece
        return self.buf

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass

    def __enter__(self) -> "Raw":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def http_request(gw: Gateway, method: str, path: str, *, key: str = "", header: str = "bearer",
                 body: Optional[Dict[str, Any]] = None, content_type: str = "application/json",
                 extra: Optional[Dict[str, str]] = None) -> Tuple[int, Dict[str, str], bytes]:
    """One request/response against a running gateway. Returns ``(status, headers, body)``."""
    headers: Dict[str, str] = {}
    if content_type:
        headers["Content-Type"] = content_type
    if key:
        if header == "bearer":
            headers["Authorization"] = f"Bearer {key}"
        elif header == "bearer-lower":
            headers["Authorization"] = f"bearer {key}"
        elif header == "x-api-key":
            headers["x-api-key"] = key
        elif header == "naked":
            headers["Authorization"] = key
    headers.update(extra or {})
    payload = json.dumps(body).encode("utf-8") if body is not None else b""
    with Raw("127.0.0.1", gw.port) as raw:
        raw.send(method, path, headers=headers, body=payload)
        blob = raw.read_all()
    head, _, rest = blob.partition(b"\r\n\r\n")
    lines = head.decode("latin-1").split("\r\n")
    status = int(lines[0].split(" ")[1])
    parsed: Dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            name, _, value = line.partition(":")
            parsed[name.strip().lower()] = value.strip()
    if parsed.get("transfer-encoding", "").lower() == "chunked":
        rest = _dechunk(rest)
    return status, parsed, rest


def _dechunk(raw: bytes) -> bytes:
    out = bytearray()
    while raw:
        head, _, raw = raw.partition(b"\r\n")
        try:
            size = int(head.split(b";")[0], 16)
        except ValueError:
            break
        if size == 0:
            break
        out += raw[:size]
        raw = raw[size + 2:]
    return bytes(out)


# =============================================================================================
# Fixtures
# =============================================================================================
@pytest.fixture()
def upstream() -> FakeUpstream:
    server = FakeUpstream()
    try:
        yield server
    finally:
        server.stop()


@pytest.fixture()
def store() -> FakeKeyStore:
    return FakeKeyStore()


@pytest.fixture()
def key(store: FakeKeyStore) -> str:
    return store.issue("primary")


@pytest.fixture()
def gateway(upstream: FakeUpstream, store: FakeKeyStore, key: str):
    """A started, authenticated, loopback gateway in front of the fake upstream."""
    gw = Gateway(upstream.base_url, store, port=0, connect_timeout_s=2.0, read_timeout_s=5.0)
    gw.start()
    try:
        yield gw
    finally:
        gw.stop(grace_s=1.0)


def free_port() -> int:
    """A port nothing is listening on — for the 'upstream is dead' case."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


CHAT = "/v1/chat/completions"
ASK = {"model": "fleet", "messages": [{"role": "user", "content": "hi"}]}


# =============================================================================================
# Authentication
# =============================================================================================
@pytest.mark.parametrize("header", ["bearer", "bearer-lower", "x-api-key"])
def test_a_valid_key_is_accepted_in_every_header_form_a_real_sdk_sends(gateway, key, header):
    """Bearer for the OpenAI clients, ``x-api-key`` for the Anthropic SDK, and case-insensitively.

    ``x-api-key`` is not a nicety: the Anthropic SDK sends that header and no other, so refusing it
    would make "a Claude-SDK tool works against a local Qwen without modification" false in the one
    place that claim is ever tested."""
    status, _, body = http_request(gateway, "POST", CHAT, key=key, header=header, body=ASK)
    assert status == 200, body
    assert json.loads(body)["choices"][0]["message"]["content"] == "hi"


def test_no_key_is_rejected_with_the_envelope_the_openai_sdk_parses(gateway):
    """A 401 the client can render. The shape matters as much as the status.

    An SDK reads ``response.json()["error"]["message"]``. A proxy that answers with an HTML error
    page, or with a bare string, turns "your key is wrong" into ``JSONDecodeError`` and sends the
    user off to debug their HTTP library."""
    status, headers, body = http_request(gateway, "POST", CHAT, body=ASK)
    assert status == 401
    assert headers["content-type"] == "application/json"
    assert "bearer" in headers.get("www-authenticate", "").lower()
    payload = json.loads(body)
    assert set(payload["error"]) == {"message", "type", "param", "code"}
    assert payload["error"]["code"] == "invalid_api_key"
    assert payload["error"]["type"] == "invalid_request_error"
    assert "invalid api key" in payload["error"]["message"]


def test_a_bare_authorization_header_without_a_scheme_is_not_a_credential(gateway, key):
    """``Authorization: <key>`` is ambiguous with Basic and Digest; guessing at it is not parsing."""
    status, _, _ = http_request(gateway, "POST", CHAT, key=key, header="naked", body=ASK)
    assert status == 401


def test_a_failed_key_never_reveals_whether_it_exists(gateway, store):
    """Unknown, revoked and malformed must be byte-identical answers.

    Anything else is an oracle. "No such key" versus "that key was revoked" tells somebody working
    through a list of leaked strings which one of them used to be real, which is precisely the
    information a leak-response is trying to deny them."""
    doomed = store.issue("doomed")
    store.revoke(doomed)
    bodies = []
    for candidate in (doomed, "fl-" + secrets.token_urlsafe(32), "not-a-key-at-all", ""):
        status, _, body = http_request(gateway, "POST", CHAT, key=candidate or "x", body=ASK)
        assert status == 401
        bodies.append(body)
    assert len(set(bodies)) == 1, "the 401 body differs depending on why the key failed"


def test_a_key_in_the_query_string_is_refused_and_the_401_says_why(gateway, key):
    """Refusing is the right call; refusing silently is not.

    Query strings are written into server logs, browser history and every proxy in between, so a
    gateway that accepts one has quietly published the credential. But a user whose client puts the
    key there sees a 401 while looking straight at a key they believe they sent, so the body names
    the problem and the fix. The key itself is never read, compared or logged — only its presence."""
    status, _, body = http_request(gateway, "POST", f"{CHAT}?api_key={key}", body=ASK)
    assert status == 401
    message = json.loads(body)["error"]["message"]
    assert "query string" in message
    assert key not in message


def test_the_messages_endpoint_rejects_with_the_anthropic_envelope(gateway):
    """The Anthropic SDK reads ``body["error"]["type"]`` and expects ``type: "error"`` at the top.

    Handing it the OpenAI shape on its own endpoint would be the same failure as handing an OpenAI
    client HTML: a parse error where an authentication error belongs."""
    status, _, body = http_request(gateway, "POST", "/v1/messages", body={"messages": []})
    assert status == 401
    payload = json.loads(body)
    assert payload["type"] == "error"
    assert payload["error"]["type"] == "authentication_error"
    assert "invalid api key" in payload["error"]["message"]


def test_revoking_a_key_takes_effect_on_the_next_request_with_no_restart(gateway, store, key):
    """The first of the three reasons this module exists, asserted directly.

    llama-server reads its key file once at startup, so revocation there means restarting the
    process and reloading the weights. Here it means the next call to ``store.verify`` returns
    ``None`` — same process, same port, same loaded model, no other client interrupted."""
    assert http_request(gateway, "POST", CHAT, key=key, body=ASK)[0] == 200
    store.revoke(key)
    status, _, body = http_request(gateway, "POST", CHAT, key=key, body=ASK)
    assert status == 401
    assert json.loads(body)["error"]["code"] == "invalid_api_key"
    # And a freshly issued key works immediately, again with no restart.
    assert http_request(gateway, "POST", CHAT, key=store.issue("second"), body=ASK)[0] == 200


def test_a_keystore_that_raises_denies_rather_than_500s(upstream, key):
    """A broken keystore must fail closed. A 500 here would be a request served without a decision."""
    class Exploding:
        def verify(self, presented: str) -> Any:
            raise RuntimeError("keystore is on fire")

    with Gateway(upstream.base_url, Exploding(), port=0) as gw:
        status, _, body = http_request(gw, "POST", CHAT, key=key, body=ASK)
    assert status == 401
    assert "fire" not in body.decode("utf-8")


# =============================================================================================
# /health
# =============================================================================================
def test_health_needs_no_key_has_no_body_and_does_not_touch_the_upstream(gateway, upstream):
    """Unauthenticated on purpose, body-less on purpose, and local on purpose.

    A health probe that needs a credential is one nobody wires up, and the tools that poll it —
    supervisors, container probes, a shell loop — hold no key. It is safe to leave open because it
    answers a question the caller already knows: they just completed a TCP connection to this port.
    It carries no body, so it names no model, no key count and no upstream.

    It also makes no upstream request, asserted here by counting: an unauthenticated endpoint that
    reached through to the model server would be a free lever on it for anyone who can reach the
    port. The honest cost is that a green /health with a dead model is reachable, which is what
    ``GET /v1/models`` is for."""
    before = upstream.cfg.count
    status, headers, body = http_request(gateway, "GET", "/health", content_type="")
    assert status == 200
    assert headers.get("content-length") == "0"
    assert body == b""
    assert upstream.cfg.count == before


def test_health_answers_head_too(gateway):
    """Probes use HEAD. A body-less endpoint may as well support the body-less method."""
    assert http_request(gateway, "HEAD", "/health", content_type="")[0] == 200


def test_health_still_refuses_a_browser_origin(gateway):
    """Unauthenticated does not mean unguarded: the cross-origin rule applies to every route."""
    status, _, _ = http_request(gateway, "GET", "/health", content_type="",
                                extra={"Origin": "https://evil.example"})
    assert status == 403


# =============================================================================================
# It is not a forward proxy
# =============================================================================================
def test_an_absolute_form_request_line_is_never_proxied(gateway, upstream):
    """``POST http://elsewhere/v1/chat/completions HTTP/1.1`` is a literal forward-proxy request.

    ``http.server`` hands the whole URL to the handler in ``self.path``, so a router that treats
    ``self.path`` as a path is one string away from following it. It is rejected before routing, and
    the upstream counter proves nothing was dialed on its behalf."""
    before = upstream.cfg.count
    body = json.dumps(ASK).encode("utf-8")
    with Raw("127.0.0.1", gateway.port) as raw:
        raw.send("", "", raw_line="POST http://example.com/v1/chat/completions HTTP/1.1",
                 headers={"Content-Type": "application/json"}, body=body)
        blob = raw.read_all()
    assert b" 404 " in blob.split(b"\r\n")[0]
    assert upstream.cfg.count == before


def test_connect_is_refused_by_name(gateway, upstream):
    """CONNECT is the verb that asks a proxy to tunnel anywhere. This one does not tunnel."""
    before = upstream.cfg.count
    with Raw("127.0.0.1", gateway.port) as raw:
        raw.send("", "", raw_line="CONNECT example.com:443 HTTP/1.1")
        blob = raw.read_all()
    assert b" 405 " in blob.split(b"\r\n")[0]
    assert upstream.cfg.count == before


def test_a_request_body_naming_another_url_changes_nothing(upstream, store, key):
    """The body is opaque bytes, and the recording transport proves where the request actually went.

    Every field a hopeful attacker would try — ``base_url``, ``api_base``, ``url``, ``host`` — is
    forwarded verbatim to the fixed upstream as part of a body this gateway never parses. The
    destination came from the router's literal, not from anything the client sent."""
    transport = RecordingTransport()
    hostile = dict(ASK, base_url="http://evil.example", api_base="http://evil.example",
                   url="http://evil.example/v1", host="evil.example")
    with Gateway(upstream.base_url, store, port=0, transport=transport) as gw:
        status, _, _ = http_request(gw, "POST", CHAT, key=key, body=hostile)
    assert status == 200
    assert len(transport.calls) == 1
    call = transport.calls[0]
    assert call["path"] == "/v1/chat/completions"
    assert json.loads(call["body"]) == hostile, "the body must cross unchanged"
    assert "evil.example" not in repr(call["headers"])


def test_the_transport_refuses_a_path_outside_the_allowlist(upstream):
    """The last line of defence, and the reason 'is this an open proxy' is a frozenset question."""
    transport = G.HttpUpstream(upstream.base_url)
    with pytest.raises(GatewayError) as excinfo:
        transport.open("GET", "/etc/passwd")
    assert "refusing to proxy" in str(excinfo.value)
    with pytest.raises(GatewayError):
        transport.open("GET", "http://evil.example/v1/models")


@pytest.mark.parametrize("bad", [
    "http://10.0.0.5:8080", "http://example.com", "http://0.0.0.0:11455",
    "http://user:pw@127.0.0.1:11455", "ftp://127.0.0.1:11455", "http://127.0.0.1:11455?x=1",
])
def test_the_upstream_must_be_loopback_and_clean(bad, store):
    """Validated once, at construction, so no request can ever be the thing that decides it."""
    with pytest.raises(GatewayError):
        Gateway(bad, store)


def test_both_spellings_of_the_upstream_base_url_are_accepted(store):
    """``Session.base_url`` and ``Session.openai_base_url`` are both in circulation.

    Getting it wrong produces a request to ``/v1/v1/chat/completions``, whose 404 is
    indistinguishable from a dead server — the same trap :mod:`forgeloop.fleet.session` documents."""
    root = Gateway("http://127.0.0.1:11455", store)
    versioned = Gateway("http://127.0.0.1:11455/v1", store)
    assert root.upstream_base_url == versioned.upstream_base_url == "http://127.0.0.1:11455"


# =============================================================================================
# What crosses to the upstream
# =============================================================================================
def test_the_clients_credential_is_never_forwarded_upstream(gateway, upstream, key):
    """The client's key is consumed here and stops here.

    Forwarding it would hand the model server a credential it has no use for and cannot protect, and
    would mean a compromised upstream learns who is calling. The upstream gets the gateway's own key
    or nothing."""
    http_request(gateway, "POST", CHAT, key=key, body=ASK)
    headers = upstream.cfg.last()["headers"]
    assert "authorization" not in headers
    assert "x-api-key" not in headers
    assert key not in json.dumps(headers)


def test_the_gateways_own_upstream_key_is_sent_as_defence_in_depth(upstream, store, key):
    """llama-server can be launched with ``--api-key-file``; this is the key that satisfies it.

    A 0600 file rather than ``--api-key K`` on a command line, which every other process on the
    machine can read out of the process table."""
    with Gateway(upstream.base_url, store, port=0, upstream_api_key="fl-upstream-secret") as gw:
        assert http_request(gw, "POST", CHAT, key=key, body=ASK)[0] == 200
    assert upstream.cfg.last()["headers"]["authorization"] == "Bearer fl-upstream-secret"


def test_accept_encoding_is_forced_to_identity(gateway, upstream, key):
    """A compressor is a buffer wearing a disguise, and it would silently kill streaming."""
    http_request(gateway, "POST", CHAT, key=key, body=ASK,
                 extra={"Accept-Encoding": "gzip, deflate, br"})
    assert upstream.cfg.last()["headers"]["accept-encoding"] == "identity"


def test_a_cookie_is_not_forwarded(gateway, upstream, key):
    """The forward list is an allowlist; nothing gets across by being unremarkable."""
    http_request(gateway, "POST", CHAT, key=key, body=ASK,
                 extra={"Cookie": "session=abc123", "X-Forwarded-Host": "evil.example"})
    headers = upstream.cfg.last()["headers"]
    assert "cookie" not in headers
    assert "x-forwarded-host" not in headers


# =============================================================================================
# Streaming — the assertion the whole module is built around
# =============================================================================================
def _stream_request(gw: Gateway, key: str, path: str = CHAT, **extra: Any) -> Raw:
    """Open a streaming request and return the raw socket, headers already on the wire."""
    body = json.dumps(dict(ASK, stream=True, **extra)).encode("utf-8")
    raw = Raw("127.0.0.1", gw.port)
    raw.send("POST", path, headers={"Content-Type": "application/json",
                                    "Authorization": f"Bearer {key}"}, body=body)
    return raw


def _parse_headers(blob: bytes) -> Dict[str, str]:
    head = blob.split(b"\r\n\r\n", 1)[0].decode("latin-1")
    out: Dict[str, str] = {}
    for line in head.split("\r\n")[1:]:
        if ":" in line:
            name, _, value = line.partition(":")
            out[name.strip().lower()] = value.strip()
    return out


def test_streaming_reaches_the_client_before_the_upstream_has_finished(gateway, upstream, key):
    """The one assertion that separates a streaming proxy from a buffering one.

    The fake upstream emits its first SSE frame and then blocks on a gate; it sets ``finished`` only
    when it has written the last byte of the response. So the client holding ``tok0`` while
    ``finished`` is still clear is direct evidence that no buffer sits in the middle. Compare bodies
    instead and a proxy that collects the entire response and re-emits it passes every time, while
    the user watches a blank window for as long as the model takes to think.

    The rest of the wire contract is checked here too, because it is all part of the same promise:
    the upstream's ``text/event-stream`` is relayed rather than replaced, framing is this hop's own
    chunked encoding, and the terminating zero-length chunk arrives at the end of a clean stream."""
    gate = threading.Event()
    upstream.cfg.gate = gate
    upstream.cfg.finished.clear()

    with _stream_request(gateway, key) as raw:
        headers = _parse_headers(raw.read_until(b"\r\n\r\n"))
        assert headers["content-type"] == "text/event-stream"
        assert headers.get("transfer-encoding", "").lower() == "chunked"
        assert headers.get("cache-control") == "no-cache"

        raw.read_until(b"tok0")
        assert not upstream.cfg.finished.is_set(), (
            "the client received a token only after the upstream had finished — this gateway is "
            "buffering the response instead of relaying it"
        )

        gate.set()
        blob = raw.read_all()

    assert upstream.cfg.finished.is_set()
    assert b"tok5" in blob, "the rest of the stream must arrive too"
    assert blob.rstrip().endswith(b"0"), "a clean stream ends with the zero-length chunk"


def test_every_upstream_frame_arrives_as_its_own_chunk(gateway, upstream, key):
    """Chunk-by-chunk, not one big chunk at the end.

    A relay could stream and still coalesce, which for SSE would mean a client's parser sees several
    events at once and renders them in a lump. Counting chunk headers on the wire is what shows each
    upstream frame was forwarded as it arrived."""
    upstream.cfg.gate = None
    upstream.cfg.stream_chunks = 5
    with _stream_request(gateway, key) as raw:
        blob = raw.read_all()
    body = blob.split(b"\r\n\r\n", 1)[1]
    frames = [line for line in body.split(b"\r\n") if line.startswith(b"data: ")]
    assert len(frames) >= 5, f"expected one chunk per upstream frame, saw {len(frames)}"


def test_a_client_that_vanishes_midstream_leaks_no_upstream_connection(gateway, upstream, key,
                                                                       capsys):
    """Closing a chat window is the most ordinary event in this module's life.

    Two things must hold. The upstream connection must be closed — ``upstream_open`` is a gauge, and
    it returning to zero is the observable form of "nothing was leaked"; a proxy that leaks a socket
    per abandoned stream runs out of descriptors during the incident that caused the abandonment.
    And nothing may print a traceback: ``socketserver``'s default prints one per occurrence, which is
    how a log becomes noise people learn to ignore.

    The frames are padded past any socket send buffer so the write to the departed client provably
    fails rather than vanishing into the kernel."""
    gate = threading.Event()
    upstream.cfg.gate = gate
    upstream.cfg.stream_chunks = 40
    upstream.cfg.pad_bytes = 65536

    raw = _stream_request(gateway, key)
    raw.read_until(b"tok0")
    raw.close()
    gate.set()

    deadline = time.monotonic() + TIMEOUT_S
    while time.monotonic() < deadline:
        stats = gateway.stats()
        if stats.upstream_open == 0 and stats.streams_aborted >= 1:
            break
        time.sleep(0.02)
    stats = gateway.stats()
    assert stats.upstream_open == 0, "the upstream connection outlived the client"
    assert stats.streams_aborted >= 1
    assert "Traceback" not in capsys.readouterr().err

    # And the gateway is still serving everyone else.
    assert http_request(gateway, "POST", CHAT, key=key, body=ASK)[0] == 200


def test_an_upstream_that_dies_midstream_does_not_fake_a_clean_ending(gateway, upstream, key):
    """The status line is already sent and cannot be taken back, so the framing carries the truth.

    Withholding the chunked terminator makes the client's HTTP library raise on a truncated body.
    Writing ``0\\r\\n\\r\\n`` would tell it the answer completed — and a silently truncated answer is
    worse than an error, because nobody notices it."""
    gate = threading.Event()
    upstream.cfg.gate = gate
    upstream.cfg.die_midstream = True

    with _stream_request(gateway, key) as raw:
        raw.read_until(b"tok0")
        gate.set()
        blob = raw.read_all()
    body = blob.split(b"\r\n\r\n", 1)[1]
    assert b"tok0" in body
    assert not body.endswith(b"0\r\n\r\n"), "a broken stream must not be terminated as if it were fine"
    assert gateway.stats().streams_aborted >= 1


# =============================================================================================
# Failure is an answer
# =============================================================================================
def test_an_upstream_that_is_not_running_is_a_502(store, key):
    """The model server crashed or was never started. The client must learn that immediately.

    Deliberately a 502 even though the failure on this platform is a *timeout*: connecting to a
    closed loopback port on Windows does not produce ECONNREFUSED, it drops the SYN and times out a
    couple of seconds later. Classifying that as 504 would tell a user whose llama-server is not
    running that their model is slow — sending them to look at the wrong thing entirely. So the
    gateway splits on phase rather than on exception type: anything that goes wrong before the
    connection is established is "cannot reach", anything after it is "would not answer"."""
    dead = f"http://127.0.0.1:{free_port()}"
    with Gateway(dead, store, port=0, connect_timeout_s=1.0) as gw:
        started = time.monotonic()
        status, headers, body = http_request(gw, "POST", CHAT, key=key, body=ASK)
    assert status == 502
    assert time.monotonic() - started < 5.0, "a dead upstream must fail fast, not hang"
    payload = json.loads(body)
    assert payload["error"]["code"] == "upstream_unavailable"
    assert payload["error"]["type"] == "api_error"


def test_an_upstream_that_goes_quiet_is_a_504(upstream, store, key):
    """Connected but silent is a different fault from not listening, and needs a different fix.

    502 says "start your model server". 504 says "yours is wedged or still loading". Collapsing them
    into one status makes the user guess."""
    upstream.cfg.delay_s = 0.8
    with Gateway(upstream.base_url, store, port=0, connect_timeout_s=2.0,
                 read_timeout_s=0.15) as gw:
        started = time.monotonic()
        status, _, body = http_request(gw, "POST", CHAT, key=key, body=ASK)
    assert status == 504
    assert time.monotonic() - started < 2.0
    assert json.loads(body)["error"]["code"] == "upstream_timeout"


def test_an_upstream_error_status_is_relayed_rather_than_swallowed(upstream, store, key):
    """llama-server's own error body is already the right shape; replacing it would lose detail."""
    upstream.cfg.status = 400
    with Gateway(upstream.base_url, store, port=0) as gw:
        status, _, body = http_request(gw, "POST", CHAT, key=key, body=ASK)
    assert status == 400
    assert b"upstream says no" in body


def test_at_the_worker_bound_the_answer_is_503_and_not_a_queue(upstream, store, key):
    """A request queued behind a sixty-second generation is indistinguishable from a hang.

    So the bound is enforced by refusing, immediately, with ``Retry-After`` — a client that is told
    "busy" can back off, and a client that is hung cannot."""
    gate = threading.Event()
    upstream.cfg.gate = gate
    with Gateway(upstream.base_url, store, port=0, max_workers=1, overflow_wait_s=0.05) as gw:
        held = _stream_request(gw, key)
        try:
            held.read_until(b"tok0")
            status, headers, body = http_request(gw, "GET", "/health", content_type="")
            assert status == 503
            assert headers.get("retry-after") == "1"
            assert json.loads(body)["error"]["code"] == "gateway_busy"
            assert gw.stats().refused_over_capacity >= 1
        finally:
            gate.set()
            held.close()


def test_concurrent_clients_are_all_served(gateway, key):
    """Editor plugins open several connections at once; so does every agent framework."""
    results: List[int] = []
    lock = threading.Lock()

    def call() -> None:
        status, _, _ = http_request(gateway, "POST", CHAT, key=key, body=ASK)
        with lock:
            results.append(status)

    threads = [threading.Thread(target=call) for _ in range(10)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=TIMEOUT_S)
    assert results == [200] * 10


# =============================================================================================
# Routing and request hygiene
# =============================================================================================
def test_an_unknown_route_is_a_404_that_names_the_real_ones_and_echoes_nothing(gateway, key):
    """An error that echoes the request is how a query-string key ends up in a response body."""
    status, _, body = http_request(gateway, "GET", "/v1/fl-secret-in-the-path/models", key=key,
                                   content_type="")
    assert status == 404
    message = json.loads(body)["error"]["message"]
    assert "/v1/chat/completions" in message
    assert "fl-secret-in-the-path" not in message


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/completions", "/v1/embeddings"])
def test_the_post_routes_refuse_other_methods(gateway, key, path):
    status, _, body = http_request(gateway, "GET", path, key=key, content_type="")
    assert status == 405
    assert json.loads(body)["error"]["code"] == "method_not_allowed"


def test_a_non_json_content_type_is_refused_with_the_fix_in_the_message(gateway, key):
    """Insisting on ``application/json`` costs nothing and buys a real defence.

    Every SDK already sends it. But it is not a CORS *simple* content type, so a browser must
    preflight a cross-origin request that uses it — and this gateway answers no preflight unless an
    origin is allowlisted. Together those mean a page the user happens to have open cannot POST to
    their local model at all, which matters because ``127.0.0.1`` is reachable from every tab."""
    status, _, body = http_request(gateway, "POST", CHAT, key=key, body=ASK,
                                   content_type="text/plain")
    assert status == 415
    assert "application/json" in json.loads(body)["error"]["message"]


def test_a_body_without_a_content_length_is_a_411(gateway, key):
    with Raw("127.0.0.1", gateway.port) as raw:
        raw.send("POST", CHAT, headers={"Content-Type": "application/json",
                                        "Authorization": f"Bearer {key}",
                                        "Transfer-Encoding": "chunked"})
        blob = raw.read_all()
    assert b" 411 " in blob.split(b"\r\n")[0]


# =============================================================================================
# Request framing — the smuggling primitives, refused rather than resolved
#
# Not protocol pedantry. Each of these was reproduced against this gateway before its check
# existed, and each is a way for the bytes ONE client sends to be framed differently by two
# parsers. That matters the moment somebody puts a reverse proxy in front for TLS, which is the
# obvious next step after `--lan`, and closing it costs one comparison.
# =============================================================================================
def _pipeline(port: int, requests: bytes, timeout: float = TIMEOUT_S) -> bytes:
    """Send raw bytes on ONE keep-alive connection and read everything that comes back.

    Deliberately not :class:`Raw`, which adds ``Connection: close``: a desync is only observable on
    a connection the gateway would otherwise reuse."""
    sock = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    try:
        sock.sendall(requests)
        deadline = time.monotonic() + timeout
        out = b""
        while time.monotonic() < deadline:
            sock.settimeout(max(0.05, deadline - time.monotonic()))
            try:
                piece = sock.recv(65536)
            except socket.timeout:
                break
            if not piece:
                break
            out += piece
        return out
    finally:
        try:
            sock.close()
        except OSError:
            pass


def _framed(port: int, line: bytes, headers: bytes, body: bytes = b"") -> bytes:
    return _pipeline(port, line + b"\r\nHost: 127.0.0.1\r\n" + headers + b"\r\n" + body)


def test_transfer_encoding_with_a_content_length_is_refused_not_desynced(gateway, key, upstream):
    """The classic CL.TE desync, and the reason the 411 message used to be a lie.

    ``Transfer-Encoding: chunked`` plus ``Content-Length: 0`` was accepted: the gateway read the
    zero bytes Content-Length promised, forwarded an EMPTY body upstream, kept the connection
    alive, and then read the chunk-framed remainder as a **second request**. Measured before the
    fix: one request in, two HTTP responses out.

    Both halves are asserted, because only the second is the vulnerability — a 411 that still left
    the body in the socket would pass a status assertion and fail a user."""
    body = json.dumps(ASK).encode("utf-8")
    before = upstream.cfg.count
    blob = _framed(
        gateway.port, b"POST " + CHAT.encode() + b" HTTP/1.1",
        f"Authorization: Bearer {key}\r\n".encode()
        + b"Content-Type: application/json\r\nTransfer-Encoding: chunked\r\nContent-Length: 0\r\n",
        b"%x\r\n" % len(body) + body + b"\r\n0\r\n\r\n",
    )
    assert b" 411 " in blob.split(b"\r\n")[0]
    assert blob.count(b"HTTP/1.1 ") == 1, "the smuggled body was parsed as a second request"
    assert upstream.cfg.count == before, "a refused request must not reach the model server"


def test_two_disagreeing_content_lengths_are_a_400(gateway, key, upstream):
    """RFC 9112 6.3: an unframeable message is refused, not guessed at.

    ``self.headers.get`` returns the FIRST value, so a peer that honours the last one frames the
    body differently from this gateway — and the difference is whatever sits between the two
    lengths. Both orderings are checked, because first-wins makes exactly one of them look
    correct."""
    body = json.dumps(ASK).encode("utf-8")
    for first, second in ((0, len(body)), (len(body), 0)):
        before = upstream.cfg.count
        blob = _framed(
            gateway.port, b"POST " + CHAT.encode() + b" HTTP/1.1",
            f"Authorization: Bearer {key}\r\n".encode()
            + b"Content-Type: application/json\r\n"
            + b"Content-Length: %d\r\nContent-Length: %d\r\n" % (first, second),
            body,
        )
        assert b" 400 " in blob.split(b"\r\n")[0], (first, second, blob[:200])
        assert blob.count(b"HTTP/1.1 ") == 1, (first, second)
        assert upstream.cfg.count == before


def test_two_agreeing_content_lengths_are_still_served(gateway, key):
    """Identical duplicates are unambiguous, so they are not what is being refused.

    Worth pinning: a check written as "more than one Content-Length header" rather than "more than
    one DISTINCT value" would reject a client that repeats a header harmlessly, and that failure
    would look like the gateway turning away valid traffic."""
    body = json.dumps(ASK).encode("utf-8")
    blob = _framed(
        gateway.port, b"POST " + CHAT.encode() + b" HTTP/1.1",
        f"Authorization: Bearer {key}\r\n".encode()
        + b"Connection: close\r\nContent-Type: application/json\r\n"
        + b"Content-Length: %d\r\nContent-Length: %d\r\n" % (len(body), len(body)),
        body,
    )
    assert b" 200 " in blob.split(b"\r\n")[0], blob[:200]


def test_health_cannot_be_used_to_smuggle_a_second_request(gateway):
    """``/health`` is the one route reached before authentication, so it is the one to smuggle on.

    It never reads a body. Without closing the connection, bytes announced by a ``Content-Length``
    on ``GET /health`` stay in the socket and the gateway's next read starts inside them. The fix
    is not to parse them — it is to refuse to reuse the connection at all."""
    smuggled = b"GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"
    blob = _framed(gateway.port, b"GET /health HTTP/1.1",
                   b"Content-Length: %d\r\n" % len(smuggled), smuggled)
    assert b" 200 " in blob.split(b"\r\n")[0]
    assert blob.count(b"HTTP/1.1 ") == 1, "the smuggled request got its own response"
    assert b"connection: close" in blob.lower()


def test_an_unread_body_on_a_served_route_closes_the_connection(gateway, key):
    """The general rule, on a route that answers 200 without reading a body: ``GET /v1/models``.

    ``_dispatch``'s ``finally`` is the choke point rather than a check per handler, so a route
    added later inherits it. This test is what makes that a property rather than an intention."""
    smuggled = b"GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"
    blob = _framed(gateway.port, b"GET /v1/models HTTP/1.1",
                   f"Authorization: Bearer {key}\r\n".encode()
                   + b"Content-Length: %d\r\n" % len(smuggled), smuggled)
    assert b" 200 " in blob.split(b"\r\n")[0]
    assert blob.count(b"HTTP/1.1 ") == 1


def test_a_keep_alive_connection_is_still_reused_for_ordinary_requests(gateway, key):
    """The counterweight: closing on an UNREAD body must not become closing on every request.

    Two pipelined, fully-framed requests on one connection must both be answered on it. Without
    this, the fix above could be "close always", which is a silent performance regression for every
    SDK that keeps a connection pool."""
    body = json.dumps(ASK).encode("utf-8")
    one = (b"POST " + CHAT.encode() + b" HTTP/1.1\r\nHost: 127.0.0.1\r\n"
           + f"Authorization: Bearer {key}\r\n".encode()
           + b"Content-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
    blob = _pipeline(gateway.port, one + one)
    assert blob.count(b"HTTP/1.1 200") == 2, blob[:400]


def test_hop_by_hop_headers_are_filtered_out_of_the_forwarded_set():
    """:data:`HOP_BY_HOP_HEADERS` is enforced, not decorative.

    It cannot fire against today's two-entry allowlist, which is exactly why it needs a test: the
    check exists for the future edit that adds ``connection`` or ``te`` to
    :data:`FORWARDED_REQUEST_HEADERS`, and a guard nobody exercises is a guard somebody deletes.
    Driven by widening the allowlist rather than by asserting on the constant, so it fails if the
    filter is removed rather than if the tuple is reordered."""
    import forgeloop.fleet.gateway.server as server_mod

    original = server_mod.FORWARDED_REQUEST_HEADERS
    try:
        server_mod.FORWARDED_REQUEST_HEADERS = ("content-type", "connection", "te",
                                                "transfer-encoding", "upgrade")
        out = server_mod.forwardable_request_headers({
            "Content-Type": "application/json", "Connection": "upgrade", "TE": "trailers",
            "Transfer-Encoding": "chunked", "Upgrade": "websocket",
        })
    finally:
        server_mod.FORWARDED_REQUEST_HEADERS = original
    assert out == {"content-type": "application/json"}


def test_an_oversized_body_is_refused_before_it_is_read(upstream, store, key):
    """The limit is a policy bound on what one client can make the gateway allocate at once."""
    with Gateway(upstream.base_url, store, port=0, max_body_bytes=512) as gw:
        status, _, body = http_request(gw, "POST", CHAT, key=key,
                                       body=dict(ASK, filler="x" * 4096))
    assert status == 413
    assert "512" in json.loads(body)["error"]["message"]


def test_there_is_no_cors_wildcard_and_a_stray_origin_is_refused(gateway, key):
    """No ``Access-Control-Allow-Origin`` is ever sent by default, and a browser origin is a 403."""
    status, headers, _ = http_request(gateway, "POST", CHAT, key=key, body=ASK)
    assert status == 200
    assert "access-control-allow-origin" not in headers

    status, _, body = http_request(gateway, "POST", CHAT, key=key, body=ASK,
                                   extra={"Origin": "https://evil.example"})
    assert status == 403
    assert json.loads(body)["error"]["code"] == "forbidden_origin"


def test_no_preflight_is_answered_by_default(gateway):
    """Without an answered preflight a browser never sends the real cross-origin request."""
    status, _, _ = http_request(gateway, "OPTIONS", CHAT, content_type="")
    assert status == 404


def test_an_allowlisted_origin_is_honoured_exactly(upstream, store, key):
    """Opt-in, never wildcard: '*' is refused at construction."""
    with Gateway(upstream.base_url, store, port=0,
                 allow_origins=["https://studio.example"]) as gw:
        status, headers, _ = http_request(gw, "POST", CHAT, key=key, body=ASK,
                                          extra={"Origin": "https://studio.example"})
        assert status == 200
        assert headers["access-control-allow-origin"] == "https://studio.example"
        assert http_request(gw, "OPTIONS", CHAT, content_type="",
                            extra={"Origin": "https://studio.example"})[0] == 204
    with pytest.raises(GatewayError):
        Gateway(upstream.base_url, store, allow_origins=["*"])


def test_the_server_header_does_not_announce_the_python_version(gateway):
    """Free reconnaissance in exchange for nothing. ``http.server``'s default gives both versions."""
    _, headers, _ = http_request(gateway, "GET", "/health", content_type="")
    assert headers["server"] == G.SERVER_TOKEN
    assert "Python" not in headers["server"]


# =============================================================================================
# /v1/models — what is actually loaded
# =============================================================================================
def test_models_reports_what_the_upstream_has_with_a_stable_readable_id(gateway, upstream, key):
    """Asked of the upstream, then reduced to the file's stem.

    llama-server reports whatever it was given as ``-m``, which for the fleet is an absolute path.
    Handing that to a model picker is unreadable and leaks the user's home directory — therefore
    their account name — to every client that asks. The stem is stable across restarts, cache moves
    and port changes, so a client that pinned the name keeps working."""
    status, _, body = http_request(gateway, "GET", "/v1/models", key=key, content_type="")
    assert status == 200
    payload = json.loads(body)
    assert payload["object"] == "list"
    assert [entry["id"] for entry in payload["data"]] == ["Qwen3-4B-Q4_K_M"]
    assert payload["data"][0]["owned_by"] == "forgeloop-fleet"
    assert "\\" not in body.decode("utf-8")
    assert "someone" not in body.decode("utf-8"), "the user's home directory must not travel"


def test_models_drops_the_shard_suffix_so_one_model_is_one_entry(gateway, upstream, key):
    """A four-file split model is one model, not four."""
    upstream.cfg.model_ids = ("/models/Qwen3-30B-Q4_K_M-00001-of-00004.gguf",
                              "/models/Qwen3-30B-Q4_K_M-00002-of-00004.gguf")
    _, _, body = http_request(gateway, "GET", "/v1/models", key=key, content_type="")
    assert [entry["id"] for entry in json.loads(body)["data"]] == ["Qwen3-30B-Q4_K_M"]


def test_models_never_invents_an_id(gateway, upstream, key):
    """An empty picker is the truth; a hardcoded name that answers to nothing costs an afternoon."""
    upstream.cfg.model_ids = ()
    _, _, body = http_request(gateway, "GET", "/v1/models", key=key, content_type="")
    assert json.loads(body)["data"] == []


def test_models_reports_an_upstream_refusal_as_a_502_naming_the_status(gateway, upstream, key):
    """This is the authenticated probe for 'is a model actually loaded', so it must not lie."""
    upstream.cfg.status = 503
    status, _, body = http_request(gateway, "GET", "/v1/models", key=key, content_type="")
    assert status == 502
    assert "503" in json.loads(body)["error"]["message"]


# =============================================================================================
# /v1/messages — the Anthropic shape
# =============================================================================================
class FakeTranslator:
    """A translator with the contract the gateway documents, and nothing clever.

    Its streaming method is a real generator, which is the property the gateway cannot enforce and
    the reason :class:`~forgeloop.fleet.gateway.server.Translator` says so out loud."""

    def to_openai_request(self, body):
        messages = list(body.get("messages") or [])
        if body.get("system"):
            messages.insert(0, {"role": "system", "content": body["system"]})
        return {"model": body.get("model", "fleet"), "messages": messages,
                "max_tokens": body.get("max_tokens", 16)}

    def from_openai_response(self, body):
        text = body["choices"][0]["message"]["content"]
        return {"id": "msg_fake", "type": "message", "role": "assistant",
                "content": [{"type": "text", "text": text}], "stop_reason": "end_turn"}

    def to_anthropic_events(self, chunks):
        yield "message_start", {"type": "message_start", "message": {"id": "msg_fake"}}
        for chunk in chunks:
            piece = (chunk.get("choices") or [{}])[0].get("delta", {}).get("content")
            if piece:
                yield "content_block_delta", {"type": "content_block_delta",
                                              "delta": {"type": "text_delta", "text": piece}}
        yield "message_stop", {"type": "message_stop"}


@pytest.fixture()
def anthropic_gateway(upstream, store, key):
    gw = Gateway(upstream.base_url, store, port=0, translator=FakeTranslator(),
                 connect_timeout_s=2.0, read_timeout_s=5.0)
    gw.start()
    try:
        yield gw
    finally:
        gw.stop(grace_s=1.0)


def test_an_anthropic_sdk_shaped_request_works_against_a_local_openai_server(anthropic_gateway,
                                                                            upstream, key):
    """The second of the three reasons this module exists.

    A Claude-SDK tool sends ``x-api-key``, a ``system`` string beside the messages, and expects an
    Anthropic ``Message`` back. llama-server speaks none of that. The gateway owns the HTTP and the
    translator owns the shapes, and between them a tool written for Claude talks to a local Qwen
    without modification."""
    status, _, body = http_request(anthropic_gateway, "POST", "/v1/messages", key=key,
                                   header="x-api-key",
                                   body={"model": "fleet", "system": "be brief",
                                         "messages": [{"role": "user", "content": "hi"}]})
    assert status == 200
    payload = json.loads(body)
    assert payload["type"] == "message"
    assert payload["content"][0]["text"] == "hi"

    sent = json.loads(upstream.cfg.last()["body"])
    assert upstream.cfg.last()["path"] == "/v1/chat/completions"
    assert sent["messages"][0] == {"role": "system", "content": "be brief"}
    assert sent["stream"] is False


def test_anthropic_streaming_is_relayed_event_by_event(anthropic_gateway, upstream, key):
    """The same incrementality assertion, through the translator pipeline.

    Upstream socket -> ``iter_sse_chunks`` -> translator generator -> client socket, one event at a
    time. A translator that collected its input before yielding would produce identical bytes and no
    stream, which is why the ordering — not the body — is what is asserted."""
    gate = threading.Event()
    upstream.cfg.gate = gate
    upstream.cfg.finished.clear()

    body = json.dumps({"model": "fleet", "stream": True,
                       "messages": [{"role": "user", "content": "hi"}]}).encode("utf-8")
    raw = Raw("127.0.0.1", anthropic_gateway.port)
    try:
        raw.send("POST", "/v1/messages",
                 headers={"Content-Type": "application/json", "x-api-key": key}, body=body)
        headers = _parse_headers(raw.read_until(b"\r\n\r\n"))
        assert headers["content-type"] == "text/event-stream"
        raw.read_until(b"event: content_block_delta")
        assert not upstream.cfg.finished.is_set(), "the Anthropic stream is being buffered"
        gate.set()
        blob = raw.read_all()
    finally:
        raw.close()
    assert b"event: message_start" in blob
    assert b"event: message_stop" in blob
    assert b'"text_delta"' in blob
    assert json.loads(upstream.cfg.last()["body"])["stream"] is True


def test_messages_without_a_translator_is_a_501_that_says_so(gateway, key):
    """Honest 501 rather than a pretend answer, and the OpenAI routes keep working."""
    status, _, body = http_request(gateway, "POST", "/v1/messages", key=key,
                                   body={"messages": []})
    assert status == 501
    payload = json.loads(body)
    assert payload["type"] == "error"
    assert "translator" in payload["error"]["message"]
    assert http_request(gateway, "POST", CHAT, key=key, body=ASK)[0] == 200


def test_a_translator_that_cannot_stream_says_so_instead_of_hanging(upstream, store, key):
    class NoStream(FakeTranslator):
        to_anthropic_events = None  # type: ignore[assignment]

    with Gateway(upstream.base_url, store, port=0, translator=NoStream()) as gw:
        status, _, body = http_request(gw, "POST", "/v1/messages", key=key,
                                       body={"messages": [], "stream": True})
    assert status == 501
    assert "stream" in json.loads(body)["error"]["message"]


def test_a_translator_that_rejects_a_request_is_a_400_not_a_500(upstream, store, key):
    class Picky(FakeTranslator):
        def to_openai_request(self, body):
            raise ValueError("messages must not be empty")

    with Gateway(upstream.base_url, store, port=0, translator=Picky()) as gw:
        status, _, body = http_request(gw, "POST", "/v1/messages", key=key, body={"messages": []})
    assert status == 400
    assert "messages must not be empty" in json.loads(body)["error"]["message"]


# =============================================================================================
# Usage accounting
# =============================================================================================
def test_usage_is_counted_per_key_and_never_contains_the_key(gateway, store, key):
    """The third reason this module exists: llama-server knows how many tokens, not who asked."""
    second = store.issue("secondary")
    http_request(gateway, "POST", CHAT, key=key, body=ASK)
    http_request(gateway, "POST", CHAT, key=key, body=ASK)
    http_request(gateway, "GET", "/v1/models", key=second, content_type="")

    usage = gateway.usage()
    assert set(usage) == {"primary", "secondary"}
    assert usage["primary"].requests == 2
    assert usage["primary"].by_route == {CHAT: 2}
    assert usage["primary"].prompt_tokens == 14, "two requests at 7 prompt tokens each"
    assert usage["primary"].completion_tokens == 6
    assert usage["secondary"].by_route == {"/v1/models": 1}

    blob = json.dumps({k: v.to_dict() for k, v in usage.items()})
    assert key not in blob and second not in blob


def test_tokens_stay_none_rather_than_zero_when_the_server_did_not_say(gateway, key):
    """``None`` and 0 are different facts, and a dashboard that averages them must tell them apart.

    A streaming response carries no usage block unless the client asked for one, and this gateway
    does not inject ``stream_options`` into a request it was handed — so the honest counters for a
    streaming client are requests and chunks, and the token fields say "unknown"."""
    upstream_free = _stream_request(gateway, key)
    upstream_free.read_all()
    upstream_free.close()
    record = gateway.usage()["primary"]
    assert record.streams == 1
    assert record.stream_chunks >= 1
    assert record.prompt_tokens is None
    assert record.completion_tokens is None


def test_a_keystore_that_labels_a_key_with_the_key_gets_no_help(upstream, key):
    """Defence against a sibling module's mistake, not against an attacker.

    A keystore that returned the raw credential as its own identifier would otherwise write it into
    every usage record and every access line. The label falls back to ``unknown`` instead."""
    class Naive:
        def verify(self, presented: str):
            return {"key_id": presented} if presented == key else None

    lines: List[str] = []
    with Gateway(upstream.base_url, Naive(), port=0, log=lines.append) as gw:
        assert http_request(gw, "POST", CHAT, key=key, body=ASK)[0] == 200
        usage = gw.usage()
    assert list(usage) == [G.UNKNOWN_KEY_ID]
    assert not any(key in line for line in lines)


def test_unauthenticated_mode_buckets_usage_under_anonymous(upstream):
    """Legal on loopback, and the counters still work — they just cannot tell anyone apart."""
    with Gateway(upstream.base_url, None, port=0, require_auth=False) as gw:
        assert http_request(gw, "POST", CHAT, body=ASK)[0] == 200
        assert list(gw.usage()) == [G.ANONYMOUS_KEY_ID]


def test_in_flight_returns_to_zero(gateway, key):
    """A gauge that only goes up is a gauge that will one day say the gateway is busy forever."""
    http_request(gateway, "POST", CHAT, key=key, body=ASK)
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and gateway.stats().in_flight:
        time.sleep(0.02)
    assert gateway.stats().in_flight == 0
    assert gateway.stats().requests >= 1


# =============================================================================================
# Configuration, exposure, lifecycle
# =============================================================================================
def test_authentication_cannot_be_required_without_a_keystore(upstream):
    """A gateway that demands a key and has nothing to check it against is a configuration error."""
    with pytest.raises(GatewayError) as excinfo:
        Gateway(upstream.base_url, None)
    assert "keystore" in str(excinfo.value)


def test_a_bare_callable_is_an_acceptable_keystore(upstream, key):
    """The seam is one function. A lambda in a test and ``store.verify`` in production both fit."""
    with Gateway(upstream.base_url, lambda presented: {"key_id": "cb"} if presented == key else None,
                 port=0) as gw:
        assert http_request(gw, "POST", CHAT, key=key, body=ASK)[0] == 200
        assert http_request(gw, "POST", CHAT, key="wrong", body=ASK)[0] == 401


def test_binding_a_routable_address_needs_an_explicit_flag(store):
    """Loopback needs no explanation; anything else does."""
    with pytest.raises(GatewayError) as excinfo:
        Gateway("http://127.0.0.1:11455", store, host="0.0.0.0")
    assert "allow_remote" in str(excinfo.value)


def test_a_routable_address_may_never_be_unauthenticated(store):
    """Refusing to publish an unauthenticated model is not negotiable by flag combination."""
    with pytest.raises(GatewayError) as excinfo:
        Gateway("http://127.0.0.1:11455", None, host="0.0.0.0", allow_remote=True,
                require_auth=False)
    assert "unauthenticated" in str(excinfo.value)


def test_a_routable_bind_with_no_keys_issued_refuses_to_start(store):
    """Checked at start, not at construction: the last key can be revoked in between."""
    gw = Gateway("http://127.0.0.1:11455", store, host="0.0.0.0", allow_remote=True)
    assert store.active_count() == 0
    with pytest.raises(GatewayError) as excinfo:
        gw.start()
    assert "no API keys" in str(excinfo.value)
    assert not gw.is_running


def test_a_keystore_that_will_not_say_how_many_keys_it_has_blocks_a_routable_bind(store):
    """The only safe reading of "I cannot tell" is not to open the port."""
    class Silent:
        def verify(self, presented: str):
            return None

    gw = Gateway("http://127.0.0.1:11455", Silent(), host="0.0.0.0", allow_remote=True)
    assert gw.keystore_key_count() is None
    with pytest.raises(GatewayError) as excinfo:
        gw.start()
    assert "could not confirm" in str(excinfo.value)


def test_the_exposure_notice_says_what_is_being_published_in_plain_words(store, key):
    """Printed before a routable bind, and worth reading before one."""
    local = Gateway("http://127.0.0.1:11455", store)
    assert "reachable from this machine and nothing else" in local.exposure_notice()

    remote = Gateway("http://127.0.0.1:11455", store, host="0.0.0.0", allow_remote=True)
    notice = remote.exposure_notice()
    assert "reachable from other machines" in notice
    assert "unencrypted" in notice
    assert key not in notice


def test_port_zero_is_read_back_from_the_socket(upstream, store):
    """A caller that asked for "anywhere free" still has to be able to print a URL."""
    gw = Gateway(upstream.base_url, store, port=0)
    with pytest.raises(GatewayError):
        _ = gw.base_url
    with gw:
        assert gw.port > 0
        assert gw.base_url == f"http://127.0.0.1:{gw.port}"
        assert gw.openai_base_url.endswith("/v1")
        assert gw.anthropic_base_url == gw.base_url
    assert not gw.is_running


def test_stop_is_idempotent_and_the_context_manager_stops_it(upstream, store, key):
    """``stop`` runs on error paths and in ``__exit__``; raising there would mask a real failure."""
    gw = Gateway(upstream.base_url, store, port=0)
    gw.start()
    gw.start()  # starting twice is a no-op, not a second socket
    assert http_request(gw, "POST", CHAT, key=key, body=ASK)[0] == 200
    gw.stop(grace_s=0.5)
    gw.stop(grace_s=0.5)
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", gw.port), timeout=1.0).close()


def test_describe_is_printable_and_holds_no_credential(upstream, store, key):
    gw = Gateway(upstream.base_url, store, port=0, upstream_api_key="fl-upstream")
    with gw:
        text = gw.describe()
    assert "OpenAI" in text and "Anthropic" in text
    assert "fl-upstream" not in text and key not in text
    assert "no translator configured" in text


# =============================================================================================
# Logging
# =============================================================================================
def test_no_log_line_carries_a_key_or_a_query_string(gateway, upstream, store, key):
    """``http.server``'s default logger writes the whole request line, query string included.

    A client that sends ``?api_key=fl-…`` would therefore write the user's key into their terminal,
    their scrollback, and whatever ships that scrollback to a bug tracker. The logger is replaced;
    this is the assertion that it stayed replaced."""
    lines: List[str] = []
    with Gateway(upstream.base_url, store, port=0, log=lines.append) as gw:
        http_request(gw, "POST", f"{CHAT}?api_key={key}", body=ASK)
        http_request(gw, "POST", CHAT, key=key, body=ASK)
        http_request(gw, "GET", "/v1/models", key=key, content_type="")
    assert lines, "the log callable should have been used"
    blob = "\n".join(lines)
    assert key not in blob
    assert "api_key=" not in blob
    assert "key=primary" in blob, "the keystore's public id is what a usage line may name"


def test_scrub_masks_a_key_shaped_token_wherever_it_turns_up():
    """A backstop, not the mechanism — the mechanism is never putting a key in a string."""
    assert G.scrub("/v1/chat?api_key=fl-abcdefghijkl") == "/v1/chat?<redacted>"
    assert "fl-abcdefghijkl" not in G.scrub("stray fl-abcdefghijkl in a message")
    assert G.scrub("nothing to hide") == "nothing to hide"


def test_a_gateway_with_no_log_callable_prints_nothing_at_all(gateway, key, capsys):
    """A library that writes to stderr uninvited is a library that corrupts somebody's output."""
    http_request(gateway, "POST", CHAT, key=key, body=ASK)
    http_request(gateway, "POST", "/nope", key=key, body=ASK)
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""


# =============================================================================================
# The rest of the OpenAI surface, and keep-alive
# =============================================================================================
@pytest.mark.parametrize("route", ["/v1/completions", "/v1/embeddings"])
def test_the_other_openai_routes_proxy_too(gateway, upstream, key, route):
    """Three POST routes, one relay. The route table pins the path; nothing else may reach it."""
    status, _, body = http_request(gateway, "POST", route, key=key, body={"input": "hello"})
    assert status == 200
    assert json.loads(body)["id"] == "cmpl-fake"
    assert upstream.cfg.last()["path"] == route


def test_keep_alive_serves_several_requests_on_one_connection(gateway, key):
    """Editor plugins park connections and reuse them; HTTP/1.1 is not optional for them.

    Each response therefore has to carry framing the client can use to find the end of the body
    without waiting for a close — an exact ``Content-Length`` here, chunked for a stream."""
    body = json.dumps(ASK).encode("utf-8")
    head = (f"POST {CHAT} HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            f"Authorization: Bearer {key}\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n\r\n").encode("utf-8") + body

    sock = socket.create_connection(("127.0.0.1", gateway.port), timeout=TIMEOUT_S)
    try:
        seen = 0
        buf = b""
        for _ in range(3):
            sock.sendall(head)
            while buf.count(b"cmpl-fake") <= seen:
                piece = sock.recv(65536)
                assert piece, "the gateway closed a keep-alive connection"
                buf += piece
            seen += 1
        assert buf.count(b"HTTP/1.1 200") == 3
    finally:
        sock.close()


def test_a_rejected_request_never_reaches_the_upstream(gateway, upstream):
    """An unauthenticated caller must not get any work done on their behalf.

    That is the whole content of an auth boundary: not only "no answer", but "no cost". A gateway
    that dialed the model first and checked the key afterwards would let anyone who can reach the
    port occupy the GPU."""
    before = upstream.cfg.count
    assert http_request(gateway, "POST", CHAT, body=ASK)[0] == 401
    assert http_request(gateway, "POST", CHAT, key="fl-nope", body=ASK)[0] == 401
    assert upstream.cfg.count == before


def test_rejections_are_counted_as_requests_that_happened(gateway, key):
    """The number an operator watching for a brute-force attempt most wants is the rejected one."""
    before = gateway.stats()
    http_request(gateway, "POST", CHAT, body=ASK)
    http_request(gateway, "POST", CHAT, key=key, body=ASK)
    after = gateway.stats()
    assert after.requests - before.requests == 2
    assert after.unauthorized - before.unauthorized == 1


def test_the_access_line_records_the_status_the_client_actually_got(upstream, store, key):
    """A log that says 502 while the client received 504 sends the next person to the wrong half."""
    upstream.cfg.delay_s = 0.8
    lines: List[str] = []
    with Gateway(upstream.base_url, store, port=0, read_timeout_s=0.15, log=lines.append) as gw:
        assert http_request(gw, "POST", CHAT, key=key, body=ASK)[0] == 504
    assert any("-> 504" in line for line in lines), lines


# =============================================================================================
# The small pure functions, checked directly
# =============================================================================================
@pytest.mark.parametrize("host,expected", [
    ("127.0.0.1", True), ("127.5.5.5", True), ("::1", True), ("[::1]", True),
    ("localhost", True), ("0.0.0.0", False), ("::", False), ("10.0.0.5", False),
    ("example.com", False), ("", False), ("127.0.0.1.evil.com", False),
])
def test_is_loopback_host_parses_addresses_instead_of_guessing(host, expected):
    """``startswith("127.")`` gets ``127.5.5.5`` right by luck and ``::1`` wrong by construction.

    ``0.0.0.0`` and ``::`` matter most: they parse cleanly and are correctly NOT loopback, because
    they are the addresses that publish a server to every interface."""
    assert G.is_loopback_host(host) is expected


def test_credential_extraction_accepts_what_the_sdks_send_and_nothing_else():
    assert G.credential_from_headers({"Authorization": "Bearer fl-abc"}) == "fl-abc"
    assert G.credential_from_headers({"authorization": "bearer fl-abc"}) == "fl-abc"
    assert G.credential_from_headers({"X-Api-Key": "fl-abc"}) == "fl-abc"
    assert G.credential_from_headers({"Authorization": "Basic fl-abc"}) == ""
    assert G.credential_from_headers({"Authorization": "fl-abc"}) == ""
    assert G.credential_from_headers({}) == ""


def test_query_key_detection_looks_but_never_reads():
    """Knowing a key-shaped parameter was there is enough to explain the 401; reading it is not."""
    assert G.query_key_present("api_key=fl-abc") is True
    assert G.query_key_present("access_token=x&b=2") is True
    assert G.query_key_present("temperature=0.7") is False
    assert G.query_key_present("") is False


def test_the_error_envelopes_are_the_shapes_the_sdks_destructure():
    openai = G.error_envelope(G.STYLE_OPENAI, status=401, message="m", code="invalid_api_key")
    assert openai == {"error": {"message": "m", "type": "invalid_request_error",
                                "param": None, "code": "invalid_api_key"}}
    anthropic = G.error_envelope(G.STYLE_ANTHROPIC, status=401, message="m", code="ignored")
    assert anthropic == {"type": "error",
                         "error": {"type": "authentication_error", "message": "m"}}
    assert G.error_envelope(G.STYLE_ANTHROPIC, status=503, message="m",
                            code="x")["error"]["type"] == "overloaded_error"


def test_key_label_never_returns_the_credential():
    assert G.key_label(FakeKeyRecord(key_id="k1"), "fl-secret") == "k1"
    assert G.key_label({"key_id": "k2"}, "fl-secret") == "k2"
    assert G.key_label(True, "fl-secret") == G.UNKNOWN_KEY_ID
    assert G.key_label({"key_id": "fl-secret"}, "fl-secret") == G.UNKNOWN_KEY_ID
    assert G.key_label({"name": "unlabelled"}, "fl-secret") == G.UNKNOWN_KEY_ID


def test_sse_reassembly_is_lazy_tolerant_and_bounded():
    """Malformed frames are skipped the way :mod:`forgeloop.fleet.bench` skips them.

    A truncated final frame is what a server killed mid-response produces, and ending the stream
    there beats replacing a partial answer with a JSON error."""
    body = (b'data: {"a": 1}\n\n'
            b'data: not json\n\n'
            b': a comment line\n\n'
            b'data: {"b": 2}\n\n'
            b'data: [DONE]\n\n'
            b'data: {"c": 3}\n\n')
    up = UpstreamResponse(status=200, headers=(("content-type", "text/event-stream"),),
                          _raw=_BytesBody(body))
    assert list(G.iter_sse_chunks(up, chunk_bytes=7)) == [{"a": 1}, {"b": 2}]

    flood = UpstreamResponse(status=200, _raw=_BytesBody(b"x" * (G.MAX_SSE_LINE_BYTES + 10)))
    with pytest.raises(G.UpstreamUnavailable):
        list(G.iter_sse_chunks(flood))


def test_the_package_forwards_unknown_names_to_siblings_and_says_so_when_it_cannot():
    """The keystore and translator land beside this module; the package must not break before then."""
    import forgeloop.fleet.gateway as pkg

    assert pkg.Gateway is Gateway
    with pytest.raises(AttributeError) as excinfo:
        _ = pkg.SomethingThatWillNeverExist
    assert "anthropic" in str(excinfo.value)


def test_an_http_1_0_client_gets_a_stream_it_can_actually_read(gateway, upstream, key):
    """Chunked encoding did not exist in HTTP/1.0, so a 1.0 client must not be sent it.

    Hand one a chunked body and it renders the hex length prefixes as content — a corruption that
    looks exactly like a model producing garbage. It still gets its stream; it is just delimited the
    HTTP/1.0 way, by the close. No SDK speaks 1.0 today, but ``curl --http1.0`` does, and the person
    reaching for it is usually the person debugging something."""
    upstream.cfg.stream_chunks = 3
    body = json.dumps(dict(ASK, stream=True)).encode("utf-8")
    with Raw("127.0.0.1", gateway.port) as raw:
        raw.send("", "", raw_line=f"POST {CHAT} HTTP/1.0",
                 headers={"Content-Type": "application/json",
                          "Authorization": f"Bearer {key}"}, body=body)
        blob = raw.read_all()
    head, _, payload = blob.partition(b"\r\n\r\n")
    assert b"transfer-encoding" not in head.lower()
    assert payload.startswith(b"data: "), "an HTTP/1.0 body must not carry chunk framing"
    assert payload.count(b"data: ") >= 3


def test_a_broken_anthropic_stream_says_so_before_it_stops(anthropic_gateway, upstream, key):
    """The status line is long gone, so the reason travels as an SSE ``error`` event.

    And the chunked terminator is still withheld, so a client that ignores unknown event types
    learns about the failure from its HTTP library instead of believing the answer finished."""
    gate = threading.Event()
    upstream.cfg.gate = gate
    upstream.cfg.die_midstream = True

    body = json.dumps({"model": "fleet", "stream": True,
                       "messages": [{"role": "user", "content": "hi"}]}).encode("utf-8")
    with Raw("127.0.0.1", anthropic_gateway.port) as raw:
        raw.send("POST", "/v1/messages",
                 headers={"Content-Type": "application/json", "x-api-key": key}, body=body)
        raw.read_until(b"event: message_start")
        gate.set()
        blob = raw.read_all()
    assert b"event: error" in blob
    assert not blob.endswith(b"0\r\n\r\n")
    assert anthropic_gateway.stats().upstream_open == 0


def test_injecting_a_transport_does_not_bypass_the_loopback_check(store):
    """The escape hatch for tests must not be an escape hatch for the invariant.

    ``transport`` exists so a test can record what was dialed. If supplying one also skipped the
    validation of ``upstream_base_url``, it would be a documented way to point the gateway at a
    routable host — which is the single property this module promises most loudly."""
    with pytest.raises(GatewayError):
        Gateway("http://10.0.0.5:8080", store, transport=RecordingTransport())


# =============================================================================================
# Against the real keystore — the seam, exercised rather than described
# =============================================================================================
@pytest.fixture()
def real_store(tmp_path):
    """The actual :class:`forgeloop.fleet.keys.KeyStore`, on a temp file.

    Skipped rather than failed if that sibling is absent: the gateway's OpenAI surface does not
    depend on it, and a suite that cannot run without a neighbouring module is a suite that reports
    the neighbour's problems as its own."""
    keys = pytest.importorskip("forgeloop.fleet.keys")
    return keys.KeyStore(root=tmp_path)


def test_the_real_keystore_plugs_into_the_gateway_unmodified(upstream, real_store):
    """One method on each side — ``verify(plaintext) -> record`` — and nothing else is shared.

    This is the assertion that the two modules were written against the same contract rather than
    against two compatible-looking descriptions of one."""
    record, plaintext = real_store.create("editor")
    with Gateway(upstream.base_url, real_store, port=0) as gw:
        assert http_request(gw, "POST", CHAT, key=plaintext, body=ASK)[0] == 200
        assert http_request(gw, "POST", CHAT, key=plaintext, header="x-api-key", body=ASK)[0] == 200
        assert http_request(gw, "POST", CHAT, key="fl-" + secrets.token_urlsafe(32),
                            body=ASK)[0] == 401

        # The whole reason this gateway exists in front of a server that already has --api-key.
        real_store.revoke(record.id)
        assert http_request(gw, "POST", CHAT, key=plaintext, body=ASK)[0] == 401

        usage = gw.usage()
    assert list(usage) == [record.id], "usage is labelled with the keystore's public id"
    assert plaintext not in json.dumps({k: v.to_dict() for k, v in usage.items()})


def test_usage_is_mirrored_into_the_real_keystore_so_it_survives_a_restart(upstream, real_store):
    """In-process counters die with the process; the keystore's do not.

    The gateway is the only component that sees identity and traffic at once, so it is the only
    place these can be produced — and the keystore is the only place they can be kept."""
    record, plaintext = real_store.create("agent")
    with Gateway(upstream.base_url, real_store, port=0) as gw:
        assert http_request(gw, "POST", CHAT, key=plaintext, body=ASK)[0] == 200
        assert http_request(gw, "POST", CHAT, key=plaintext, body=ASK)[0] == 200
    stored = real_store.get(record.id)
    assert stored.usage.requests == 2
    assert stored.usage.prompt_tokens == 14
    assert stored.usage.completion_tokens == 6
    assert stored.last_used_at


def test_persist_usage_can_be_turned_off(upstream, real_store):
    """A benchmark loop should not pay for a keystore write per request."""
    record, plaintext = real_store.create("bench")
    with Gateway(upstream.base_url, real_store, port=0, persist_usage=False) as gw:
        assert http_request(gw, "POST", CHAT, key=plaintext, body=ASK)[0] == 200
        assert gw.usage()[record.id].requests == 1
    assert real_store.get(record.id).usage.requests == 0


def test_a_revoked_key_does_not_count_towards_a_routable_bind(upstream, real_store):
    """``KeyStore.list()`` includes revoked keys by default, which is right for a listing and wrong
    for this gate.

    Counting them would let a gateway whose only key was revoked this morning publish itself to the
    LAN — an unauthenticated model on a network, arrived at by arithmetic."""
    record, _ = real_store.create("only-one")
    gw = Gateway(upstream.base_url, real_store, host="0.0.0.0", allow_remote=True)
    assert gw.keystore_key_count() == 1
    real_store.revoke(record.id)
    assert gw.keystore_key_count() == 0
    with pytest.raises(GatewayError) as excinfo:
        gw.start()
    assert "no API keys" in str(excinfo.value)


# =============================================================================================
# Against the real translator — the other seam
# =============================================================================================
@pytest.fixture()
def real_translator():
    """The actual :class:`forgeloop.fleet.gateway.anthropic.GatewayTranslator`.

    Skipped rather than failed if that sibling is absent, for the same reason as ``real_store``:
    without it the gateway answers 501 on one route and serves the rest, and this suite should
    report that as "not tested here" rather than as a failure of the gateway."""
    anthropic = pytest.importorskip("forgeloop.fleet.gateway.anthropic")
    return anthropic.GatewayTranslator(model="Qwen3-4B-Q4_K_M")


def test_the_real_translator_completes_a_non_streaming_message(upstream, store, key,
                                                               real_translator):
    """Two modules, one seam, three method names — exercised rather than described.

    The gateway owns sockets and the translator owns dictionaries, and this is the test that proves
    the two descriptions of that boundary are the same description."""
    with Gateway(upstream.base_url, store, port=0, translator=real_translator) as gw:
        status, headers, body = http_request(
            gw, "POST", "/v1/messages", key=key, header="x-api-key",
            body={"model": "fleet", "max_tokens": 64, "system": "be brief",
                  "messages": [{"role": "user", "content": "hi"}]})
    assert status == 200, body
    payload = json.loads(body)
    assert payload["type"] == "message"
    assert payload["role"] == "assistant"
    assert payload["content"][0]["text"] == "hi"

    sent = json.loads(upstream.cfg.last()["body"])
    assert sent["messages"][0]["role"] == "system"
    assert sent["stream"] is False


def test_the_real_translator_streams_event_by_event(upstream, store, key, real_translator):
    """The full pipeline, lazily: upstream socket -> chunk parser -> translator -> client socket.

    The gateway cannot enforce that the translator is a generator, so this asserts the observable
    consequence instead: a named Anthropic event reaches the client while the upstream is still
    blocked and has provably not finished its response."""
    gate = threading.Event()
    upstream.cfg.gate = gate
    upstream.cfg.finished.clear()

    body = json.dumps({"model": "fleet", "max_tokens": 64, "stream": True,
                       "messages": [{"role": "user", "content": "hi"}]}).encode("utf-8")
    with Gateway(upstream.base_url, store, port=0, translator=real_translator) as gw:
        raw = Raw("127.0.0.1", gw.port)
        try:
            raw.send("POST", "/v1/messages",
                     headers={"Content-Type": "application/json", "x-api-key": key}, body=body)
            headers = _parse_headers(raw.read_until(b"\r\n\r\n"))
            assert headers["content-type"] == "text/event-stream"
            raw.read_until(b"event: content_block_delta")
            assert not upstream.cfg.finished.is_set(), (
                "an Anthropic event arrived only after the upstream finished — something in this "
                "pipeline is buffering"
            )
            gate.set()
            blob = raw.read_all()
        finally:
            raw.close()
    assert b"event: message_start" in blob
    assert b"event: message_stop" in blob
    assert b"tok0" in blob
