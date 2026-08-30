"""Batch-14: the session's serving lifecycle — gateway, keys, and the upstream's own lock.

**No llama.cpp, no model, no GPU, no outbound network.** The runtime is a fake adapter that launches
nothing and hands back a handle pointing at a twenty-line stdlib HTTP server on an ephemeral
loopback port. Everything between that fake upstream and the client is real: a real
:class:`forgeloop.fleet.gateway.Gateway` on a real socket, real key hashing, a real file on disk.
That split is the point — the properties under test are properties of the wire and of the
filesystem, and asserting them against mocks would prove nothing about either.

Five contracts, each of which is a specific way a local-model front door goes wrong:

1. **Both doors open, and the key works.** A session started with ``gateway=True`` must expose an
   OpenAI base URL *and* an Anthropic base URL, and a request carrying a valid key must arrive at
   the upstream. The test follows the request all the way through and reads what the fake
   llama-server actually received.

2. **The upstream is locked too, and the lock is cleaned up.** The ``--api-key-file`` is written
   0600, contains a key that is *not* any client's key, is presented by the gateway on the way
   upstream, and is **gone** after ``stop()``. A plaintext credential that outlives the process that
   needed it is a credential nobody is watching.

3. **A gateway that cannot bind does not cost the user their GPU.** This is the expensive failure:
   a port conflict that leaves an orphaned llama-server holding VRAM until somebody finds the pid.
   The test takes the port first, then asserts the runtime was stopped and the key file removed.

4. **Stopping actually stops.** ``stop()`` twice is the same as once, and afterwards
   ``threading.enumerate()`` holds no gateway thread. A listener that survives its session is a
   port that answers for a model that is gone.

5. **The default path did not move.** With no gateway argument, a session is what it was in Batch
   13: no listener, no thread, no key, no file, and the same URLs and the same status block. Every
   assertion in that test is a regression guard on somebody else's working setup.
"""
from __future__ import annotations

import json
import os
import socket
import stat
import threading
import time
import urllib.error
import urllib.request
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

from forgeloop.fleet import keys as keys_mod
from forgeloop.fleet import session as S
from forgeloop.fleet.plan import Plan
from forgeloop.fleet.runtimes import llamacpp as lc
from forgeloop.fleet.runtimes.base import LaunchError, RuntimeHandle
from forgeloop.fleet.types import (
    Candidate,
    ExecutionMode,
    Feasibility,
    FleetError,
    HardwareProfile,
    InferenceConfig,
    ModelProfile,
    PerfPrediction,
    RuntimeProfile,
)

HW_DIR = Path(__file__).parent / "fixtures" / "hardware"

#: Nothing here may take longer than this. A serving test that hangs is testing the exact defect the
#: gateway exists to prevent, so every socket and every wait gets a deadline.
TIMEOUT_S = 10.0

#: A deterministic token source for the ONE place this package uses cryptographic randomness. 43
#: URL-safe characters, which is the shape ``secrets.token_urlsafe(32)`` produces — so the key, its
#: digest, its public id and therefore the api-key-file's PATH are all predictable in a test while
#: staying real everywhere else. See ``forgeloop.fleet.keys.generate``: an injected rng owns the
#: entropy of what comes out, and a test key is not a secret.
FIXED_TOKEN = "T" * 43


def fixed_rng(nbytes: int) -> str:
    return FIXED_TOKEN


@pytest.fixture(autouse=True)
def isolated_home(monkeypatch, tmp_path):
    """Every path this suite touches lives under tmp_path, including the fleet cache root."""
    monkeypatch.setenv("FORGELOOP_HOME", str(tmp_path / "home"))
    for var in ("FORGELOOP_OFFLINE", "HF_HUB_OFFLINE", "HF_HOME", "FORGELOOP_LLAMA_SERVER"):
        monkeypatch.delenv(var, raising=False)


def cache_root() -> Path:
    from forgeloop.fleet.cache import cache_root as root

    return root()


# =============================================================================================
# The fake upstream — enough llama-server to be proxied
# =============================================================================================
class _UpstreamState:
    """What the fake llama-server saw, and what it should answer with."""

    def __init__(self) -> None:
        self.requests: List[Dict[str, Any]] = []
        self.lock = threading.Lock()

    def record(self, method: str, path: str, headers: Dict[str, str], body: bytes) -> None:
        with self.lock:
            self.requests.append({"method": method, "path": path, "headers": headers,
                                  "body": body})

    @property
    def count(self) -> int:
        with self.lock:
            return len(self.requests)

    def last(self) -> Dict[str, Any]:
        with self.lock:
            return dict(self.requests[-1])


class _UpstreamHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:  # keep the test output readable
        return

    @property
    def state(self) -> _UpstreamState:
        return self.server.state  # type: ignore[attr-defined]

    def _read_body(self) -> bytes:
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
        body = self._read_body()
        self.state.record(method, self.path, {k.lower(): v for k, v in self.headers.items()}, body)
        if self.path == "/health":
            self._json(200, {"status": "ok"})
        elif self.path == "/v1/models":
            self._json(200, {"object": "list",
                             "data": [{"id": "Qwen3-8B-Q4_K_M.gguf", "object": "model"}]})
        elif self.path in ("/v1/chat/completions", "/v1/completions"):
            self._json(200, {
                "id": "cmpl-fake", "object": "chat.completion", "model": "fake",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
            })
        else:
            self._json(404, {"error": {"message": "no such upstream route"}})

    def _json(self, status: int, payload: Dict[str, Any]) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
        self.wfile.flush()


class _QuietServer(ThreadingHTTPServer):
    """``socketserver`` prints a traceback per connection error; a proxied test provokes several."""

    daemon_threads = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        return


class FakeUpstream:
    """A real HTTP server on a real ephemeral loopback port, standing in for llama-server."""

    def __init__(self) -> None:
        self.state = _UpstreamState()
        self._httpd = _QuietServer(("127.0.0.1", 0), _UpstreamHandler)
        self._httpd.state = self.state  # type: ignore[attr-defined]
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


@pytest.fixture()
def upstream():
    server = FakeUpstream()
    try:
        yield server
    finally:
        server.stop()


# =============================================================================================
# The plan and the fake runtime
# =============================================================================================
def hardware() -> HardwareProfile:
    return HardwareProfile.from_json(
        (HW_DIR / "rtx2080-mobile-8gb-16gb.json").read_text(encoding="utf-8"))


MODEL = ModelProfile(
    repo_id="org/Qwen3-8B-GGUF", architecture="qwen3", kind="dense",
    params_total=8_190_000_000, params_active=8_190_000_000, n_layers=36, n_embd=4096,
    n_heads=32, n_kv_heads=8, head_dim=128, context_native=32768, vocab_size=151936,
    quant="q4_k_m", weights_bytes=5_027_782_400, source="gguf", name="Qwen3-8B",
)

RUNTIME = RuntimeProfile(name="llama.cpp", version="b10588", available=True,
                         backends=["cuda", "cpu"], features={"flash_attn", "kv_quant"})


def model_file(tmp_path: Path) -> Path:
    path = tmp_path / "Qwen3-8B-Q4_K_M.gguf"
    path.write_bytes(b"GGUF" + b"\0" * 128)
    return path


def make_plan(path: str, *, port: int = 11455) -> Plan:
    from forgeloop.fleet.hub import HubRef

    cfg = InferenceConfig(
        runtime="llama.cpp", model_path=path, context=16384, gpu_layers=28, layers_total=36,
        batch=512, ubatch=512, threads=8, flash_attn=True, mode=ExecutionMode.HYBRID,
        host="127.0.0.1", port=port,
    )
    return Plan(
        reference=path, ref=HubRef(kind="local_file", path=path), hardware=hardware(),
        model=MODEL, runtime=RUNTIME, model_files=[],
        chosen=Candidate(config=cfg, model=MODEL,
                         feasibility=Feasibility(True, "fits", 1 << 30),
                         prediction=PerfPrediction(decode_tps=31.5, basis="analytic",
                                                   confidence=0.5)),
        stage="done",
    )


class FakePopen:
    def __init__(self) -> None:
        self.alive = True

    def poll(self):
        return None if self.alive else 0


class FakeAdapter:
    """A runtime adapter that launches nothing but honours the api-key-file contract.

    ``launch`` accepts ``api_key_file`` exactly the way
    :meth:`forgeloop.fleet.runtimes.llamacpp.LlamaCppAdapter.launch` does, because that keyword is
    what :func:`forgeloop.fleet.session._accepts_api_key_file` inspects for — a double that did not
    accept it would silently exercise the "this runtime cannot be locked" branch and the tests would
    pass while testing nothing.

    ``base_url`` is the fake upstream's, so the gateway proxies to a server that really answers."""

    name = "llama.cpp"

    def __init__(self, base_url: str, *, dropped: Tuple[str, ...] = (),
                 failures: Tuple[BaseException, ...] = ()) -> None:
        self.base_url = base_url
        self.dropped = list(dropped)
        self.failures = list(failures)
        self.launched: List[InferenceConfig] = []
        self.key_files: List[Optional[Path]] = []
        self.stopped: List[RuntimeHandle] = []

    def launch(self, config: InferenceConfig, *,
               api_key_file: Optional[Path] = None) -> RuntimeHandle:
        self.launched.append(config)
        self.key_files.append(Path(api_key_file) if api_key_file is not None else None)
        if self.failures:
            failure = self.failures.pop(0)
            if failure is not None:
                raise failure
        return RuntimeHandle(
            pid=4242, popen=FakePopen(), base_url=self.base_url, config=config,
            started_at=100.0, ready_at=104.5, command=["llama-server", "-m", config.model_path],
            dropped=list(self.dropped),
        )

    def stop(self, handle: RuntimeHandle) -> None:
        self.stopped.append(handle)
        if handle.popen is not None:
            handle.popen.alive = False

    def health(self, handle: RuntimeHandle) -> bool:
        return handle.alive

    def metrics(self, handle: RuntimeHandle) -> Dict[str, Any]:
        return {"runtime": self.name, "pid": handle.pid, "base_url": handle.base_url,
                "alive": handle.alive, "uptime_s": 61.0}


class Sample:
    """A memory reading, injected so no status call spawns ``nvidia-smi``."""

    def __init__(self, ram: Optional[int] = None, vram: Optional[int] = None) -> None:
        self.ram_bytes, self.vram_bytes, self.source = ram, vram, "test"


def sample(_pid):
    return Sample()


# =============================================================================================
# HTTP helpers
# =============================================================================================
def call(url: str, *, key: Optional[str] = None, payload: Optional[Dict[str, Any]] = None,
         method: str = "POST", header: str = "authorization") -> Tuple[int, Dict[str, Any]]:
    """One request, with a deadline, returning ``(status, parsed body)``.

    ``Connection: close`` on purpose: keep-alive would leave the gateway's per-connection thread
    parked on a read, and one of these tests counts threads."""
    data = json.dumps(payload if payload is not None else {}).encode("utf-8") if method == "POST" \
        else None
    request = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        request.add_header("Content-Type", "application/json")
    request.add_header("Connection", "close")
    if key is not None:
        request.add_header(header, f"Bearer {key}" if header == "authorization" else key)
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            raw = response.read()
            status = int(response.status)
    except urllib.error.HTTPError as exc:
        raw, status = exc.read(), int(exc.code)
    try:
        return status, json.loads(raw.decode("utf-8"))
    except ValueError:
        return status, {}


def busy_port() -> Tuple[socket.socket, int]:
    """A port that is already taken, held open by the returned socket."""
    holder = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    holder.bind(("127.0.0.1", 0))
    holder.listen(1)
    return holder, int(holder.getsockname()[1])


def gateway_threads() -> List[threading.Thread]:
    return [t for t in threading.enumerate() if "forgeloop" in t.name.lower() and t.is_alive()]


def settle(predicate, timeout_s: float = TIMEOUT_S) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


# =============================================================================================
# 1. Both doors, and a key that works
# =============================================================================================
def test_a_gateway_session_exposes_both_base_urls_and_a_valid_key_reaches_the_upstream(
        tmp_path, upstream):
    """The whole point of the batch, asserted end to end on real sockets.

    ``openai_base_url`` must be the GATEWAY's (a client pointed at the runtime would need the
    internal key, which no client has), it must end in ``/v1`` because that is what every
    OpenAI-compatible client appends to, and ``anthropic_base_url`` must be the root because the
    Anthropic SDK appends ``/v1/messages`` itself. Then a real request with a real key is followed
    through to the fake llama-server."""
    path = model_file(tmp_path)
    client_key = "fl-" + "c" * 43
    adapter = FakeAdapter(upstream.base_url)

    sess = S.start(make_plan(str(path)), adapter=adapter, gateway=True, api_keys=[client_key],
                   rng=fixed_rng)
    try:
        assert sess.gateway is not None
        assert sess.openai_base_url.startswith("http://127.0.0.1:")
        assert sess.openai_base_url.endswith("/v1")
        assert sess.openai_base_url != sess.upstream_openai_base_url, \
            "the client-facing URL must be the gateway's, not the model server's"
        assert sess.api_base_url == sess.openai_base_url
        # The Anthropic SDK appends /v1/messages, so its base is the ROOT.
        assert sess.anthropic_base_url == sess.openai_base_url[: -len("/v1")]
        # The runtime's own address is still reachable as such, for the fleet's own callers.
        assert sess.base_url == upstream.base_url

        status, body = call(f"{sess.openai_base_url}/chat/completions", key=client_key,
                            payload={"model": "fleet", "messages": [{"role": "user",
                                                                     "content": "hi"}]})
        assert status == 200, body
        assert body["choices"][0]["message"]["content"] == "hello"
        assert upstream.state.count >= 1
        assert upstream.state.last()["path"] == "/v1/chat/completions"
    finally:
        sess.stop()


def test_an_unknown_key_is_a_401_that_reveals_nothing_and_never_reaches_the_upstream(
        tmp_path, upstream):
    """A wrong key must not be an oracle, and must not cost the model server a single request."""
    path = model_file(tmp_path)
    adapter = FakeAdapter(upstream.base_url)
    sess = S.start(make_plan(str(path)), adapter=adapter, gateway=True,
                   api_keys=["fl-" + "c" * 43], rng=fixed_rng)
    try:
        before = upstream.state.count
        for wrong in ("fl-" + "z" * 43, "not-a-key-at-all-really", ""):
            status, body = call(f"{sess.openai_base_url}/chat/completions", key=wrong,
                                payload={"model": "fleet", "messages": []})
            assert status == 401, (wrong[:3], status, body)
            blob = json.dumps(body).lower()
            # The same body every time: nothing that separates "no such key" from "revoked".
            assert "revoked" not in blob and "expired" not in blob and "unknown key" not in blob
        assert upstream.state.count == before, "an unauthenticated request must do no upstream work"
    finally:
        sess.stop()


def test_the_anthropic_shape_is_served_by_the_same_session(tmp_path, upstream):
    """``/v1/messages`` in, an Anthropic Message out — from a fake llama-server that only speaks
    OpenAI. That translation is the reason a Claude-SDK tool can be pointed at a local Qwen."""
    path = model_file(tmp_path)
    client_key = "fl-" + "c" * 43
    sess = S.start(make_plan(str(path)), adapter=FakeAdapter(upstream.base_url), gateway=True,
                   api_keys=[client_key], rng=fixed_rng)
    try:
        status, body = call(f"{sess.anthropic_base_url}/v1/messages", key=client_key,
                            header="x-api-key",
                            payload={"model": "fleet", "max_tokens": 16,
                                     "messages": [{"role": "user", "content": "hi"}]})
        assert status == 200, body
        assert body.get("type") == "message" and body.get("role") == "assistant"
        assert body["content"][0]["text"] == "hello"
        assert upstream.state.last()["path"] == "/v1/chat/completions", \
            "the Anthropic route must be translated into the OpenAI one, not proxied verbatim"
    finally:
        sess.stop()


def test_a_real_keystore_can_be_passed_and_revocation_takes_effect_immediately(tmp_path, upstream):
    """The reason the gateway exists rather than only ``llama-server --api-key-file``.

    llama-server reads its keys once, at startup. A ForgeLoop keystore is read on every request, so
    a key revoked mid-session stops working on the very next one — with no restart, and with the
    model still loaded."""
    path = model_file(tmp_path)
    store = keys_mod.KeyStore(root=tmp_path / "store")
    record, plaintext = store.create("opencode on this laptop")
    sess = S.start(make_plan(str(path)), adapter=FakeAdapter(upstream.base_url), gateway=True,
                   api_keys=store, rng=fixed_rng)
    try:
        assert sess.key_ids() == [record.id]
        status, _ = call(f"{sess.openai_base_url}/models", method="GET", key=plaintext)
        assert status == 200

        # The gateway mirrors each request's counters into the keystore from its own worker thread,
        # and it does so AFTER the response has been written — so a client that has its answer can
        # still be racing that write. Waiting for it here is not politeness: `write_json` names its
        # temp file after the PID, so two writers inside one process share a path, and on Windows
        # `os.replace` over a handle another thread still holds raises PermissionError. That is a
        # real hazard for `forgeloop fleet keys revoke` run against a busy gateway; this test asserts
        # revocation, not concurrency, so it waits for the write to land first.
        assert settle(lambda: (store.get(record.id) or record).usage.requests >= 1), \
            "the gateway must mirror usage into the keystore"

        store.revoke(record.id)
        status, _ = call(f"{sess.openai_base_url}/models", method="GET", key=plaintext)
        assert status == 401, "a revoked key must fail on the next request, not after a restart"
        assert sess.key_ids() == [], "status must stop listing a key that no longer works"
    finally:
        sess.stop()


# =============================================================================================
# 2. The upstream's own lock: written 0600, presented upstream, removed on stop
# =============================================================================================
def test_the_api_key_file_is_written_0600_and_removed_when_the_session_stops(tmp_path, upstream):
    """The second lock, and its cleanup.

    The path is deterministic because the rng is injected: the key's public id names the file. The
    mode assertion is POSIX-only and says so — ``os.chmod`` on Windows toggles the read-only
    attribute and nothing else, which
    :func:`forgeloop.fleet.keys._restrict_file` documents at length; there, the protection is the
    ACL the 0700 cache directory hands down, which this test cannot meaningfully assert."""
    path = model_file(tmp_path)
    adapter = FakeAdapter(upstream.base_url)
    sess = S.start(make_plan(str(path)), adapter=adapter, gateway=True,
                   api_keys=["fl-" + "c" * 43], rng=fixed_rng)
    try:
        key_file = sess.api_key_file
        assert key_file is not None and key_file.is_file()
        assert key_file.parent == cache_root() / lc.API_KEY_DIR
        # The launcher was actually given it — the flag is what locks the server.
        assert adapter.key_files == [key_file]

        if os.name != "nt":
            mode = stat.S_IMODE(key_file.stat().st_mode)
            assert mode == 0o600, f"expected 0600, got {oct(mode)}"
            assert stat.S_IMODE(key_file.parent.stat().st_mode) == 0o700

        # llama.cpp's own parser would read exactly one key out of it, and it is NOT a client key.
        loaded = keys_mod.read_api_key_file(key_file)
        assert len(loaded) == 1
        assert loaded[0].startswith(keys_mod.KEY_PREFIX)
        assert loaded[0] != "fl-" + "c" * 43
        assert key_file.read_text(encoding="utf-8").startswith("#")
    finally:
        sess.stop()

    assert sess.api_key_file is not None, "the record of what was written survives the stop"
    assert not sess.api_key_file.exists(), "a plaintext key must not outlive the server it locked"


def test_the_gateway_presents_the_fleets_own_key_upstream_and_never_the_clients(tmp_path, upstream):
    """Defence in depth, proved from the upstream's point of view.

    Two things are asserted at once, and the second matters as much as the first: llama-server sees
    the fleet's internal key (so a process that finds the loopback port without it is refused), and
    it does **not** see the client's key — the client credential is consumed at the gateway, so a
    compromised model server learns nothing about who is calling."""
    path = model_file(tmp_path)
    client_key = "fl-" + "c" * 43
    sess = S.start(make_plan(str(path)), adapter=FakeAdapter(upstream.base_url), gateway=True,
                   api_keys=[client_key], rng=fixed_rng)
    try:
        internal = keys_mod.read_api_key_file(sess.api_key_file)[0]
        status, _ = call(f"{sess.openai_base_url}/chat/completions", key=client_key,
                         payload={"model": "fleet", "messages": [{"role": "user", "content": "x"}]})
        assert status == 200
        seen = upstream.state.last()
        assert seen["headers"].get("authorization") == f"Bearer {internal}"
        blob = json.dumps({"h": seen["headers"], "b": seen["body"].decode("utf-8", "replace")})
        assert client_key not in blob, "the client's credential must stop at the gateway"
    finally:
        sess.stop()


def test_a_build_without_the_flag_removes_the_useless_file_and_says_the_upstream_is_open(
        tmp_path, upstream):
    """An older llama.cpp has no ``--api-key-file``. The file then protects nothing, so it is
    deleted rather than left on disk, and the session says plainly what is not protected."""
    path = model_file(tmp_path)
    dropped = (f"{lc.API_KEY_FLAG} /some/path (this llama.cpp build's --help does not list it)",)
    adapter = FakeAdapter(upstream.base_url, dropped=dropped)
    sess = S.start(make_plan(str(path)), adapter=adapter, gateway=True,
                   api_keys=["fl-" + "c" * 43], rng=fixed_rng)
    try:
        assert sess.api_key_file is None
        written = adapter.key_files[0]
        assert written is not None and not written.exists()
        assert any("UNAUTHENTICATED" in note for note in sess.notes)
        assert sess.status(memory_sampler=sample).upstream_locked is False
        # ... and the gateway is still serving, because it is the lock that was actually asked for.
        assert sess.gateway is not None and sess.gateway.is_running
    finally:
        sess.stop()


def test_a_launcher_that_cannot_take_the_file_gets_a_note_not_a_crash(tmp_path, upstream):
    """Injected launchers and stub runtimes take one positional argument. Upstream auth is optional
    hardening: it degrades to a note, and it must not leave a written file behind."""
    path = model_file(tmp_path)
    adapter = FakeAdapter(upstream.base_url)

    def one_argument_launcher(config: InferenceConfig) -> RuntimeHandle:
        return adapter.launch(config)

    sess = S.start(make_plan(str(path)), adapter=adapter, launcher=one_argument_launcher,
                   gateway=True, api_keys=["fl-" + "c" * 43], rng=fixed_rng)
    try:
        assert sess.api_key_file is None
        assert any("UNAUTHENTICATED" in note for note in sess.notes)
        assert not (cache_root() / lc.API_KEY_DIR).exists() or \
            not list((cache_root() / lc.API_KEY_DIR).glob("*")), \
            "no key file may be left behind when it could not be wired up"
        assert sess.gateway is not None
    finally:
        sess.stop()


def test_the_key_file_survives_a_retry_after_an_oom(tmp_path, upstream):
    """The recovery ladder relaunches the same server. Deleting the lock between attempts would
    bring the second one up unauthenticated, so every attempt must carry the same file."""
    from forgeloop.fleet.runtimes.base import KIND_OOM

    path = model_file(tmp_path)
    oom = LaunchError(
        "llama-server exited during model load", kind=KIND_OOM,
        log_tail=["ggml_backend_cuda_buffer_type_alloc_buffer: allocating 4416.00 MiB on device 0 "
                  "failed: out of memory"],
        command=["llama-server"], returncode=1)
    adapter = FakeAdapter(upstream.base_url, failures=(oom,))
    sess = S.start(make_plan(str(path)), adapter=adapter, gateway=True,
                   api_keys=["fl-" + "c" * 43], rng=fixed_rng)
    try:
        assert sess.attempts == 2
        assert len(adapter.key_files) == 2
        assert adapter.key_files[0] == adapter.key_files[1] == sess.api_key_file
        assert sess.api_key_file.is_file()
    finally:
        sess.stop()
    assert not sess.api_key_file.exists()


def test_a_launch_that_never_succeeds_leaves_no_key_file_behind(tmp_path, upstream):
    """Nothing is running, so a plaintext key on disk protects nothing and is only a secret."""
    from forgeloop.fleet.runtimes.base import KIND_BINARY_MISSING

    path = model_file(tmp_path)
    fatal = LaunchError("llama-server could not be started", kind=KIND_BINARY_MISSING,
                        log_tail=["'llama-server' is not recognized as an internal or external "
                                  "command"],
                        command=["llama-server"], returncode=127)
    adapter = FakeAdapter(upstream.base_url, failures=(fatal,))
    with pytest.raises(FleetError):
        S.start(make_plan(str(path)), adapter=adapter, gateway=True,
                api_keys=["fl-" + "c" * 43], rng=fixed_rng)
    leftovers = list((cache_root() / lc.API_KEY_DIR).glob("*")) \
        if (cache_root() / lc.API_KEY_DIR).exists() else []
    assert leftovers == [], f"a failed launch left a plaintext key on disk: {leftovers}"


# =============================================================================================
# 3. A gateway that cannot bind must not orphan a model server
# =============================================================================================
def test_a_gateway_that_cannot_bind_stops_the_upstream(tmp_path, upstream):
    """**The expensive failure.** A port conflict that leaves llama-server running holds several
    gigabytes of VRAM until the user finds the pid — on a laptop that is the difference between "try
    a different port" and "reboot". So: take the port, start the session, and assert the runtime was
    stopped, its process is not alive, the key file is gone, and no listener survived."""
    path = model_file(tmp_path)
    holder, port = busy_port()
    adapter = FakeAdapter(upstream.base_url)
    try:
        with pytest.raises(FleetError) as excinfo:
            S.start(make_plan(str(path)), adapter=adapter, gateway=True,
                    api_keys=["fl-" + "c" * 43], gateway_port=port, rng=fixed_rng)

        assert "bind" in str(excinfo.value).lower()
        assert len(adapter.launched) == 1, "the model was launched before the gateway failed"
        assert len(adapter.stopped) == 1, "the model server must have been stopped"
        handle = adapter.stopped[0]
        assert handle.popen.alive is False, "the process must not survive the failed start"
        written = adapter.key_files[0]
        assert written is not None and not written.exists()
        assert gateway_threads() == []
    finally:
        holder.close()


def test_the_upstream_is_stopped_even_when_the_gateway_refuses_at_construction(tmp_path):
    """Not every gateway failure is a bind failure. A gateway constructed against a non-loopback
    upstream refuses immediately — and must still take the launched runtime down with it, because
    the cost of the leak is identical."""
    path = model_file(tmp_path)

    class RoutableAdapter(FakeAdapter):
        def launch(self, config: InferenceConfig, *,
                   api_key_file: Optional[Path] = None) -> RuntimeHandle:
            handle = super().launch(config, api_key_file=api_key_file)
            handle.base_url = "http://10.0.0.5:11455"  # not loopback: the gateway must refuse
            return handle

    adapter = RoutableAdapter("http://127.0.0.1:1")
    with pytest.raises(FleetError) as excinfo:
        S.start(make_plan(str(path)), adapter=adapter, gateway=True,
                api_keys=["fl-" + "c" * 43], rng=fixed_rng)
    assert "loopback" in str(excinfo.value).lower()
    assert len(adapter.stopped) == 1
    assert adapter.stopped[0].popen.alive is False


# =============================================================================================
# 4. Stopping actually stops
# =============================================================================================
def test_stop_is_idempotent_and_leaves_no_live_thread(tmp_path, upstream):
    """``threading.enumerate()`` is the assertion, because a gateway that survives its session is a
    port still answering for a model that is gone — and the process only notices at exit, if ever."""
    path = model_file(tmp_path)
    adapter = FakeAdapter(upstream.base_url)
    before = set(threading.enumerate())

    sess = S.start(make_plan(str(path)), adapter=adapter, gateway=True,
                   api_keys=["fl-" + "c" * 43], rng=fixed_rng)
    assert gateway_threads(), "the gateway must actually be serving on a thread"
    status, _ = call(f"{sess.openai_base_url}/models", method="GET", key="fl-" + "c" * 43)
    assert status == 200

    for _ in range(3):
        sess.stop()  # idempotent: three calls, one teardown
    assert len(adapter.stopped) == 1, "the runtime must be stopped exactly once"

    assert settle(lambda: gateway_threads() == []), \
        f"a gateway thread survived stop(): {gateway_threads()}"
    assert settle(lambda: set(threading.enumerate()) <= before | {threading.current_thread()}), \
        f"threads left behind: {set(threading.enumerate()) - before}"
    assert not sess.api_key_file.exists()


def test_stop_tears_the_gateway_down_before_the_runtime(tmp_path, upstream):
    """Order, asserted rather than assumed. Stopping the model first would leave the front door open
    and answering 502 — and the gateway's threads are what must go before the port they serve."""
    path = model_file(tmp_path)
    order: List[str] = []

    class OrderedAdapter(FakeAdapter):
        def stop(self, handle: RuntimeHandle) -> None:
            order.append("runtime")
            super().stop(handle)

    adapter = OrderedAdapter(upstream.base_url)
    sess = S.start(make_plan(str(path)), adapter=adapter, gateway=True,
                   api_keys=["fl-" + "c" * 43], rng=fixed_rng)
    real_stop = sess.gateway.stop

    def watched_stop(**kwargs):
        order.append("gateway")
        return real_stop(**kwargs)

    sess.gateway.stop = watched_stop  # type: ignore[method-assign]
    sess.stop()
    assert order == ["gateway", "runtime"]


def test_a_gateway_that_throws_on_stop_still_lets_the_runtime_go(tmp_path, upstream):
    """The ``finally`` that keeps a socket bug from costing somebody their GPU."""
    path = model_file(tmp_path)
    adapter = FakeAdapter(upstream.base_url)
    sess = S.start(make_plan(str(path)), adapter=adapter, gateway=True,
                   api_keys=["fl-" + "c" * 43], rng=fixed_rng)
    real_stop = sess.gateway.stop

    def broken_stop(**kwargs):
        real_stop(**kwargs)
        raise RuntimeError("the socket layer misbehaved")

    sess.gateway.stop = broken_stop  # type: ignore[method-assign]
    sess.stop()  # must not raise
    assert len(adapter.stopped) == 1
    assert not sess.api_key_file.exists()


def test_the_context_manager_closes_everything(tmp_path, upstream):
    path = model_file(tmp_path)
    adapter = FakeAdapter(upstream.base_url)
    with S.start(make_plan(str(path)), adapter=adapter, gateway=True,
                 api_keys=["fl-" + "c" * 43], rng=fixed_rng) as sess:
        key_file = sess.api_key_file
        assert sess.gateway.is_running
    assert not sess.gateway.is_running
    assert not key_file.exists()
    assert settle(lambda: gateway_threads() == [])


# =============================================================================================
# 5. The default path did not move
# =============================================================================================
def test_the_default_path_is_what_it_was(tmp_path, upstream):
    """Every existing caller — the ForgeLoop provider, ``fleet serve``, the assistant — goes through
    this path, and none of them passes a gateway argument. Nothing may have changed for them: no
    listener, no thread, no key, no file on disk, and the same URLs."""
    path = model_file(tmp_path)
    adapter = FakeAdapter(upstream.base_url)
    before = set(threading.enumerate())

    sess = S.start(make_plan(str(path)), adapter=adapter)
    try:
        assert sess.gateway is None
        assert sess.api_key_file is None
        assert adapter.key_files == [None], "no api-key-file may be wired on the default path"
        assert sess.openai_base_url == sess.handle.openai_base_url == f"{upstream.base_url}/v1"
        assert sess.api_base_url == sess.openai_base_url
        assert sess.upstream_openai_base_url == sess.openai_base_url
        assert sess.anthropic_base_url == "", "llama-server has no /v1/messages; '' is the truth"
        assert sess.auth_required is False
        assert sess.key_ids() == []
        assert set(threading.enumerate()) == before, "no thread may be started"
        assert not (cache_root() / lc.API_KEY_DIR).exists(), "nothing may be written to disk"

        block = sess.status(memory_sampler=sample).format()
        for marker in ("anthropic", "auth", "upstream", "gateway"):
            assert marker not in block.lower(), \
                f"the status block must be byte-identical to the pre-gateway one ({marker!r})"
        assert [line.split()[0] for line in block.splitlines()] == \
            ["model", "endpoint", "state", "speed", "context", "memory", "loaded", "note"]
        assert "provider: fleet" in sess.describe(memory_sampler=sample)
        assert "Anthropic" not in sess.describe(memory_sampler=sample)
    finally:
        sess.stop()
    assert gateway_threads() == []


def test_status_serializes_and_carries_ids_but_never_a_key(tmp_path, upstream):
    """``--json`` output is piped, pasted and committed. It may carry ids; it may never carry a key
    or a digest."""
    path = model_file(tmp_path)
    client_key = "fl-" + "c" * 43
    sess = S.start(make_plan(str(path)), adapter=FakeAdapter(upstream.base_url), gateway=True,
                   api_keys=[client_key], rng=fixed_rng)
    try:
        st = sess.status(memory_sampler=sample)
        blob = json.dumps(st.to_dict())  # must be JSON-serializable, Paths and all
        assert st.auth_required is True
        assert st.key_ids == [keys_mod.key_id_for(keys_mod.key_digest(client_key))]
        assert st.upstream_locked is True
        assert st.gateway_base_url and st.anthropic_base_url
        block = st.format()
        for marker in ("anthropic", "auth", "upstream"):
            assert marker in block.lower(), f"the status block must name {marker!r}"
        assert upstream.base_url in block, "the block must still name the model server behind it"
        assert client_key not in blob
        assert keys_mod.key_digest(client_key) not in blob
        internal = keys_mod.read_api_key_file(sess.api_key_file)[0]
        assert internal not in blob

        text = st.format() + "\n" + sess.describe(memory_sampler=sample) + "\n" + repr(sess)
        assert client_key not in text and internal not in text
        assert st.key_ids[0] in text, "the id is what a user needs in order to revoke the key"
    finally:
        sess.stop()


def test_a_keystore_that_uses_the_key_as_its_own_id_never_gets_it_printed(tmp_path, upstream):
    """A backstop for a third-party keystore. Ids are printed in terminals, logs and ``--json``; a
    store that derived one from the key itself would turn every status line into a leak."""
    class LeakyRecord:
        id = "fl-" + "c" * 43

        @staticmethod
        def is_usable() -> bool:
            return True

    class LeakyStore:
        @staticmethod
        def verify(presented: str) -> None:
            return None

        @staticmethod
        def list(*, include_revoked: bool = True) -> List[Any]:
            return [LeakyRecord()]

    path = model_file(tmp_path)
    sess = S.start(make_plan(str(path)), adapter=FakeAdapter(upstream.base_url), gateway=True,
                   api_keys=LeakyStore(), rng=fixed_rng)
    try:
        assert sess.key_ids() == []
        text = sess.status(memory_sampler=sample).format() + sess.describe(memory_sampler=sample)
        assert LeakyRecord.id not in text
    finally:
        sess.stop()


def test_the_upstream_lock_can_be_turned_off_deliberately(tmp_path, upstream):
    """``upstream_auth=False`` is an opt-out, and it must leave nothing on disk to clean up."""
    path = model_file(tmp_path)
    adapter = FakeAdapter(upstream.base_url)
    sess = S.start(make_plan(str(path)), adapter=adapter, gateway=True,
                   api_keys=["fl-" + "c" * 43], upstream_auth=False, rng=fixed_rng)
    try:
        assert sess.api_key_file is None
        assert adapter.key_files == [None]
        assert not (cache_root() / lc.API_KEY_DIR).exists()
        assert sess.status(memory_sampler=sample).upstream_locked is False
    finally:
        sess.stop()


# =============================================================================================
# Refusals — every one of them before the model is loaded
# =============================================================================================
class TestRefusals:
    def test_gateway_options_without_the_gateway_do_not_silently_do_nothing(self, tmp_path,
                                                                           upstream):
        path = model_file(tmp_path)
        adapter = FakeAdapter(upstream.base_url)
        with pytest.raises(FleetError) as excinfo:
            S.start(make_plan(str(path)), adapter=adapter, api_keys=["fl-" + "c" * 43])
        assert "gateway=True" in str(excinfo.value)
        assert adapter.launched == [], "nothing may be launched before the arguments make sense"

    def test_a_routable_host_needs_an_explicit_flag(self, tmp_path, upstream):
        path = model_file(tmp_path)
        adapter = FakeAdapter(upstream.base_url)
        with pytest.raises(FleetError) as excinfo:
            S.start(make_plan(str(path)), adapter=adapter, gateway=True,
                    api_keys=["fl-" + "c" * 43], host="0.0.0.0")
        message = str(excinfo.value)
        assert "other machines" in message and "allow_remote" in message
        assert adapter.launched == []

    def test_a_routable_host_needs_a_key_as_well_as_the_flag(self, tmp_path, upstream):
        path = model_file(tmp_path)
        adapter = FakeAdapter(upstream.base_url)
        with pytest.raises(FleetError) as excinfo:
            S.start(make_plan(str(path)), adapter=adapter, gateway=True, host="0.0.0.0",
                    allow_remote=True)
        message = str(excinfo.value)
        assert "unauthenticated" in message.lower() and "keys create" in message
        assert adapter.launched == []

    def test_one_string_is_not_a_list_of_keys(self, tmp_path, upstream):
        path = model_file(tmp_path)
        with pytest.raises(FleetError) as excinfo:
            S.start(make_plan(str(path)), adapter=FakeAdapter(upstream.base_url), gateway=True,
                    api_keys="fl-" + "c" * 43)
        assert "character by character" in str(excinfo.value)

    def test_a_mapping_of_names_to_keys_is_refused(self, tmp_path, upstream):
        """``list({"laptop": "fl-..."})`` is ``["laptop"]`` — the labels would become the keys."""
        path = model_file(tmp_path)
        with pytest.raises(FleetError) as excinfo:
            S.start(make_plan(str(path)), adapter=FakeAdapter(upstream.base_url), gateway=True,
                    api_keys={"opencode on this laptop": "fl-" + "c" * 43})
        assert "NAMES" in str(excinfo.value)

    def test_an_empty_key_list_is_not_quietly_no_auth(self, tmp_path, upstream):
        path = model_file(tmp_path)
        with pytest.raises(FleetError) as excinfo:
            S.start(make_plan(str(path)), adapter=FakeAdapter(upstream.base_url), gateway=True,
                    api_keys=[])
        assert "at least one key" in str(excinfo.value)

    def test_a_guessable_key_is_refused_and_never_echoed(self, tmp_path, upstream):
        path = model_file(tmp_path)
        with pytest.raises(FleetError) as excinfo:
            S.start(make_plan(str(path)), adapter=FakeAdapter(upstream.base_url), gateway=True,
                    api_keys=["hunter2"])
        message = str(excinfo.value)
        assert str(S.MIN_SUPPLIED_KEY_CHARS) in message
        assert "hunter2" not in message, "an exception message is a log line waiting to happen"

    def test_an_apikey_record_cannot_be_used_as_a_key(self, tmp_path, upstream):
        """The keystore holds only a hash. A record is not a credential and cannot become one."""
        path = model_file(tmp_path)
        store = keys_mod.KeyStore(root=tmp_path / "store")
        record, _plaintext = store.create("a key")
        with pytest.raises(FleetError) as excinfo:
            S.start(make_plan(str(path)), adapter=FakeAdapter(upstream.base_url), gateway=True,
                    api_keys=[record])
        assert "cannot recover the plaintext" in str(excinfo.value)

    def test_a_key_with_a_newline_is_refused(self, tmp_path, upstream):
        """A newline in a key forges a second entry in llama.cpp's --api-key-file."""
        path = model_file(tmp_path)
        with pytest.raises(FleetError) as excinfo:
            S.start(make_plan(str(path)), adapter=FakeAdapter(upstream.base_url), gateway=True,
                    api_keys=["fl-" + "c" * 20 + "\nfl-" + "d" * 20])
        assert "control character" in str(excinfo.value)


# =============================================================================================
# An unauthenticated gateway: allowed on loopback, and honest about it
# =============================================================================================
def test_a_loopback_gateway_without_keys_serves_and_says_it_is_unauthenticated(tmp_path, upstream):
    """A narrow convenience — it adds the Anthropic shape to an endpoint that was already open to
    everything on this machine — and it must never look like it is protected."""
    path = model_file(tmp_path)
    sess = S.start(make_plan(str(path)), adapter=FakeAdapter(upstream.base_url), gateway=True,
                   rng=fixed_rng)
    try:
        assert sess.auth_required is False
        status, _ = call(f"{sess.openai_base_url}/models", method="GET")
        assert status == 200, "no key is needed, because none was configured"
        st = sess.status(memory_sampler=sample)
        assert st.auth_required is False
        assert "NONE" in st.format()
    finally:
        sess.stop()


# =============================================================================================
# The llama.cpp end of the wire
# =============================================================================================
class TestLlamaCppFlag:
    """The command builder's half of the contract, tested where it is pure."""

    @staticmethod
    def caps(*, with_flag: bool = True):
        flags = ["--model", "--host", "--port", "--ctx-size", "--n-gpu-layers", "--alias"]
        if with_flag:
            flags.append(lc.API_KEY_FLAG)
        return lc.HelpCapabilities.declared(flags, valued=flags)

    @staticmethod
    def config(tmp_path: Path, **overrides) -> InferenceConfig:
        base = InferenceConfig(runtime="llama.cpp", model_path=str(tmp_path / "m.gguf"),
                               context=4096, gpu_layers=10, host="127.0.0.1", port=11455)
        return replace(base, **overrides) if overrides else base

    def test_the_file_flag_is_emitted_and_the_inline_flag_never_is(self, tmp_path):
        built = lc.build_argv(self.config(tmp_path), self.caps(),
                              api_key_file=tmp_path / "keys.txt")
        assert lc.API_KEY_FLAG in built.argv
        assert built.argv[built.argv.index(lc.API_KEY_FLAG) + 1] == str(tmp_path / "keys.txt")
        assert "--api-key" not in built.argv, "a key on a command line is readable by every process"

    def test_the_argv_is_unchanged_when_no_file_is_given(self, tmp_path):
        caps = self.caps()
        assert lc.build_argv(self.config(tmp_path), caps).argv == \
            lc.build_argv(self.config(tmp_path), caps, api_key_file=None).argv
        assert lc.API_KEY_FLAG not in lc.build_argv(self.config(tmp_path), caps).argv

    def test_a_build_without_the_flag_drops_it_loudly(self, tmp_path):
        built = lc.build_argv(self.config(tmp_path), self.caps(with_flag=False),
                              api_key_file=tmp_path / "keys.txt")
        assert lc.API_KEY_FLAG not in built.argv
        dropped = " ".join(built.dropped)
        assert lc.API_KEY_FLAG in dropped
        assert "ANY request" in dropped, "the consequence must be stated, not just the flag name"

    def test_a_credential_flag_cannot_be_smuggled_in_through_extra(self, tmp_path):
        """``extra`` is a passthrough, and a passthrough that will carry a secret onto a command
        line is a passthrough with a hole in it. The check reuses ``security.is_credential_like``
        rather than keeping a second list of names."""
        caps = lc.HelpCapabilities.declared(["--model", "--host", "--port", "--api-key",
                                             "--hf-token", "--ctx-size", "--n-gpu-layers"],
                                            valued=["--model", "--api-key", "--hf-token"])
        built = lc.build_argv(self.config(tmp_path, extra={"--api-key": "fl-secret-value-here",
                                                           "--hf-token": "hf_secret"}), caps)
        assert "--api-key" not in built.argv and "--hf-token" not in built.argv
        joined = " ".join(built.argv) + " ".join(built.dropped)
        assert "fl-secret-value-here" not in joined and "hf_secret" not in joined

    def test_the_path_is_deterministic_and_cannot_escape_its_directory(self, tmp_path):
        assert lc.api_key_file_path("abc123").name == \
            f"{lc.API_KEY_FILE_PREFIX}abc123{lc.API_KEY_FILE_SUFFIX}"
        escaped = lc.api_key_file_path("../../etc/passwd")
        assert escaped.parent == cache_root() / lc.API_KEY_DIR
        assert ".." not in escaped.name

    def test_removing_a_missing_file_is_a_success_not_an_exception(self, tmp_path):
        assert lc.remove_api_key_file(tmp_path / "never-existed.txt") is True
        assert lc.remove_api_key_file(None) is True

    # -- the sweep: what happens when a session never gets to run stop() --------------------
    def _plant(self, directory: Path, key_id: str, *, age_s: float) -> Path:
        """One abandoned key file, with its mtime pushed into the past."""
        path = lc.install_api_key_file(["fl-" + "z" * 40], key_id=key_id, root=directory)
        past = time.time() - age_s
        os.utime(path, (past, past))
        return path

    def test_an_abandoned_key_file_is_swept_and_a_fresh_one_is_not(self, tmp_path):
        """The hole: ``stop()`` covers every orderly end, and nothing covered a disorderly one.

        Reproduced against the real thing before this existed — ``taskkill /F`` on a live
        ``fleet serve`` process tree left ``run/llama-api-keys-*.txt``, a file of PLAINTEXT keys for
        a server that no longer existed, and nothing ever removed it: the run directory sits outside
        the cache subdirs ``fleet cache clear`` owns, so even that did not touch it.

        Both directions are asserted in one test on purpose, because the failure that matters is not
        "the sweep did nothing" — it is "the sweep deleted a live session's file", which would take
        that session's next relaunch down with it."""
        old = self._plant(tmp_path, "aaaaaaaaaaaa", age_s=lc.STALE_API_KEY_FILE_S * 2)
        fresh = lc.install_api_key_file(["fl-" + "y" * 40], key_id="bbbbbbbbbbbb", root=tmp_path)

        removed = lc.sweep_api_key_files(root=tmp_path)

        assert removed == [old]
        assert not old.exists()
        assert fresh.exists(), "a file written minutes ago belongs to a session that is still alive"

    def test_the_sweep_never_removes_the_file_it_was_told_to_keep(self, tmp_path):
        """``keep`` is what makes it safe to sweep immediately after installing.

        The kept file is aged past the threshold deliberately: without an explicit exemption, a
        session whose own file happened to be old — a relaunch from a plan cached yesterday — would
        delete the key it had just written and then refuse to start."""
        mine = self._plant(tmp_path, "cccccccccccc", age_s=lc.STALE_API_KEY_FILE_S * 3)
        theirs = self._plant(tmp_path, "dddddddddddd", age_s=lc.STALE_API_KEY_FILE_S * 3)

        removed = lc.sweep_api_key_files(root=tmp_path, keep=mine)

        assert removed == [theirs]
        assert mine.exists()

    def test_the_sweep_touches_nothing_that_is_not_a_key_file(self, tmp_path):
        """A glob is a blast radius. This one is pinned to the prefix AND the suffix, because the
        run directory is a place other things may one day be written."""
        bystanders = [tmp_path / "endpoint.json", tmp_path / "llama-api-keys-note.md",
                      tmp_path / "notes.txt"]
        for path in bystanders:
            path.write_text("keep me", encoding="utf-8")
            past = time.time() - lc.STALE_API_KEY_FILE_S * 5
            os.utime(path, (past, past))

        assert lc.sweep_api_key_files(root=tmp_path) == []
        assert all(path.exists() for path in bystanders)

    def test_the_sweep_survives_a_directory_that_is_not_there(self, tmp_path):
        """It runs on the launch path, so it may not fail a launch. A missing directory is the
        ordinary first-run case, not an error."""
        assert lc.sweep_api_key_files(root=tmp_path / "no-such-run-dir") == []

    def test_starting_a_gateway_session_sweeps_what_an_earlier_one_abandoned(self, tmp_path,
                                                                            upstream):
        """The wiring, not just the function: a real ``session.start(gateway=True)`` clears residue.

        A sweep nothing calls is exactly the defect class this batch was reviewed for — a security
        module fully written, fully tested and reached by nothing — so the call site gets its own
        test on real sockets rather than a unit test of the helper alone."""
        run_dir = cache_root() / lc.API_KEY_DIR
        abandoned = self._plant(run_dir, "eeeeeeeeeeee", age_s=lc.STALE_API_KEY_FILE_S * 2)
        assert abandoned.exists()

        path = model_file(tmp_path)
        sess = S.start(make_plan(str(path)), adapter=FakeAdapter(upstream.base_url), gateway=True,
                       api_keys=["fl-" + "c" * 43], rng=fixed_rng)
        try:
            assert not abandoned.exists(), "start() left another session's plaintext key on disk"
            assert sess.api_key_file is not None and sess.api_key_file.is_file(), \
                "the sweep must not have taken the file this launch just wrote"
        finally:
            sess.stop()

    def test_launch_refuses_when_the_key_file_is_missing(self, tmp_path):
        """A missing key file means the server would come up unauthenticated. Refusing is the only
        answer that does not hand the user a lock they believe is closed."""
        binary = tmp_path / "llama-server"
        binary.write_text("#!/bin/sh\n", encoding="utf-8")
        model = tmp_path / "m.gguf"
        model.write_bytes(b"GGUF")
        adapter = lc.LlamaCppAdapter(binary=str(binary))
        with pytest.raises(LaunchError) as excinfo:
            adapter.launch(self.config(tmp_path, model_path=str(model)), caps=self.caps(),
                           api_key_file=tmp_path / "gone.txt",
                           spawn=lambda argv, log: pytest.fail("nothing may be spawned"))
        assert "does not exist" in str(excinfo.value)


# =============================================================================================
# The ephemeral keystore, on its own
# =============================================================================================
class TestEphemeralKeyStore:
    def test_it_holds_no_plaintext_anywhere(self):
        key = "fl-" + "c" * 43
        store = S.EphemeralKeyStore([key])
        assert key not in repr(store)
        assert key not in json.dumps({k: str(v) for k, v in vars(store).items()})
        assert key not in json.dumps([r.public_dict() for r in store.list()])

    def test_verification_matches_the_real_store_id_for_id(self, tmp_path):
        """The same key must have the same public id here and in the on-disk store, or a status line
        and ``fleet keys list`` would be talking about different things."""
        real = keys_mod.KeyStore(root=tmp_path)
        record, plaintext = real.create("a key")
        ephemeral = S.EphemeralKeyStore([plaintext])
        assert ephemeral.key_ids() == [record.id]
        assert ephemeral.verify(plaintext).id == record.id

    def test_wrong_keys_and_junk_verify_to_none(self):
        store = S.EphemeralKeyStore(["fl-" + "c" * 43])
        for wrong in ("fl-" + "d" * 43, "", "   ", None, 12345, b"fl-bytes-not-str"):
            assert store.verify(wrong) is None

    def test_duplicates_collapse_and_emptiness_is_refused(self):
        key = "fl-" + "c" * 43
        assert S.EphemeralKeyStore([key, key]).active_count() == 1
        with pytest.raises(FleetError):
            S.EphemeralKeyStore([])

    def test_it_answers_the_gateways_remote_bind_question(self):
        """``Gateway.keystore_key_count`` calls ``list(include_revoked=False)`` and treats a store
        that will not answer as a refusal to bind anywhere routable."""
        from forgeloop.fleet.gateway.server import Gateway

        store = S.EphemeralKeyStore(["fl-" + "c" * 43, "fl-" + "d" * 43])
        gw = Gateway("http://127.0.0.1:11455", store)
        assert gw.keystore_key_count() == 2
