"""Batch 14 cross-module regressions — the seams between the keystore, the gateway and the CLI.

Every test here is a bug that was *found by running the thing*, not by reading it: five modules were
built in parallel against agreed interfaces, each one is well covered on its own, and the failures
all live in the gaps between them. They are grouped by the gap they belong to.

None of these needs a GPU, a model or a socket to a real server.
"""
from __future__ import annotations

import io
import json
import re
import threading
import time
from pathlib import Path

import pytest

from forgeloop.fleet import cli as fleet_cli
from forgeloop.fleet import keys as fk
from forgeloop.fleet import util as fu
from forgeloop.fleet.assistant import transcript as ft
from forgeloop.fleet.gateway import anthropic as ga
from forgeloop.fleet.gateway import server as gs


# =============================================================================================
# The keystore under a THREADED gateway
#
# The gateway is a ThreadingHTTPServer that mirrors per-key counters into the keystore from every
# worker thread, and the keystore is a read-modify-write over one JSON file. Nothing in either
# module's own tests puts those two facts together, and together they were broken: measured on
# Windows, 479 of 480 concurrent updates failed and the gateway logged "keystore refused a usage
# update: PermissionError" during a live run.
# =============================================================================================
def _store(tmp_path: Path) -> fk.KeyStore:
    return fk.KeyStore(root=tmp_path)


def test_the_temp_file_name_is_unique_per_call_not_per_process():
    """``<name>.tmp-<pid>`` is the same string in every thread of one process.

    Two threads writing one target then opened, wrote and replaced the SAME temp path. On Windows
    the loser gets ``PermissionError`` (the file is open in the other thread) or
    ``FileNotFoundError`` (the other thread already moved it away); on POSIX it is a silent content
    race. The pid keeps the name unique between processes and the counter within one."""
    seen = {fu._tmp_name_for(Path("keys.json")).name for _ in range(100)}
    assert len(seen) == 100, "every call must get its own temp name"
    assert all(n.startswith("keys.json.tmp-") for n in seen)


def test_write_text_atomic_survives_many_threads_writing_one_path(tmp_path):
    """The promise in the function's NAME, held against the load that used to break it.

    The unique temp name is necessary and is not sufficient, and the difference was measured rather
    than reasoned about. 480 threads writing one target on Windows: ``.tmp-<pid>`` + plain
    ``os.replace`` failed 480 times; a unique name alone still failed 458; a unique name plus the
    retrying replace still failed 455 — ``MoveFileEx`` onto a destination another thread is
    replacing raises ``PermissionError`` whatever the source is called, and 480 threads outlast any
    bounded retry. Serializing writers of the same path takes it to zero.

    ``KeyStore`` was already safe because it holds its own per-path lock around the whole
    read-modify-write. That is a property of that caller; this is a property of the function, and
    the function is the one whose name says "atomic"."""
    target = tmp_path / "hot.json"
    threads_n = 120
    start = threading.Barrier(threads_n)
    failures: list[str] = []

    def one(i: int) -> None:
        start.wait()
        try:
            fu.write_text_atomic(target, json.dumps({"writer": i}))
        except Exception as exc:  # noqa: BLE001 - the bug WAS an exception
            failures.append(f"{type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=one, args=(i,)) for i in range(threads_n)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert failures == [], f"{len(failures)} of {threads_n} concurrent writes failed"
    # Whole document, exactly one writer's — never a mixture, which is the quiet failure the
    # per-call temp name removes and which no exception would ever have reported.
    assert json.loads(target.read_text(encoding="utf-8"))["writer"] in range(threads_n)
    assert not list(tmp_path.glob("*.tmp-*")), "a failed write must not leave its temp file"


def test_concurrent_usage_updates_all_land(tmp_path):
    """The gateway's own concurrency, reproduced: many writers, several readers, one file."""
    store = _store(tmp_path)
    record, plaintext = store.create("racer")
    errors: list[str] = []
    stop = threading.Event()

    def writer():
        for _ in range(25):
            try:
                store.record_usage(record.id, requests=1, prompt_tokens=1)
            except Exception as exc:  # noqa: BLE001 - the bug WAS an exception
                errors.append(f"{type(exc).__name__}: {exc}")

    def reader():
        while not stop.is_set():
            try:
                store.verify(plaintext)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"reader {type(exc).__name__}: {exc}")

    readers = [threading.Thread(target=reader, daemon=True) for _ in range(3)]
    writers = [threading.Thread(target=writer) for _ in range(6)]
    for t in readers + writers:
        t.start()
    for t in writers:
        t.join()
    stop.set()
    for t in readers:
        t.join(timeout=2)

    assert errors == [], f"concurrent keystore access raised: {errors[:3]}"
    assert store.get(record.id).usage.requests == 6 * 25, "updates were lost, not merely delayed"


def test_a_read_and_a_write_of_one_store_do_not_race_each_other(tmp_path):
    """``verify()`` holding the file open is what made another thread's replace fail on Windows.

    The read path takes the same process-wide lock the writers do, so ForgeLoop's own threads
    cannot make each other fail. Asserted on behaviour (no exception, no lost update) rather than on
    the lock object, so a different implementation of the same guarantee still passes."""
    store = _store(tmp_path)
    record, plaintext = store.create("both")
    failures: list[str] = []

    def churn():
        for _ in range(40):
            try:
                store.touch(record.id)
                assert store.verify(plaintext) is not None
            except Exception as exc:  # noqa: BLE001
                failures.append(repr(exc))

    threads = [threading.Thread(target=churn) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert failures == []


def test_two_keystore_objects_for_one_file_share_a_lock(tmp_path):
    """Every method builds its own view of the world, so the lock cannot live on the instance."""
    a = fk.KeyStore(root=tmp_path)
    b = fk.KeyStore(path=tmp_path / fk.KEYS_FILENAME)
    assert fk._path_lock(a.path) is fk._path_lock(b.path)


def test_a_transient_read_failure_does_not_empty_the_store(tmp_path, monkeypatch):
    """An unreadable store means EVERY key stops working, so a momentary blip must not count.

    On Windows a reader that lands inside another writer's ``os.replace`` gets ``PermissionError``
    on a file that is fine a millisecond later; failing closed on that is a spurious 401, not a
    security property. Corruption is still fail-closed — that is asserted elsewhere."""
    store = _store(tmp_path)
    record, plaintext = store.create("blip")
    real = Path.read_text
    calls = {"n": 0}

    def flaky(self, *a, **kw):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise PermissionError(32, "being used by another process")
        return real(self, *a, **kw)

    monkeypatch.setattr(Path, "read_text", flaky)
    monkeypatch.setattr(fk, "READ_RETRY_INTERVAL_S", 0.001)
    assert store.verify(plaintext) is not None, "a transient read blip must not revoke every key"
    assert calls["n"] >= 3
    assert store.get(record.id) is not None


def test_a_genuinely_unreadable_store_still_fails_closed(tmp_path, monkeypatch, caplog):
    """The retry changes how long we wait before believing it, never whether we believe it."""
    store = _store(tmp_path)
    _record, plaintext = store.create("gone")

    def always(self, *a, **kw):
        raise PermissionError(13, "permission denied")

    monkeypatch.setattr(Path, "read_text", always)
    monkeypatch.setattr(fk, "READ_RETRY_S", 0.02)
    monkeypatch.setattr(fk, "READ_RETRY_INTERVAL_S", 0.001)
    assert store.verify(plaintext) is None
    assert store.list() == []


def test_a_revoke_cannot_be_undone_by_a_concurrent_usage_write(tmp_path):
    """The sequence that made revocation reversible.

    A writer reads the records (key active), a revoke lands, and the first writer then writes back
    the copy it read — resurrecting the key. The read and the write have to be inside ONE critical
    section for revocation to mean anything, which is the property the whole gateway rests on."""
    store = _store(tmp_path)
    record, plaintext = store.create("victim")
    revoked = threading.Event()
    resurrections: list[str] = []
    stop = threading.Event()

    def user():
        while not stop.is_set():
            store.record_usage(record.id, requests=1)
            if revoked.is_set() and store.verify(plaintext) is not None:
                resurrections.append("a revoked key authenticated")

    workers = [threading.Thread(target=user, daemon=True) for _ in range(4)]
    for t in workers:
        t.start()
    time.sleep(0.05)
    store.revoke(record.id)
    revoked.set()
    time.sleep(0.15)
    stop.set()
    for t in workers:
        t.join(timeout=2)

    assert resurrections == []
    assert store.get(record.id).is_revoked()
    assert store.verify(plaintext) is None


# =============================================================================================
# One owner per pattern
#
# The gateway, the keystore and the transcript scrubber each had their own idea of what a
# ForgeLoop key looks like, and of how to write a file atomically.
# =============================================================================================
def test_write_json_and_the_key_file_share_one_atomic_write(tmp_path):
    """Both are wrappers over :func:`forgeloop.fleet.util.write_text_atomic`, not copies of it."""
    assert "write_text_atomic" in fu.write_json.__doc__
    j = fu.write_json(tmp_path / "a.json", {"x": 1})
    k = fk.write_api_key_file(["fl-aaaa", "fl-bbbb"], tmp_path / "k.txt")
    assert json.loads(j.read_text(encoding="utf-8")) == {"x": 1}
    assert b"\r\n" not in k.read_bytes(), "llama.cpp's std::getline does not strip a trailing CR"
    assert list(tmp_path.glob("*.tmp-*")) == []


def test_the_gateway_log_scrubber_uses_the_keystores_pattern():
    """The gateway kept a private ``_KEYISH`` that had already drifted from the keystore's."""
    assert not hasattr(gs, "_KEYISH")
    assert gs.scrub("GET /v1/models?api_key=fl-canary-planted-key") == "GET /v1/models?<redacted>"
    assert gs.scrub("bearer fl-canary-planted-key") == f"bearer {fk.KEY_REDACTION}"
    assert fk.redact_keys("use fl-canary-planted-key now") == f"use {fk.KEY_REDACTION} now"


def test_a_forgeloop_key_is_redacted_from_a_transcript_by_shape():
    """The keystore's docstring named this omission as "a real, current gap". It is closed.

    The strict pattern, not the log scrubber's broad one: a transcript is prose, where
    over-redaction destroys content the user needs. A real key is 43 characters, so nothing real is
    missed; a deliberately short test key is not a secret."""
    assert fk.BARE_KEY_RE in ft.BARE_TOKEN_PATTERNS
    real = "fl-" + "A" * 43
    assert real not in ft.redact_text(f"my key is {real} ok")
    assert ft.REDACTED in ft.redact_text(f"my key is {real} ok")
    assert "fl-my-feature-branch" in ft.redact_text("on fl-my-feature-branch")


@pytest.mark.parametrize("status", [400, 401, 403, 404, 408, 413, 415, 422, 429, 499,
                                    500, 501, 502, 503, 504, 529])
def test_the_two_error_renderers_cannot_disagree(status):
    """Two modules, two copies of the HTTP-status -> error-type tables, six statuses of drift.

    The translator said a 503 was ``api_error`` while the gateway that actually emits 503s said
    ``overloaded_error``, and the OpenAI 5xx type differed too. The server owns the tables now (it
    has to: it must keep serving when the translator is missing, so the dependency can only point
    one way) and the translator imports them."""
    assert (gs.error_envelope(gs.STYLE_OPENAI, status=status, message="m")
            == ga.error_envelope(status, "m", dialect="openai"))
    assert (gs.error_envelope(gs.STYLE_ANTHROPIC, status=status, message="m")
            == ga.error_envelope(status, "m"))


def test_the_translator_still_loads_when_the_server_owns_the_tables():
    """The one-way dependency, asserted: the server must not import the optional translator."""
    src = Path(gs.__file__).read_text(encoding="utf-8")
    assert not re.search(r"^\s*from forgeloop\.fleet\.gateway\.anthropic import", src, re.M)
    assert not re.search(r"^\s*import forgeloop\.fleet\.gateway\.anthropic", src, re.M)
    assert ga.ANTHROPIC_ERROR_TYPES is gs.ANTHROPIC_ERROR_TYPES


# =============================================================================================
# The translator's declared status was thrown away
# =============================================================================================
def test_a_translation_failure_keeps_the_status_it_asked_for():
    """``AnthropicTranslationError`` carries a status "so the gateway never has to re-derive them".

    The gateway re-derived them anyway: every request-direction failure was flattened to 400 and
    every response-direction one to 502, whatever the translator said. The SDK on the other end
    branches on the status."""
    err = ga.AnthropicTranslationError("too big", status=413)
    assert gs._translator_status(err, default=400) == 413
    assert gs._translator_error_type(err) == "request_too_large"
    plain = ValueError("no opinion")
    assert gs._translator_status(plain, default=400) == 400
    assert gs._translator_error_type(plain) == ""


def test_a_translator_cannot_choose_an_arbitrary_status_line():
    """A translator is a plug-in object; the number it hands back is checked, not trusted."""
    for bogus in (200, 302, 999, -1, "413", None, float("nan")):
        exc = type("X", (Exception,), {"status": bogus})()
        assert gs._translator_status(exc, default=400) == 400


def test_a_translator_cannot_inject_an_arbitrary_error_type():
    """It lands verbatim in a JSON body sent to a client."""
    for bogus in ("a" * 200, "type; drop", "<script>", "", None, 7):
        exc = type("X", (Exception,), {"error_type": bogus})()
        got = gs._translator_error_type(exc)
        assert got == "" or (len(got) <= 48 and got.replace("_", "").isalnum())


# =============================================================================================
# `fleet serve --json` is the machine-readable handoff, and it never arrived
# =============================================================================================
def test_the_cli_flushes_every_line_it_writes():
    """``serve`` prints the endpoint and then blocks holding the model up, for hours.

    Python block-buffers a stream that is not a terminal, so without an explicit flush the whole
    document sits in an 8 KB userspace buffer until the process exits — and this one does not. Any
    consumer reading the endpoint back off the pipe waits forever on bytes that were written
    seconds ago. Measured before the fix: a child printing a document and sleeping delivered zero
    bytes for the whole sleep."""
    class CountingIO(io.StringIO):
        flushes = 0

        def flush(self):
            type(self).flushes += 1
            return super().flush()

    stream = CountingIO()
    out = fleet_cli.Out(json_mode=True, stdout=stream, stderr=io.StringIO())
    out.json_obj({"command": "serve", "openai_base_url": "http://127.0.0.1:1/v1"})
    assert CountingIO.flushes >= 1, "the JSON document must be flushed, not buffered"
    assert json.loads(stream.getvalue())["command"] == "serve"


def test_the_human_serve_output_is_flushed_too():
    """``forgeloop fleet serve <model> | tee session.log`` has the same problem."""
    class CountingIO(io.StringIO):
        flushes = 0

        def flush(self):
            type(self).flushes += 1
            return super().flush()

    stream = CountingIO()
    out = fleet_cli.Out(stdout=stream, stderr=io.StringIO(), plain=True)
    out.line("serving at http://127.0.0.1:1/v1")
    assert CountingIO.flushes >= 1


def test_a_stream_that_cannot_be_flushed_is_not_an_error():
    """Test doubles and closed pipes both refuse to flush; neither may take down a command."""
    class NoFlush:
        def write(self, _text):
            return 0

        def flush(self):
            raise ValueError("I/O operation on closed file")

    out = fleet_cli.Out(stdout=NoFlush(), stderr=NoFlush(), plain=True)
    out.line("still fine")
    out.note("still fine")
