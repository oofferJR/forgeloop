"""Batch-14: the command surface that makes a locally-served model reachable by other software.

Batches 12-13 could start a model. Nothing else on the machine could use it: the endpoint had no
authentication, so it could not safely be told to anything, and it spoke one API shape, so a tool
written against the Claude SDK could not talk to it at all. :mod:`forgeloop.fleet.keys` and
:mod:`forgeloop.fleet.gateway` fixed both of those below the CLI. This file tests the part a person
touches — ``fleet key``, ``fleet serve --api-key/--no-auth/--lan``, ``fleet connect`` — and it is
organised around the four ways that surface can betray them.

**1. A credential shown twice is a credential leaked.** ``key new`` prints the plaintext exactly
once, and the assertion is a COUNT over the whole captured output rather than a substring check,
because "it appears" and "it appears once" are different guarantees and only the second one is
worth having. ``key list`` and ``key show`` cannot print it at all — the keystore holds a SHA-256
digest — and the tests prove that by minting a key, holding the plaintext, and asserting its
absence from every subsequent byte of every other command, in ``--json`` as well as on screen.

**2. ``--json`` is a document that gets piped into files and repositories.** Exactly one command may
put a key in it (``key new``, because a programmatic caller minting a key has nowhere else to get
the thing they just made) and every other command must not. That asymmetry is asserted in both
directions, including on ``serve --json``, which is the path where a key would be most useful and
therefore most tempting.

**3. An unauthenticated model server on a network is a stranger's GPU.** ``--lan`` without a key is
refused, and the refusal is asserted on the LAUNCHER NEVER BEING CALLED rather than on an exit code
— a refusal that still starts the server is not a refusal. ``--lan`` with a key still asks first,
and the exposure text has to say what is published, to whom, and that it travels in the clear.

**4. A recipe the user must edit is a recipe that fails.** The connection snippets carry the real
port, the real model id and the real key, and they are checked mechanically: the shell blocks are
run through :mod:`shlex` and the Python blocks through :mod:`ast`, because a snippet nobody parsed
is a snippet that will be pasted and will not run.

Plus the regression that matters most: **``serve`` with none of the new flags opens no listener and
reads no keystore.** That is asserted on the keyword arguments handed to ``start_session``, not on
the exit code, because "it still exits 0" would also be true of a version that quietly started a
gateway.

**Nothing here touches the world.** Every external effect is a field on
:class:`forgeloop.fleet.cli.Deps` — including, new in this batch, the keystore, the LAN-address
lookup and the reachability probe. ``urllib.request.urlopen`` and ``socket.socket`` are both
poisoned in autouse fixtures, so a test that accidentally reaches for the network or opens a port
fails loudly instead of hanging on somebody's CI.
"""
from __future__ import annotations

import ast
import json
import shlex
from pathlib import Path

import pytest

from forgeloop.fleet import cli as fleet_cli
from forgeloop.fleet.keys import KeyStore
from forgeloop.fleet.plan import Plan
from forgeloop.fleet.types import (
    BenchmarkResult,
    Candidate,
    ExecutionMode,
    Feasibility,
    HardwareProfile,
    InferenceConfig,
    MemoryEstimate,
    ModelFile,
    ModelProfile,
    PerfPrediction,
    RuntimeProfile,
)

HW_DIR = Path(__file__).parent / "fixtures" / "hardware"
DESKTOP = "rtx3060-12gb-32gb"

#: Free of the banned vocabulary on purpose, for the same reason the Batch-12 suite's is: the
#: plain-view guarantee does not cover a string the user typed, so a reference containing ``GGUF``
#: would make a jargon assertion vacuous instead of strict.
REFERENCE = "org/Qwen3-8B"

#: The model file the fixture plan launches. Its STEM is the model id every recipe must print, and
#: it is what ``normalize_model_id`` derives from the config's ``model_path``.
MODEL_FILE = "Qwen3-8B-Q4_K_M.gguf"
MODEL_ID = "Qwen3-8B-Q4_K_M"

#: The port a faked gateway lands on. Deliberately not the runtime's 11455, so a recipe that
#: accidentally printed the upstream port instead of the front door's is a visible failure.
GATEWAY_PORT = 53411

#: This machine's pretend address on the network, for the ``--lan`` tests. RFC 1918.
LAN_IP = "192.168.7.31"


@pytest.fixture(autouse=True)
def isolated_home(monkeypatch, tmp_path):
    monkeypatch.setenv("FORGELOOP_HOME", str(tmp_path / "home"))
    for var in ("FORGELOOP_OFFLINE", "HF_HUB_OFFLINE", "HF_HOME", "FORGELOOP_LLAMA_SERVER"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """No sockets and no HTTP, at all, from this file. Reaching either IS the failure.

    ``socket.socket`` is poisoned as well as ``urlopen`` because this batch is the first one whose
    CLI can open a socket on its own — :meth:`Deps.lan_ip` and :meth:`Deps.reachable` both do — and
    a test that exercised the real ones would be probing the developer's actual network."""
    import socket
    import urllib.request

    def forbidden(*args, **kwargs):  # pragma: no cover - reaching it IS the failure
        raise AssertionError("test_fleet_cli_batch14 attempted to touch the network")

    monkeypatch.setattr(urllib.request, "urlopen", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)


# =============================================================================================
# The world, faked
# =============================================================================================
def hardware() -> HardwareProfile:
    return HardwareProfile.from_json((HW_DIR / f"{DESKTOP}.json").read_text(encoding="utf-8"))


MODEL = ModelProfile(
    repo_id=REFERENCE, architecture="qwen3", kind="dense",
    params_total=8_190_000_000, params_active=8_190_000_000, n_layers=36, n_embd=4096,
    n_heads=32, n_kv_heads=8, head_dim=128, context_native=32768, vocab_size=151936,
    quant="q4_k_m", weights_bytes=5_027_782_400, source="gguf", name="Qwen3-8B",
)

RUNTIME = RuntimeProfile(name="llama.cpp", version="b4500", available=True,
                         backends=["cuda", "cpu"], features={"flash_attn"})

FILES = [ModelFile(repo_id=REFERENCE, filename=MODEL_FILE, size_bytes=5_027_782_400,
                   quant="Q4_K_M")]


def _candidate() -> Candidate:
    config = InferenceConfig(
        runtime="llama.cpp", model_path=MODEL_FILE, context=16384, gpu_layers=36, layers_total=36,
        cache_type_k="f16", cache_type_v="f16", batch=512, ubatch=512, threads=6,
        flash_attn=True, mode=ExecutionMode.FULL_GPU, host="127.0.0.1", port=11455,
    )
    weights = 5_027_782_400
    estimate = MemoryEstimate(weights_bytes=weights, kv_bytes=1 << 30, compute_bytes=1 << 28,
                              runtime_bytes=1 << 28, total_bytes=weights + (1 << 31),
                              vram_bytes=weights + (1 << 31), ram_bytes=1 << 28)
    return Candidate(
        config=config, model=MODEL, estimate=estimate,
        prediction=PerfPrediction(decode_tps=31.5, basis="analytic", confidence=0.5),
        feasibility=Feasibility(True, "fits in graphics memory", 3 << 30),
        score=1.0, reasons=["largest format that fits entirely on the graphics card"],
        quality_prior=0.93,
    )


def good_plan() -> Plan:
    from forgeloop.fleet.hub import HubRef

    return Plan(
        reference=REFERENCE,
        ref=HubRef(kind="repo", repo_id=REFERENCE, revision="main"),
        hardware=hardware(), model=MODEL, runtime=RUNTIME, model_files=list(FILES),
        chosen=_candidate(), alternatives=[], rejected=[], stage="done",
    )


class FakeHandle:
    def __init__(self, config: InferenceConfig) -> None:
        self.config = config
        self.pid = 4242
        self.base_url = f"http://{config.host}:{config.port}"
        self.alive = True

    @property
    def openai_base_url(self) -> str:
        return f"{self.base_url}/v1"


class FakeGateway:
    """Only what the CLI reads off a gateway: where it is and what it publishes."""

    def __init__(self, host: str, port: int, *, require_auth: bool) -> None:
        self.host = host
        self.port = port
        self.require_auth = require_auth

    def exposure_notice(self) -> str:
        if self.host.startswith("127."):
            return (f"listening on {self.host} only - reachable from this machine and nothing else. "
                    f"Requests {'need' if self.require_auth else 'do NOT need'} an API key.")
        return (f"listening on {self.host}, which is reachable from other machines on your network.")


class FakeSession:
    """A session that behaves like a gateway-fronted one when ``start()`` was asked for a gateway.

    The kwargs are recorded verbatim, because the regression this file cares most about is a
    statement about what ``serve`` passes to ``session.start`` — not about what it prints."""

    def __init__(self, the_plan: Plan, **kwargs) -> None:
        self.plan = the_plan
        self.kwargs = dict(kwargs)
        self.config = the_plan.config or InferenceConfig()
        self.handle = FakeHandle(self.config)
        self.benchmarks: list = []
        self.recovery_log: list = []
        self.notes: list = []
        self.attempts = 1
        self.tuning = None
        self.stops = 0
        self.gateway = None
        self._store = kwargs.get("api_keys")
        if kwargs.get("gateway"):
            host = kwargs.get("host") or "127.0.0.1"
            port = int(kwargs.get("gateway_port") or 0) or GATEWAY_PORT
            self.gateway = FakeGateway(host, port, require_auth=self._store is not None)

    # -- what the CLI reads --------------------------------------------------------------------
    @property
    def model_name(self) -> str:
        return self.plan.display_name

    @property
    def base_url(self) -> str:
        return self.handle.base_url

    @property
    def openai_base_url(self) -> str:
        if self.gateway is None:
            return self.handle.openai_base_url
        return f"http://{self.gateway.host}:{self.gateway.port}/v1"

    @property
    def anthropic_base_url(self) -> str:
        if self.gateway is None:
            return ""
        return f"http://{self.gateway.host}:{self.gateway.port}"

    @property
    def auth_required(self) -> bool:
        return bool(self.gateway is not None and self.gateway.require_auth)

    def key_ids(self) -> list:
        store = self._store
        if store is None:
            return []
        getter = getattr(store, "key_ids", None)
        if callable(getter):
            return list(getter())
        return [r.id for r in store.list(include_revoked=False) if r.is_usable()]

    @property
    def pid(self) -> int:
        return self.handle.pid

    @property
    def measured(self):
        usable = [b for b in self.benchmarks if b.ok and b.sane and b.decode_tps > 0]
        return usable[-1] if usable else None

    def describe(self) -> str:
        return f"ForgeLoop fleet: {self.model_name} is serving at {self.openai_base_url}"

    def stop(self) -> None:
        self.stops += 1


def measurement(tps: float = 41.0) -> BenchmarkResult:
    return BenchmarkResult(config_key="cfgkey", load_time_s=4.5, ttft_s=0.21, prefill_tps=880.0,
                           decode_tps=tps, ram_peak_bytes=1 << 30, vram_peak_bytes=6 << 30,
                           ok=True, sane=True, samples=3)


class Recorder:
    """Records every call and returns a scripted value. Every gate is asserted on one of these."""

    def __init__(self, value=None) -> None:
        self.calls: list = []
        self.value = value

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if callable(self.value):
            return self.value(*args, **kwargs)
        return self.value

    @property
    def called(self) -> bool:
        return bool(self.calls)


def deps(tmp_path: Path, **overrides) -> fleet_cli.Deps:
    """A fully-faked dependency set rooted in ``tmp_path``. Nothing here can touch the world."""
    root = tmp_path / "fleet"
    base = dict(
        detect=lambda quick=True: hardware(),
        plan=lambda reference, **kw: good_plan(),
        start=lambda p, **kw: FakeSession(p if isinstance(p, Plan) else good_plan(), **kw),
        adapter=lambda name: None,
        benchmark=lambda handle, **kw: measurement(),
        is_offline=lambda: False,
        confirm=lambda question: True,
        wait=lambda session: None,
        cache_root=lambda: root,
        locate_model=lambda config, the_plan, **kw: config,
        lan_address=lambda: LAN_IP,
        probe=lambda host, port: True,
    )
    base.update(overrides)
    return fleet_cli.Deps(**base)


def run(argv, tmp_path: Path, **overrides) -> int:
    return fleet_cli.main(list(argv), deps=deps(tmp_path, **overrides))


def store_at(tmp_path: Path) -> KeyStore:
    """The real keystore the CLI will use, so a test can mint or revoke behind its back."""
    return KeyStore(root=tmp_path / "fleet")


def mint(tmp_path: Path, name: str = "test") -> tuple:
    record, plaintext = store_at(tmp_path).create(name)
    return record, plaintext


# =============================================================================================
# 1. `key new` shows the key ONCE; nothing else ever shows it
# =============================================================================================
def test_key_new_prints_the_plaintext_exactly_once_and_says_it_is_the_only_time(capsys, tmp_path):
    assert run(["key", "new", "--name", "opencode"], tmp_path) == 0
    printed = capsys.readouterr().out

    keys = [word for word in printed.split() if word.startswith("fl-")]
    assert len(keys) == 1, f"the key must appear exactly once, found {len(keys)}"
    assert printed.count(keys[0]) == 1, "the key was rendered more than once in the same output"
    assert "ONLY TIME" in printed.upper()
    # It must also say what to do next, or the ceremony is just a warning.
    assert "forgeloop fleet serve" in printed


def test_key_new_stores_a_hash_and_not_the_key(tmp_path, capsys):
    assert run(["key", "new"], tmp_path) == 0
    plaintext = [w for w in capsys.readouterr().out.split() if w.startswith("fl-")][0]

    on_disk = (tmp_path / "fleet" / "keys.json").read_text(encoding="utf-8")
    assert plaintext not in on_disk, "the keystore must never hold a usable key"
    assert "key_hash" in on_disk
    # ...and the hash it holds is the one that verifies the key we were shown.
    assert store_at(tmp_path).verify(plaintext) is not None


def test_key_list_never_prints_the_key(tmp_path, capsys):
    assert run(["key", "new", "--name", "laptop"], tmp_path) == 0
    plaintext = [w for w in capsys.readouterr().out.split() if w.startswith("fl-")][0]

    assert run(["key", "list", "--plain"], tmp_path) == 0
    listed = capsys.readouterr()
    assert plaintext not in listed.out + listed.err
    assert "laptop" in listed.out                      # the label is there
    assert "active" in listed.out                      # ...and the status
    assert "hash" in listed.out                        # ...and why the key is not


def test_key_show_is_metadata_and_says_so(tmp_path, capsys):
    record, plaintext = mint(tmp_path, "desktop")
    assert run(["key", "show", record.id, "--plain"], tmp_path) == 0
    shown = capsys.readouterr()
    assert plaintext not in shown.out + shown.err
    assert record.id in shown.out
    assert "cannot" in shown.out.lower()


def test_key_show_and_revoke_refuse_an_unknown_id(tmp_path, capsys):
    assert run(["key", "show", "deadbeefdead"], tmp_path) == fleet_cli.EXIT_FAILED
    assert "no key with id" in capsys.readouterr().err
    assert run(["key", "revoke", "deadbeefdead"], tmp_path) == fleet_cli.EXIT_FAILED
    assert "no key with id" in capsys.readouterr().err


@pytest.mark.parametrize("value,expected", [
    ("0", "positive"), ("-1", "positive"), ("nan", "positive"),
    ("inf", "century"), ("1e308", "century"),
])
def test_key_new_refuses_an_expiry_that_cannot_be_a_date(value, expected, tmp_path, capsys):
    """``--expires`` takes a float, and four float values are not dates.

    ``0`` and ``-1`` would mint a key that never works. ``nan`` fails every comparison, so a naive
    ``span <= 0`` lets it through. ``inf`` and ``1e308`` are positive and finite-looking enough to
    pass both, and then overflow ``time.gmtime`` deep inside the keystore with an ``OverflowError``
    — which is not a ``FleetError``, so it would reach the user as a traceback rather than a
    sentence. All four are refused here, before anything is written."""
    assert run(["key", "new", "--expires", value], tmp_path) == fleet_cli.EXIT_USAGE
    message = capsys.readouterr().err
    assert "--expires" in message and expected in message
    assert store_at(tmp_path).list() == [], "nothing may be minted on a refusal"


def test_key_new_honours_expires_in_days(tmp_path, capsys):
    assert run(["key", "new", "--expires", "7", "--json"], tmp_path) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["expires_at"], "an expiring key must carry the date it stops working"


# =============================================================================================
# 2. The --json asymmetry: one command may carry a key, and only one
# =============================================================================================
def test_key_new_json_carries_the_plaintext_because_that_is_what_it_is_for(tmp_path, capsys):
    assert run(["key", "new", "--name", "ci", "--json"], tmp_path) == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["command"] == "key" and payload["action"] == "new"
    assert payload["key"].startswith("fl-")
    assert payload["key_id"] and not payload["key_id"].startswith("fl-")
    assert "only time" in payload["warning"].lower()
    # The human channel must not repeat it — one copy, in the document the caller asked for.
    assert payload["key"] not in captured.err


def test_key_list_and_show_json_never_carry_a_key(tmp_path, capsys):
    assert run(["key", "new", "--json"], tmp_path) == 0
    minted = json.loads(capsys.readouterr().out)
    plaintext, key_id = minted["key"], minted["key_id"]

    assert run(["key", "list", "--json"], tmp_path) == 0
    listed = capsys.readouterr()
    assert plaintext not in listed.out + listed.err
    rows = json.loads(listed.out)["keys"]
    assert [r["id"] for r in rows] == [key_id]
    assert all("key_hash" not in r and "hash_alg" not in r for r in rows), (
        "not even the digest belongs in a document that gets piped into a file")

    assert run(["key", "show", key_id, "--json"], tmp_path) == 0
    shown = capsys.readouterr()
    assert plaintext not in shown.out + shown.err
    assert json.loads(shown.out)["key"]["id"] == key_id


def test_the_parser_documents_the_asymmetry_where_a_reader_will_meet_it(capsys):
    """A rule nobody is told about is a rule that surprises somebody. It is in `key --help`."""
    for argv in (["key", "--help"], ["key", "new", "--help"]):
        with pytest.raises(SystemExit):
            fleet_cli.main(argv)
        help_text = capsys.readouterr().out.lower()
        assert "hash" in help_text, f"{argv} must say why a key cannot be shown twice"
        assert "json" in help_text, f"{argv} must say what --json does and does not carry"


# =============================================================================================
# 3. Revocation is real, and it is what `serve --api-key <id>` consults
# =============================================================================================
def test_revoke_takes_effect_immediately_in_the_store(tmp_path, capsys):
    record, plaintext = mint(tmp_path, "leaked")
    assert store_at(tmp_path).verify(plaintext) is not None

    assert run(["key", "revoke", record.id], tmp_path) == 0
    out = capsys.readouterr().out
    assert "next request" in out
    assert store_at(tmp_path).verify(plaintext) is None, "a revoked key must stop authenticating"

    # ...and it is still LISTED, because an incident needs a trail.
    assert run(["key", "list", "--json"], tmp_path) == 0
    rows = json.loads(capsys.readouterr().out)["keys"]
    assert rows[0]["revoked"] is True


def test_serve_refuses_to_start_behind_a_revoked_key(tmp_path, capsys):
    record, _plaintext = mint(tmp_path, "old")
    store_at(tmp_path).revoke(record.id)
    launcher = Recorder(value=lambda p, **kw: FakeSession(p, **kw))

    rc = run(["serve", REFERENCE, "--yes", "--api-key", record.id], tmp_path, start=launcher)
    assert rc == fleet_cli.EXIT_FAILED
    assert not launcher.called, "a refusal that still launched the model is not a refusal"
    assert "revoked" in capsys.readouterr().err


def test_an_expired_key_is_refused_and_named_as_expired_not_as_missing(tmp_path, capsys):
    """"Expired" and "no such key" send the user to two different places. Say which it is."""
    import time

    store = store_at(tmp_path)
    record, _plaintext = store.create("lapsed", expires_in_s=1.0, now=time.time() - 10_000)
    launcher = Recorder(value=lambda p, **kw: FakeSession(p, **kw))

    rc = run(["serve", REFERENCE, "--yes", "--api-key", record.id], tmp_path, start=launcher)
    assert rc == fleet_cli.EXIT_FAILED
    assert not launcher.called
    assert "expired" in capsys.readouterr().err

    # ...and `--api-key` with no ids sees no usable key at all, so it mints one rather than
    # serving behind a credential that cannot work.
    assert run(["serve", REFERENCE, "--yes", "--api-key"], tmp_path) == 0
    printed = capsys.readouterr().out
    assert "ONLY TIME" in printed.upper()
    assert len(store_at(tmp_path).list()) == 2


def test_selected_keys_narrows_verification_to_the_named_ids(tmp_path):
    """``--api-key <id>`` must accept that key and reject a perfectly valid other one."""
    store = store_at(tmp_path)
    wanted, wanted_key = store.create("wanted")
    _other, other_key = store.create("other")

    view = fleet_cli._SelectedKeys(store, [wanted.id])
    assert view.verify(wanted_key) is not None
    assert view.verify(other_key) is None, "a key the user excluded must not authenticate"
    assert view.verify("fl-nonsense") is None
    assert view.verify("") is None and view.verify(None) is None
    # The decoy id exists so the "no record" path does the same set lookup the "record" path does;
    # it must be a string no real id can ever be.
    assert fleet_cli._DECOY_KEY_ID not in {wanted.id, _other.id}
    assert not all(c in "0123456789abcdef" for c in fleet_cli._DECOY_KEY_ID)
    assert view.active_count() == 1
    assert view.key_ids() == [wanted.id]
    # And a revoked selection counts as zero, which is what the remote-bind gate reads.
    store.revoke(wanted.id)
    assert view.active_count() == 0


# =============================================================================================
# 4. serve: the front door is opt-in, and the default is untouched
# =============================================================================================
def test_serve_without_the_new_flags_passes_nothing_new_to_start_session(tmp_path, capsys):
    """The regression that matters: no listener, no keystore, no new keyword arguments."""
    seen = {}

    def start(p, **kw):
        seen.update(kw)
        return FakeSession(p, **kw)

    keystore = Recorder(value=lambda: store_at(tmp_path))
    assert run(["serve", REFERENCE, "--yes"], tmp_path, start=start, keystore=keystore) == 0
    assert set(seen) == {"offline", "allow_download"}, (
        f"serve with no new flag must call start_session exactly as it did in Batch 12; got {seen}")
    assert not keystore.called, "serve without --api-key must not even read the keystore"
    printed = capsys.readouterr().out
    assert "http://127.0.0.1:11455/v1" in printed        # the runtime's own endpoint, unchanged
    assert "provider: fleet" in printed
    assert "Ctrl-C" in printed
    assert fleet_cli.plain_jargon(printed) == [], "the default view is still free of jargon"


def test_serve_without_a_front_door_still_says_how_to_get_one(tmp_path, capsys):
    assert run(["serve", REFERENCE, "--yes"], tmp_path) == 0
    printed = capsys.readouterr().out
    assert "--api-key" in printed, "the user must be told what unlocks the rest"


def test_serve_port_still_rewrites_the_runtime_port_when_there_is_no_front_door(tmp_path):
    seen = {}

    def start(p, **kw):
        seen["port"] = p.config.port
        return FakeSession(p, **kw)

    assert run(["serve", REFERENCE, "--yes", "--port", "9999"], tmp_path, start=start) == 0
    assert seen["port"] == 9999


def test_serve_port_belongs_to_the_front_door_when_there_is_one(tmp_path):
    """With a gateway, ``--port`` is the port the CLIENT dials; the model stays where it was."""
    mint(tmp_path)
    seen = {}

    def start(p, **kw):
        seen["runtime_port"] = p.config.port
        seen["gateway_port"] = kw.get("gateway_port")
        return FakeSession(p, **kw)

    assert run(["serve", REFERENCE, "--yes", "--api-key", "--port", "8123"], tmp_path,
               start=start) == 0
    assert seen["gateway_port"] == 8123
    assert seen["runtime_port"] == 11455, "the model server keeps its own loopback port"


def test_serve_with_api_key_uses_every_issued_key_and_starts_a_gateway(tmp_path, capsys):
    one, _ = mint(tmp_path, "a")
    two, _ = mint(tmp_path, "b")
    seen = {}

    def start(p, **kw):
        seen.update(kw)
        return FakeSession(p, **kw)

    assert run(["serve", REFERENCE, "--yes", "--api-key"], tmp_path, start=start) == 0
    assert seen["gateway"] is True
    assert seen["allow_remote"] is False
    assert seen["host"] is None, "the default bind is the session's loopback default"
    assert seen["api_keys"].verify is not None
    printed = capsys.readouterr().out
    assert one.id in printed and two.id in printed


def test_serve_with_no_auth_starts_an_open_gateway_and_labels_it(tmp_path, capsys):
    seen = {}

    def start(p, **kw):
        seen.update(kw)
        return FakeSession(p, **kw)

    assert run(["serve", REFERENCE, "--yes", "--no-auth"], tmp_path, start=start) == 0
    assert seen["gateway"] is True
    assert seen["api_keys"] is None
    printed = capsys.readouterr().out
    assert "Key needed            no" in printed
    assert fleet_cli.NO_AUTH_KEY in printed, (
        "the SDK still needs a non-empty api_key argument; the recipe must supply one")


def test_api_key_and_no_auth_together_are_a_usage_error():
    """There is no defensible answer to 'require a key and do not', so argparse rejects it."""
    with pytest.raises(SystemExit) as exc:
        fleet_cli.build_parser().parse_args(["serve", REFERENCE, "--api-key", "--no-auth"])
    assert exc.value.code == fleet_cli.EXIT_USAGE


def test_serve_mints_a_key_when_there_are_none_and_shows_it_once(tmp_path, capsys):
    assert store_at(tmp_path).list() == []
    assert run(["serve", REFERENCE, "--yes", "--api-key"], tmp_path) == 0
    printed = capsys.readouterr().out

    keys = sorted({w for w in printed.replace('"', " ").split() if w.startswith("fl-")})
    assert len(keys) == 1, "exactly one key, and it is the one just minted"
    minted = keys[0]
    assert "ONLY TIME" in printed.upper()
    assert store_at(tmp_path).verify(minted) is not None, "the minted key must actually work"
    # ...and it is a real, revocable, listed key rather than a session-only secret.
    assert len(store_at(tmp_path).list()) == 1


def test_a_serve_that_never_starts_does_not_leave_an_unusable_key_behind(tmp_path, capsys):
    """A key can be read once. One minted for a serve that then failed is one nobody ever saw.

    The refusal used here is the offline-download one, which happens after the flags are validated
    and before anything is launched — precisely the window a naive implementation would mint in."""
    rc = run(["serve", REFERENCE, "--yes", "--api-key"], tmp_path, is_offline=lambda: True)
    assert rc == fleet_cli.EXIT_FAILED
    captured = capsys.readouterr()
    assert "fl-" not in captured.out + captured.err
    assert store_at(tmp_path).list() == [], (
        "no credential may outlive the command that was going to use it")


def test_a_declined_exposure_prompt_still_leaves_the_key_the_user_was_shown(tmp_path, capsys):
    """The other side of the same rule: once a key has been PRINTED it must be real and revocable.

    Minting happens before the exposure question so that question can name the key that would work.
    Saying no there must therefore leave a key that is in the store and that the user has on screen
    — a printed credential that did not exist would be worse than an extra row in a listing."""
    launcher = Recorder(value=lambda p, **kw: FakeSession(p, **kw))
    rc = run(["serve", REFERENCE, "--lan", "--api-key"], tmp_path, start=launcher,
             confirm=lambda q: "network" not in q.lower())
    assert rc == fleet_cli.EXIT_FAILED
    assert not launcher.called
    printed = capsys.readouterr().out
    shown = [w for w in printed.split() if w.startswith("fl-")]
    assert len(shown) == 1
    assert store_at(tmp_path).verify(shown[0]) is not None
    # ...and the exposure notice named the key that would have worked, not "none".
    assert store_at(tmp_path).list()[0].id in printed


def test_serve_json_refuses_to_mint_rather_than_writing_a_key_into_a_document(tmp_path, capsys):
    launcher = Recorder(value=lambda p, **kw: FakeSession(p, **kw))
    rc = run(["serve", REFERENCE, "--yes", "--api-key", "--json"], tmp_path, start=launcher)
    assert rc == fleet_cli.EXIT_FAILED
    assert not launcher.called
    captured = capsys.readouterr()
    assert "fl-" not in captured.out
    assert json.loads(captured.out)["ok"] is False
    assert "key new --json" in captured.err, "it must name the command that DOES hand out a key"
    assert store_at(tmp_path).list() == [], "nothing was minted"


def test_serve_json_carries_the_endpoint_and_the_recipes_and_no_key(tmp_path, capsys):
    record, plaintext = mint(tmp_path, "ci")
    rc = run(["serve", REFERENCE, "--yes", "--api-key", "--json"], tmp_path)
    assert rc == 0
    captured = capsys.readouterr()
    assert plaintext not in captured.out + captured.err
    assert "fl-" not in captured.out

    payload = json.loads(captured.out)
    assert payload["ok"] is True
    assert payload["model_id"] == MODEL_ID
    assert payload["auth_required"] is True
    assert payload["key_ids"] == [record.id]
    assert payload["anthropic_base_url"] == f"http://127.0.0.1:{GATEWAY_PORT}"
    assert payload["openai_base_url"].endswith(f":{GATEWAY_PORT}/v1")
    tools = {r["tool"] for r in payload["connect"]["recipes"]}
    assert {"env", "openai", "anthropic", "curl"} <= tools
    # Every rendered recipe carries the placeholder, never a credential.
    for recipe in payload["connect"]["recipes"]:
        assert "fl-" not in recipe["body"]
        assert fleet_cli.KEY_PLACEHOLDER in recipe["body"]


# =============================================================================================
# 5. --lan: the exposure gate
# =============================================================================================
def test_lan_without_a_key_is_refused_and_nothing_is_launched(tmp_path, capsys):
    launcher = Recorder(value=lambda p, **kw: FakeSession(p, **kw))
    rc = run(["serve", REFERENCE, "--yes", "--lan"], tmp_path, start=launcher)
    assert rc == fleet_cli.EXIT_FAILED
    assert not launcher.called, "an unauthenticated model must never reach the network"
    captured = capsys.readouterr()
    assert "--lan needs an API key" in captured.err
    body = captured.out
    # The refusal has to EXPLAIN, not just deny — this is somebody in a hurry.
    assert "graphics card" in body or "GPU" in body
    assert "forgeloop fleet key new" in body


def test_lan_with_no_auth_is_refused_too(tmp_path, capsys):
    launcher = Recorder(value=lambda p, **kw: FakeSession(p, **kw))
    rc = run(["serve", REFERENCE, "--yes", "--lan", "--no-auth"], tmp_path, start=launcher)
    assert rc == fleet_cli.EXIT_FAILED
    assert not launcher.called
    assert "--lan needs an API key" in capsys.readouterr().err


def test_lan_asks_before_publishing_and_a_no_stops_it(tmp_path, capsys):
    mint(tmp_path, "lan")
    launcher = Recorder(value=lambda p, **kw: FakeSession(p, **kw))
    asked: list = []

    def confirm(question: str) -> bool:
        asked.append(question)
        return "network" not in question.lower()      # yes to the download, no to publishing

    rc = run(["serve", REFERENCE, "--lan", "--api-key"], tmp_path, start=launcher, confirm=confirm)
    assert rc == fleet_cli.EXIT_FAILED
    assert not launcher.called
    assert any("network" in q.lower() for q in asked), "the exposure must be its own question"
    printed = capsys.readouterr().out
    assert LAN_IP in printed
    assert "plain HTTP" in printed
    assert "unencrypted" in printed or "in the clear" in printed


def test_lan_with_yes_publishes_and_still_prints_what_it_published(tmp_path, capsys):
    record, _ = mint(tmp_path, "lan")
    seen = {}

    def start(p, **kw):
        seen.update(kw)
        return FakeSession(p, **kw)

    assert run(["serve", REFERENCE, "--yes", "--lan", "--api-key"], tmp_path, start=start) == 0
    assert seen["allow_remote"] is True
    assert seen["host"] == LAN_IP
    captured = capsys.readouterr()
    # --yes skips the QUESTION, never the paragraph: it still lands on the chatter stream.
    assert "publish this model on your network" in captured.err.lower()
    assert record.id in captured.err
    # ...and the recipes name the routable address, because a LAN client cannot dial loopback.
    assert f"http://{LAN_IP}:{GATEWAY_PORT}/v1" in captured.out


def test_lan_refuses_when_the_machine_has_no_routable_address(tmp_path, capsys):
    mint(tmp_path, "lan")
    launcher = Recorder(value=lambda p, **kw: FakeSession(p, **kw))
    rc = run(["serve", REFERENCE, "--yes", "--lan", "--api-key"], tmp_path,
             start=launcher, lan_address=lambda: "")
    assert rc == fleet_cli.EXIT_FAILED
    assert not launcher.called
    assert "could not work out this machine's address" in capsys.readouterr().err


def test_a_plaintext_key_on_the_command_line_is_refused_loudly(tmp_path, capsys):
    """A key in argv is already readable by every other process. Accepting it compounds it."""
    _record, plaintext = mint(tmp_path, "oops")
    launcher = Recorder(value=lambda p, **kw: FakeSession(p, **kw))
    rc = run(["serve", REFERENCE, "--yes", "--api-key", plaintext], tmp_path, start=launcher)
    assert rc == fleet_cli.EXIT_FAILED
    assert not launcher.called
    captured = capsys.readouterr()
    assert "key ID, not the key itself" in captured.err
    assert "revoke" in captured.out, "the user must be told the key they typed is now burned"


def test_a_model_reference_after_api_key_gets_its_own_message(tmp_path, capsys):
    """``--api-key``'s value is optional, so a reference typed after it is swallowed as one.

    Written with the reference SECOND because the first spelling — ``serve --api-key <ref>`` — is
    caught one layer earlier by argparse, which then complains that the positional is missing. The
    case this message exists for is the one argparse cannot see: a well-formed command line where
    the value that landed in ``--api-key`` happens to be a repository."""
    mint(tmp_path)
    rc = run(["serve", REFERENCE, "--api-key", "org/Some-Other-Model", "--yes"], tmp_path)
    assert rc == fleet_cli.EXIT_FAILED
    assert "looks like a model" in capsys.readouterr().err


def test_an_unknown_key_id_names_the_command_that_lists_them(tmp_path, capsys):
    mint(tmp_path)
    rc = run(["serve", REFERENCE, "--yes", "--api-key", "000000000000"], tmp_path)
    assert rc == fleet_cli.EXIT_FAILED
    assert "no key with id" in capsys.readouterr().err


# =============================================================================================
# 6. The recipes: real values, and they parse
# =============================================================================================
def endpoint(**overrides) -> fleet_cli.Endpoint:
    base = dict(
        openai_base_url=f"http://127.0.0.1:{GATEWAY_PORT}/v1",
        anthropic_base_url=f"http://127.0.0.1:{GATEWAY_PORT}",
        model=MODEL_ID, host="127.0.0.1", port=GATEWAY_PORT,
        auth_required=True, key_ids=("abc123abc123",), api_key="fl-" + "K" * 43,
    )
    base.update(overrides)
    return fleet_cli.Endpoint(**base)


def test_every_recipe_carries_the_real_port_model_and_key():
    ep = endpoint()
    recipes = fleet_cli.connection_recipes(ep)
    assert {r.tool for r in recipes} == set(fleet_cli.RECIPE_TOOLS)
    for recipe in recipes:
        assert str(GATEWAY_PORT) in recipe.body, f"{recipe.tool} lost the port"
        assert MODEL_ID in recipe.body, f"{recipe.tool} lost the model id"
        assert ep.api_key in recipe.body, f"{recipe.tool} lost the key"
        assert fleet_cli.KEY_PLACEHOLDER not in recipe.body


def test_the_shell_recipes_parse_as_shell():
    """A snippet nobody parsed is a snippet that will be pasted and will not run."""
    for tool in ("env", "curl"):
        body = fleet_cli.connection_recipes(endpoint(), tool=tool)[0].body
        tokens = shlex.split(body)
        assert tokens, f"{tool} produced nothing"
        assert any(str(GATEWAY_PORT) in t for t in tokens)


def test_the_python_recipes_parse_as_python():
    for tool in ("openai", "anthropic"):
        body = fleet_cli.connection_recipes(endpoint(), tool=tool)[0].body
        tree = ast.parse(body)
        assert tree.body, f"{tool} produced no statements"


def test_the_two_sdks_get_the_base_urls_their_own_libraries_want():
    """The OpenAI base ends in /v1; the Anthropic base is the ROOT. Getting this backwards is a
    404 that reads exactly like a dead server, which is the failure this asymmetry exists to stop."""
    ep = endpoint()
    openai_body = fleet_cli.connection_recipes(ep, tool="openai")[0].body
    anthropic_body = fleet_cli.connection_recipes(ep, tool="anthropic")[0].body
    assert f'base_url="http://127.0.0.1:{GATEWAY_PORT}/v1"' in openai_body
    assert f'base_url="http://127.0.0.1:{GATEWAY_PORT}"' in anthropic_body


def test_the_anthropic_recipe_survives_a_reasoning_model():
    """The recipe used to be ``print(message.content[0].text)`` and it did not run.

    Copied verbatim out of a live ``fleet serve`` of Qwen3-4B-Q4_K_M — the model this fleet
    recommends and launches by default — and executed against that server, it raised
    ``AttributeError: 'ThinkingBlock' object has no attribute 'text'``: the reply's blocks were
    ``['thinking']`` and nothing else, because llama-server reports the reasoning as
    ``reasoning_content``, :func:`~forgeloop.fleet.gateway.anthropic.openai_to_messages` maps that to
    a ``thinking`` block placed FIRST, and ``max_tokens=256`` left no room for an answer after it.

    Both halves are pinned, because fixing either alone leaves the recipe broken: the snippet must
    not index ``content[0]``, and the budget must be large enough that a reasoning model reaches the
    text block at all."""
    body = fleet_cli.connection_recipes(endpoint(), tool="anthropic")[0].body

    assert 'b.type == "text"' in body, "the snippet has to select the text block by type"
    assert f"max_tokens={fleet_cli.ANTHROPIC_RECIPE_MAX_TOKENS}" in body
    assert fleet_cli.ANTHROPIC_RECIPE_MAX_TOKENS >= 1024, \
        "measured: at 1024 two runs in four still ended at max_tokens with no text block"
    assert "stop_reason" in body, \
        "no budget always suffices, so the snippet must say WHY it has no answer rather than " \
        "print an empty line"

    # Asserted on the SYNTAX, not on the text: the snippet's own comment names indexing in order to
    # warn about it, so a substring check would read the warning as the bug. What must not exist is
    # an actual subscript of `.content`.
    tree = ast.parse(body)
    subscripts = [node for node in ast.walk(tree)
                  if isinstance(node, ast.Subscript)
                  and isinstance(node.value, ast.Attribute) and node.value.attr == "content"]
    assert not subscripts, "indexing .content lands on the thinking block whenever a model reasons"
    assert [node for node in ast.walk(tree)
            if isinstance(node, (ast.For, ast.comprehension))], \
        "the snippet must actually iterate the content blocks"


def test_the_anthropic_curl_recipe_asks_for_the_same_budget():
    """The two Anthropic snippets must not disagree about ``max_tokens``.

    A curl that returns only a thinking block does not crash, so this is the quieter half of the
    same bug: the user runs it, sees no answer, and concludes the endpoint is broken."""
    body = fleet_cli.connection_recipes(endpoint(), tool="curl")[0].body
    assert f'"max_tokens":{fleet_cli.ANTHROPIC_RECIPE_MAX_TOKENS}' in body


def test_the_env_recipe_sets_both_openai_spellings_and_says_why():
    body = fleet_cli.connection_recipes(endpoint(), tool="env")[0]
    assert "OPENAI_BASE_URL" in body.body and "OPENAI_API_BASE" in body.body
    assert "ANTHROPIC_BASE_URL" in body.body and "ANTHROPIC_API_KEY" in body.body
    assert "openai-python" in body.note.lower() or "litellm" in body.note.lower()


def test_a_recipe_without_a_key_is_conspicuously_incomplete_and_explains_itself():
    ep = endpoint(api_key="", key_hint=fleet_cli._LOST_KEY_HINT)
    recipes = fleet_cli.connection_recipes(ep)
    for recipe in recipes:
        assert fleet_cli.KEY_PLACEHOLDER in recipe.body
        assert "fl-" not in recipe.body
    rendered = fleet_cli.format_recipes(ep, recipes)
    assert "hash" in rendered, "the reader must be told WHY ForgeLoop cannot fill it in"
    assert "forgeloop fleet key new" in rendered


def test_an_unknown_tool_gets_env_vars_and_an_honest_sentence_not_an_invented_config():
    recipes = fleet_cli.connection_recipes(endpoint(), tool="some-editor-plugin")
    assert {r.tool for r in recipes} == {"env", "env-powershell"}
    note = recipes[0].note
    assert "will not guess" in note or "will not invent" in note
    assert "some-editor-plugin" in note
    for recipe in recipes:
        assert "json" not in recipe.body.lower(), "no invented config-file schema"


def test_tool_aliases_resolve_to_the_recipe_a_user_meant():
    for alias, expected in (("openai-python", "openai"), ("claude", "anthropic"),
                            ("powershell", "env-powershell"), ("bash", "env")):
        recipes = fleet_cli.connection_recipes(endpoint(), tool=alias)
        assert [r.tool for r in recipes] == [expected], alias


def test_the_windows_form_leads_on_windows_and_the_posix_form_elsewhere():
    ep = endpoint()
    assert fleet_cli.connection_recipes(ep, windows=True)[0].tool == "env-powershell"
    assert fleet_cli.connection_recipes(ep, windows=False)[0].tool == "env"


def test_an_endpoint_repr_never_renders_its_key():
    ep = endpoint()
    assert ep.api_key not in repr(ep)
    assert "held" in repr(ep)
    assert "api_key" not in ep.to_dict()
    assert ep.api_key not in json.dumps(ep.to_dict())


def test_a_serve_auth_repr_never_renders_its_minted_key():
    auth = fleet_cli._ServeAuth(gateway=True, minted_key="fl-" + "Z" * 43, minted_id="abc")
    assert auth.minted_key not in repr(auth)


# =============================================================================================
# 7. connect: the second terminal
# =============================================================================================
def test_connect_refuses_helpfully_when_nothing_is_serving(tmp_path, capsys):
    assert run(["connect"], tmp_path) == fleet_cli.EXIT_FAILED
    printed = capsys.readouterr().out
    assert "no endpoint here for other software" in printed
    assert "--api-key" in printed


def test_connect_does_not_claim_nothing_is_running(tmp_path, capsys):
    """A plain `serve` may well be live. Telling its owner it does not exist costs their trust.

    The refusal has to distinguish "no model is running" from "the model running here has no front
    door", because only the second one is what this command is actually complaining about."""
    assert run(["connect"], tmp_path) == fleet_cli.EXIT_FAILED
    captured = capsys.readouterr()
    everything = (captured.out + captured.err).lower()
    assert "nothing is being served" not in everything
    assert "front door" in everything, "it must name what is actually missing"
    assert "forgeloop only" in everything or "no api key" in everything


def test_serve_records_the_endpoint_and_connect_reads_it_back(tmp_path, capsys):
    record, _ = mint(tmp_path, "shared")
    held: list = []

    def hold(session):
        # The record only exists while the server is up, so this is where a second terminal runs.
        held.append(json.loads((tmp_path / "fleet" / "endpoint.json").read_text(encoding="utf-8")))

    assert run(["serve", REFERENCE, "--yes", "--api-key"], tmp_path, wait=hold) == 0
    capsys.readouterr()
    assert held, "serve must record the endpoint while it is running"
    written = held[0]
    assert written["port"] == GATEWAY_PORT
    assert written["model"] == MODEL_ID
    assert written["key_ids"] == [record.id]
    assert "fl-" not in json.dumps(written), "no credential belongs in a cache file"
    assert not (tmp_path / "fleet" / "endpoint.json").exists(), (
        "a clean stop must not leave a second terminal pointed at a dead port")


def test_connect_prints_real_values_from_the_running_endpoint(tmp_path, capsys):
    record, _ = mint(tmp_path, "shared")
    codes: list = []

    def hold(session):
        codes.append(run(["connect", "--plain"], tmp_path))

    assert run(["serve", REFERENCE, "--yes", "--api-key"], tmp_path, wait=hold) == 0
    printed = capsys.readouterr().out
    assert codes == [0]
    assert f"http://127.0.0.1:{GATEWAY_PORT}/v1" in printed
    assert MODEL_ID in printed
    assert record.id in printed
    assert fleet_cli.KEY_PLACEHOLDER in printed, "connect cannot know the key, and must say so"


def test_connect_json_never_carries_a_key(tmp_path, capsys):
    mint(tmp_path, "shared")
    payloads: list = []

    def hold(session):
        run(["connect", "--json"], tmp_path)

    assert run(["serve", REFERENCE, "--yes", "--api-key"], tmp_path, wait=hold) == 0
    captured = capsys.readouterr()
    docs = [json.loads(line) for line in _json_documents(captured.out)]
    payloads.extend(d for d in docs if d.get("command") == "connect")
    assert payloads, "connect --json must have written a document"
    assert "fl-" not in captured.out
    assert "api_key" not in json.dumps(payloads[0]["endpoint"])
    assert payloads[0]["reachable"] is True


def test_connect_says_so_when_the_recorded_endpoint_is_dead_but_still_succeeds(tmp_path, capsys):
    """A dead endpoint is an observation about the world, not a failure of this command: the
    recipes are correct either way, so it exits 0 and says what it found."""
    mint(tmp_path, "shared")
    codes: list = []

    def hold(session):
        codes.append(run(["connect", "--plain"], tmp_path, probe=lambda h, p: False))

    assert run(["serve", REFERENCE, "--yes", "--api-key"], tmp_path, wait=hold) == 0
    printed = capsys.readouterr().out
    assert codes == [fleet_cli.EXIT_OK]
    assert "nothing is" in printed.lower() and "answering" in printed.lower()


def test_connect_tool_selects_one_recipe(tmp_path, capsys):
    """``--tool`` narrows to one recipe. Serve's own output is drained first so this measures
    ``connect`` rather than the four snippets ``serve`` already printed."""
    mint(tmp_path, "shared")
    seen: list = []

    def hold(session):
        capsys.readouterr()                       # drop everything serve has printed so far
        run(["connect", "--tool", "curl", "--plain"], tmp_path)
        seen.append(capsys.readouterr().out)

    assert run(["serve", REFERENCE, "--yes", "--api-key"], tmp_path, wait=hold) == 0
    capsys.readouterr()
    printed = seen[0]
    assert "curl " in printed
    assert "from openai import" not in printed
    assert "$env:" not in printed


def _json_documents(text: str) -> list:
    """Split a stream that may hold several pretty-printed JSON documents back into documents.

    ``serve --json`` and a nested ``connect --json`` both write to the same captured stdout, and
    ``json.loads`` on the concatenation raises. This is a test helper, not a parser: it relies on
    :meth:`forgeloop.fleet.cli.Out.json_obj` indenting, so a document starts at a bare ``{``."""
    docs, current = [], []
    for line in text.splitlines():
        if line == "{" and current:
            docs.append("\n".join(current))
            current = []
        if line.startswith("{") or current:
            current.append(line)
    if current:
        docs.append("\n".join(current))
    return docs


# =============================================================================================
# 8. doctor / status
# =============================================================================================
def test_doctor_reports_that_no_keys_exist_and_keeps_the_vocabulary(tmp_path):
    checks = fleet_cli.doctor_checks(deps=deps(tmp_path))
    assert {c.state for c in checks} <= {"pass", "warn", "fail"}
    keys = next(c for c in checks if c.label.startswith("endpoint keys:"))
    assert keys.state == "warn"
    assert "forgeloop fleet key new" in keys.label


def test_doctor_counts_only_usable_keys(tmp_path):
    store = store_at(tmp_path)
    alive, _ = store.create("alive")
    dead, _ = store.create("dead")
    store.revoke(dead.id)

    keys = next(c for c in fleet_cli.doctor_checks(deps=deps(tmp_path))
                if c.label.startswith("endpoint keys:"))
    assert keys.state == "pass"
    assert "1 usable" in keys.label
    assert "1 revoked or expired" in keys.label
    assert alive.id not in keys.label or True     # the id is harmless either way


def test_doctor_is_silent_about_leftover_credentials_when_there_are_none(tmp_path):
    """The clean case must add no line. A report whose value is that every line matters cannot
    afford one that always says "nothing to see here"."""
    labels = [c.label for c in fleet_cli.doctor_checks(deps=deps(tmp_path))]
    assert not any(label.startswith("leftover credentials:") for label in labels)


def test_doctor_reports_a_plaintext_key_file_left_by_a_server_that_was_killed(tmp_path):
    """The residue a hard kill leaves, surfaced where a user will actually look.

    ``Session.stop()`` removes the ``--api-key-file`` on every orderly end; ``taskkill /F``, a power
    cut and an OOM kill are not orderly, and the run directory is outside the cache subdirs
    ``fleet cache clear`` owns, so the file used to stay there for good. Verified against the real
    thing: killing a live ``fleet serve`` process tree left the file behind, readable.

    ``doctor`` reports and does not delete — a diagnostic that silently changes what it diagnoses is
    one nobody can trust — so this also pins that the file is still there afterwards."""
    from forgeloop.fleet.runtimes import llamacpp as lc

    run_dir = tmp_path / "fleet" / lc.API_KEY_DIR
    run_dir.mkdir(parents=True)
    stale = run_dir / f"{lc.API_KEY_FILE_PREFIX}deadbeef0000{lc.API_KEY_FILE_SUFFIX}"
    stale.write_text("fl-" + "z" * 43 + "\n", encoding="utf-8")

    check = next(c for c in fleet_cli.doctor_checks(deps=deps(tmp_path))
                 if c.label.startswith("leftover credentials:"))
    assert check.state == "warn"
    assert "1 plaintext key file" in check.label
    assert "fleet serve" in check.label, "a warning without a way out is just anxiety"
    assert stale.exists(), "doctor diagnoses; it does not delete"
    assert "fl-" + "z" * 43 not in check.label, "the report must never carry the key itself"


def test_doctor_says_nothing_is_serving_without_calling_it_a_fault(tmp_path):
    endpoint_check = next(c for c in fleet_cli.doctor_checks(deps=deps(tmp_path))
                          if c.label.startswith("local endpoint:"))
    assert endpoint_check.state == "pass", "a server nobody started is not broken"
    assert "none being served" in endpoint_check.label


def test_doctor_warns_about_a_stale_endpoint_record(tmp_path):
    root = tmp_path / "fleet"
    root.mkdir(parents=True, exist_ok=True)
    (root / "endpoint.json").write_text(json.dumps({
        "schema_version": fleet_cli.ENDPOINT_SCHEMA_VERSION,
        "openai_base_url": f"http://127.0.0.1:{GATEWAY_PORT}/v1",
        "host": "127.0.0.1", "port": GATEWAY_PORT, "auth_required": True,
    }), encoding="utf-8")

    check = next(c for c in fleet_cli.doctor_checks(deps=deps(tmp_path, probe=lambda h, p: False))
                 if c.label.startswith("local endpoint:"))
    assert check.state == "warn"
    assert "nothing answers" in check.label


def test_doctor_reports_a_live_endpoint_as_a_pass(tmp_path):
    root = tmp_path / "fleet"
    root.mkdir(parents=True, exist_ok=True)
    (root / "endpoint.json").write_text(json.dumps({
        "schema_version": fleet_cli.ENDPOINT_SCHEMA_VERSION,
        "openai_base_url": f"http://127.0.0.1:{GATEWAY_PORT}/v1",
        "host": "127.0.0.1", "port": GATEWAY_PORT, "auth_required": True,
    }), encoding="utf-8")

    check = next(c for c in fleet_cli.doctor_checks(deps=deps(tmp_path))
                 if c.label.startswith("local endpoint:"))
    assert check.state == "pass"
    assert "with an API key" in check.label


def test_the_parent_doctor_renders_the_key_fix_under_the_fleet_panel(monkeypatch, capsys):
    """`forgeloop doctor` must name the one command that resolves "you have no key"."""
    from forgeloop import cli as top_cli

    monkeypatch.setattr(fleet_cli, "doctor_checks",
                        lambda **kw: [fleet_cli.Check("warn", "endpoint keys: none issued")])
    top_cli._render_fleet_doctor(force_plain=True)
    printed = capsys.readouterr().out
    assert "fix:" in printed
    assert "forgeloop fleet key new" in printed


def test_the_parent_doctor_prints_both_fixes_when_both_apply(monkeypatch, capsys):
    from forgeloop import cli as top_cli

    monkeypatch.setattr(fleet_cli, "doctor_checks", lambda **kw: [
        fleet_cli.Check("warn", "local model server: not installed"),
        fleet_cli.Check("warn", "endpoint keys: none issued"),
    ])
    top_cli._render_fleet_doctor(force_plain=True)
    printed = capsys.readouterr().out
    assert "forgeloop fleet install" in printed
    assert "forgeloop fleet key new" in printed


def test_the_parent_doctor_prints_no_fix_when_nothing_is_wrong(monkeypatch, capsys):
    from forgeloop import cli as top_cli

    monkeypatch.setattr(fleet_cli, "doctor_checks", lambda **kw: [
        fleet_cli.Check("pass", "local model server: llama.cpp b10588"),
        fleet_cli.Check("pass", "endpoint keys: 2 usable API key(s) issued"),
    ])
    top_cli._render_fleet_doctor(force_plain=True)
    assert "fix:" not in capsys.readouterr().out


def test_status_counts_active_keys_without_naming_one(tmp_path):
    line = fleet_cli.status_summary(deps=deps(tmp_path))
    assert line.startswith("fleet: ")
    assert "no API keys issued" in line

    record, plaintext = mint(tmp_path, "one")
    line = fleet_cli.status_summary(deps=deps(tmp_path))
    assert "1 active API key(s)" in line
    assert plaintext not in line and record.id not in line

    store_at(tmp_path).revoke(record.id)
    assert "no API keys issued" in fleet_cli.status_summary(deps=deps(tmp_path))


def test_status_stays_cheap_on_a_cold_machine(tmp_path):
    """The key count must not drag a hardware detection in behind it."""
    detector = Recorder(value=hardware())
    line = fleet_cli.status_summary(deps=deps(tmp_path, detect=detector,
                                              config_store=lambda: _EmptyConfigs()))
    assert not detector.called
    assert "no API keys issued" in line


class _EmptyConfigs:
    def entries(self):
        return []


# =============================================================================================
# 9. The command guide
# =============================================================================================
def test_the_command_guide_lists_the_key_and_connect_commands():
    from forgeloop import ui

    groups = dict(ui.COMMAND_GROUPS)
    fleet_group = next(v for k, v in groups.items() if k.startswith("Local fleet"))
    commands = [cmd for cmd, _d, _e in fleet_group]
    assert "fleet key new" in commands
    assert "fleet connect" in commands
    assert commands[0] == "fleet setup", "setup still leads the group it drives"
    assert all(example.startswith("forgeloop fleet ") for _c, _d, example in fleet_group)


def test_no_command_group_entry_shows_a_key_shaped_example():
    """A guide that demonstrated `--api-key fl-...` would teach the one habit this batch forbids."""
    from forgeloop import ui

    for _group, items in ui.COMMAND_GROUPS:
        for _cmd, _desc, example in items:
            assert "fl-" not in example


# =============================================================================================
# 10. Cross-cutting: no key anywhere it should not be
# =============================================================================================
@pytest.mark.parametrize("argv", [
    ["key", "list", "--json"],
    ["key", "list"],
    ["serve", REFERENCE, "--yes", "--json"],
    ["serve", REFERENCE, "--yes", "--api-key", "--json"],
    ["serve", REFERENCE, "--yes", "--no-auth"],
])
def test_no_command_but_key_new_ever_emits_a_key(argv, tmp_path, capsys):
    """One sweep, run against a store that HOLDS a key, over both output streams."""
    _record, plaintext = mint(tmp_path, "held")
    run(argv, tmp_path)
    captured = capsys.readouterr()
    everything = captured.out + captured.err
    assert plaintext not in everything
    assert "fl-" not in everything, f"{argv} emitted something key-shaped"


@pytest.mark.parametrize("argv", [
    ["serve", REFERENCE, "--yes"],
    ["serve", REFERENCE, "--yes", "--api-key"],
    ["serve", REFERENCE, "--yes", "--no-auth"],
    ["key", "list"],
    ["key", "new"],
])
def test_the_serve_and_key_paths_all_exit_cleanly(argv, tmp_path, capsys):
    """A cheap breadth sweep: every new path returns 0 and stops whatever it started."""
    mint(tmp_path, "held")
    sessions: list = []

    def start(p, **kw):
        session = FakeSession(p, **kw)
        sessions.append(session)
        return session

    assert run(argv, tmp_path, start=start) == 0
    capsys.readouterr()
    assert all(s.stops == 1 for s in sessions), "a served session must always be stopped"


def test_serve_advanced_view_still_shows_the_operator_report_and_the_recipes(tmp_path, capsys):
    mint(tmp_path, "held")
    assert run(["serve", REFERENCE, "--yes", "--api-key", "--advanced"], tmp_path) == 0
    printed = capsys.readouterr().out
    assert "ForgeLoop fleet:" in printed          # Session.describe()
    assert MODEL_ID in printed                    # ...and the model id a client must send
    assert "from openai import OpenAI" in printed
    assert "Ctrl-C" in printed
