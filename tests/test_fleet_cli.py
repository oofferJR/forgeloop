"""Batch-12: the ``forgeloop fleet`` command surface and the ``provider: fleet`` registry entry.

**Nothing here touches the world.** Every external effect the CLI can have is a field on
:class:`forgeloop.fleet.cli.Deps` — hardware detection, planning, launching, the Hub, the
benchmark, the two caches, the confirmation prompt, the wait-for-Ctrl-C — so every test drives
``main(argv, deps=...)`` with fakes and the whole file runs in milliseconds with no subprocess, no
socket, no GPU and no download. ``urllib.request.urlopen`` is poisoned in an autouse fixture, so a
test that accidentally reaches for the network fails loudly instead of hanging on someone's CI.

The plan under test is a REAL :class:`forgeloop.fleet.plan.Plan`, not a stub. That matters: the
default human view is mostly ``Plan.summary()``'s prose and the JSON view is exactly
``Plan.to_dict()``, so a fake plan object would test the renderer against itself and prove nothing
about what a user sees.

Five contracts, each corresponding to a way a CLI over an expensive subsystem goes wrong:

1. **The plain view stays plain.** :func:`~forgeloop.fleet.cli.plain_jargon` is run over the REAL
   rendered stdout of every default view. One "just this once" ``Q4_K_M`` in a table header and the
   whole promise of the default view is gone, so the promise is a test rather than a convention.
   The same check inverted proves ``--advanced`` still speaks the fleet's own vocabulary.
2. **``--json`` is a document, not a decoration.** Each command's stdout is parsed with
   ``json.loads`` and asserted to carry its documented keys, while the human chatter is checked to
   be on stderr where it cannot corrupt it.
3. **Consent gates the expensive things.** ``serve`` without ``--yes``, with a confirmation that
   says no, must not call the launcher at all. The test asserts on the launcher never being
   invoked, not merely on the exit code.
4. **Existing configs are untouched.** ``build_providers`` on a mock task and on an
   ``openai``-style config behaves exactly as before the fleet provider existed.
5. **One model, one server.** Two roles resolving to the same fleet entry share ONE session. On a
   single-GPU box the alternative is a second server that fails to allocate, so this is a
   correctness property and not an optimization.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from forgeloop.fleet import cli as fleet_cli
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
    Recommendation,
    RuntimeProfile,
)

HW_DIR = Path(__file__).parent / "fixtures" / "hardware"
DESKTOP = "rtx3060-12gb-32gb"

#: Deliberately free of the banned vocabulary, because the plain-view guarantee explicitly does NOT
#: cover strings the user typed (a repo really named ``...-GGUF`` is echoed verbatim so the "run
#: this next" hint can be copy-pasted). Using a clean reference keeps the test measuring ForgeLoop's
#: own prose, which is the thing the guarantee is about.
REFERENCE = "org/Qwen3-8B"


@pytest.fixture(autouse=True)
def isolated_home(monkeypatch, tmp_path):
    monkeypatch.setenv("FORGELOOP_HOME", str(tmp_path / "home"))
    for var in ("FORGELOOP_OFFLINE", "HF_HUB_OFFLINE", "HF_HOME", "FORGELOOP_LLAMA_SERVER"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    import urllib.request

    def forbidden(*args, **kwargs):  # pragma: no cover - reaching it IS the failure
        raise AssertionError("test_fleet_cli attempted a real network request")

    monkeypatch.setattr(urllib.request, "urlopen", forbidden)


@pytest.fixture(autouse=True)
def no_leftover_sessions():
    from forgeloop.providers import registry

    registry.reset_fleet_sessions()
    yield
    registry.reset_fleet_sessions()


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
                         backends=["cuda", "cpu"], features={"flash_attn", "kv_quant"})

FILES = [
    ModelFile(repo_id=REFERENCE, filename="Qwen3-8B-Q4_K_M.gguf",
              size_bytes=5_027_782_400, quant="Q4_K_M"),
    ModelFile(repo_id=REFERENCE, filename="Qwen3-8B-Q6_K.gguf",
              size_bytes=6_700_000_000, quant="Q6_K"),
    ModelFile(repo_id=REFERENCE, filename="Qwen3-8B-Q8_0.gguf",
              size_bytes=8_700_000_000, quant="Q8_0"),
]


def _candidate(filename: str, *, feasible: bool, margin: int, weights: int,
               tps: float = 31.5) -> Candidate:
    config = InferenceConfig(
        runtime="llama.cpp", model_path=filename, context=16384, gpu_layers=36, layers_total=36,
        cache_type_k="f16", cache_type_v="f16", batch=512, ubatch=512, threads=6,
        flash_attn=True, mode=ExecutionMode.FULL_GPU, host="127.0.0.1", port=11455,
    )
    estimate = MemoryEstimate(weights_bytes=weights, kv_bytes=1 << 30, compute_bytes=1 << 28,
                              runtime_bytes=1 << 28, total_bytes=weights + (1 << 31),
                              vram_bytes=weights + (1 << 31), ram_bytes=1 << 28)
    return Candidate(
        config=config, model=MODEL, estimate=estimate,
        prediction=PerfPrediction(decode_tps=tps, basis="analytic", confidence=0.5),
        feasibility=Feasibility(
            feasible,
            "fits in graphics memory" if feasible else "needs more graphics memory than there is",
            margin,
        ),
        score=1.0 if feasible else 0.0,
        reasons=["largest format that fits entirely on the graphics card"],
        quality_prior=0.93,
    )


def good_plan() -> Plan:
    """A successful plan over the desktop fixture: Q4_K_M wins, Q6_K is second, Q8_0 does not fit."""
    from forgeloop.fleet.hub import HubRef

    return Plan(
        reference=REFERENCE,
        ref=HubRef(kind="repo", repo_id=REFERENCE, revision="main"),
        hardware=hardware(),
        model=MODEL,
        runtime=RUNTIME,
        model_files=list(FILES),
        chosen=_candidate("Qwen3-8B-Q4_K_M.gguf", feasible=True, margin=3 << 30,
                          weights=5_027_782_400),
        alternatives=[_candidate("Qwen3-8B-Q6_K.gguf", feasible=True, margin=1 << 30,
                                 weights=6_700_000_000, tps=24.0)],
        rejected=[_candidate("Qwen3-8B-Q8_0.gguf", feasible=False, margin=-(2 << 30),
                             weights=8_700_000_000, tps=18.0)],
        stage="done",
    )


def failed_plan() -> Plan:
    return Plan(
        reference=REFERENCE,
        hardware=hardware(),
        model=MODEL,
        runtime=RUNTIME,
        error="every option needs more memory than this machine has",
        next_step="try a smaller model, or `forgeloop fleet recommend`",
        stage="screen",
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


class FakeSession:
    """Everything ``forgeloop.fleet.cli`` reads off a session, and nothing else."""

    def __init__(self, the_plan: Plan, **kwargs) -> None:
        self.plan = the_plan
        self.kwargs = dict(kwargs)
        self.config = the_plan.config or InferenceConfig()
        self.handle = FakeHandle(self.config)
        self.benchmarks: list[BenchmarkResult] = []
        self.recovery_log: list[str] = []
        self.notes: list[str] = []
        self.attempts = 1
        self.tuning = None
        self.stops = 0

    @property
    def model_name(self) -> str:
        return self.plan.display_name

    @property
    def base_url(self) -> str:
        return self.handle.base_url

    @property
    def openai_base_url(self) -> str:
        return self.handle.openai_base_url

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


def measurement(tps: float = 41.0, *, ok: bool = True, sane: bool = True) -> BenchmarkResult:
    return BenchmarkResult(config_key="cfgkey", load_time_s=4.5, ttft_s=0.21, prefill_tps=880.0,
                           decode_tps=tps, ram_peak_bytes=1 << 30, vram_peak_bytes=6 << 30,
                           ok=ok, sane=sane, samples=3)


class Recorder:
    """Records every call and returns a scripted value. The launch gate is asserted on this."""

    def __init__(self, value=None) -> None:
        self.calls: list[tuple] = []
        self.value = value

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if callable(self.value):
            return self.value(*args, **kwargs)
        return self.value

    @property
    def called(self) -> bool:
        return bool(self.calls)


def deps(**overrides) -> fleet_cli.Deps:
    """A fully-faked dependency set. Anything not overridden still cannot touch the world."""
    base = dict(
        detect=lambda quick=True: hardware(),
        plan=lambda reference, **kw: good_plan(),
        start=lambda p, **kw: FakeSession(p if isinstance(p, Plan) else good_plan(), **kw),
        hub=lambda: FakeHub(),
        recommend=lambda hw, pref, top_k=3: RECOMMENDATIONS[:top_k],
        adapter=lambda name: FakeAdapter(),
        benchmark=lambda handle, **kw: measurement(),
        config_store=lambda: FakeConfigStore(),
        bench_store=lambda: FakeBenchStore(),
        is_offline=lambda: False,
        confirm=lambda question: True,
        wait=lambda session: None,
        # `bench` resolves a cached config's model file before launching it. The fixture's weights
        # do not exist anywhere, so the default here is the identity — the REFUSAL path gets its own
        # test that injects a raising resolver rather than relying on a fixture side effect.
        locate_model=lambda config, the_plan, **kw: config,
    )
    base.update(overrides)
    return fleet_cli.Deps(**base)


class FakeHub:
    HITS = [
        {"id": "Qwen/Qwen3-8B-GGUF", "downloads": 120_000, "likes": 400, "gated": False,
         "tags": ["gguf"]},
        {"id": "somebody/qwen3-8b-gguf", "downloads": 900, "likes": 3, "gated": False,
         "tags": ["gguf"]},
    ]

    def __init__(self) -> None:
        self.queries: list[str] = []

    def search_models(self, query, *, limit=20, **kwargs):
        self.queries.append(query)
        return list(self.HITS)[:limit]


class FakeAdapter:
    name = "llama.cpp"

    def __init__(self) -> None:
        self.launched: list[InferenceConfig] = []
        self.stopped: list[object] = []

    def detect(self, **kwargs) -> RuntimeProfile:
        return RUNTIME

    def launch(self, config: InferenceConfig) -> FakeHandle:
        self.launched.append(config)
        return FakeHandle(config)

    def stop(self, handle) -> None:
        self.stopped.append(handle)


class FakeConfigStore:
    """A ConfigStore-shaped object. ``entry`` is what ``get`` returns (None = cold cache)."""

    entry = None
    stored: list = []

    def __init__(self, entry=None, entries=()) -> None:
        self.entry = entry
        self._entries = list(entries)

    def get(self, hardware_profile, model, runtime_name, runtime_version=""):
        return self.entry

    def entries(self):
        return list(self._entries)


class FakeBenchStore:
    def __init__(self, records=()) -> None:
        self._records = list(records)
        self.appended: list = []

    def records(self):
        return list(self._records)

    def append(self, hardware_profile, model, result, **kwargs):
        self.appended.append((model, result))
        return result


#: Fixtures for the `recommend` command.
#:
#: ``why`` and ``caveats`` here are written the way the REAL narrator writes them — full of format
#: tags, ``tok/s`` and ``VRAM`` — and that is the entire point. They used to be hand-written plain
#: English, which made ``test_default_view_contains_no_jargon[recommend]`` pass while the shipped
#: command leaked ``q4_k_m``, ``q5_k_m`` and ``tok/s`` into the default view: the fixture was
#: dodging the thing the test was for. A fixture for a sanitizer must contain what needs sanitizing.
RECOMMENDATIONS = [
    Recommendation(
        model_id="qwen3-8b", display_name="Qwen3-8B", reference="org/Qwen3-8B-GGUF",
        quant="Q4_K_M", score=0.81,
        capability={"code": 0.72}, expected=PerfPrediction(decode_tps=31.5, basis="analytic"),
        estimate=MemoryEstimate(vram_bytes=7 << 30, ram_bytes=1 << 28),
        why=["Qwen3-8B at Q4_K_M — scores 0.72 on your requested mix (code)",
             "Everything resident on the GPU: 7.0 GB of VRAM, 1.2 GB of the budget left over.",
             "8,192-token context, KV cache 512.0 MB."],
        caveats=["needs a ~4.6 GB download (size estimated from bits-per-weight)",
                 "~31.5 tok/s is comfortable for reading",
                 "GPU memory bandwidth was not detected; assumed a conservative 200 GB/s PRIOR.",
                 "capability numbers are hand-set priors, not measured benchmark results"],
    ),
    Recommendation(
        model_id="qwen3-4b", display_name="Qwen3-4B", reference="org/Qwen3-4B-GGUF",
        quant="Q6_K", score=0.66,
        capability={"code": 0.58}, expected=PerfPrediction(decode_tps=58.0, basis="analytic"),
        estimate=MemoryEstimate(vram_bytes=4 << 30, ram_bytes=1 << 28),
        why=["Qwen3-4B at Q6_K — twice the speed, at a smaller size"], caveats=[],
    ),
]


def run(argv, **overrides):
    """Drive ``main(argv)`` with fakes, in plain mode so assertions see the cell text."""
    return fleet_cli.main(list(argv) + ["--plain"], deps=deps(**overrides))


# =============================================================================================
# The plain-view contract
# =============================================================================================
def test_plain_jargon_detects_what_it_claims_to():
    """The checker itself must work, or every test that uses it is vacuous."""
    assert fleet_cli.plain_jargon("it fits on the graphics card at 31 tokens a second") == []
    assert "vram" in fleet_cli.plain_jargon("needs 7 GB of VRAM")
    assert "q4_k_m" in fleet_cli.plain_jargon("pick Q4_K_M")
    assert "gpu_layers" in fleet_cli.plain_jargon("set gpu_layers=36")
    # Word boundaries, not substrings: "single" must not trip the "ngl" rule.
    assert fleet_cli.plain_jargon("a single angle of attack") == []


def test_serve_refuses_before_downloading_when_there_is_no_local_server(capsys):
    """A launch that cannot happen must not spend the user's bandwidth first.

    ``fleet serve <ref> --yes`` on a machine with no llama-server used to download the entire model
    and only then discover the missing binary — a fact the plan already carried in
    ``plan.runtime.available`` and printed in its own notes. On a real 6 GB card this cost 2.4 GB
    before the failure."""
    from dataclasses import replace as _replace

    started = []
    plan_without_runtime = _replace(
        good_plan(),
        runtime=RuntimeProfile(name="llama.cpp", available=False,
                               notes="llama-server not found. Set FORGELOOP_LLAMA_SERVER."),
    )

    def _start(p, **kw):
        started.append(p)
        return FakeSession(good_plan(), **kw)

    rc = run(["serve", REFERENCE, "--yes"],
             plan=lambda reference, **kw: plan_without_runtime, start=_start)
    printed = capsys.readouterr().out
    assert rc == 1
    assert started == [], "serve started a session (and a download) it could not finish"
    assert "nothing was downloaded and nothing was started" in printed
    assert fleet_cli.plain_jargon(printed) == []


def test_optimize_refuses_on_the_same_precondition(capsys):
    from dataclasses import replace as _replace

    started = []
    plan_without_runtime = _replace(
        good_plan(), runtime=RuntimeProfile(name="llama.cpp", available=False))
    rc = run(["optimize", REFERENCE, "--yes"],
             plan=lambda reference, **kw: plan_without_runtime,
             start=lambda p, **kw: started.append(p))
    assert rc == 1
    assert started == []
    assert "nothing was downloaded" in capsys.readouterr().out


def test_a_present_runtime_is_not_blocked(capsys):
    """The guard must be a precondition check, not a new way to fail."""
    assert run(["serve", REFERENCE, "--yes"]) == 0


@pytest.mark.parametrize("argv", [
    ["scan"],
    ["plan", REFERENCE],
    ["model", REFERENCE],
    ["serve", REFERENCE, "--yes"],
    ["recommend"],
    ["cache"],
])
def test_default_view_contains_no_jargon(argv, capsys):
    rc = run(argv)
    assert rc == 0
    printed = capsys.readouterr().out
    assert printed.strip(), f"{argv[0]} printed nothing"
    assert fleet_cli.plain_jargon(printed) == [], (
        f"`fleet {argv[0]}` leaked jargon into the default view: "
        f"{fleet_cli.plain_jargon(printed)}"
    )


@pytest.mark.parametrize("argv,expected", [
    (["scan", "--advanced"], "vram"),
    (["plan", REFERENCE, "--advanced"], "gpu_layers"),
    (["model", REFERENCE, "--advanced"], "q4_k_m"),
])
def test_advanced_view_speaks_the_fleets_own_vocabulary(argv, expected, capsys):
    """The inverse of the plain-view test: ``--advanced`` is the debugging surface and must NOT be
    sanitized, or a user comparing it against llama.cpp's own flags cannot find anything."""
    assert run(argv) == 0
    printed = capsys.readouterr().out
    assert expected in fleet_cli.plain_jargon(printed), (
        f"`fleet {argv[0]} --advanced` did not mention {expected}: "
        f"{fleet_cli.plain_jargon(printed)}"
    )


# =============================================================================================
# scan
# =============================================================================================
def test_scan_json_carries_the_documented_keys(capsys):
    assert fleet_cli.main(["scan", "--json"], deps=deps()) == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["command"] == "scan"
    assert payload["ok"] is True
    assert payload["measured"] is False          # no --bench => bandwidth was NOT measured
    assert len(payload["fingerprint"]) == 12
    assert payload["hardware"]["gpus"][0]["name"] == "NVIDIA GeForce RTX 3060"
    assert payload["runtime"]["name"] == "llama.cpp"
    assert payload["cache_root"]
    # An unmeasured bandwidth stays null. A spec-sheet number here would be a fabricated measurement.
    assert payload["hardware"]["memory"]["measured_read_gbps"] is None


def test_scan_bench_asks_the_detector_to_measure(capsys):
    seen = {}

    def detect(quick=True):
        seen["quick"] = quick
        return hardware()

    assert fleet_cli.main(["scan", "--bench", "--json"], deps=deps(detect=detect)) == 0
    assert seen["quick"] is False, "--bench must run the slow, measuring detection"
    assert json.loads(capsys.readouterr().out)["measured"] is True


# =============================================================================================
# search
# =============================================================================================
def test_search_json_annotates_every_hit_with_a_labelled_guess(capsys):
    assert fleet_cli.main(["search", "qwen3", "--json", "--limit", "5"], deps=deps()) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == "search"
    assert payload["ok"] is True
    assert payload["query"] == "qwen3"
    assert payload["count"] == len(payload["results"]) == 2
    first = payload["results"][0]
    assert set(first) >= {"repo_id", "tier", "score", "downloads", "likes", "gated", "fit"}
    # The official repo must outrank the community copy of the same model.
    assert first["repo_id"] == "Qwen/Qwen3-8B-GGUF"
    # The verdict is a guess about a guess and says so in the record, not only in the prose.
    assert first["fit"]["basis"] == "estimated-from-name"
    assert first["fit"]["params_total"] == 8_000_000_000
    assert first["fit"]["verdict"] in {"fits_on_gpu", "fits_in_ram", "too_big", "unknown"}


def test_search_refuses_politely_when_offline(capsys):
    called = Recorder()
    rc = fleet_cli.main(["search", "qwen3"], deps=deps(is_offline=lambda: True, hub=called))
    assert rc == fleet_cli.EXIT_FAILED
    assert not called.called, "an offline search must not build a hub client at all"
    err = capsys.readouterr().err
    assert "offline" in err.lower()
    assert "FORGELOOP_OFFLINE" in err


def test_offline_flag_is_threaded_through_deps_not_the_environment(monkeypatch, capsys):
    """``--offline`` must not export FORGELOOP_OFFLINE into the process: this CLI runs inside
    ``forgeloop run`` and a leaked switch would silently disable the network for everything after
    it."""
    monkeypatch.delenv("FORGELOOP_OFFLINE", raising=False)
    rc = fleet_cli.main(["search", "qwen3", "--offline"], deps=deps(is_offline=lambda: False))
    assert rc == fleet_cli.EXIT_FAILED
    assert "FORGELOOP_OFFLINE" not in __import__("os").environ
    assert "offline" in capsys.readouterr().err.lower()


# =============================================================================================
# model
# =============================================================================================
def test_model_json_lists_every_option_with_the_planners_own_verdict(capsys):
    assert fleet_cli.main(["model", REFERENCE, "--json"], deps=deps()) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == "model"
    assert payload["ok"] is True
    assert payload["display_name"] == "Qwen3-8B"
    assert payload["source"] == "gguf"
    options = {o["quant"]: o for o in payload["options"]}
    assert set(options) == {"Q4_K_M", "Q6_K", "Q8_0"}
    assert options["Q4_K_M"]["chosen"] is True
    assert options["Q4_K_M"]["fits"] is True
    assert options["Q8_0"]["fits"] is False
    # Sizes came from the file listing, so they are facts and are marked as such.
    assert options["Q4_K_M"]["size_measured"] is True
    assert options["Q4_K_M"]["size_bytes"] == 5_027_782_400


def test_model_default_view_names_quality_not_formats(capsys):
    assert run(["model", REFERENCE]) == 0
    printed = capsys.readouterr().out
    assert "Q4_K_M" not in printed
    assert "balanced" in printed or "high quality" in printed
    assert "ForgeLoop would pick this" in printed


# =============================================================================================
# plan
# =============================================================================================
def test_plan_json_is_the_plans_own_document(capsys):
    assert fleet_cli.main(["plan", REFERENCE, "--json"], deps=deps()) == 0
    payload = json.loads(capsys.readouterr().out)
    for key in ("command", "ok", "stage", "error", "next_step", "offline", "display_name",
                "model", "runtime", "config", "estimate", "prediction", "download_bytes",
                "alternatives", "rejected", "notes"):
        assert key in payload, f"plan --json is missing the documented key {key!r}"
    assert payload["command"] == "plan"
    assert payload["ok"] is True
    assert payload["config"]["gpu_layers"] == 36
    assert payload["download_bytes"] == 5_027_782_400


def test_plan_that_cannot_run_exits_nonzero_and_says_why(capsys):
    rc = run(["plan", REFERENCE], plan=lambda reference, **kw: failed_plan())
    assert rc == fleet_cli.EXIT_FAILED
    printed = capsys.readouterr().out
    assert "cannot run" in printed
    assert "more memory than this machine has" in printed
    assert fleet_cli.plain_jargon(printed) == []


def test_plan_never_launches_anything():
    """`plan` is the thing you read BEFORE agreeing to anything, so it must have no teeth."""
    launcher = Recorder()
    assert run(["plan", REFERENCE], start=launcher) == 0
    assert not launcher.called


# =============================================================================================
# serve — the consent gate
# =============================================================================================
def test_serve_without_yes_does_not_launch_when_confirmation_is_declined(capsys):
    launcher = Recorder()
    rc = run(["serve", REFERENCE], start=launcher, confirm=lambda q: False)
    assert rc == fleet_cli.EXIT_FAILED
    assert not launcher.called, "a declined confirmation must not start a server"
    combined = capsys.readouterr()
    assert "nothing was downloaded and nothing was started" in combined.err
    assert "--yes" in combined.err
    # The user was shown the cost before being asked.
    assert "4.7 GB" in combined.out


def test_serve_asks_before_launching_and_launches_after_a_yes(capsys):
    questions: list[str] = []

    def confirm(question):
        questions.append(question)
        return True

    launcher = Recorder(value=lambda p, **kw: FakeSession(p, **kw))
    assert run(["serve", REFERENCE], start=launcher, confirm=confirm) == 0
    assert questions, "serve must ask before launching"
    assert launcher.called


def test_serve_with_yes_skips_the_question(capsys):
    def confirm(question):  # pragma: no cover - reaching it IS the failure
        raise AssertionError("--yes must not prompt")

    assert run(["serve", REFERENCE, "--yes"], confirm=confirm) == 0
    out = capsys.readouterr()
    assert "is running on this machine" in out.out
    # The plan is still SHOWN, just not gated behind a question.
    assert "about to start" in out.err


def test_serve_refuses_politely_when_offline_and_a_download_is_needed(capsys):
    launcher = Recorder()
    rc = run(["serve", REFERENCE, "--yes"], start=launcher, is_offline=lambda: True)
    assert rc == fleet_cli.EXIT_FAILED
    assert not launcher.called
    assert "offline" in capsys.readouterr().err.lower()


def test_serve_json_reports_the_endpoint_and_the_measurement(capsys):
    rc = fleet_cli.main(["serve", REFERENCE, "--yes", "--json"], deps=deps())
    assert rc == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["command"] == "serve"
    assert payload["ok"] is True
    # The /v1 suffix is what forgeloop.providers.openai_compatible needs; without it the endpoint
    # 404s in a way that looks like a dead server.
    assert payload["openai_base_url"].endswith("/v1")
    assert payload["base_url"] == "http://127.0.0.1:11455"
    assert payload["config"]["context"] == 16384
    assert payload["measured"]["decode_tps"] == 41.0
    assert payload["measured"]["sane"] is True
    # Human chatter stayed off stdout so the document parsed.
    assert "about to start" in captured.err


def test_serve_default_view_wires_the_user_up_without_naming_the_machinery(capsys):
    """The default running-server report is the CLI's own prose, not Session.describe() — that one
    is the operator view and names VRAM and the KV cache, which the plain view promises not to."""
    assert run(["serve", REFERENCE, "--yes"]) == 0
    printed = capsys.readouterr().out
    assert "http://127.0.0.1:11455/v1" in printed          # the /v1 endpoint, ready to paste
    assert "provider: fleet" in printed                     # ...and where to paste it
    assert "measured just now" in printed                   # the speed's provenance travels with it
    assert "Ctrl-C" in printed


def test_serve_advanced_view_uses_the_sessions_own_operator_report(capsys):
    class Loud(FakeSession):
        def describe(self):
            return "OPERATOR REPORT: VRAM 6.0 GB, KV cache f16"

    assert run(["serve", REFERENCE, "--yes", "--advanced"],
               start=lambda p, **kw: Loud(p, **kw)) == 0
    printed = capsys.readouterr().out
    assert "OPERATOR REPORT" in printed
    assert "vram" in fleet_cli.plain_jargon(printed)


def test_serve_no_bench_leaves_the_speed_an_estimate(capsys):
    benchmarker = Recorder(value=measurement())
    rc = fleet_cli.main(["serve", REFERENCE, "--yes", "--no-bench", "--json"],
                        deps=deps(benchmark=benchmarker))
    assert rc == 0
    assert not benchmarker.called
    assert json.loads(capsys.readouterr().out)["measured"] is None


def test_serve_port_flag_rewrites_the_chosen_configuration():
    seen = {}

    def start(p, **kw):
        seen["port"] = p.config.port
        return FakeSession(p, **kw)

    assert run(["serve", REFERENCE, "--yes", "--port", "9999"], start=start) == 0
    assert seen["port"] == 9999


def test_serve_stops_the_session_when_the_wait_returns():
    """The server the CLI started is the CLI's to clean up, including on the happy path."""
    sessions: list[FakeSession] = []

    def start(p, **kw):
        session = FakeSession(p, **kw)
        sessions.append(session)
        return session

    assert run(["serve", REFERENCE, "--yes"], start=start) == 0
    assert sessions and sessions[0].stops == 1


# =============================================================================================
# recommend
# =============================================================================================
def test_recommend_json_carries_the_documented_keys(capsys):
    assert fleet_cli.main(["recommend", "--use-case", "code,tools", "--top", "2", "--json"],
                          deps=deps()) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == "recommend"
    assert payload["ok"] is True
    assert payload["count"] == 2
    assert payload["profile"] == "balanced"
    assert payload["use_cases"] == {"code": 0.5, "tools": 0.5}
    first = payload["recommendations"][0]
    assert set(first) >= {"model_id", "display_name", "quant", "score", "capability", "expected",
                          "estimate", "why", "caveats"}
    assert first["expected"]["basis"] == "analytic"


def test_recommend_with_nothing_that_fits_says_so_and_exits_nonzero(capsys):
    rc = run(["recommend"], recommend=lambda hw, pref, top_k=3: [])
    assert rc == fleet_cli.EXIT_FAILED
    printed = capsys.readouterr().out
    assert "--make-it-run" in printed
    assert fleet_cli.plain_jargon(printed) == []


def test_make_it_run_unlocks_the_extreme_modes():
    """``--make-it-run`` is not just a profile name: it is the only thing that sets
    ``allow_extreme``, and a user who typed it has said they would rather be slow than stopped."""
    seen = {}

    def recommend(hw, pref, top_k=3):
        seen["profile"] = pref.profile.value
        seen["extreme"] = pref.allow_extreme
        return RECOMMENDATIONS[:1]

    assert run(["recommend", "--make-it-run"], recommend=recommend) == 0
    assert seen == {"profile": "make_it_run", "extreme": True}


# =============================================================================================
# optimize
# =============================================================================================
def _tuned_session(p, **kw):
    from forgeloop.fleet.autotune import TuningReport, Trial

    session = FakeSession(p, **kw)
    session.benchmarks.append(measurement(48.0))
    session.tuning = TuningReport(
        trials=[Trial(config=session.config, result=measurement(48.0), source="seed", round=0)],
        winner=session.config,
        winner_result=measurement(48.0),
        baseline_result=measurement(40.0),
        rounds=1,
        stopped_because="budget exhausted",
        elapsed_s=61.0,
    )
    return session


def test_optimize_passes_the_budget_and_the_stores_to_the_session(capsys):
    seen = {}

    def start(p, **kw):
        seen.update(kw)
        return _tuned_session(p, **kw)

    assert run(["optimize", REFERENCE, "--budget", "45", "--yes"], start=start) == 0
    assert seen["autotune_budget_s"] == 45.0
    assert callable(seen["benchmarker"])
    # Both halves of the persistence pair are handed over: the append-only log AND the winner store.
    assert seen["store"].bench is not None and seen["store"].config is not None


def test_optimize_json_reports_measured_improvement(capsys):
    rc = fleet_cli.main(["optimize", REFERENCE, "--yes", "--json"],
                        deps=deps(start=_tuned_session))
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == "optimize"
    assert payload["ok"] is True
    assert payload["stopped_because"] == "budget exhausted"
    assert payload["improvement"] == pytest.approx((48.0 - 40.0) / 40.0)
    assert payload["measured"]["decode_tps"] == 48.0
    assert payload["trials"][0]["source"] == "seed"


def test_optimize_declined_launches_nothing(capsys):
    launcher = Recorder()
    rc = run(["optimize", REFERENCE], start=launcher, confirm=lambda q: False)
    assert rc == fleet_cli.EXIT_FAILED
    assert not launcher.called


# ---------------------------------------------------------------------------------------------
# optimize: the run where every stopwatch worked and every verdict failed
#
# This is the shape a reasoning model produced before batch 14 fixed the harness, and it is the
# shape a genuinely broken quantization produces now. The three claims below are the three
# separate lies the old view told about it.
# ---------------------------------------------------------------------------------------------
def _insane_session(p, **kw):
    """A session whose every trial was TIMED at 26 tok/s and failed its sanity check."""
    from forgeloop.fleet.autotune import TuningReport, Trial

    session = FakeSession(p, **kw)
    bad = measurement(26.4, sane=False)
    bad.error = "sanity checks failed -> arithmetic: FAIL (said '')"
    session.benchmarks.append(bad)
    session.tuning = TuningReport(
        trials=[Trial(config=session.config, result=bad, source="seed", round=0)],
        winner=session.config,
        winner_result=None,
        baseline_result=bad,
        rounds=0,
        stopped_because="no seeded configuration produced a usable measurement",
        elapsed_s=61.0,
        saved_entry=None,
        not_saved_because=("1 configuration(s) were timed but failed the sanity check, and "
                           "ForgeLoop does not save a configuration whose output it does not trust"),
    )
    return session


def test_optimize_does_not_claim_it_failed_to_time_something_it_timed(capsys):
    rc = run(["optimize", REFERENCE, "--yes"], start=_insane_session)
    assert rc == 0
    out = capsys.readouterr().out
    assert "could not time the starting point" not in out
    assert "failed its sanity check" in out
    assert "26" in out, "a real measurement must still be shown to the user"


def test_optimize_does_not_claim_a_save_that_did_not_happen(capsys):
    rc = run(["optimize", REFERENCE, "--yes"], start=_insane_session)
    assert rc == 0
    out = capsys.readouterr().out
    assert "Not saved" in out
    assert "Saved            the next start" not in out
    assert "uses ForgeLoop's estimate" in out


def test_optimize_json_separates_measured_from_timed_and_reports_the_save(capsys):
    rc = fleet_cli.main(["optimize", REFERENCE, "--yes", "--json"],
                        deps=deps(start=_insane_session))
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["measured"] is None, "nothing sane was measured"
    assert payload["timed"]["decode_tps"] == 26.4, "but a stopwatch did run"
    assert payload["saved"] is False
    assert payload["saved_key"] is None
    assert "sanity check" in payload["not_saved_because"]
    assert "failed its sanity check" in payload["improvement_reason"]
    assert payload["trials"][0]["verdict"] == "unsane"


def test_optimize_stays_plain_even_when_it_has_bad_news(capsys):
    """The new "we timed it and are throwing it away" text is the hardest thing to say plainly.

    The raw benchmark ``error`` — which is full of the fleet's own vocabulary — is deliberately
    written to the CHATTER channel, so the result stream stays jargon-free."""
    run(["optimize", REFERENCE, "--yes"], start=_insane_session)
    printed = capsys.readouterr().out
    assert fleet_cli.plain_jargon(printed) == [], fleet_cli.plain_jargon(printed)


def test_optimize_json_reports_the_saved_key_when_something_was_written(capsys):
    def saving_session(p, **kw):
        from forgeloop.fleet.cache import ConfigEntry

        session = _tuned_session(p, **kw)
        session.tuning.saved_entry = ConfigEntry(key="abc123deadbee")
        return session

    rc = fleet_cli.main(["optimize", REFERENCE, "--yes", "--json"],
                        deps=deps(start=saving_session))
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["saved"] is True and payload["saved_key"] == "abc123deadbee"
    assert payload["not_saved_because"] == ""
    assert payload["improvement_reason"] == ""


# =============================================================================================
# bench
# =============================================================================================
def _entry(config: InferenceConfig, *, stale=None):
    from forgeloop.fleet.cache import ConfigEntry

    return ConfigEntry(key="k", hardware_fingerprint="fp", model_key="mk", runtime_name="llama.cpp",
                       runtime_version="b4500", config=config, benchmark=measurement(40.0),
                       saved_at="2026-01-01T00:00:00Z", stale=stale)


def test_bench_without_a_saved_configuration_says_so_instead_of_tuning(capsys):
    adapter = FakeAdapter()
    rc = run(["bench", REFERENCE, "--yes"],
             config_store=lambda: FakeConfigStore(entry=None),
             adapter=lambda name: adapter)
    assert rc == fleet_cli.EXIT_FAILED
    assert not adapter.launched, "a cold cache must not launch anything"
    assert "forgeloop fleet optimize" in capsys.readouterr().out


def test_bench_launches_exactly_the_saved_configuration_and_records_it(capsys):
    config = replace_port(good_plan().config, 12345)
    adapter = FakeAdapter()
    store = FakeBenchStore()
    rc = fleet_cli.main(
        ["bench", REFERENCE, "--yes", "--json"],
        deps=deps(config_store=lambda: FakeConfigStore(entry=_entry(config)),
                  adapter=lambda name: adapter, bench_store=lambda: store),
    )
    assert rc == 0
    assert [c.port for c in adapter.launched] == [12345]
    assert adapter.stopped, "the benchmarked server must be stopped again"
    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == "bench"
    assert payload["result"]["decode_tps"] == 41.0
    assert payload["recorded"] is True
    assert store.appended and store.appended[0][1].decode_tps == 41.0


def test_bench_resolves_the_saved_model_file_before_launching_it(capsys):
    """The saved winner carries a path; ``bench`` still asks where the model IS.

    An entry written before the weights moved would otherwise be handed straight to llama-server,
    which fails thirty seconds later with "model file does not exist" — a refusal dressed up as a
    crash."""
    config = good_plan().config
    adapter = FakeAdapter()
    seen = []

    def locate(cfg, the_plan, **kw):
        seen.append(kw)
        return replace_model_path(cfg, "/real/place/Qwen3-8B-Q4_K_M.gguf")

    rc = run(["bench", REFERENCE, "--yes"],
             config_store=lambda: FakeConfigStore(entry=_entry(config)),
             adapter=lambda name: adapter, locate_model=locate)
    assert rc == 0
    assert [c.model_path for c in adapter.launched] == ["/real/place/Qwen3-8B-Q4_K_M.gguf"]
    assert seen == [{"offline": True, "allow_download": False}], "bench promised no download"


def test_bench_refuses_when_the_saved_model_file_is_gone(capsys):
    from forgeloop.fleet.types import FleetError as _FleetError

    adapter = FakeAdapter()

    def missing(cfg, the_plan, **kw):
        raise _FleetError("Qwen3-8B-Q4_K_M.gguf is not on this machine")

    rc = run(["bench", REFERENCE, "--yes"],
             config_store=lambda: FakeConfigStore(entry=_entry(good_plan().config)),
             adapter=lambda name: adapter, locate_model=missing)
    assert rc == fleet_cli.EXIT_FAILED
    assert not adapter.launched, "a missing file must be a refusal, not a doomed launch"
    assert "is not on this machine" in capsys.readouterr().err


def replace_model_path(config: InferenceConfig, path: str) -> InferenceConfig:
    from dataclasses import replace

    return replace(config, model_path=path)


def test_bench_surfaces_a_stale_cache_entry(capsys):
    config = good_plan().config
    rc = run(["bench", REFERENCE, "--yes"],
             config_store=lambda: FakeConfigStore(
                 entry=_entry(config, stale="GPU driver changed since this was measured")))
    assert rc == 0
    assert "driver changed" in capsys.readouterr().out


def replace_port(config: InferenceConfig, port: int) -> InferenceConfig:
    from dataclasses import replace

    return replace(config, port=port)


# =============================================================================================
# cache
# =============================================================================================
def test_cache_path_prints_only_the_path(tmp_path, capsys):
    root = tmp_path / "fleet"
    assert fleet_cli.main(["cache", "--path"], deps=deps(cache_root=lambda: root)) == 0
    assert capsys.readouterr().out.strip() == str(root)


def test_cache_json_reports_what_is_on_disk(tmp_path, capsys):
    root = tmp_path / "fleet"
    (root / "models" / "org").mkdir(parents=True)
    (root / "models" / "org" / "Qwen3-8B-Q4_K_M.gguf").write_bytes(b"x" * 2048)
    config = good_plan().config
    rc = fleet_cli.main(["cache", "--json"],
                        deps=deps(cache_root=lambda: root,
                                  config_store=lambda: FakeConfigStore(entries=[_entry(config)]),
                                  bench_store=lambda: FakeBenchStore(records=[1, 2, 3])))
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == "cache"
    assert payload["root"] == str(root)
    assert payload["writable"] is True
    assert payload["total_bytes"] == 2048
    assert payload["models"][0]["name"] == "Qwen3-8B-Q4_K_M.gguf"
    assert payload["configs"][0]["runtime_name"] == "llama.cpp"
    assert payload["benchmarks"] == 3


def test_cache_default_view_hides_the_format_tag_in_the_filename(tmp_path, capsys):
    root = tmp_path / "fleet"
    (root / "models").mkdir(parents=True)
    (root / "models" / "Qwen3-8B-Q4_K_M.gguf").write_bytes(b"x" * 4096)
    assert run(["cache"], cache_root=lambda: root) == 0
    printed = capsys.readouterr().out
    assert "Qwen3-8B" in printed
    assert fleet_cli.plain_jargon(printed) == []


# =============================================================================================
# doctor / status support
# =============================================================================================
def test_doctor_checks_use_the_pass_warn_fail_vocabulary(tmp_path):
    checks = fleet_cli.doctor_checks(deps=deps(cache_root=lambda: tmp_path / "fleet"))
    assert {c.state for c in checks} <= {"pass", "warn", "fail"}
    labels = " ".join(c.label for c in checks)
    assert "local model server" in labels
    assert "GPU" in labels
    assert "fleet cache" in labels


def test_doctor_warns_rather_than_fails_when_the_server_is_absent(tmp_path):
    class Missing(FakeAdapter):
        def detect(self, **kwargs):
            return RuntimeProfile(name="llama.cpp", available=False, notes="not found")

    checks = fleet_cli.doctor_checks(deps=deps(adapter=lambda name: Missing(),
                                               cache_root=lambda: tmp_path / "fleet"))
    server = next(c for c in checks if "local model server" in c.label)
    assert server.state == "warn"
    assert "FORGELOOP_LLAMA_SERVER" in server.label


def test_status_summary_is_quiet_and_cheap_on_a_cold_machine(tmp_path):
    detector = Recorder(value=hardware())
    line = fleet_cli.status_summary(deps=deps(cache_root=lambda: tmp_path / "fleet",
                                              config_store=lambda: FakeConfigStore(),
                                              detect=detector))
    assert line.startswith("fleet: ")
    assert "no models downloaded" in line
    assert "no tuned configuration yet" in line
    assert not detector.called, ("status must not profile the machine when there is no tuned "
                                 "configuration to attribute to it")


def test_status_summary_attributes_a_tuned_config_to_this_machine(tmp_path):
    hw = hardware()
    entry = _entry(good_plan().config)
    entry.hardware_fingerprint = hw.fingerprint()
    (tmp_path / "fleet" / "models").mkdir(parents=True)
    (tmp_path / "fleet" / "models" / "m-Q4_K_M.gguf").write_bytes(b"x" * 1024)
    line = fleet_cli.status_summary(deps=deps(
        cache_root=lambda: tmp_path / "fleet",
        config_store=lambda: FakeConfigStore(entries=[entry]),
        detect=lambda quick=True: hw))
    assert "1 model file(s)" in line
    assert "1 tuned configuration(s) for this machine" in line


# =============================================================================================
# Reaching the fleet through the parent CLI
# =============================================================================================
def test_parent_cli_routes_fleet_scan_json_to_the_same_handler(monkeypatch):
    """`forgeloop fleet scan --json` and `fleet_cli.main(["scan","--json"])` must be the same
    code path — otherwise the two surfaces drift and only one of them is tested."""
    import forgeloop.cli as forgeloop_cli

    seen = {}

    def fake_scan(args, out, dependencies):
        seen["command"] = args.fleet_command
        seen["json"] = out.json_mode
        seen["bench"] = args.bench
        return 0

    monkeypatch.setattr(fleet_cli, "_cmd_scan", fake_scan)
    assert forgeloop_cli.main(["fleet", "scan", "--json"]) == 0
    assert seen == {"command": "scan", "json": True, "bench": False}


def test_parent_cli_forwards_leading_flags_to_the_fleet_parser(monkeypatch, capsys):
    """``forgeloop fleet --help`` must reach the fleet's own parser. argparse's REMAINDER refuses
    to start on a ``-``-prefixed token, which is exactly why forgeloop.cli.main splits argv itself."""
    import forgeloop.cli as forgeloop_cli

    with pytest.raises(SystemExit) as excinfo:
        forgeloop_cli.main(["fleet", "--help"])
    assert excinfo.value.code == 0
    assert "forgeloop fleet" in capsys.readouterr().out


def test_parent_cli_lists_fleet_as_a_subcommand():
    import forgeloop.cli as forgeloop_cli

    actions = forgeloop_cli.build_parser()._subparsers._group_actions[0].choices
    assert "fleet" in actions


def test_fleet_with_no_subcommand_prints_help_and_returns_usage(capsys):
    assert fleet_cli.main([]) == fleet_cli.EXIT_USAGE
    assert "scan" in capsys.readouterr().err


def test_ui_command_guide_includes_the_fleet_group():
    from forgeloop import ui

    groups = dict(ui.COMMAND_GROUPS)
    fleet_group = next((v for k, v in groups.items() if k.startswith("Local fleet")), None)
    assert fleet_group is not None, "forgeloop ui must surface the fleet"
    commands = {cmd for cmd, _desc, _example in fleet_group}
    assert "fleet scan" in commands
    for _cmd, _desc, example in fleet_group:
        assert example.startswith("forgeloop fleet ")


# =============================================================================================
# The registry: provider: fleet
# =============================================================================================
def _models_cfg(tmp_path: Path, models: dict) -> Path:
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump({"models": models}), encoding="utf-8")
    return path


def _task(**agents):
    from forgeloop.schemas.task import Task

    return Task(task_id="t", repo_url=".", agents=agents or {})


class FakeFleetSession:
    """What registry._instantiate reads off a session: a URL, a config, liveness, and a stop."""

    def __init__(self, reference: str) -> None:
        self.reference = reference
        self.openai_base_url = "http://127.0.0.1:11455/v1"
        self.config = InferenceConfig(model_path="/models/Qwen3-8B-Q4_K_M.gguf",
                                      extra={"alias": "qwen3-8b"})
        self.stops = 0

    def healthy(self) -> bool:
        return True

    def stop(self) -> None:
        self.stops += 1


def test_existing_configs_still_build_exactly_as_before(tmp_path):
    """Regression: the fleet provider is additive. A config that never mentions it must behave
    identically, including the (provider, model) de-duplication across roles."""
    from forgeloop.providers.openai_compatible import OpenAICompatibleProvider
    from forgeloop.providers.registry import build_providers

    cfg = _models_cfg(tmp_path, {
        "boss": {"provider": "local", "model": "big", "base_url": "http://localhost:8000/v1"},
        "coder": {"provider": "local", "model": "small", "base_url": "http://localhost:8001/v1"},
    })
    providers = build_providers(_task(planner="boss", coder="coder", debugger="coder",
                                      reviewer="boss"), cfg)
    assert set(providers) == {"planner", "coder", "debugger", "reviewer"}
    assert all(isinstance(p, OpenAICompatibleProvider) for p in providers.values())
    assert providers["coder"] is providers["debugger"]
    assert providers["planner"] is providers["reviewer"]
    assert providers["coder"] is not providers["planner"]
    assert providers["coder"].base_url == "http://localhost:8001/v1"


def test_mock_task_still_shares_one_mock_provider(tmp_path):
    from forgeloop.providers.mock import MockProvider
    from forgeloop.providers.registry import build_providers
    from forgeloop.schemas.task import Task

    task = Task(task_id="t", repo_url=".", mock={"responses": [{"files": {}, "notes": "n"}]})
    providers = build_providers(task, _models_cfg(tmp_path, {}))
    assert all(isinstance(p, MockProvider) for p in providers.values())
    assert len({id(p) for p in providers.values()}) == 1


def test_fleet_provider_with_base_url_never_launches(tmp_path, monkeypatch):
    from forgeloop.fleet import session as fleet_session
    from forgeloop.providers.openai_compatible import OpenAICompatibleProvider
    from forgeloop.providers.registry import build_providers

    def forbidden(*args, **kwargs):  # pragma: no cover - reaching it IS the failure
        raise AssertionError("a fleet entry with base_url must not start a server")

    monkeypatch.setattr(fleet_session, "start", forbidden)

    cfg = _models_cfg(tmp_path, {
        "local_worker": {"provider": "fleet", "model": REFERENCE,
                         "base_url": "http://127.0.0.1:8080/v1", "served_model": "fleet"},
    })
    providers = build_providers(_task(planner="local_worker", coder="local_worker",
                                      debugger="local_worker", reviewer="local_worker"), cfg)
    provider = providers["coder"]
    assert isinstance(provider, OpenAICompatibleProvider)
    assert provider.base_url == "http://127.0.0.1:8080/v1"
    assert provider._fleet_session is None


def test_fleet_provider_without_base_url_or_autostart_refuses_clearly(tmp_path, monkeypatch):
    from forgeloop.fleet import session as fleet_session
    from forgeloop.providers.registry import build_providers

    monkeypatch.setattr(fleet_session, "start", lambda *a, **k: pytest.fail("must not launch"))
    cfg = _models_cfg(tmp_path, {
        "w": {"provider": "fleet", "model": REFERENCE, "autostart": False},
    })
    with pytest.raises(ValueError) as excinfo:
        build_providers(_task(planner="w", coder="w", debugger="w", reviewer="w"), cfg)
    assert "base_url" in str(excinfo.value)
    assert "forgeloop fleet serve" in str(excinfo.value)


def test_two_roles_on_the_same_fleet_entry_share_one_session(tmp_path, monkeypatch):
    """The OOM guard. Four roles, one model: one server. The cache is keyed on what changes the
    SERVER, so resolve_provider (the router's per-attempt path) reuses it too."""
    from forgeloop.fleet import session as fleet_session
    from forgeloop.providers import registry

    starts: list[str] = []

    def fake_start(reference, **kwargs):
        starts.append(str(reference))
        return FakeFleetSession(str(reference))

    monkeypatch.setattr(fleet_session, "start", fake_start)

    cfg = _models_cfg(tmp_path, {
        "coder": {"provider": "fleet", "model": REFERENCE, "context": 8192},
        "planner": {"provider": "fleet", "model": REFERENCE, "context": 8192},
    })
    providers = registry.build_providers(_task(planner="planner", coder="coder",
                                               debugger="coder", reviewer="planner"), cfg)
    assert starts == [REFERENCE], f"expected exactly one server, got {len(starts)}"
    # Every role points at the one endpoint...
    assert {p.base_url for p in providers.values()} == {"http://127.0.0.1:11455/v1"}
    # ...and the session is reachable from the provider, so it cannot be collected out from under it.
    assert providers["coder"]._fleet_session is providers["planner"]._fleet_session

    # The router's path (resolve_provider, once per attempt) must reuse it as well.
    again = registry.resolve_provider("planner", cfg)
    assert starts == [REFERENCE]
    assert again._fleet_session is providers["coder"]._fleet_session


def test_fleet_session_cache_separates_different_context_lengths(tmp_path, monkeypatch):
    """Two contexts genuinely need two servers, so the cache must NOT collapse them. Stated as a
    test because the shipped configs/models.fleet.yaml warns about exactly this."""
    from forgeloop.fleet import session as fleet_session
    from forgeloop.providers import registry

    starts: list[dict] = []

    def fake_start(reference, **kwargs):
        starts.append({"ref": str(reference), "ctx": kwargs["pref"].context_target})
        return FakeFleetSession(str(reference))

    monkeypatch.setattr(fleet_session, "start", fake_start)
    cfg = _models_cfg(tmp_path, {
        "short": {"provider": "fleet", "model": REFERENCE, "context": 4096},
        "long": {"provider": "fleet", "model": REFERENCE, "context": 32768},
    })
    registry.resolve_provider("short", cfg)
    registry.resolve_provider("long", cfg)
    assert [s["ctx"] for s in starts] == [4096, 32768]

    # build_providers must agree with resolve_provider about what makes two entries the same
    # server: (provider, model) alone would collapse these two and silently drop one `context:`.
    registry.reset_fleet_sessions()
    starts.clear()
    providers = registry.build_providers(_task(planner="long", coder="short", debugger="short",
                                               reviewer="long"), cfg)
    assert sorted(s["ctx"] for s in starts) == [4096, 32768]
    assert providers["coder"] is providers["debugger"]
    assert providers["coder"] is not providers["planner"]


def test_reset_fleet_sessions_stops_everything_and_is_idempotent(tmp_path, monkeypatch):
    from forgeloop.fleet import session as fleet_session
    from forgeloop.providers import registry

    session = FakeFleetSession(REFERENCE)
    monkeypatch.setattr(fleet_session, "start", lambda *a, **k: session)
    cfg = _models_cfg(tmp_path, {"w": {"provider": "fleet", "model": REFERENCE}})
    registry.resolve_provider("w", cfg)
    registry.reset_fleet_sessions()
    registry.reset_fleet_sessions()
    assert session.stops == 1
    assert not registry._FLEET_SESSIONS
