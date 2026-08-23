"""Batch-13: the assistant tool surface — the security boundary between a model and this machine.

Every test here drives :func:`forgeloop.fleet.assistant.tools.invoke` with a fully-faked
:class:`~forgeloop.fleet.assistant.tools.Deps`, so the whole file runs with no network, no GPU, no
llama.cpp, no subprocess and no download. ``urllib.request.urlopen`` is poisoned in an autouse
fixture, so a test that accidentally reaches for the network fails loudly rather than hanging on
somebody's CI.

The file is organized around the six properties the module exists to have, because each one is a
specific way an LLM-driven provisioner goes wrong:

1. **The registry is closed, and it is the one written down.** The exact tool names are asserted.
   There is no shell tool, no file-read tool and no arbitrary-path write, and adding one has to
   break this file. A closed registry is what makes every other control here meaningful.
2. **The confirmation gate is a property, not a policy.** Every consequential tool is invoked with
   ``confirm: true`` in the MODEL's own arguments and must still raise
   :class:`~forgeloop.fleet.assistant.tools.ConfirmationRequired` — and the assertion is on the
   underlying fake never having been called, not merely on the exception, because "it raised" and
   "it did nothing" are different claims and only the second one is the one that matters.
3. **Paths cannot escape.** Relative traversal, an absolute path elsewhere, another drive and a
   symlink planted inside the project are all refused by the same rule, and a legitimate path
   inside the project is accepted — a containment check that refuses everything is not a test of
   containment.
4. **Bad arguments are readable values, not exceptions.** A malformed reference, an unknown use
   case, a string where an integer belongs and an argument that does not exist each come back as a
   structured error a model can act on. A traceback would end the conversation.
5. **Every output survives the transport.** ``json.dumps`` is run over the complete envelope of
   every tool, and a handler that returns a dataclass or a ``Path`` is proven to produce a
   structured internal error rather than an exception at serialization time.
6. **Both schema dialects come from one definition.** The OpenAI/Mistral ``parameters`` and the
   Anthropic ``input_schema`` are asserted to be the same object as :attr:`Tool.json_schema`, so
   they cannot drift.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
import yaml

from forgeloop.fleet.assistant import tools as T
from forgeloop.fleet.plan import Plan
from forgeloop.fleet.types import (
    Candidate,
    ExecutionMode,
    Feasibility,
    FleetError,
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

#: A repo id with no ``-GGUF`` suffix, so assertions about ForgeLoop's own prose are not confused by
#: a user-supplied string that happens to contain jargon.
REFERENCE = "org/Qwen3-8B"

#: The registry, spelled out. This list is the security surface: a twelfth entry appearing here
#: without a deliberate edit to this line is exactly the failure the test exists to catch.
EXPECTED_TOOLS = [
    "scan_machine",
    "search_models",
    "inspect_model",
    "plan_model",
    "recommend_models",
    "check_runtime",
    "install_runtime",
    "download_model",
    "start_model",
    "stop_model",
    "write_config",
]

CONSEQUENTIAL = ["install_runtime", "download_model", "start_model", "write_config"]


# =============================================================================================
# Hermeticity
# =============================================================================================
@pytest.fixture(autouse=True)
def isolated_home(monkeypatch, tmp_path):
    monkeypatch.setenv("FORGELOOP_HOME", str(tmp_path / "home"))
    for var in ("FORGELOOP_OFFLINE", "HF_HUB_OFFLINE", "HF_HOME", "FORGELOOP_LLAMA_SERVER"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    import urllib.request

    def forbidden(*args, **kwargs):  # pragma: no cover - reaching it IS the failure
        raise AssertionError("test_fleet_assistant_tools attempted a real network request")

    monkeypatch.setattr(urllib.request, "urlopen", forbidden)


@pytest.fixture(autouse=True)
def nothing_written_into_the_real_project():
    """Fail if a test writes into the checkout's own ``configs/``.

    Not paranoia — this fixture was added because an earlier version of the module let a parameter
    DEFAULT skip its validator, so ``write_config`` with no ``path`` resolved
    ``configs/models.fleet.yaml`` against the process's working directory and overwrote the real
    repository's file during a test run. A containment bug is exactly the kind that hides inside a
    green suite, because the test that triggers it is usually asserting something else entirely."""
    configs = Path.cwd() / "configs"

    def snapshot():
        if not configs.is_dir():
            return {}
        return {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in configs.iterdir()}

    before = snapshot()
    yield
    assert snapshot() == before, (
        "a test modified the real project's configs/ directory — every write must land inside "
        "tmp_path"
    )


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
        threads=6, flash_attn=True, mode=ExecutionMode.FULL_GPU, host="127.0.0.1", port=11455,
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


def good_plan(reference: str = REFERENCE) -> Plan:
    """A successful plan over the desktop fixture: Q4_K_M wins, Q8_0 does not fit."""
    from forgeloop.fleet.hub import HubRef

    return Plan(
        reference=reference,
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


def failed_plan(reference: str = REFERENCE) -> Plan:
    return Plan(
        reference=reference, hardware=hardware(), model=MODEL, runtime=RUNTIME,
        error="every option needs more memory than this machine has",
        next_step="try a smaller model, or ask for a recommendation",
        stage="screen",
    )


RECOMMENDATIONS = [
    Recommendation(
        model_id="qwen3-8b", display_name="Qwen3 8B", reference=REFERENCE, quant="Q4_K_M",
        score=0.81, capability={"coding": 0.72, "tool_use": 0.66},
        expected=PerfPrediction(decode_tps=31.5, basis="analytic", confidence=0.5),
        estimate=MemoryEstimate(weights_bytes=5_027_782_400, vram_bytes=7 << 30),
        why=["fits entirely on the graphics card"],
        caveats=["quality figures are priors, not measurements"],
    ),
    Recommendation(
        model_id="qwen3-4b", display_name="Qwen3 4B", reference="org/Qwen3-4B", quant="Q5_K_M",
        score=0.74, capability={"coding": 0.61},
        expected=PerfPrediction(decode_tps=58.0, basis="analytic", confidence=0.5),
        estimate=MemoryEstimate(weights_bytes=2_900_000_000, vram_bytes=4 << 30),
        why=["leaves room for the rest of the machine"], caveats=[],
    ),
]

SEARCH_HITS = [
    {"id": "org/Qwen3-8B", "downloads": 91234, "likes": 410, "gated": False, "tags": ["gguf"]},
    {"id": "bartowski/Qwen3-8B-GGUF", "downloads": 55210, "likes": 180, "gated": False,
     "tags": ["gguf"]},
    {"id": "someone/qwen3-8b-mine", "downloads": 12, "likes": 0, "gated": True, "tags": ["gguf"]},
]


class Recorder:
    """Records every call and returns a scripted value. The gate is asserted on ``.called``."""

    def __init__(self, value: Any = None) -> None:
        self.calls: List[tuple] = []
        self.value = value

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if callable(self.value):
            return self.value(*args, **kwargs)
        return self.value

    @property
    def called(self) -> bool:
        return bool(self.calls)


class FakeHub:
    def __init__(self, hits: Optional[List[Dict[str, Any]]] = None) -> None:
        self.hits = SEARCH_HITS if hits is None else hits
        self.queries: List[tuple] = []

    def search_models(self, query, *, limit=20, **kwargs):
        self.queries.append((query, limit))
        return list(self.hits)[:limit]


class FakeAdapter:
    def __init__(self, profile: Optional[RuntimeProfile] = None) -> None:
        self.profile = profile if profile is not None else RUNTIME

    def detect(self) -> RuntimeProfile:
        return self.profile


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
    """Everything the tool surface reads off a session, and nothing else."""

    def __init__(self, the_plan: Plan, **kwargs: Any) -> None:
        self.plan = the_plan
        self.kwargs = dict(kwargs)
        self.config = the_plan.config or InferenceConfig()
        self.handle = FakeHandle(self.config)
        self.recovery_log: List[str] = []
        self.notes: List[str] = []
        self.attempts = 1
        self.stops = 0

    @property
    def model_name(self) -> str:
        return self.plan.display_name

    @property
    def openai_base_url(self) -> str:
        return self.handle.openai_base_url

    def status(self):
        from forgeloop.fleet.session import SessionStatus

        return SessionStatus(model=self.model_name, runtime="llama.cpp",
                             base_url=self.handle.base_url,
                             openai_base_url=self.openai_base_url,
                             alive=True, healthy=True, context_total=16384,
                             decode_tps=31.5, decode_basis="estimated")

    def stop(self) -> None:
        self.stops += 1
        self.handle.alive = False


def deps(tmp_path: Path, **overrides: Any) -> T.Deps:
    """A fully-faked dependency set. Anything not overridden still cannot touch the world."""
    project = tmp_path / "project"
    project.mkdir(parents=True, exist_ok=True)
    cache = tmp_path / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    base: Dict[str, Any] = dict(
        detect=lambda quick=True: hardware(),
        hub=lambda: FakeHub(),
        plan=lambda reference, **kw: good_plan(reference),
        recommend=lambda hw, pref, top_k=3: RECOMMENDATIONS[:top_k],
        adapter=lambda name: FakeAdapter(),
        start=lambda p, **kw: FakeSession(p if isinstance(p, Plan) else good_plan(), **kw),
        ensure_model=lambda config, the_plan, **kw: config,
        is_offline=lambda: False,
        cache_root=lambda: cache,
        repo_root=project,
        # An empty module list models a build that ships no runtime installer, which is the state
        # this surface has to handle gracefully and the only one a test can pin down.
        install_modules=(),
    )
    base.update(overrides)
    return T.Deps(**base)


# =============================================================================================
# 1. The registry is closed
# =============================================================================================
def test_registry_is_exactly_the_documented_set():
    assert T.tool_names() == EXPECTED_TOOLS


def test_there_is_no_shell_or_file_tool():
    """The absence is the feature. A shell tool makes every other control here decorative."""
    forbidden = ("shell", "bash", "exec", "run_command", "read_file", "write_file", "python",
                 "eval", "http", "fetch_url", "list_files", "glob")
    for name in T.tool_names():
        assert name not in forbidden
    # And nothing in the registry accepts a free-form command or a bare filesystem path. Exactly
    # one parameter anywhere names a location on disk, it belongs to write_config, and the
    # containment tests below are what prove it cannot leave the project.
    location_params = [(t.name, p.name) for t in T.TOOLS for p in t.params
                       if p.name in ("path", "file", "dest", "directory", "command", "code")]
    assert location_params == [("write_config", "path")]


def test_consequence_levels_are_closed_and_gating_follows_from_them():
    for t in T.TOOLS:
        assert t.consequence in T.CONSEQUENCES
        assert t.requires_confirmation == (t.consequence != T.READ_ONLY)
    assert [t.name for t in T.TOOLS if t.requires_confirmation] == CONSEQUENTIAL


def test_every_consequential_tool_can_describe_itself_before_acting():
    """A human cannot approve a blank description, so the registry check refuses one at import."""
    for t in T.TOOLS:
        if t.requires_confirmation:
            assert t.previewer is not None
            assert t.param(T.CONFIRM_ARG) is not None


def test_unknown_tool_name_is_a_readable_value(tmp_path):
    out = T.invoke("delete_everything", {}, deps=deps(tmp_path))
    assert out["ok"] is False
    assert out["error"]["code"] == "unknown_tool"
    assert out["error"]["available_tools"] == EXPECTED_TOOLS
    json.dumps(out)


# =============================================================================================
# 2. Schemas — both dialects, one definition
# =============================================================================================
@pytest.mark.parametrize("dialect", ["openai", "mistral", "anthropic"])
def test_schema_is_valid_and_serializable(dialect):
    schemas = T.render_schemas(dialect)
    assert len(schemas) == len(EXPECTED_TOOLS)
    json.dumps(schemas)  # a schema the transport cannot encode is not a schema

    for entry, the_tool in zip(schemas, T.TOOLS):
        if dialect == "anthropic":
            assert entry["name"] == the_tool.name
            body = entry["input_schema"]
            assert set(entry) == {"name", "description", "input_schema"}
        else:
            assert entry["type"] == "function"
            assert entry["function"]["name"] == the_tool.name
            body = entry["function"]["parameters"]
            assert set(entry["function"]) == {"name", "description", "parameters"}
        assert body["type"] == "object"
        assert body["additionalProperties"] is False
        assert set(body["required"]) <= set(body["properties"])
        for prop_name, prop in body["properties"].items():
            assert prop["type"] in ("string", "integer", "boolean", "array")
            assert prop["description"].strip(), f"{the_tool.name}.{prop_name} has no description"
            if prop["type"] == "array":
                assert prop["items"]["type"] == "string"


def test_both_dialects_render_the_same_single_definition():
    """The failure this prevents: a parameter added to one list and forgotten in the other."""
    openai = T.render_schemas("openai")
    anthropic = T.render_schemas("anthropic")
    for o, a, the_tool in zip(openai, anthropic, T.TOOLS):
        assert o["function"]["parameters"] == a["input_schema"] == the_tool.json_schema
        assert o["function"]["description"] == a["description"] == the_tool.description


def test_mistral_is_the_openai_shape():
    assert T.render_schemas("mistral") == T.render_schemas("openai")


def test_unknown_dialect_raises():
    with pytest.raises(FleetError) as exc:
        T.render_schemas("gemini")
    assert "gemini" in str(exc.value)


def test_schemas_render_without_touching_the_machine():
    """A runner shows the tool list before anything is detected; that must cost nothing."""
    def explode(*_a, **_k):  # pragma: no cover - reaching it IS the failure
        raise AssertionError("render_schemas touched the machine")

    d = T.Deps(detect=explode, hub=explode, plan=explode, adapter=explode)
    assert len(T.render_schemas("anthropic")) == len(EXPECTED_TOOLS)
    assert d.state.hardware is None


# =============================================================================================
# 3. The confirmation gate
# =============================================================================================
@pytest.mark.parametrize("name", CONSEQUENTIAL)
def test_model_cannot_confirm_on_the_users_behalf(tmp_path, name):
    """The property, not the policy: ``confirm: true`` from the model changes nothing.

    The assertion that matters is the second one — the underlying fake was never called. "It
    raised" and "it did nothing" are different claims, and only the second is the guarantee."""
    launcher = Recorder(lambda p, **kw: FakeSession(p if isinstance(p, Plan) else good_plan()))
    downloader = Recorder(lambda config, the_plan, **kw: config)
    installer = Recorder({"backend": "cuda"})
    writer = Recorder(None)
    d = deps(tmp_path, start=launcher, ensure_model=downloader, install=installer,
             write_text=writer)
    # write_config needs a settled plan; making one is read-only and must not open the gate.
    T.invoke("plan_model", {"reference": REFERENCE}, deps=d)

    args = {"confirm": True}
    if T.tool(name).param("reference") is not None:
        args["reference"] = REFERENCE

    with pytest.raises(T.ConfirmationRequired) as raised:
        T.invoke(name, args, deps=d)

    assert not launcher.called
    assert not downloader.called
    assert not installer.called
    assert not writer.called

    ask = raised.value
    assert ask.tool_name == name
    assert ask.model_requested_confirm is True   # it tried, and it did not matter
    assert ask.description.strip()
    assert str(ask) == ask.description
    json.dumps(ask.payload())


@pytest.mark.parametrize("name", CONSEQUENTIAL)
def test_the_runners_flag_is_what_opens_the_gate(tmp_path, name):
    installer = Recorder({"backend": "cuda", "path": "somewhere"})
    d = deps(tmp_path, install=installer)
    T.invoke("plan_model", {"reference": REFERENCE}, deps=d)

    args: Dict[str, Any] = {}
    if T.tool(name).param("reference") is not None:
        args["reference"] = REFERENCE
    out = T.invoke(name, args, deps=d, confirmed=True)
    assert out["ok"] is True, out
    assert out["consequence"] == T.tool(name).consequence
    json.dumps(out)


def test_confirm_never_reaches_a_handler(tmp_path):
    """Consent is a fact by the time a handler runs, not an argument it could misread.

    Asserted against the real registry's own validator, on every consequential tool, because the
    guarantee is about those tools and not about a probe invented for the test."""
    d = deps(tmp_path)
    for name in CONSEQUENTIAL:
        the_tool = T.tool(name)
        raw: Dict[str, Any] = {"confirm": True}
        if the_tool.param("reference") is not None:
            raw["reference"] = REFERENCE
        raw.pop(T.CONFIRM_ARG)          # exactly what invoke() does, before validation
        validated = T._validate_arguments(the_tool, raw, d)
        assert T.CONFIRM_ARG not in validated, name


def test_read_only_tools_never_ask(tmp_path):
    d = deps(tmp_path)
    for name in EXPECTED_TOOLS:
        if name in CONSEQUENTIAL:
            continue
        args: Dict[str, Any] = {}
        if T.tool(name).param("reference") is not None:
            args["reference"] = REFERENCE
        if name == "recommend_models":
            args["use_cases"] = ["coding"]
        if name == "search_models":
            args["query"] = "qwen3 8b"
        out = T.invoke(name, args, deps=d)   # must not raise
        assert out["consequence"] == T.READ_ONLY


def test_the_description_names_the_real_cost(tmp_path):
    """A confirmation that does not state the number is a confirmation of nothing."""
    d = deps(tmp_path)
    with pytest.raises(T.ConfirmationRequired) as raised:
        T.invoke("download_model", {"reference": REFERENCE}, deps=d)
    ask = raised.value
    assert ask.details["bytes"] == good_plan().download_bytes > 0
    assert "GB" in ask.description or "MB" in ask.description

    with pytest.raises(T.ConfirmationRequired) as raised:
        T.invoke("start_model", {"reference": REFERENCE}, deps=d)
    ask = raised.value
    assert ask.details["port"] == 11455
    assert "11455" in ask.description
    assert ask.details["memory_basis"] == "estimated"


def test_the_real_installer_is_found_by_name(tmp_path):
    """The lazy-by-name hook actually reaches :mod:`forgeloop.fleet.install`.

    ``Deps`` resolves the installer by name so this module imports on a build where that phase is
    absent. The cost of that flexibility is that a rename there fails silently HERE — the tool would
    quietly start answering "this build cannot install a runtime". So the join is pinned, and skipped
    rather than failed when the module genuinely is not present.

    Only :func:`~forgeloop.fleet.install.select_backend` is exercised, because it is pure; the
    resolver makes an HTTP request and is covered with a fake above."""
    pytest.importorskip("forgeloop.fleet.install")
    d = T.Deps(detect=lambda quick=True: hardware(), cache_root=lambda: tmp_path / "cache",
               repo_root=tmp_path / "project")
    assert d.installer() is not None
    assert d.install_planner() is not None
    assert d.install_resolver() is not None
    out = T.invoke("check_runtime", {}, deps=d)
    assert out["ok"] is True
    assert out["result"]["can_install"] is True
    # The desktop fixture is an NVIDIA card, so the installer's own chooser must say so.
    assert out["result"]["backend_that_would_be_chosen"] == "cuda"
    assert out["result"]["backend_basis"] == "installer"


def test_a_gate_that_cannot_be_described_is_refused_not_asked(tmp_path):
    """With no installer at all, ``install_runtime`` refuses instead of asking a pointless question."""
    d = deps(tmp_path, install_modules=())
    out = T.invoke("install_runtime", {"confirm": True}, deps=d)
    assert out["ok"] is False
    assert out["error"]["code"] == "runtime_unavailable"


def test_the_installer_is_told_that_consent_was_obtained(tmp_path):
    """``forgeloop.fleet.install.install`` has its own consent gate; this side must satisfy it.

    ``confirm=True`` is reachable only downstream of :func:`invoke`'s gate, so passing it here is
    not a bypass — it is one gate reporting to the next that a human answered."""
    seen: Dict[str, Any] = {}

    def installer(**kwargs):
        seen.update(kwargs)
        return {"backend": kwargs.get("backend", "cpu")}

    d = deps(tmp_path, install=installer)
    with pytest.raises(T.ConfirmationRequired):
        T.invoke("install_runtime", {"confirm": True}, deps=d)
    assert seen == {}                                  # not called before the human answered

    T.invoke("install_runtime", {}, deps=d, confirmed=True)
    assert seen["confirm"] is True
    assert seen["hardware"].fingerprint() == hardware().fingerprint()


def test_the_backend_is_only_forced_when_the_installer_chose_it(tmp_path):
    """A guess from this module must not override the installer's own judgement."""
    seen: Dict[str, Any] = {}
    d = deps(tmp_path, install=lambda **kw: seen.update(kw) or {"ok": True})
    T.invoke("install_runtime", {}, deps=d, confirmed=True)
    assert "backend" not in seen                       # basis was detected-hardware, so withheld

    seen.clear()
    chooser = lambda hardware=None: {"backend": "vulkan"}          # noqa: E731
    d2 = deps(tmp_path, install=lambda **kw: seen.update(kw) or {"ok": True},
              plan_install=chooser)
    check = T.invoke("check_runtime", {}, deps=d2)
    assert check["result"]["backend_that_would_be_chosen"] == "vulkan"
    assert check["result"]["backend_basis"] == "installer"
    T.invoke("install_runtime", {}, deps=d2, confirmed=True)
    assert seen["backend"] == "vulkan"                 # described as vulkan, installed as vulkan


def test_the_install_prompt_states_the_download_size_when_it_can(tmp_path):
    class FakeInstallPlan:
        download_bytes = 187_000_000
        install_dir = Path("C:/cache/runtime/llama.cpp/b4500-cuda12")

        def summary(self) -> str:
            return "ForgeLoop would download llama-b4500-cuda12.zip (178.3 MB) and unpack it."

    d = deps(tmp_path, install=lambda **kw: {"ok": True},
             resolve_install=lambda hardware=None: FakeInstallPlan())
    with pytest.raises(T.ConfirmationRequired) as raised:
        T.invoke("install_runtime", {}, deps=d)
    ask = raised.value
    assert ask.details["download_bytes"] == 187_000_000
    assert "178.3 MB" in ask.description


def test_a_failing_preflight_still_produces_a_usable_prompt(tmp_path):
    """Offline, rate-limited or a mirror that 500s: the question still gets asked, less precisely."""
    def explode(**kwargs):
        raise RuntimeError("github said no")

    d = deps(tmp_path, install=lambda **kw: {"ok": True}, resolve_install=explode)
    with pytest.raises(T.ConfirmationRequired) as raised:
        T.invoke("install_runtime", {}, deps=d)
    assert raised.value.details["download_bytes"] is None
    assert "llama.cpp" in raised.value.description


def test_a_foreign_install_record_is_coerced_rather_than_refused(tmp_path):
    """The one lenient boundary: an InstallResult carries Paths, and a good install must not be
    reported as an internal error because of somebody else's field type."""
    from dataclasses import dataclass as _dc

    @_dc
    class FakeInstallResult:
        backend: str = "cuda"
        binary: Path = Path("C:/cache/runtime/bin/llama-server.exe")
        downloaded_bytes: int = 187_000_000
        fallbacks: tuple = ("vulkan", "cpu")

    d = deps(tmp_path, install=lambda **kw: FakeInstallResult())
    out = T.invoke("install_runtime", {}, deps=d, confirmed=True)
    assert out["ok"] is True, out
    assert out["result"]["binary"].endswith("llama-server.exe")
    assert out["result"]["fallbacks"] == ["vulkan", "cpu"]
    assert json.loads(json.dumps(out)) == out


def test_installing_verifies_by_reprobing(tmp_path):
    """"Installed" means the adapter can now find a binary, not that the installer said so."""
    d = deps(tmp_path, install=lambda **kw: {"backend": "cuda"},
             adapter=lambda name: FakeAdapter(RuntimeProfile(name="llama.cpp", version="b9",
                                                             available=True, binary="/x/server")))
    out = T.invoke("install_runtime", {}, deps=d, confirmed=True)
    assert out["result"]["installed"] is True
    assert out["result"]["verification"] == {"probed": True, "installed": True, "version": "b9",
                                             "binary": "/x/server", "note": ""}
    assert out["result"]["backend"] == "cuda"


def test_a_failed_verification_is_reported_as_a_failed_install(tmp_path):
    """The installer unpacking a build it cannot run is the case this re-probe exists for."""
    d = deps(tmp_path, install=lambda **kw: {"backend": "cuda"},
             adapter=lambda name: FakeAdapter(RuntimeProfile(name="llama.cpp", available=False)))
    out = T.invoke("install_runtime", {}, deps=d, confirmed=True)
    assert out["result"]["installed"] is False
    assert out["result"]["verification"]["probed"] is True


# =============================================================================================
# 4. Path containment
# =============================================================================================
@pytest.mark.parametrize("bad", [
    "../escape.yaml",
    "../../etc/hosts.yaml",
    "configs/../../outside.yaml",
    "~/elsewhere.yaml",      # the user's home directory is not the project directory
])
def test_paths_cannot_escape_the_project(tmp_path, bad):
    d = deps(tmp_path)
    T.invoke("plan_model", {"reference": REFERENCE}, deps=d)
    out = T.invoke("write_config", {"path": bad}, deps=d, confirmed=True)
    assert out["ok"] is False
    assert out["error"]["code"] == "path_not_allowed", out
    assert out["error"]["argument"] == "path"
    assert out["error"]["allowed_roots"]


def test_absolute_path_outside_the_project_is_refused(tmp_path):
    d = deps(tmp_path)
    T.invoke("plan_model", {"reference": REFERENCE}, deps=d)
    outside = tmp_path / "not-the-project" / "models.fleet.yaml"
    out = T.invoke("write_config", {"path": str(outside)}, deps=d, confirmed=True)
    assert out["ok"] is False
    assert out["error"]["code"] == "path_not_allowed"
    assert not outside.exists()


def test_a_symlink_out_of_the_project_is_refused(tmp_path):
    """Resolution happens BEFORE containment, so a planted symlink is the same refusal."""
    project = tmp_path / "project"
    project.mkdir(exist_ok=True)
    outside = tmp_path / "outside"
    outside.mkdir(exist_ok=True)
    link = project / "escape"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):  # Windows without developer mode
        pytest.skip("this platform does not allow creating symlinks in the test environment")

    d = deps(tmp_path)
    T.invoke("plan_model", {"reference": REFERENCE}, deps=d)
    out = T.invoke("write_config", {"path": "escape/models.fleet.yaml"}, deps=d, confirmed=True)
    assert out["ok"] is False
    assert out["error"]["code"] == "path_not_allowed"
    assert not (outside / "models.fleet.yaml").exists()


def test_a_non_yaml_target_is_refused(tmp_path):
    d = deps(tmp_path)
    T.invoke("plan_model", {"reference": REFERENCE}, deps=d)
    out = T.invoke("write_config", {"path": "README.md"}, deps=d, confirmed=True)
    assert out["ok"] is False
    assert out["error"]["code"] == "invalid_argument"


def test_the_containment_check_still_allows_the_real_path(tmp_path):
    """A rule that refuses everything is not a containment rule; the legitimate case must work."""
    d = deps(tmp_path)
    T.invoke("plan_model", {"reference": REFERENCE}, deps=d)
    out = T.invoke("write_config", {"path": "configs/models.fleet.yaml"}, deps=d, confirmed=True)
    assert out["ok"] is True, out
    written = tmp_path / "project" / "configs" / "models.fleet.yaml"
    assert written.is_file()
    doc = yaml.safe_load(written.read_text(encoding="utf-8"))
    assert doc["models"]["local_worker"]["provider"] == "fleet"
    assert doc["models"]["local_worker"]["model"] == REFERENCE
    assert doc["models"]["coder"]["model"] == REFERENCE
    json.dumps(out)


def test_the_fleet_cache_is_also_writable(tmp_path):
    d = deps(tmp_path)
    T.invoke("plan_model", {"reference": REFERENCE}, deps=d)
    target = tmp_path / "cache" / "configs" / "models.fleet.yaml"
    out = T.invoke("write_config", {"path": str(target)}, deps=d, confirmed=True)
    assert out["ok"] is True, out
    assert target.is_file()


def test_an_omitted_path_is_still_resolved_against_the_project(tmp_path):
    """The regression test for a real hole: a DEFAULT that skipped its own validator.

    ``write_config`` called with no ``path`` used to hand the handler the raw relative string, which
    ``Path()`` then interpreted against the process's working directory instead of the project root
    the containment rule is written in terms of. The omitted argument was the one that escaped —
    and it escaped to whatever directory ForgeLoop happened to be launched from."""
    d = deps(tmp_path)
    T.invoke("plan_model", {"reference": REFERENCE}, deps=d)
    out = T.invoke("write_config", {}, deps=d, confirmed=True)
    assert out["ok"] is True, out
    assert Path(out["result"]["path"]) == tmp_path / "project" / "configs" / "models.fleet.yaml"
    assert (tmp_path / "project" / "configs" / "models.fleet.yaml").is_file()


def test_every_default_passes_its_own_validator(tmp_path):
    """A default the validator would refuse is a bug that only shows up when an argument is left out."""
    d = deps(tmp_path)
    for the_tool in T.TOOLS:
        for param in the_tool.params:
            if param.default is None:
                continue
            param.validate(param.default, d)   # must not raise


def test_write_config_refuses_before_a_model_is_chosen(tmp_path):
    d = deps(tmp_path)
    out = T.invoke("write_config", {"path": "configs/models.fleet.yaml"}, deps=d, confirmed=True)
    assert out["ok"] is False
    assert out["error"]["code"] == "no_model_chosen"
    assert not (tmp_path / "project" / "configs").exists()


def test_a_reference_cannot_be_used_to_probe_the_filesystem(tmp_path):
    """A local reference outside the allowed model roots is refused, so no oracle."""
    elsewhere = tmp_path / "secrets"
    elsewhere.mkdir()
    secret = elsewhere / "private.gguf"
    secret.write_bytes(b"not really a model")
    d = deps(tmp_path)
    out = T.invoke("inspect_model", {"reference": str(secret)}, deps=d)
    assert out["ok"] is False
    assert out["error"]["code"] == "path_not_allowed"
    assert out["error"]["argument"] == "reference"


def test_a_local_model_inside_an_allowed_root_is_accepted(tmp_path):
    """The allowlist has to permit the legitimate case too, or it is just a refusal."""
    models = tmp_path / "cache" / "models"
    models.mkdir(parents=True)
    local = models / "Qwen3-8B-Q4_K_M.gguf"
    local.write_bytes(b"gguf-ish")
    seen: List[str] = []
    d = deps(tmp_path, plan=lambda reference, **kw: seen.append(reference) or good_plan(reference))
    out = T.invoke("inspect_model", {"reference": str(local)}, deps=d)
    assert out["ok"] is True, out
    assert seen == [str(local)]


def test_yaml_injection_through_a_reference_is_neutralized():
    """The reference is a string a language model chose; it must not be able to write structure."""
    text = T.render_fleet_config(
        reference='evil"\nmodels:\n  attacker:\n    provider: shell\n    model: "x',
        profile="balanced", context=4096)
    doc = yaml.safe_load(text)
    assert set(doc) == {"models"}
    assert "attacker" not in doc["models"]
    assert "\n" not in doc["models"]["local_worker"]["model"]


# =============================================================================================
# 5. Argument validation
# =============================================================================================
@pytest.mark.parametrize("bad", ["", "   ", "not a repo!!", "://", "a" * 600])
def test_a_bad_reference_is_a_readable_refusal(tmp_path, bad):
    planner = Recorder(good_plan())
    d = deps(tmp_path, plan=planner)
    out = T.invoke("plan_model", {"reference": bad}, deps=d)
    assert out["ok"] is False
    assert out["error"]["code"] in ("invalid_argument", "path_not_allowed")
    assert out["error"]["argument"] == "reference"
    assert out["error"]["hint"].strip()
    assert not planner.called          # nothing reached the planner
    json.dumps(out)


def test_references_the_cli_accepts_are_accepted_here(tmp_path):
    d = deps(tmp_path)
    for ref in (REFERENCE, "org/Qwen3-8B:Q4_K_M", "https://huggingface.co/org/Qwen3-8B",
                "hf.co/org/Qwen3-8B"):
        out = T.invoke("plan_model", {"reference": ref}, deps=d)
        assert out["ok"] is True, (ref, out)


def test_unknown_argument_is_refused_not_ignored(tmp_path):
    out = T.invoke("search_models", {"query": "qwen", "sort": "downloads"}, deps=deps(tmp_path))
    assert out["ok"] is False
    assert out["error"]["code"] == "unknown_argument"
    assert out["error"]["accepted_arguments"] == ["query", "limit"]


def test_missing_required_argument_is_refused(tmp_path):
    out = T.invoke("plan_model", {}, deps=deps(tmp_path))
    assert out["ok"] is False
    assert out["error"]["code"] == "missing_argument"
    assert out["error"]["argument"] == "reference"


@pytest.mark.parametrize("value,code", [
    ("10", "invalid_argument"),        # a string that looks like a number is NOT coerced
    (True, "invalid_argument"),        # bool is an int in Python; it is not a limit
    (0, "invalid_argument"),           # below the floor
    (10_000, "invalid_argument"),      # above the ceiling — refused, never clamped
])
def test_integers_are_range_checked_and_never_coerced(tmp_path, value, code):
    out = T.invoke("search_models", {"query": "qwen", "limit": value}, deps=deps(tmp_path))
    assert out["ok"] is False
    assert out["error"]["code"] == code
    assert out["error"]["argument"] == "limit"


def test_a_valid_limit_reaches_the_hub_unchanged(tmp_path):
    hub = FakeHub()
    out = T.invoke("search_models", {"query": "qwen3 8b", "limit": 2}, deps=deps(tmp_path,
                                                                                hub=lambda: hub))
    assert out["ok"] is True
    assert hub.queries == [("qwen3 8b", 2)]
    assert out["result"]["count"] == 2


def test_unknown_use_case_is_refused_with_the_valid_list(tmp_path):
    from forgeloop.fleet.catalog import USE_CASES

    out = T.invoke("recommend_models", {"use_cases": ["vibes"]}, deps=deps(tmp_path))
    assert out["ok"] is False
    assert out["error"]["code"] == "invalid_argument"
    assert out["error"]["valid_values"] == sorted(USE_CASES)


def test_use_case_aliases_resolve_and_are_reported(tmp_path):
    """An alias is documented catalog vocabulary — but the canonical form is what comes back."""
    out = T.invoke("recommend_models", {"use_cases": ["code", "tools"]}, deps=deps(tmp_path))
    assert out["ok"] is True
    assert out["result"]["use_cases"] == ["coding", "tool_use"]


def test_every_use_case_in_the_registry_is_accepted(tmp_path):
    from forgeloop.fleet.catalog import USE_CASES

    d = deps(tmp_path)
    for label in sorted(USE_CASES):
        out = T.invoke("recommend_models", {"use_cases": [label], "top": 1}, deps=d)
        assert out["ok"] is True, (label, out)


def test_bad_profile_is_refused(tmp_path):
    out = T.invoke("plan_model", {"reference": REFERENCE, "profile": "fastest"},
                   deps=deps(tmp_path))
    assert out["ok"] is False
    assert out["error"]["argument"] == "profile"
    assert "balanced" in out["error"]["valid_values"]


def test_arguments_must_be_an_object(tmp_path):
    out = T.invoke("plan_model", ["org/x"], deps=deps(tmp_path))  # type: ignore[arg-type]
    assert out["ok"] is False
    assert out["error"]["code"] == "invalid_arguments"


def test_an_explicit_null_for_an_optional_argument_uses_the_default(tmp_path):
    out = T.invoke("plan_model", {"reference": REFERENCE, "context": None}, deps=deps(tmp_path))
    assert out["ok"] is True, out


def test_a_null_for_a_required_argument_is_still_refused(tmp_path):
    out = T.invoke("plan_model", {"reference": None}, deps=deps(tmp_path))
    assert out["ok"] is False
    assert out["error"]["argument"] == "reference"


def test_a_broken_handler_becomes_a_value_not_a_traceback(tmp_path):
    def explode(quick=True):
        raise RuntimeError("the detector fell over")

    out = T.invoke("scan_machine", {}, deps=deps(tmp_path, detect=explode))
    assert out["ok"] is False
    assert out["error"]["code"] == "internal"
    assert "RuntimeError" in out["error"]["message"]
    json.dumps(out)


def test_a_fleet_failure_becomes_a_value(tmp_path):
    def refuse(config, the_plan, **kw):
        raise FleetError("not enough disk space to download 5.0 GB")

    d = deps(tmp_path, ensure_model=refuse)
    out = T.invoke("download_model", {"reference": REFERENCE}, deps=d, confirmed=True)
    assert out["ok"] is False
    assert out["error"]["code"] == "download_failed"
    assert "disk space" in out["error"]["message"]


# =============================================================================================
# 6. Every output is JSON-serializable
# =============================================================================================
def _all_tool_calls() -> List[tuple]:
    return [
        ("scan_machine", {}, False),
        ("search_models", {"query": "qwen3 8b"}, False),
        ("inspect_model", {"reference": REFERENCE}, False),
        ("plan_model", {"reference": REFERENCE, "profile": "quality", "context": 8192}, False),
        ("recommend_models", {"use_cases": ["coding", "tool_use"], "top": 2}, False),
        ("check_runtime", {}, False),
        ("download_model", {"reference": REFERENCE}, True),
        ("start_model", {"reference": REFERENCE}, True),
        ("stop_model", {}, False),
        ("write_config", {"path": "configs/models.fleet.yaml"}, True),
    ]


@pytest.mark.parametrize("name,args,confirmed", _all_tool_calls())
def test_every_output_survives_a_real_json_round_trip(tmp_path, name, args, confirmed):
    d = deps(tmp_path, install=lambda **kw: {"backend": "cuda"})
    T.invoke("plan_model", {"reference": REFERENCE}, deps=d)   # write_config needs a settled model
    out = T.invoke(name, args, deps=d, confirmed=confirmed)
    assert out["ok"] is True, out
    text = json.dumps(out)
    assert json.loads(text) == out
    assert set(out) == {"tool", "ok", "consequence", "result"}


def test_install_runtime_output_survives_a_json_round_trip(tmp_path):
    d = deps(tmp_path, install=lambda **kw: {"backend": "cuda", "path": "x"})
    out = T.invoke("install_runtime", {}, deps=d, confirmed=True)
    assert json.loads(json.dumps(out)) == out


def test_a_handler_that_returns_an_object_is_caught_here_not_at_the_transport(tmp_path):
    """The strictness is the point: a dataclass leaking out is a bug, and this is where it dies."""
    for bad in (MODEL, Path("C:/models/x.gguf"), {"set": {1, 2}}, {1: "int key"},
                float("nan")):
        with pytest.raises(T.ToolError) as exc:
            T._json_safe(bad)
        assert exc.value.code == "internal"


def test_a_handler_returning_an_object_produces_a_structured_error(tmp_path):
    probe = T.Tool(name="probe", description="d", consequence=T.READ_ONLY, params=(),
                   handler=lambda a, dd: {"model": MODEL})
    # Drive the same path invoke does, since the registry is closed to test-only tools.
    with pytest.raises(T.ToolError):
        T._json_safe(probe.handler({}, deps(tmp_path)), "probe.result")


def test_plan_output_carries_both_the_data_and_the_plain_summary(tmp_path):
    out = T.invoke("plan_model", {"reference": REFERENCE}, deps=deps(tmp_path))
    result = out["result"]
    assert result["ok"] is True
    assert result["config"]["context"] == 16384
    assert result["would_download_bytes"] == good_plan().download_bytes
    assert result["runtime_installed"] is True
    assert "estimated" in result["summary"].lower()


def test_inspect_reports_planner_verdicts_and_never_invents_one(tmp_path):
    out = T.invoke("inspect_model", {"reference": REFERENCE}, deps=deps(tmp_path))
    versions = {v["format"]: v for v in out["result"]["versions"]}
    assert versions["Q4_K_M"]["forgeloop_would_pick"] is True
    assert versions["Q4_K_M"]["fits"] is True
    assert versions["Q8_0"]["fits"] is False
    assert versions["Q8_0"]["margin_bytes"] < 0
    assert versions["Q4_K_M"]["size_basis"] == "listing"


def test_search_labels_its_guess_as_a_guess(tmp_path):
    out = T.invoke("search_models", {"query": "qwen3 8b"}, deps=deps(tmp_path))
    result = out["result"]
    assert "guessed" in result["caveat"]
    for hit in result["results"]:
        assert hit["fit"]["basis"] == "estimated-from-name"
        assert hit["fit"]["assumed_format"] == T.SEARCH_FIT_QUANT


def test_scan_reports_unmeasured_bandwidth_as_unmeasured(tmp_path):
    """The fleet never reports a bandwidth it did not measure; the basis says which state it is."""
    out = T.invoke("scan_machine", {}, deps=deps(tmp_path))
    memory = out["result"]["memory"]
    assert memory["measured_bandwidth_gbps"] is None
    assert memory["bandwidth_basis"] == "not_measured"
    assert out["result"]["usable_for_a_model"]["vram_bytes"] > 0


def test_recommendations_carry_their_caveat(tmp_path):
    out = T.invoke("recommend_models", {"use_cases": ["coding"], "top": 2}, deps=deps(tmp_path))
    assert out["result"]["count"] == 2
    assert "priors" in out["result"]["caveat"]
    assert out["result"]["recommendations"][0]["reference"] == REFERENCE


def test_no_recommendations_is_an_answer_not_an_error(tmp_path):
    d = deps(tmp_path, recommend=lambda hw, pref, top_k=3: [])
    out = T.invoke("recommend_models", {"use_cases": ["coding"]}, deps=d)
    assert out["ok"] is True
    assert out["result"]["count"] == 0
    assert "make_it_run" in out["result"]["note"]


# =============================================================================================
# Session lifecycle — the state that makes stop_model safe
# =============================================================================================
def test_start_then_stop(tmp_path):
    d = deps(tmp_path)
    started = T.invoke("start_model", {"reference": REFERENCE}, deps=d, confirmed=True)
    assert started["result"]["running"] is True
    assert started["result"]["endpoint"].endswith("/v1")
    session = d.state.session
    stopped = T.invoke("stop_model", {}, deps=d)
    assert stopped["result"]["stopped"] is True
    assert session.stops == 1
    assert d.state.session is None


def test_stopping_nothing_is_not_an_error(tmp_path):
    out = T.invoke("stop_model", {}, deps=deps(tmp_path))
    assert out["ok"] is True
    assert out["result"]["stopped"] is False


def test_stop_model_takes_no_arguments_at_all(tmp_path):
    """It can only stop what this surface started; there is no process id to point it at."""
    assert T.tool("stop_model").params == ()
    out = T.invoke("stop_model", {"pid": 1234}, deps=deps(tmp_path))
    assert out["ok"] is False
    assert out["error"]["code"] == "unknown_argument"


def test_a_second_model_is_refused_while_one_is_running(tmp_path):
    launcher = Recorder(lambda p, **kw: FakeSession(p if isinstance(p, Plan) else good_plan()))
    d = deps(tmp_path, start=launcher)
    T.invoke("start_model", {"reference": REFERENCE}, deps=d, confirmed=True)
    assert len(launcher.calls) == 1
    out = T.invoke("start_model", {"reference": "org/Qwen3-4B"}, deps=d, confirmed=True)
    assert out["ok"] is False
    assert out["error"]["code"] == "already_running"
    assert len(launcher.calls) == 1


def test_a_failed_plan_stops_a_launch(tmp_path):
    launcher = Recorder(None)
    d = deps(tmp_path, plan=lambda reference, **kw: failed_plan(reference), start=launcher)
    out = T.invoke("start_model", {"reference": REFERENCE}, deps=d, confirmed=True)
    assert out["ok"] is False
    assert out["error"]["code"] == "plan_failed"
    assert not launcher.called


def test_write_config_points_at_a_live_server_when_there_is_one(tmp_path):
    d = deps(tmp_path)
    T.invoke("start_model", {"reference": REFERENCE}, deps=d, confirmed=True)
    out = T.invoke("write_config", {"path": "configs/models.fleet.yaml"}, deps=d, confirmed=True)
    assert out["ok"] is True
    doc = yaml.safe_load((tmp_path / "project" / "configs" / "models.fleet.yaml")
                         .read_text(encoding="utf-8"))
    assert doc["models"]["local_worker"]["base_url"].endswith("/v1")


def test_the_plan_behind_a_confirmation_is_the_plan_that_runs(tmp_path):
    """Describe-then-do must read one object, or the description is not a description of the act."""
    planner = Recorder(lambda reference, **kw: good_plan(reference))
    d = deps(tmp_path, plan=planner)
    with pytest.raises(T.ConfirmationRequired) as raised:
        T.invoke("download_model", {"reference": REFERENCE}, deps=d)
    described = raised.value.details["bytes"]
    out = T.invoke("download_model", {"reference": REFERENCE}, deps=d, confirmed=True)
    assert out["result"]["bytes_expected"] == described
    assert len(planner.calls) == 1     # one plan, read twice


def test_offline_refuses_the_network_tools(tmp_path):
    d = deps(tmp_path, is_offline=lambda: True)
    search = T.invoke("search_models", {"query": "qwen"}, deps=d)
    assert search["error"]["code"] == "offline"
    download = T.invoke("download_model", {"reference": REFERENCE}, deps=d, confirmed=True)
    assert download["error"]["code"] == "offline"


def test_hardware_is_detected_once_per_conversation(tmp_path):
    """Detection spawns processes; doing it per tool call would make the assistant unusable."""
    detector = Recorder(lambda quick=True: hardware())
    d = deps(tmp_path, detect=detector)
    T.invoke("scan_machine", {}, deps=d)
    T.invoke("search_models", {"query": "qwen"}, deps=d)
    T.invoke("check_runtime", {}, deps=d)
    assert len(detector.calls) == 1
    T.invoke("scan_machine", {"refresh": True}, deps=d)
    assert len(detector.calls) == 2


# =============================================================================================
# Adversarial review (batch 13): a consent prompt for an action that cannot happen.
# =============================================================================================
@pytest.mark.parametrize("name", ["start_model", "download_model"])
def test_a_doomed_action_is_never_put_to_a_person_as_a_question(tmp_path, name):
    """The previewer used to return the plan's FAILURE as the confirmation description, so a
    beginner was shown "ForgeLoop could not work out how to run X: it is not in the local cache"
    and then asked "Go ahead?" — answered yes, and got the error anyway.

    A prompt that does not matter is how somebody learns to stop reading the ones that do, and the
    ones that do are the two on either side of it spending 5 GB of their data allowance. Nothing can
    be gained by asking, so nothing asks: ``invoke`` turns the previewer's refusal into a
    ``preview_failed`` result the assistant can act on, with no human interrupted."""
    d = deps(tmp_path, plan=lambda reference, **kw: failed_plan(reference))
    out = T.invoke(name, {"reference": REFERENCE}, deps=d)      # note: confirmed NOT passed
    assert out["ok"] is False
    assert out["error"]["code"] == "preview_failed"
    assert "every option needs more memory" in out["error"]["message"], \
        "the reason the person would want is missing"
    assert "pending_confirmation" not in out, "a human was asked about something that cannot happen"


def test_a_workable_plan_still_asks(tmp_path):
    """The other direction, so the fix above cannot become 'never ask'."""
    d = deps(tmp_path)
    with pytest.raises(T.ConfirmationRequired) as raised:
        T.invoke("start_model", {"reference": REFERENCE}, deps=d)
    assert raised.value.consequence == T.CHANGES_SYSTEM
