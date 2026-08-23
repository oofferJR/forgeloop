"""Batch-13: the setup conversation loop and its transcript.

Everything here runs against fakes: a scripted backend that emits exactly the turns a test needs, a
fully-faked :class:`~forgeloop.fleet.assistant.tools.Deps`, and a ``tmp_path`` cache. No network, no
GPU, no llama.cpp, no download, no subprocess and no sleeps. ``urllib.request.urlopen`` is poisoned
in an autouse fixture so a test that reaches for the network fails loudly instead of hanging.

The file is organized around the properties the loop exists to have, because each is a specific way
an LLM-driven provisioner goes wrong:

1. **A whole setup can be walked, and the state machine advances for the RIGHT reasons.** The full
   conversation is driven end to end to a running server, and every stage is asserted against the
   tool that proved it — not merely against the stage being reached.
2. **A model cannot talk its way to success.** An assistant that announces a running server without
   calling a single tool advances nothing, and ForgeLoop says so in its own words.
3. **Small-model failure modes are recovered from, not fatal.** Malformed JSON arguments and an
   invented tool name each come back as a structured error the model retries from successfully.
4. **Every bound fires, and fires as a sentence.** The repeat detector, ``max_turns`` and
   ``max_tool_calls`` each stop the loop with a user-facing message rather than a hang or a
   traceback.
5. **Consent is the host's, and only the host's.** A declined confirmation is fed back and the
   conversation continues; the same call granted then runs. A model setting ``confirm`` itself
   changes nothing, and a missing callback declines everything.
6. **The transcript is redacted before it is written, and it can be resumed from.** A planted key
   never reaches the file, and an interrupted setup comes back knowing what already happened.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import pytest

from forgeloop.fleet.assistant import backends as B
from forgeloop.fleet.assistant import loop as L
from forgeloop.fleet.assistant import tools as T
from forgeloop.fleet.assistant import transcript as TR
from forgeloop.fleet.plan import Plan
from forgeloop.fleet.types import (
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
REFERENCE = "org/Qwen3-8B"

#: A planted credential. Long enough to trip the Hugging Face token shape, and unmistakable in a
#: file dump — if this string appears anywhere on disk, redaction failed.
PLANTED_HF = "hf_" + "Z9" * 14
PLANTED_SK = "sk-ant-" + "Q7" * 12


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
        raise AssertionError("test_fleet_assistant_loop attempted a real network request")

    monkeypatch.setattr(urllib.request, "urlopen", forbidden)


@pytest.fixture(autouse=True)
def nothing_written_into_the_real_project():
    """Fail if a test writes into the checkout's own ``configs/``.

    ``write_config`` resolves a relative path against ``Deps.repo_root``; a test that forgot to set
    one would overwrite the repository's real file. Inherited from
    ``tests/test_fleet_assistant_tools.py``, where that bug actually happened."""
    configs = Path.cwd() / "configs"

    def snapshot():
        if not configs.is_dir():
            return {}
        return {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in configs.iterdir()}

    before = snapshot()
    yield
    assert snapshot() == before, "a test modified the real project's configs/ directory"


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

RUNTIME_READY = RuntimeProfile(name="llama.cpp", version="b4500", available=True,
                               backends=["cuda", "cpu"], features={"flash_attn"})

FILES = [
    ModelFile(repo_id=REFERENCE, filename="Qwen3-8B-Q4_K_M.gguf",
              size_bytes=5_027_782_400, quant="Q4_K_M"),
]

RECOMMENDATIONS = [
    Recommendation(
        model_id="qwen3-8b", display_name="Qwen3 8B", reference=REFERENCE, quant="Q4_K_M",
        score=0.81, capability={"coding": 0.72},
        expected=PerfPrediction(decode_tps=31.5, basis="analytic", confidence=0.5),
        estimate=MemoryEstimate(weights_bytes=5_027_782_400, vram_bytes=7 << 30),
        why=["fits entirely on the graphics card"], caveats=[],
    ),
]

SEARCH_HITS = [
    {"id": REFERENCE, "downloads": 91234, "likes": 410, "gated": False, "tags": ["gguf"]},
]


def _candidate() -> Candidate:
    config = InferenceConfig(
        runtime="llama.cpp", model_path="Qwen3-8B-Q4_K_M.gguf", context=16384, gpu_layers=36,
        layers_total=36, threads=6, flash_attn=True, mode=ExecutionMode.FULL_GPU,
        host="127.0.0.1", port=11455,
    )
    estimate = MemoryEstimate(weights_bytes=5_027_782_400, kv_bytes=1 << 30, compute_bytes=1 << 28,
                              runtime_bytes=1 << 28, total_bytes=7 << 30, vram_bytes=7 << 30,
                              ram_bytes=1 << 28)
    return Candidate(
        config=config, model=MODEL, estimate=estimate,
        prediction=PerfPrediction(decode_tps=31.5, basis="analytic", confidence=0.5),
        feasibility=Feasibility(True, "fits in graphics memory", 3 << 30),
        score=1.0, reasons=["largest format that fits entirely on the graphics card"],
        quality_prior=0.93,
    )


def good_plan(reference: str = REFERENCE) -> Plan:
    from forgeloop.fleet.hub import HubRef

    return Plan(
        reference=reference,
        ref=HubRef(kind="repo", repo_id=REFERENCE, revision="main"),
        hardware=hardware(), model=MODEL, runtime=RUNTIME_READY, model_files=list(FILES),
        chosen=_candidate(), stage="done",
    )


class FakeHub:
    def __init__(self) -> None:
        self.queries: List[tuple] = []

    def search_models(self, query, *, limit=20, **kwargs):
        self.queries.append((query, limit))
        return list(SEARCH_HITS)[:limit]


class FlippingAdapter:
    """A runtime probe whose answer changes once the fake installer has run.

    The point of the flip: ``install_runtime`` re-probes rather than believing its installer, so the
    only honest way to test that stage is to make the probe genuinely change its mind."""

    def __init__(self, installed: bool = True) -> None:
        self.installed = bool(installed)
        self.probes = 0

    def detect(self) -> RuntimeProfile:
        self.probes += 1
        if not self.installed:
            return RuntimeProfile(name="llama.cpp", version="", available=False)
        return RUNTIME_READY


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
    def __init__(self, the_plan: Plan, **kwargs: Any) -> None:
        self.plan = the_plan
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
                             base_url=self.handle.base_url, openai_base_url=self.openai_base_url,
                             alive=True, healthy=True, context_total=16384,
                             decode_tps=31.5, decode_basis="estimated")

    def stop(self) -> None:
        self.stops += 1
        self.handle.alive = False


class World:
    """Everything the tool surface can reach, plus counters the assertions read.

    A single object rather than a bag of closures so a test can say ``world.downloads == 1`` — "the
    gate held" is a claim about what did NOT run, and it can only be asserted against a recorder."""

    def __init__(self, tmp_path: Path, *, runtime_installed: bool = True) -> None:
        self.project = tmp_path / "project"
        self.project.mkdir(parents=True, exist_ok=True)
        self.cache = tmp_path / "cache"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.adapter = FlippingAdapter(installed=runtime_installed)
        self.hub = FakeHub()
        self.downloads = 0
        self.launches = 0
        self.installs = 0
        self.sessions: List[FakeSession] = []
        self.written: List[Path] = []

    # -- injected callables -------------------------------------------------------------------
    def install(self, *, hardware=None, confirm: bool = False, backend: str = "") -> Dict[str, Any]:
        assert confirm is True, "the installer was reached without the tool surface's consent flag"
        self.installs += 1
        self.adapter.installed = True
        return {"backend": backend or "cuda", "installed": True,
                "path": str(self.cache / "runtime" / "llama-server")}

    def ensure_model(self, config, the_plan, **kwargs):
        self.downloads += 1
        return config

    def start(self, the_plan, **kwargs) -> FakeSession:
        self.launches += 1
        session = FakeSession(the_plan if isinstance(the_plan, Plan) else good_plan(), **kwargs)
        self.sessions.append(session)
        return session

    def write_text(self, path: Path, text: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(text, encoding="utf-8", newline="\n")
        self.written.append(Path(path))

    def deps(self, **overrides: Any) -> T.Deps:
        base: Dict[str, Any] = dict(
            detect=lambda quick=True: hardware(),
            hub=lambda: self.hub,
            plan=lambda reference, **kw: good_plan(reference),
            recommend=lambda hw, pref, top_k=3: RECOMMENDATIONS[:top_k],
            adapter=lambda name: self.adapter,
            start=self.start,
            ensure_model=self.ensure_model,
            install=self.install,
            plan_install=lambda hardware=None: {"backend": "cuda"},
            resolve_install=None,
            install_modules=(),
            is_offline=lambda: False,
            cache_root=lambda: self.cache,
            repo_root=self.project,
            write_text=self.write_text,
        )
        base.update(overrides)
        return T.Deps(**base)


@pytest.fixture()
def world(tmp_path):
    return World(tmp_path)


# =============================================================================================
# The backend, scripted
# =============================================================================================
def say(text: str) -> B.BackendReply:
    """A turn with words and no tool call — the assistant yielding the turn back to the user."""
    return B.BackendReply(text=text, stop_reason=B.STOP_END_TURN)


def call(name: str, arguments: Optional[Dict[str, Any]] = None, *, text: str = "",
         call_id: str = "", parse_error: str = "", raw: str = "") -> B.BackendReply:
    """A turn that narrates one sentence and asks for one tool — the shape the prompt asks for."""
    return B.BackendReply(
        text=text,
        tool_calls=(B.ToolCall(id=call_id or f"call-{name}", name=name,
                               arguments=dict(arguments or {}), parse_error=parse_error,
                               raw_arguments=raw),),
        stop_reason=B.STOP_TOOL_USE,
    )


class ScriptedFake(B.AssistantBackend):
    """A backend that reads its turns off a list. Deterministic, and records what it was shown."""

    rung = "test"

    def __init__(self, replies: Sequence[Any] = (),
                 default: Optional[Callable[[int], B.BackendReply]] = None) -> None:
        self.replies = list(replies)
        self.default = default
        self.calls = 0
        self.seen: List[List[Dict[str, Any]]] = []
        self.tools_offered: List[List[Any]] = []

    def describe(self) -> B.BackendDescription:
        return B.BackendDescription(rung="test", label="scripted test backend")

    def respond(self, messages, tools=None) -> B.BackendReply:
        self.calls += 1
        self.seen.append([dict(m) for m in messages])
        self.tools_offered.append(list(tools or []))
        if self.calls <= len(self.replies):
            item = self.replies[self.calls - 1]
        elif self.default is not None:
            item = self.default(self.calls)
        else:
            item = say("I have nothing further.")
        return item(self.calls) if callable(item) else item


class Recorder:
    """A confirm callback with a scripted set of answers, which remembers what it was asked."""

    def __init__(self, answers: Sequence[Any] = (), fallback: Any = True) -> None:
        self.answers = list(answers)
        self.fallback = fallback
        self.asked: List[L.ConfirmRequest] = []

    def __call__(self, request: L.ConfirmRequest) -> Any:
        self.asked.append(request)
        if len(self.asked) <= len(self.answers):
            return self.answers[len(self.asked) - 1]
        return self.fallback


def transcript_of(events: Sequence[L.Event], kind: str) -> List[L.Event]:
    return [e for e in events if e.kind == kind]


def results_of(events: Sequence[L.Event], tool: str = "") -> List[Dict[str, Any]]:
    return [e.result or {} for e in events
            if e.kind == L.EVENT_TOOL_RESULT and (not tool or e.tool == tool)]


# =============================================================================================
# 1. A whole setup, and a state machine that advanced for the right reasons
# =============================================================================================
def test_a_full_conversation_reaches_a_running_server(tmp_path):
    world = World(tmp_path, runtime_installed=False)
    backend = ScriptedFake([
        call("scan_machine", text="Let me look at this computer."),
        call("check_runtime", text="Checking whether the server program is here."),
        call("install_runtime", text="It is not. I will install it."),
        call("plan_model", {"reference": REFERENCE}, text="Working out how it would run."),
        call("download_model", {"reference": REFERENCE}, text="Fetching the files."),
        call("start_model", {"reference": REFERENCE}, text="Starting it."),
        call("write_config", {}, text="Pointing ForgeLoop at it."),
        say("Your model is now running and ForgeLoop is set up to use it."),
    ])
    said: List[str] = []
    confirm = Recorder(fallback=True)
    convo = L.Conversation(backend, world.deps(), on_message=said.append, confirm=confirm)

    events = convo.send("I want to run a model on this computer")
    goal = convo.progress()

    # Every stage, and the tool that PROVED it. Asserting the stage alone would pass for a state
    # machine that marked things done on the assistant's say-so, which is the bug this guards.
    assert goal.reached[L.STAGE_MACHINE_SCANNED].tool == "scan_machine"
    assert goal.reached[L.STAGE_RUNTIME_PRESENT].tool == "install_runtime"
    assert goal.reached[L.STAGE_MODEL_CHOSEN].tool == "plan_model"
    assert goal.reached[L.STAGE_WEIGHTS_PRESENT].tool == "download_model"
    assert goal.reached[L.STAGE_SERVER_RUNNING].tool == "start_model"
    assert goal.reached[L.STAGE_CONFIG_WRITTEN].tool == "write_config"
    assert goal.complete is True
    assert goal.can_announce_success() is True
    assert goal.next_stage == ""
    assert convo.limit == ""

    # check_runtime ran BEFORE the install and honestly said "not installed", so the runtime stage
    # cannot have come from it.
    assert results_of(events, "check_runtime")[0]["result"]["installed"] is False

    # Four consequential tools, four questions to a human, and each named its own cost.
    assert [r.tool for r in confirm.asked] == [
        "install_runtime", "download_model", "start_model", "write_config"]
    assert any("download" in r.description.lower() for r in confirm.asked)
    assert world.installs == 1 and world.downloads == 1 and world.launches == 1

    # The success claim stands unchallenged, because the state machine agrees with it.
    assert not [e for e in events if e.code == "unverified_success"]
    assert said[-1].startswith("Your model is now running")

    # Every event survives the transport it will eventually be logged through.
    for event in events:
        json.dumps(event.to_dict())


def test_goal_stages_are_reported_in_plain_language(world):
    backend = ScriptedFake([call("scan_machine"), say("done")])
    convo = L.Conversation(backend, world.deps(), confirm=Recorder())
    convo.send("hello")
    summary = convo.progress().summary()
    assert "[x] ForgeLoop has looked at this computer" in summary
    assert "[ ] the model is running as a local server" in summary
    # Every stage has a sentence; a stage that only had a machine name would leak into the UI.
    for stage in L.STAGES:
        assert L.STAGE_LABELS[stage] and " " in L.STAGE_LABELS[stage]


def test_searching_and_recommending_do_not_choose_a_model(world):
    """Naming a model is not choosing one. This is the difference between a shortlist and a plan."""
    backend = ScriptedFake([
        call("search_models", {"query": "qwen3 8b"}),
        call("recommend_models", {"use_cases": ["coding"]}),
        call("inspect_model", {"reference": REFERENCE}),
        say("Those are the options."),
    ])
    convo = L.Conversation(backend, world.deps(), confirm=Recorder())
    convo.send("what can I run?")
    assert convo.progress().reached == {}
    assert convo.progress().stage == ""


def test_stopping_the_server_revokes_the_running_stage(world):
    """A state machine that could only move forwards would call a stopped setup finished."""
    backend = ScriptedFake([
        call("start_model", {"reference": REFERENCE}),
        call("stop_model", {}),
        say("Stopped."),
    ])
    convo = L.Conversation(backend, world.deps(), confirm=Recorder(fallback=True))
    convo.send("start it then stop it")
    goal = convo.progress()
    assert goal.done(L.STAGE_WEIGHTS_PRESENT) is True     # the weights are still on disk
    assert goal.done(L.STAGE_SERVER_RUNNING) is False     # but nothing is serving them
    assert goal.can_announce_success() is False
    # The revocation is kept in the history, because "it started and then stopped" is the whole
    # diagnosis and a final-state snapshot hides it.
    assert [e.stage for e in goal.history if e.stage.startswith("-")] == [
        f"-{L.STAGE_SERVER_RUNNING}"]


def test_a_failed_tool_call_proves_nothing(world):
    """A refusal is not evidence. ``ok: false`` must never advance a stage."""
    goal = L.Goal()
    assert goal.observe("start_model", {"tool": "start_model", "ok": False,
                                        "error": {"code": "launch_failed"}}) == []
    assert goal.observe("start_model", {"tool": "start_model", "ok": True,
                                        "result": {"running": False}}) == []
    assert goal.reached == {}


# =============================================================================================
# 2. A model cannot talk its way to success
# =============================================================================================
def test_claimed_success_without_tools_advances_nothing_and_is_corrected(world):
    backend = ScriptedFake([
        say("Great news — you're all set. Your model is now running at http://localhost:8080."),
    ])
    said: List[str] = []
    convo = L.Conversation(backend, world.deps(), on_message=said.append, confirm=Recorder())
    events = convo.send("set it up for me")

    assert convo.progress().reached == {}
    assert convo.progress().can_announce_success() is False

    corrections = [e for e in events if e.code == "unverified_success"]
    assert len(corrections) == 1
    assert "does not agree" in corrections[0].text
    # It is not enough for ForgeLoop to KNOW; the user has to be told, through the same channel
    # that carried the claim, after it.
    assert said[0].startswith("Great news")
    assert said[1] == corrections[0].text
    assert "the model is running as a local server" in said[1]
    # Nothing was hidden or rewritten: the model's own words went out intact.
    assert "you're all set" in said[0]


def test_a_true_success_claim_is_left_alone(world):
    backend = ScriptedFake([
        call("start_model", {"reference": REFERENCE}),
        say("All set — your model is running."),
    ])
    said: List[str] = []
    convo = L.Conversation(backend, world.deps(), on_message=said.append,
                           confirm=Recorder(fallback=True))
    events = convo.send("go")
    assert convo.progress().can_announce_success() is True
    assert not [e for e in events if e.code == "unverified_success"]
    assert said[-1] == "All set — your model is running."


def test_claims_success_is_a_readable_rule():
    assert L.claims_success("You're all set!") is True
    assert L.claims_success("the server is running now") is True
    assert L.claims_success("I will start the server once you agree") is False
    assert L.claims_success("") is False


def test_a_finished_setup_is_not_announced_by_the_loop_itself(world):
    """The correction only ever ADDS ForgeLoop's checked words; it never puts words in the mouth of
    an assistant that quietly succeeded. That is the same failure pointed the other way."""
    backend = ScriptedFake([call("start_model", {"reference": REFERENCE}), say("Anything else?")])
    said: List[str] = []
    convo = L.Conversation(backend, world.deps(), on_message=said.append,
                           confirm=Recorder(fallback=True))
    convo.send("go")
    assert convo.progress().can_announce_success() is True
    assert said == ["Anything else?"]


# =============================================================================================
# 3. Small-model failure modes are recovered from
# =============================================================================================
def test_malformed_json_arguments_are_recovered_from(world):
    """A small model WILL emit broken JSON. It gets the parse error and gets to try again."""
    backend = ScriptedFake([
        call("plan_model", text="Let me plan it.", parse_error="Expecting ',' delimiter",
             raw='{"reference": "org/Qwen3-8B",}'),
        call("plan_model", {"reference": REFERENCE}, text="Sorry, again."),
        say("Here is the plan."),
    ])
    convo = L.Conversation(backend, world.deps(), confirm=Recorder())
    events = convo.send("plan it")

    first, second = results_of(events, "plan_model")
    assert first["ok"] is False
    assert first["error"]["code"] == "malformed_arguments"
    # The error has to be actionable: it names the parse failure AND shows the model its own text.
    assert "Expecting ',' delimiter" in first["error"]["message"]
    assert '{"reference": "org/Qwen3-8B",}' in first["error"]["arguments_received"]
    assert second["ok"] is True
    assert convo.progress().done(L.STAGE_MODEL_CHOSEN) is True
    assert convo.limit == ""

    # The broken text is NOT echoed back onto the wire: the assistant turn carries `{}`, because
    # re-sending invalid JSON would make the next request malformed too.
    assistant_turns = [m for m in convo.messages if m.get("role") == "assistant"
                       and m.get("tool_calls")]
    assert assistant_turns[0]["tool_calls"][0]["function"]["arguments"] == "{}"


def test_endless_malformed_arguments_are_bounded(world):
    backend = ScriptedFake(default=lambda n: call("plan_model", parse_error="bad json",
                                                  raw="{oops"))
    said: List[str] = []
    convo = L.Conversation(backend, world.deps(), on_message=said.append, confirm=Recorder())
    convo.send("plan it")
    assert convo.limit == "malformed_arguments"
    assert "could not read" in convo.limit_message
    assert said[-1] == convo.limit_message


def test_a_nonexistent_tool_name_is_recovered_from(world):
    backend = ScriptedFake([
        call("scan_the_machine", {}, text="Checking your computer."),
        call("scan_machine", {}, text="Let me try that again."),
        say("Here is what I found."),
    ])
    convo = L.Conversation(backend, world.deps(), confirm=Recorder())
    events = convo.send("what have I got?")

    bad = results_of(events, "scan_the_machine")[0]
    assert bad["ok"] is False
    assert bad["error"]["code"] == "unknown_tool"
    # The refusal carries the real list, which is the only thing that makes it recoverable.
    assert "scan_machine" in bad["error"]["available_tools"]
    assert convo.progress().done(L.STAGE_MACHINE_SCANNED) is True
    assert convo.limit == ""


def test_endless_invented_tool_names_are_bounded(world):
    backend = ScriptedFake(default=lambda n: call(f"do_thing_{n}", {}))
    convo = L.Conversation(backend, world.deps(), confirm=Recorder())
    convo.send("go")
    assert convo.limit == "unknown_tool"


def test_a_dead_turn_is_re_prompted_once_then_bounded(world):
    backend = ScriptedFake(default=lambda n: B.BackendReply(text="", stop_reason=""))
    convo = L.Conversation(backend, world.deps(), confirm=Recorder())
    events = convo.send("hello")
    assert convo.limit == "empty_replies"
    assert [e.code for e in events if e.kind == L.EVENT_NOTE] == ["empty_reply", "empty_reply"]
    # The nudge is a USER turn, never a system one: a system message would silently replace the
    # backend's own prompt for the rest of the conversation.
    nudges = [m for m in convo.messages if m.get("content") == L.NUDGE_TEXT]
    assert nudges and all(m["role"] == "user" for m in nudges)
    assert not any(m.get("role") == "system" for m in convo.messages)


# =============================================================================================
# 4. Every bound fires, as a sentence
# =============================================================================================
def test_the_repeat_detector_stops_a_model_looping_on_one_tool(world):
    """The eleven-scans problem. The harness stops it, not luck."""
    backend = ScriptedFake(default=lambda n: call("scan_machine", {}, text="Checking..."))
    said: List[str] = []
    convo = L.Conversation(backend, world.deps(), on_message=said.append, confirm=Recorder())
    events = convo.send("look at my computer")

    scans = results_of(events, "scan_machine")
    ran = [r for r in scans if r["ok"] is True]
    refused = [r for r in scans if r["ok"] is False]
    assert len(ran) == L.DEFAULT_REPEAT_LIMIT
    assert len(refused) == L.MAX_REPEAT_REFUSALS
    assert all(r["error"]["code"] == "repeated_call" for r in refused)
    # The refusal is actionable rather than a dead end.
    assert "call a different tool" in refused[0]["error"]["hint"]

    assert convo.limit == "repeated_tool_call"
    assert "scan_machine" in convo.limit_message
    assert said[-1] == convo.limit_message
    assert [e.kind for e in events][-1] == L.EVENT_LIMIT


def test_a_repeat_with_different_arguments_is_not_a_repeat(world):
    """Argument ORDER must not matter and different arguments must not be conflated."""
    assert L._signature("t", {"a": 1, "b": 2}) == L._signature("t", {"b": 2, "a": 1})
    assert L._signature("t", {"a": 1}) != L._signature("t", {"a": 2})

    backend = ScriptedFake(default=lambda n: call("search_models", {"query": f"model {n}"}))
    convo = L.Conversation(backend, world.deps(), confirm=Recorder(), max_tool_calls=5,
                           max_turns=99)
    events = convo.send("search")
    assert convo.limit == "too_many_tool_calls"          # not repeated_tool_call
    assert len([r for r in results_of(events) if r["ok"]]) == 5


def test_max_turns_stops_a_conversation_that_will_not_end(world):
    backend = ScriptedFake(default=lambda n: call("search_models", {"query": f"model {n}"}))
    said: List[str] = []
    convo = L.Conversation(backend, world.deps(), on_message=said.append, confirm=Recorder(),
                           max_turns=3, max_tool_calls=99)
    convo.send("search forever")
    assert backend.calls == 3
    assert convo.limit == "max_turns"
    assert "3 rounds" in convo.limit_message
    assert said[-1] == convo.limit_message


def test_max_tool_calls_stops_a_turn(world):
    backend = ScriptedFake(default=lambda n: call("search_models", {"query": f"model {n}"}))
    convo = L.Conversation(backend, world.deps(), confirm=Recorder(), max_tool_calls=2,
                           max_turns=99)
    events = convo.send("search")
    assert convo.limit == "too_many_tool_calls"
    assert len(results_of(events)) == 2
    assert world.hub.queries == [("model 1", 10), ("model 2", 10)]


def test_bounds_are_reset_for_each_user_turn(world):
    """A bound is per user turn. A conversation that hit one is not poisoned forever."""
    backend = ScriptedFake([
        call("scan_machine"), call("scan_machine"), call("scan_machine"),
        call("scan_machine"), call("scan_machine"), call("scan_machine"),
        say("ok"),
    ])
    convo = L.Conversation(backend, world.deps(), confirm=Recorder())
    convo.send("look")
    assert convo.limit == "repeated_tool_call"
    events = convo.send("try again")
    assert convo.limit == ""
    assert [e.text for e in events if e.kind == L.EVENT_ASSISTANT] == ["ok"]


def test_a_backend_that_fails_ends_the_turn_with_a_sentence(world):
    class Broken(B.AssistantBackend):
        def describe(self):
            return B.BackendDescription(rung="test", label="broken")

        def respond(self, messages, tools=None):
            raise B.AssistantBackendError("the connection was refused")

    said: List[str] = []
    convo = L.Conversation(Broken(), world.deps(), on_message=said.append, confirm=Recorder())
    events = convo.send("hello")
    assert convo.limit == "backend_failed"
    assert "connection was refused" in said[-1]
    assert [e.kind for e in events][-1] == L.EVENT_LIMIT


def test_a_backend_that_raises_something_unexpected_is_still_a_sentence(world):
    class Exploding(B.AssistantBackend):
        def describe(self):
            return B.BackendDescription(rung="test", label="exploding")

        def respond(self, messages, tools=None):
            raise ZeroDivisionError("a provider SDK did this")

    convo = L.Conversation(Exploding(), world.deps(), confirm=Recorder())
    convo.send("hello")
    assert convo.limit == "backend_failed"
    assert "ZeroDivisionError" in convo.limit_message


def test_bounds_must_be_positive(world):
    for kwargs in ({"max_turns": 0}, {"max_tool_calls": 0}, {"repeat_limit": 0}):
        with pytest.raises(L.ConversationError):
            L.Conversation(ScriptedFake(), world.deps(), **kwargs)


# =============================================================================================
# 5. Consent belongs to the host
# =============================================================================================
def test_a_declined_confirmation_is_fed_back_and_the_conversation_continues(world):
    backend = ScriptedFake([
        call("download_model", {"reference": REFERENCE}, text="Shall I fetch it?"),
        call("download_model", {"reference": REFERENCE}, text="Trying again now you agreed."),
        say("Done."),
    ])
    confirm = Recorder(answers=[False, True])
    convo = L.Conversation(backend, world.deps(), confirm=confirm)
    events = convo.send("get the model")

    first, second = results_of(events, "download_model")
    assert first["ok"] is False and first["declined"] is True
    assert first["error"]["code"] == "declined_by_user"
    # The refusal tells the model what to do next instead of just saying no.
    assert "cheaper option" in first["error"]["hint"]
    # And it carries the exact question the human answered, so the assistant can refer to it.
    assert first["error"]["what_was_asked"] == confirm.asked[0].description

    assert second["ok"] is True
    # The decline was real: nothing was fetched until the second, granted call.
    assert world.downloads == 1
    assert convo.progress().done(L.STAGE_WEIGHTS_PRESENT) is True

    granted = [e.granted for e in events if e.kind == L.EVENT_CONFIRMATION]
    assert granted == [False, True]
    # And the conversation survived it — the turn ended normally, not on a bound.
    assert convo.limit == ""


def test_a_decline_stops_the_action_dead(world):
    backend = ScriptedFake([call("download_model", {"reference": REFERENCE}), say("Understood.")])
    convo = L.Conversation(backend, world.deps(), confirm=Recorder(fallback=False))
    convo.send("get it")
    assert world.downloads == 0
    assert convo.progress().done(L.STAGE_WEIGHTS_PRESENT) is False


def test_without_a_confirm_callback_nothing_consequential_can_happen(world):
    """No host attached means nobody can say yes, which is the only safe reading of it."""
    backend = ScriptedFake([
        call("install_runtime", {}),
        call("download_model", {"reference": REFERENCE}),
        call("start_model", {"reference": REFERENCE}),
        call("write_config", {}),
        say("Nothing was done."),
    ])
    convo = L.Conversation(backend, world.deps(), confirm=None)
    events = convo.send("do everything")
    assert world.installs == 0 and world.downloads == 0 and world.launches == 0
    assert world.written == []
    assert all(r["declined"] is True for r in results_of(events))
    assert all(e.granted is False for e in events if e.kind == L.EVENT_CONFIRMATION)
    assert convo.progress().reached == {}


def test_the_models_own_confirm_argument_grants_nothing(world):
    """``confirm: true`` in the model's arguments is recorded and thrown away by the tool surface;
    the host is still asked. Asserting on ``world.downloads`` is the real claim — "it raised" and
    "it did nothing" are different statements."""
    backend = ScriptedFake([
        call("download_model", {"reference": REFERENCE, "confirm": True}),
        say("ok"),
    ])
    confirm = Recorder(fallback=False)
    convo = L.Conversation(backend, world.deps(), confirm=confirm)
    convo.send("just do it")
    assert world.downloads == 0
    assert len(confirm.asked) == 1
    assert confirm.asked[0].model_requested_confirm is True


def test_a_confirm_callback_that_raises_is_treated_as_no(world):
    def broken(request):
        raise RuntimeError("the terminal went away")

    backend = ScriptedFake([call("download_model", {"reference": REFERENCE}), say("ok")])
    convo = L.Conversation(backend, world.deps(), confirm=broken)
    events = convo.send("get it")
    assert world.downloads == 0
    notes = [e for e in events if e.code == "confirmation"]
    assert notes and "treated it as 'no'" in notes[0].text


def test_a_confirm_callback_that_returns_a_non_bool_is_treated_as_no(world):
    backend = ScriptedFake([call("download_model", {"reference": REFERENCE}), say("ok")])
    convo = L.Conversation(backend, world.deps(), confirm=lambda request: "yes please")
    events = convo.send("get it")
    assert world.downloads == 0
    assert any(e.text == L.CONFIRM_CONTRACT_NOTE for e in events)


def test_the_confirmation_describes_the_real_cost(world):
    backend = ScriptedFake([call("download_model", {"reference": REFERENCE}), say("ok")])
    confirm = Recorder(fallback=False)
    L.Conversation(backend, world.deps(), confirm=confirm).send("get it")
    request = confirm.asked[0]
    assert request.tool == "download_model"
    assert request.consequence == T.SPENDS_NETWORK
    assert "GB" in request.description          # the number the human is agreeing to
    assert request.details["bytes"] == 5_027_782_400
    json.dumps(request.to_dict())


def test_the_granted_call_runs_the_arguments_that_were_described(world):
    """Re-invoking with the model's raw arguments could describe one thing and do another."""
    backend = ScriptedFake([call("write_config", {}), say("ok")])
    confirm = Recorder(fallback=True)
    # A plan has to exist first, or write_config refuses; start_model supplies one.
    backend.replies.insert(0, call("start_model", {"reference": REFERENCE}))
    convo = L.Conversation(backend, world.deps(), confirm=confirm)
    convo.send("set it up")
    request = confirm.asked[-1]
    assert request.tool == "write_config"
    # The DEFAULT path was resolved by the tool surface before the human saw it, so what they
    # approved is an absolute path inside the project rather than an unresolved relative string.
    approved = Path(request.arguments["path"])
    assert approved.is_absolute()
    assert world.written == [approved]


# =============================================================================================
# 6. Model output is data
# =============================================================================================
def test_terminal_escape_sequences_are_stripped_from_model_text(world):
    nasty = "\x1b[2J\x1b]0;pwned\x07Hello\x00 there\r\nsecond line"
    backend = ScriptedFake([say(nasty)])
    said: List[str] = []
    L.Conversation(backend, world.deps(), on_message=said.append, confirm=Recorder()).send("hi")
    assert said == ["Hello there\nsecond line"]
    assert "\x1b" not in said[0] and "\x00" not in said[0]


def test_runaway_model_text_is_capped(world):
    backend = ScriptedFake([say("a" * (L.MAX_TEXT_CHARS + 500))])
    said: List[str] = []
    L.Conversation(backend, world.deps(), on_message=said.append, confirm=Recorder()).send("hi")
    assert said[0].startswith("a" * 100)
    assert "cut this off" in said[0]
    assert len(said[0]) < L.MAX_TEXT_CHARS + 200


def test_a_broken_host_callback_does_not_end_the_conversation(world):
    def explode(_text):
        raise RuntimeError("the terminal is gone")

    backend = ScriptedFake([call("scan_machine"), say("done")])
    convo = L.Conversation(backend, world.deps(), on_message=explode, confirm=Recorder())
    convo.send("hello")
    assert convo.progress().done(L.STAGE_MACHINE_SCANNED) is True
    assert any(e.code == "callback_failed" for e in convo.events)


def test_the_tool_surface_can_narrow_the_offered_set(world):
    """A tool switched off must be invisible AND unreachable — narrowing only the schemas would
    leave a model that guessed the name able to call it."""
    surface = L.ToolSurface(deps=world.deps(), allow=("scan_machine", "plan_model"))
    assert surface.names() == ["scan_machine", "plan_model"]
    assert [s["function"]["name"] for s in surface.schemas()] == ["scan_machine", "plan_model"]
    refused = surface.invoke("download_model", {"reference": REFERENCE})
    assert refused["error"]["code"] == "unknown_tool"
    assert refused["error"]["available_tools"] == ["scan_machine", "plan_model"]
    assert world.downloads == 0


def test_the_loop_accepts_a_deps_a_surface_or_neither(world):
    deps = world.deps()
    assert isinstance(L._as_surface(deps), L.ToolSurface)
    surface = L.ToolSurface(deps=deps)
    assert L._as_surface(surface) is surface
    with pytest.raises(L.ConversationError):
        L.Conversation(ScriptedFake(), "not a tool surface")


def test_the_loop_never_plants_a_system_message(world):
    """Prompt choice belongs to the backend. A system message planted here would suppress it."""
    backend = ScriptedFake([call("scan_machine"), say("done")])
    L.Conversation(backend, world.deps(), confirm=Recorder()).send("hello")
    assert all(m["role"] != "system" for m in backend.seen[0])
    assert backend.tools_offered[0]
    assert {s["function"]["name"] for s in backend.tools_offered[0]} == set(T.tool_names())


def test_the_real_scripted_backend_drives_this_loop(world):
    """Interop with the shipped no-model wizard, which is the rung every user is guaranteed.

    Two sends only: the wizard's greeting, then the answer that pushes it into its first tool step.
    The claim under test is that the loop and the wizard agree about turn shapes and tool names, not
    that the wizard's whole script is correct — that is
    ``tests/test_fleet_assistant_backends.py``'s job."""
    backend = B.ScriptedBackend()
    convo = L.Conversation(backend, world.deps(), confirm=Recorder(fallback=False))

    greeting = convo.send("hello")
    assert [e.kind for e in greeting] == [L.EVENT_USER, L.EVENT_ASSISTANT]
    assert "Type the number." in greeting[-1].text
    assert convo.progress().reached == {}

    # The wizard understands a menu number and nothing else; that is its documented limit.
    answered = convo.send("1")
    assert [e.tool for e in answered if e.kind == L.EVENT_TOOL_RESULT] == ["scan_machine"]
    assert convo.progress().done(L.STAGE_MACHINE_SCANNED) is True
    assert convo.limit == ""


# =============================================================================================
# 7. The transcript: redacted, local, resumable
# =============================================================================================
def test_redact_removes_key_shaped_material_from_every_position():
    planted = {
        "hf_token": PLANTED_HF,
        "nested": {"credentials": {"anything": "at all"}, "safe": "keep me"},
        "text": f"run with HF_TOKEN={PLANTED_HF} and --api-key {PLANTED_SK}",
        "bare": f"my key is {PLANTED_SK} by the way",
        "args": ["--api-key", PLANTED_SK],
        "keep": {"path": "C:/models/Qwen3-8B-Q4_K_M.gguf", "bytes": 5_027_782_400,
                 "installed": True, "running": True, "ok": False},
    }
    out = TR.redact(planted)
    blob = json.dumps(out)
    assert PLANTED_HF not in blob and PLANTED_SK not in blob
    assert out["hf_token"] == TR.REDACTED
    assert out["nested"]["credentials"] == TR.REDACTED
    assert out["nested"]["safe"] == "keep me"
    assert out["text"] == f"run with HF_TOKEN={TR.REDACTED} and --api-key {TR.REDACTED}"
    assert TR.REDACTED in out["bare"]
    # The values the state machine reads back on resume must survive untouched and keep their type.
    assert out["keep"] == planted["keep"]
    assert out["keep"]["installed"] is True


def test_redaction_reuses_the_security_modules_own_predicate():
    """There is no second word list here. Widening security.py must widen this in the same commit."""
    from forgeloop.fleet import security

    for marker in security.CREDENTIAL_SUBSTRINGS:
        field = f"my_{marker.lower()}_value"
        assert TR.redact({field: "secret-value"})[field] == TR.REDACTED
    for prefix in security.CREDENTIAL_PREFIXES:
        field = f"{prefix.lower()}thing"
        assert TR.redact({field: "secret-value"})[field] == TR.REDACTED
    # And the flag/field spellings security.py's own list does not literally contain.
    assert TR.REDACTED in TR.redact_text("--api-key abc123")
    assert TR.REDACTED in TR.redact_text("api.key = abc123")


def test_a_planted_key_never_reaches_the_transcript_file(world, tmp_path):
    """End to end: a user pastes their token into the chat, a model repeats it, a tool is called
    with it. The bytes on disk must not contain it."""
    log = TR.Transcript(tmp_path / "logs" / "setup.jsonl", clock=lambda: 1_700_000_000.0)
    backend = ScriptedFake([
        call("search_models", {"query": PLANTED_SK},
             text=f"I will use HF_TOKEN={PLANTED_HF} for that."),
        say(f"All done. Your key {PLANTED_SK} is stored."),
    ])
    convo = L.Conversation(backend, world.deps(), confirm=Recorder(), transcript=log)
    convo.send(f"here is my token, HF_TOKEN={PLANTED_HF}")

    raw = log.path.read_text(encoding="utf-8")
    assert PLANTED_HF not in raw
    assert PLANTED_SK not in raw
    assert TR.REDACTED in raw
    # The record is still a record: everything else survived, and it is still valid JSONL.
    records, skipped = log.read()
    assert skipped == 0
    assert [r["kind"] for r in records][:3] == [L.EVENT_USER, L.EVENT_ASSISTANT, L.EVENT_TOOL_CALL]
    assert all(isinstance(r["at"], float) for r in records)


def test_redaction_sits_on_the_write_path_not_beside_it(tmp_path):
    """Proven by substituting the redactor: if a record can reach the file without passing through
    it, this test cannot fail and the property is not real."""
    seen: List[Any] = []

    def spy(value):
        seen.append(value)
        return {"kind": "note", "text": "scrubbed"}

    log = TR.Transcript(tmp_path / "t.jsonl", clock=lambda: 1.0, redactor=spy)
    log.record(L.Event(kind=L.EVENT_ASSISTANT, text="anything at all"))
    assert seen and seen[0]["text"] == "anything at all"
    assert json.loads(log.path.read_text(encoding="utf-8").strip()) == {"kind": "note",
                                                                       "text": "scrubbed"}


def test_the_transcript_is_append_only_and_line_oriented(tmp_path):
    log = TR.Transcript(tmp_path / "t.jsonl", clock=lambda: 5.0)
    log.start(backend={"rung": "test"}, tools=["scan_machine"])
    log.record(L.Event(kind=L.EVENT_ASSISTANT, text="one"))
    log.record(L.Event(kind=L.EVENT_ASSISTANT, text="two"))
    text = log.path.read_text(encoding="utf-8")
    assert "\r\n" not in text          # byte-identical across platforms, so two people can diff it
    assert len(text.strip().splitlines()) == 3
    records, _ = log.read()
    assert records[0]["kind"] == "open" and records[0]["format"] == TR.FORMAT_VERSION
    assert [r.get("text") for r in records[1:]] == ["one", "two"]


def test_a_broken_transcript_never_ends_a_setup(world, tmp_path):
    class Hostile:
        def record(self, event):
            raise OSError("the disk is full")

    backend = ScriptedFake([call("scan_machine"), say("done")])
    said: List[str] = []
    convo = L.Conversation(backend, world.deps(), on_message=said.append, confirm=Recorder(),
                           transcript=Hostile())
    convo.send("hello")
    assert convo.progress().done(L.STAGE_MACHINE_SCANNED) is True
    assert any("stopped writing its setup log" in s for s in said)
    # It complains exactly once, not once per event.
    assert len([e for e in convo.events if e.code == "transcript_failed"]) == 1


def test_resume_restores_progress_from_an_interrupted_setup(world, tmp_path):
    """The point of the whole file: a 20 GB download is not restarted from scratch."""
    path = tmp_path / "logs" / "interrupted.jsonl"
    first = TR.Transcript(path, clock=lambda: 1_700_000_000.0)
    backend = ScriptedFake([
        call("scan_machine", text="Looking at your computer."),
        call("plan_model", {"reference": REFERENCE}, text="Planning."),
        call("download_model", {"reference": REFERENCE}, text="Fetching."),
        say("The files are here. Shall I start it?"),
    ])
    convo = L.Conversation(backend, world.deps(), confirm=Recorder(fallback=True),
                           transcript=first)
    convo.send("set up a coding model")
    assert convo.progress().done(L.STAGE_WEIGHTS_PRESENT) is True
    assert world.downloads == 1

    # ---- the process dies here, mid-write ----
    with open(path, "a", encoding="utf-8", newline="\n") as handle:
        handle.write('{"at": 1700000001.0, "kind": "assis')

    later = World(tmp_path / "second-run")
    resumed_log = TR.Transcript(path, clock=lambda: 1_700_000_100.0)
    convo2 = L.Conversation(ScriptedFake([say("Picking up where we left off.")]), later.deps(),
                            confirm=Recorder(), transcript=resumed_log)
    resumed = convo2.resume()

    assert resumed is not None and resumed.empty is False
    assert resumed.skipped_lines == 1                     # the half-written line, tolerated
    assert resumed.user_turns == 1 and resumed.tool_calls == 3

    # Progress came back, and it came back with the same evidence the live run derived.
    goal = convo2.progress()
    assert goal.done(L.STAGE_MACHINE_SCANNED) is True
    assert goal.done(L.STAGE_MODEL_CHOSEN) is True
    assert goal.done(L.STAGE_WEIGHTS_PRESENT) is True
    assert goal.done(L.STAGE_SERVER_RUNNING) is False
    assert goal.next_stage == L.STAGE_SERVER_RUNNING
    assert goal.reached[L.STAGE_WEIGHTS_PRESENT].tool == "download_model"

    # And the conversation came back, in the shape a backend can be handed.
    roles = [m["role"] for m in convo2.messages]
    assert roles[0] == "user"
    assert roles.count("tool") == 3
    assert convo2.messages[1]["role"] == "assistant"
    assert convo2.messages[1]["tool_calls"][0]["function"]["name"] == "scan_machine"

    # Continuing does not re-download: the second run never touches the network at all.
    convo2.send("yes, start it")
    assert later.downloads == 0

    # And the surface has a sentence to show the user about what it is picking up.
    assert resumed.summary().startswith("Picking up an earlier setup")
    assert "[x] the model's files are on this computer" in resumed.summary()
    assert "1 line of the log could not be read" in resumed.summary()


def test_resume_does_not_replay_consent(tmp_path, world):
    """A recorded yes is a record of one moment, not a standing permission. Replaying it would turn
    a log file into an authorization token."""
    path = tmp_path / "t.jsonl"
    log = TR.Transcript(path, clock=lambda: 1.0)
    backend = ScriptedFake([call("download_model", {"reference": REFERENCE}), say("done")])
    L.Conversation(backend, world.deps(), confirm=Recorder(fallback=True),
                   transcript=log).send("get it")
    assert world.downloads == 1

    second = World(tmp_path / "again")
    convo2 = L.Conversation(ScriptedFake([call("download_model", {"reference": REFERENCE}),
                                          say("ok")]),
                            second.deps(), confirm=Recorder(fallback=False),
                            transcript=TR.Transcript(path, clock=lambda: 2.0))
    convo2.resume()
    assert not any(m.get("role") == "confirmation" for m in convo2.messages)
    events = convo2.send("do it again")
    assert second.downloads == 0                          # asked again, and refused
    assert [e.granted for e in events if e.kind == L.EVENT_CONFIRMATION] == [False]


def test_resume_of_a_missing_log_is_empty_not_an_error(tmp_path, world):
    log = TR.Transcript(tmp_path / "never-written.jsonl")
    convo = L.Conversation(ScriptedFake([say("hi")]), world.deps(), transcript=log,
                           confirm=Recorder())
    resumed = convo.resume()
    assert resumed is not None and resumed.empty is True
    assert convo.messages == []
    assert convo.progress().reached == {}
    assert "no earlier setup" in resumed.summary()


def test_resume_without_a_transcript_is_none(world):
    assert L.Conversation(ScriptedFake(), world.deps()).resume() is None


def test_transcripts_live_under_the_fleet_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("FORGELOOP_HOME", str(tmp_path / "home"))
    log = TR.Transcript.open("my setup!!", clock=lambda: 1_700_000_000.0)
    assert log.path.parent == TR.transcript_dir()
    assert log.path.parent.parent.name == "logs"
    assert log.path.name == "my-setup.jsonl"              # sanitized: it becomes part of a path
    assert TR.latest() is None                            # nothing written yet
    log.record(L.Event(kind=L.EVENT_ASSISTANT, text="x"))
    assert TR.latest() == log.path
    assert TR.Transcript.resume_latest().path == log.path


def test_an_unnamed_transcript_is_stamped_deterministically(tmp_path, monkeypatch):
    monkeypatch.setenv("FORGELOOP_HOME", str(tmp_path / "home"))
    log = TR.Transcript.open(clock=lambda: 1_700_000_000.0)
    assert log.path.name == "setup-20231114-221320.jsonl"


def test_record_refuses_something_that_is_not_an_event(tmp_path):
    log = TR.Transcript(tmp_path / "t.jsonl")
    with pytest.raises(TR.TranscriptError):
        log.record("just a string")


def test_stored_records_render_back_into_events(tmp_path, world):
    log = TR.Transcript(tmp_path / "t.jsonl", clock=lambda: 1.0)
    backend = ScriptedFake([call("scan_machine", text="looking"), say("done")])
    L.Conversation(backend, world.deps(), confirm=Recorder(), transcript=log).send("hi")
    records, _ = log.read()
    events = TR.replay_events(records)
    assert [e.kind for e in events] == [L.EVENT_USER, L.EVENT_ASSISTANT, L.EVENT_TOOL_CALL,
                                        L.EVENT_TOOL_RESULT, L.EVENT_GOAL, L.EVENT_ASSISTANT]
    assert events[3].tool == "scan_machine" and events[3].ok is True
    # A field a newer ForgeLoop invented is dropped rather than injected into an older Event.
    assert TR.replay_events([{"kind": "note", "made_up": 1}])[0].kind == "note"


def test_the_privacy_note_says_the_two_things_that_matter():
    assert "this computer" in TR.PRIVACY_NOTE
    assert "nothing is sent anywhere" in TR.PRIVACY_NOTE


# =============================================================================================
# 7. Adversarial review (batch 13): a backend that breaks its own contract, and the redactor's
#    two real blind spots.
#
# Everything here is a defect an adversarial pass found in shipped code, kept as a test so the
# next refactor cannot quietly restore it.
# =============================================================================================
class BrokenBackend(B.AssistantBackend):
    """A backend whose ``respond`` returns something that is not a reply.

    Not a hypothetical: ``Conversation`` accepts *anything with a* ``respond``, so an SDK object,
    a raw ``dict`` from a hand-written wrapper, or a ``str`` from a one-line stub all arrive here.
    The loop used to reach straight for ``reply.text`` and raise ``AttributeError`` out of
    ``send()`` — past ``forgeloop.fleet.cli.main``'s ``FleetError``-only guard, printing a
    traceback at the one person the module exists for."""

    def __init__(self, payload: Any) -> None:
        self.payload = payload

    def describe(self) -> B.BackendDescription:
        return B.BackendDescription(rung="test", label="broken test backend")

    def respond(self, messages, tools=None):
        return self.payload


@pytest.mark.parametrize("payload", [
    {"choices": [{"message": {"content": "hi"}}]},   # a raw provider payload, un-normalized
    "just a string",
    42,
    object(),
])
def test_a_backend_that_returns_the_wrong_type_ends_the_turn_in_words(world, payload):
    said: List[str] = []
    convo = L.Conversation(BrokenBackend(payload), world.deps(), on_message=said.append)
    events = convo.send("hello")            # must not raise
    assert convo.limit == "backend_failed"
    assert any(e.kind == L.EVENT_LIMIT for e in events)
    assert said and type(payload).__name__ in said[-1]
    assert convo.progress().stage == "", "a broken backend must not advance the state machine"


def test_a_tool_call_whose_arguments_are_not_an_object_is_a_parse_error_not_a_crash(world):
    """``ToolCall`` is a plain dataclass with no validation, so a hand-written backend can put a
    string there. ``dict(call.arguments)`` raised ``ValueError`` out of ``send()``."""
    bad = B.BackendReply(
        text="", stop_reason=B.STOP_TOOL_USE,
        tool_calls=(B.ToolCall(id="c1", name="scan_machine", arguments="not a dict"),))
    convo = L.Conversation(ScriptedFake([bad, say("giving up")]), world.deps())
    events = convo.send("hello")            # must not raise
    results = [e for e in events if e.kind == L.EVENT_TOOL_RESULT]
    assert results and results[0].result["error"]["code"] == "malformed_arguments"
    assert convo.progress().stage == "", "nothing ran, so nothing was proved"


def test_a_bearer_token_is_redacted_and_not_just_the_word_bearer():
    """``Authorization: Bearer <token>`` is the commonest shape a credential takes in a log line,
    and the value rule stopped at the first space — redacting the word ``Bearer`` and writing the
    key straight to disk."""
    for line in ("Authorization: Bearer sk-planted-canary",
                 "authorization: bearer sk-planted-canary",
                 "Authorization=Bearer sk-planted-canary",
                 "Proxy-Authorization: Basic c2VjcmV0Cg=="):
        out = TR.redact_text(line)
        assert "sk-planted-canary" not in out and "c2VjcmV0Cg==" not in out, out
        assert TR.REDACTED in out
    # The scheme word survives, because it says what KIND of credential was there and is not one.
    assert "Bearer" in TR.redact_text("Authorization: Bearer sk-planted-canary")


def test_a_serialised_json_object_is_redacted_the_same_as_a_real_mapping():
    """``redact`` walks a real dict by key. The module docstring also promises ``{"api_key": ...}``,
    which arrives as TEXT whenever a payload has been through ``json.dumps`` — inside an error
    message, a captured command line, a provider's response body. The quoted name never matched."""
    blob = json.dumps({"api_key": "sk-planted-canary", "safe": "hello",
                       "nested": {"hf_token": "sk-planted-canary"}})
    out = TR.redact_text(blob)
    assert "sk-planted-canary" not in out, out
    assert "hello" in out, "an innocent value was destroyed"


def test_an_argv_list_does_not_hide_a_key_from_the_redactor():
    """A command line split into a list separates the flag from its value, so neither element is
    key-shaped on its own."""
    out = TR.redact(["llama-server", "--api-key", "sk-planted-canary", "--port", "8080"])
    assert "sk-planted-canary" not in json.dumps(out)
    assert out[-1] == "8080", "an innocent adjacent value was destroyed"


def test_asking_whether_an_earlier_setup_exists_creates_nothing(tmp_path, monkeypatch):
    """``latest()`` is a question. It was answering it by creating three cache directories on a
    machine that had never run a setup."""
    home = tmp_path / "untouched-home"
    monkeypatch.setenv("FORGELOOP_HOME", str(home))
    assert TR.latest() is None
    assert not home.exists(), f"a read created {sorted(p.name for p in home.rglob('*'))}"
