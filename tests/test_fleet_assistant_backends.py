"""Batch-13: the setup assistant's backend ladder and its prompts.

Hermetic and fast by construction: no network, no GPU, no model, no API key, no downloads, no
sleeps. Every rung of the ladder is exercised through :class:`~forgeloop.fleet.assistant.backends.
BackendDeps`, which is why that seam exists — a ladder you cannot test without four credentials is a
ladder nobody ever verifies.

Four properties are worth naming, because they are the ones a future edit is most likely to break:

1. **The ladder never takes a rung whose credential is absent.** The failure mode if it did is not
   an exception — it is a provider that constructs, then fails mid-conversation, after the user has
   already started talking. Several tests here assert the negative directly.
2. **The bottom rung cannot fail.** With an empty environment, no config and nothing on disk,
   ``select_backend`` still returns a working backend. That is the promise the whole feature rests
   on: setup is never gated behind a key or a download.
3. **Three wire formats produce ONE object.** Canned payloads in the OpenAI dialect and the
   Anthropic dialect, and a synthetic turn from the scripted wizard, are asserted EQUAL — not
   "equivalent", not field-by-field, equal — so a normalizer that drifts in a field nobody thought
   to check fails here.
4. **The prompts still contain their safety rules.** Prose does not fail a build; these assertions
   do. A future edit that shortens the short prompt and takes the anti-fabrication line with it
   fails :func:`test_every_prompt_variant_contains_every_safety_phrase`.
"""
from __future__ import annotations

import json

import pytest

from forgeloop.fleet.assistant import backends as b
from forgeloop.fleet.assistant import prompts as p
from forgeloop.fleet.assistant.backends import (
    ANTHROPIC_KEY_ENV,
    ASSISTANT_BASE_URL_ENV,
    ASSISTANT_MODEL_ENV,
    MISTRAL_KEY_ENV,
    RUNG_ANTHROPIC,
    RUNG_CONFIGURED,
    RUNG_LOCAL,
    RUNG_MISTRAL,
    RUNG_SCRIPTED,
    STOP_END_TURN,
    STOP_TOOL_USE,
    AssistantBackendError,
    BackendDeps,
    BackendReply,
    ScriptedBackend,
    ToolCall,
    select_backend,
)

FAKE_MISTRAL_KEY = "mistral-ladder-test-key-11223344"
FAKE_ANTHROPIC_KEY = "anthropic-ladder-test-key-55667788"


# =============================================================================================
# Fakes
# =============================================================================================
class FakeProvider:
    """A provider that speaks whichever wire the test asks for, and records what it was sent."""

    def __init__(self, name: str = "fake", model: str = "fake-model", reply=None):
        self.name = name
        self.model = model
        self.temperature = 0.0
        self.sent = []
        self._reply = reply

    # -- openai wire (post_chat present -> detect_wire says "openai")
    def post_chat(self, payload):
        self.sent.append(payload)
        return self._reply


class FakeTextProvider:
    """A provider with nothing but ``complete`` — the text-protocol wire."""

    name = "text"
    model = "text-model"

    def __init__(self, text: str):
        self._text = text
        self.calls = []

    def complete(self, system, user):
        self.calls.append((system, user))
        return type("R", (), {"text": self._text, "model": self.model,
                              "input_tokens": 0, "output_tokens": 0})()


class FakeAnthropicProvider:
    """Shaped like :class:`~forgeloop.providers.anthropic_provider.AnthropicProvider` from outside."""

    name = "anthropic"

    def __init__(self, reply, model="claude-sonnet-4-6"):
        self.model = model
        self.kwargs = None
        outer = self

        class _Messages:
            def create(self, **kwargs):
                outer.kwargs = kwargs
                return reply

        class _Client:
            messages = _Messages()

        self._client = _Client()


def hermetic_deps(**over) -> BackendDeps:
    """Deps that touch nothing real. Every ladder test starts from these.

    Without them, ``select_backend`` would read the developer's own ``models.yaml`` and walk the
    developer's own disk looking for weights, and the suite's result would depend on whose laptop it
    ran on."""
    base = dict(
        model_keys=lambda: set(),
        resolve_provider=lambda key: FakeProvider(model=key),
        mistral_factory=lambda model, env: FakeProvider(name="mistral", model=model),
        anthropic_factory=lambda model: FakeAnthropicProvider(reply={}, model=model),
        find_local=lambda: None,
        start_local=lambda choice: None,
    )
    base.update(over)
    return BackendDeps(**base)


def tool_schema(name: str, **properties) -> dict:
    """One OpenAI-dialect tool schema with the named properties, all strings."""
    return {"type": "function",
            "function": {"name": name, "description": f"the {name} tool",
                         "parameters": {"type": "object",
                                        "properties": {k: {"type": v}
                                                       for k, v in properties.items()}}}}


# =============================================================================================
# The ladder
# =============================================================================================
def test_with_nothing_at_all_the_ladder_lands_on_the_scripted_backend():
    """The promise the whole feature rests on: no key, no config, no model, still works.

    If this test ever fails, ForgeLoop's setup is gated behind a credential or a download and the
    beginner it was built for cannot reach it."""
    backend = select_backend(env={}, deps=hermetic_deps())
    assert backend.rung == RUNG_SCRIPTED
    assert isinstance(backend, ScriptedBackend)
    description = backend.describe()
    assert description.network is False
    assert description.credential_env == ""


def test_a_mistral_key_takes_the_mistral_rung():
    backend = select_backend(env={MISTRAL_KEY_ENV: FAKE_MISTRAL_KEY}, deps=hermetic_deps())
    assert backend.rung == RUNG_MISTRAL
    assert backend.describe().credential_env == MISTRAL_KEY_ENV


def test_mistral_is_preferred_over_anthropic_when_both_keys_are_present():
    """Ordering is a price decision and it is stated as one: free before billed."""
    backend = select_backend(
        env={MISTRAL_KEY_ENV: FAKE_MISTRAL_KEY, ANTHROPIC_KEY_ENV: FAKE_ANTHROPIC_KEY},
        deps=hermetic_deps())
    assert backend.rung == RUNG_MISTRAL


def test_an_anthropic_key_alone_takes_the_anthropic_rung():
    backend = select_backend(env={ANTHROPIC_KEY_ENV: FAKE_ANTHROPIC_KEY}, deps=hermetic_deps())
    assert backend.rung == RUNG_ANTHROPIC
    assert backend.describe().credential_env == ANTHROPIC_KEY_ENV


def test_a_local_model_on_disk_is_used_when_there_is_no_key():
    choice = b.LocalModelChoice(path="D:/m/qwen2.5-0.5b-instruct-q4_k_m.gguf",
                                display_name="qwen2.5 0.5b instruct", size_bytes=400_000_000,
                                params_total=494_000_000, params_source="name", instruct=True)
    backend = select_backend(env={}, deps=hermetic_deps(find_local=lambda: choice))
    assert backend.rung == RUNG_LOCAL
    assert backend.describe().network is False


def test_a_hosted_key_outranks_a_local_model():
    """A hosted model is chosen over a local one because it is better at the job and costs the user
    nothing on the free tier — not because local is worse in general."""
    choice = b.LocalModelChoice(path="x.gguf", display_name="x", size_bytes=1, params_total=1)
    backend = select_backend(env={MISTRAL_KEY_ENV: FAKE_MISTRAL_KEY},
                             deps=hermetic_deps(find_local=lambda: choice))
    assert backend.rung == RUNG_MISTRAL


def test_an_already_running_server_is_used_without_starting_anything():
    started = []
    backend = select_backend(
        env={ASSISTANT_BASE_URL_ENV: "http://127.0.0.1:8080/v1", ASSISTANT_MODEL_ENV: "tiny"},
        deps=hermetic_deps(start_local=lambda choice: started.append(choice)))
    assert backend.rung == RUNG_LOCAL
    assert backend.base_url == "http://127.0.0.1:8080/v1"
    assert started == [], "connecting to an existing server must launch nothing"


# ---------------------------------------------------------------------------------------------
# ... and never a rung whose credential is absent
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("env", [
    {},
    {MISTRAL_KEY_ENV: ""},
    {MISTRAL_KEY_ENV: "   "},
    {ANTHROPIC_KEY_ENV: FAKE_ANTHROPIC_KEY},
])
def test_the_mistral_rung_is_never_taken_without_a_mistral_key(env):
    """A blank variable is a shell accident, not a credential.

    The dangerous version of this bug is silent: the provider constructs, the conversation starts,
    and the first real call 401s after the user has typed three answers."""
    backend = select_backend(env=env, deps=hermetic_deps())
    assert backend.rung != RUNG_MISTRAL


@pytest.mark.parametrize("env", [{}, {ANTHROPIC_KEY_ENV: ""}, {MISTRAL_KEY_ENV: FAKE_MISTRAL_KEY}])
def test_the_anthropic_rung_is_never_taken_without_an_anthropic_key(env):
    backend = select_backend(env=env, deps=hermetic_deps())
    assert backend.rung != RUNG_ANTHROPIC


def test_the_local_rung_is_never_taken_when_there_is_no_local_model():
    backend = select_backend(env={}, deps=hermetic_deps(find_local=lambda: None))
    assert backend.rung != RUNG_LOCAL


def test_the_local_rung_never_downloads_a_model_that_is_not_here():
    """Spending gigabytes of somebody's connection because they opened a chat window is exactly what
    the assistant's own prompt forbids it from doing. The ladder is held to the same rule."""
    calls = []
    backend = select_backend(env={}, deps=hermetic_deps(
        find_local=lambda: None,
        start_local=lambda choice: calls.append(choice)))
    assert backend.rung == RUNG_SCRIPTED
    assert calls == []


def test_a_rung_that_will_not_build_steps_down_instead_of_crashing():
    """No ``anthropic`` SDK installed is an ordinary state on a machine that never asked for one."""
    def explode(model):
        raise RuntimeError("AnthropicProvider needs the SDK: pip install anthropic")

    backend = select_backend(env={ANTHROPIC_KEY_ENV: FAKE_ANTHROPIC_KEY},
                             deps=hermetic_deps(anthropic_factory=explode))
    assert backend.rung == RUNG_SCRIPTED


def test_the_reason_a_rung_was_skipped_is_shown_to_the_user_without_the_key():
    """Skip reasons land on the user's screen, and they are built from exceptions raised by code
    ForgeLoop does not own. A message with a key in it is a key in a bug report."""
    def explode(model, env):
        raise RuntimeError(f"invalid api key {FAKE_MISTRAL_KEY}")

    backend = select_backend(env={MISTRAL_KEY_ENV: FAKE_MISTRAL_KEY},
                             deps=hermetic_deps(mistral_factory=explode))
    assert backend.rung == RUNG_SCRIPTED
    notes = "\n".join(backend.describe().notes)
    assert "Mistral" in notes
    assert FAKE_MISTRAL_KEY not in notes


def test_the_skip_reasons_tell_the_user_how_to_upgrade():
    backend = select_backend(env={}, deps=hermetic_deps())
    notes = "\n".join(backend.describe().notes)
    assert MISTRAL_KEY_ENV in notes
    assert "console.mistral.ai" in notes


# ---------------------------------------------------------------------------------------------
# Rung (a): an explicit choice
# ---------------------------------------------------------------------------------------------
def test_an_existing_model_key_from_models_yaml_just_works():
    """The point of rung (a): an existing ForgeLoop user's boss model drives the setup conversation
    without them configuring anything a second time."""
    deps = hermetic_deps(model_keys=lambda: {"boss", "coder"},
                         resolve_provider=lambda key: FakeProvider(model=f"model-for-{key}"))
    backend = select_backend(prefer="boss", env={}, deps=deps)
    assert backend.rung == RUNG_CONFIGURED
    assert backend.model == "model-for-boss"
    assert "boss" in backend.describe().label


def test_an_explicit_choice_beats_every_credential_in_the_environment():
    deps = hermetic_deps(model_keys=lambda: {"boss"})
    backend = select_backend(prefer="boss",
                             env={MISTRAL_KEY_ENV: FAKE_MISTRAL_KEY,
                                  ANTHROPIC_KEY_ENV: FAKE_ANTHROPIC_KEY}, deps=deps)
    assert backend.rung == RUNG_CONFIGURED


def test_a_model_key_wins_over_a_rung_name_of_the_same_spelling():
    """``--model`` means "this model key" first. A user who named a key meant the key."""
    deps = hermetic_deps(model_keys=lambda: {"mistral"},
                         resolve_provider=lambda key: FakeProvider(model="their-own-mistral"))
    backend = select_backend(prefer="mistral", env={}, deps=deps)
    assert backend.rung == RUNG_CONFIGURED
    assert backend.model == "their-own-mistral"


def test_the_rung_names_are_accepted_as_explicit_choices():
    assert select_backend(prefer="scripted", env={MISTRAL_KEY_ENV: FAKE_MISTRAL_KEY},
                          deps=hermetic_deps()).rung == RUNG_SCRIPTED
    assert select_backend(prefer="mistral", env={MISTRAL_KEY_ENV: FAKE_MISTRAL_KEY},
                          deps=hermetic_deps()).rung == RUNG_MISTRAL


def test_an_explicit_choice_that_cannot_be_honoured_raises_rather_than_substituting():
    """The automatic ladder steps down silently; an explicit choice must not.

    A user who named a model and quietly got a different one has no way to notice, and the failure
    they are most likely to hit — a key that is not set — is exactly the one they need told."""
    with pytest.raises(AssistantBackendError) as excinfo:
        select_backend(prefer="mistral", env={}, deps=hermetic_deps())
    assert MISTRAL_KEY_ENV in str(excinfo.value)

    with pytest.raises(AssistantBackendError):
        select_backend(prefer="local", env={}, deps=hermetic_deps())


def test_an_unknown_preference_names_what_is_actually_available():
    deps = hermetic_deps(model_keys=lambda: {"boss", "coder"})
    with pytest.raises(AssistantBackendError) as excinfo:
        select_backend(prefer="nonsense", env={}, deps=deps)
    message = str(excinfo.value)
    assert "boss" in message and "coder" in message


def test_a_missing_models_config_does_not_stop_the_assistant_starting():
    """A first-time user has no ``models.yaml``. That means rung (a) is unavailable, nothing more."""
    def explode():
        raise FileNotFoundError("configs/models.yaml")

    backend = select_backend(env={}, deps=hermetic_deps(model_keys=explode))
    assert backend.rung == RUNG_SCRIPTED


def test_the_ladder_constant_matches_the_order_the_code_actually_walks():
    """A second copy of an ordered list is a second copy that goes stale, so the printable ladder is
    asserted against the real order rather than eyeballed."""
    assert [rung for rung, _cost in b.LADDER] == [
        RUNG_CONFIGURED, RUNG_MISTRAL, RUNG_ANTHROPIC, RUNG_LOCAL, RUNG_SCRIPTED]
    for _rung, cost in b.LADDER:
        assert cost.strip(), "every rung must say what it costs the user"


# =============================================================================================
# One reply shape from three wire formats
# =============================================================================================
#: The same logical turn — one sentence plus one tool call — in each dialect.
OPENAI_PAYLOAD = {
    "id": "cmpl-1",
    "model": "mistral-small-latest",
    "choices": [{
        "index": 0,
        "finish_reason": "tool_calls",
        "message": {
            "role": "assistant",
            "content": "Let me look at your machine.",
            "tool_calls": [{
                "id": "call_abc123",
                "type": "function",
                "function": {"name": "scan_machine", "arguments": "{\"refresh\": false}"},
            }],
        },
    }],
    "usage": {"prompt_tokens": 120, "completion_tokens": 18},
}

ANTHROPIC_PAYLOAD = {
    "id": "msg_1",
    "model": "claude-sonnet-4-6",
    "stop_reason": "tool_use",
    "content": [
        {"type": "text", "text": "Let me look at your machine."},
        {"type": "tool_use", "id": "toolu_01xyz", "name": "scan_machine",
         "input": {"refresh": False}},
    ],
    "usage": {"input_tokens": 130, "output_tokens": 20},
}


def scripted_same_turn() -> BackendReply:
    """The same turn, produced by the wizard's synthetic-call path rather than by any wire.

    Reaches for the private ``_Step`` deliberately: the third "wire format" is a Python data
    structure, and the only way to compare it against the other two is to make the wizard emit that
    exact turn."""
    script = (b._Step(key="scan", kind="tool", role="scan",
                      text=lambda s: "Let me look at your machine.",
                      args=lambda s: {"refresh": False}),)
    wizard = ScriptedBackend(script=script)
    return wizard.respond([{"role": "user", "content": "hi"}],
                          [tool_schema("scan_machine", refresh="boolean")])


def test_the_three_wire_formats_normalize_to_identical_replies():
    """Equal, not "equivalent". This is the assertion that keeps vendor differences out of the loop.

    A normalizer that drifted in a field nobody happened to list in a field-by-field comparison would
    pass a weaker test and fail this one."""
    from_openai = b.normalize_openai(OPENAI_PAYLOAD)
    from_anthropic = b.normalize_anthropic(ANTHROPIC_PAYLOAD)
    from_script = scripted_same_turn()

    assert from_openai == from_anthropic
    assert from_openai == from_script
    assert from_anthropic == from_script

    assert from_openai.text == "Let me look at your machine."
    assert from_openai.stop_reason == STOP_TOOL_USE
    assert from_openai.tool_calls == (
        ToolCall(name="scan_machine", arguments={"refresh": False}),)


def test_the_vendor_specific_facts_survive_even_though_they_do_not_take_part_in_equality():
    """Uncompared is not the same as discarded: the model name, the token counts and the raw body
    are all still on the record, for cost accounting and for a bug report."""
    from_openai = b.normalize_openai(OPENAI_PAYLOAD)
    from_anthropic = b.normalize_anthropic(ANTHROPIC_PAYLOAD)
    assert from_openai.model == "mistral-small-latest"
    assert from_anthropic.model == "claude-sonnet-4-6"
    assert from_openai.usage.input_tokens == 120
    assert from_anthropic.usage.output_tokens == 20
    assert from_openai.raw is OPENAI_PAYLOAD


def test_every_normalized_tool_call_carries_a_correlation_id():
    """Not compared, still required: the follow-up tool-result message has to point at something."""
    for reply in (b.normalize_openai(OPENAI_PAYLOAD), b.normalize_anthropic(ANTHROPIC_PAYLOAD),
                  scripted_same_turn()):
        assert reply.tool_calls[0].id.strip()
    assert b.normalize_openai(OPENAI_PAYLOAD).tool_calls[0].id == "call_abc123"
    assert b.normalize_anthropic(ANTHROPIC_PAYLOAD).tool_calls[0].id == "toolu_01xyz"


def test_a_missing_tool_call_id_gets_a_deterministic_one():
    """llama.cpp has shipped builds that omit it. A turn with no id cannot be answered."""
    payload = json.loads(json.dumps(OPENAI_PAYLOAD))
    del payload["choices"][0]["message"]["tool_calls"][0]["id"]
    reply = b.normalize_openai(payload)
    assert reply.tool_calls[0].id == "call_1"
    assert b.normalize_openai(payload).tool_calls[0].id == "call_1", "must be deterministic"


def test_a_text_only_turn_normalizes_the_same_way_in_both_dialects():
    openai = b.normalize_openai({"choices": [{"finish_reason": "stop",
                                              "message": {"content": "Which number?"}}]})
    anthropic = b.normalize_anthropic({"stop_reason": "end_turn",
                                       "content": [{"type": "text", "text": "Which number?"}]})
    assert openai == anthropic
    assert openai.stop_reason == STOP_END_TURN
    assert not openai.wants_tool


def test_null_content_alongside_tool_calls_is_normal_not_an_error():
    """The OpenAI dialect sends ``content: null`` when the whole turn is a tool call."""
    payload = json.loads(json.dumps(OPENAI_PAYLOAD))
    payload["choices"][0]["message"]["content"] = None
    reply = b.normalize_openai(payload)
    assert reply.text == ""
    assert reply.wants_tool


def test_malformed_tool_arguments_are_reported_not_silently_emptied():
    """The single most common thing a small model gets wrong.

    Coercing garbage to ``{}`` would run the tool with silently-dropped arguments, which is worse
    than failing: the user gets a plausible answer to a question nobody asked."""
    payload = json.loads(json.dumps(OPENAI_PAYLOAD))
    payload["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = "{not json"
    reply = b.normalize_openai(payload)
    call = reply.tool_calls[0]
    assert call.arguments == {}
    assert call.parse_error
    assert call.ok() is False
    assert call.raw_arguments == "{not json"
    assert reply.notes, "the surface needs to be able to tell the user what went wrong"


def test_arguments_that_are_valid_json_but_not_an_object_are_also_a_parse_error():
    payload = json.loads(json.dumps(OPENAI_PAYLOAD))
    payload["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = "[1, 2]"
    assert b.normalize_openai(payload).tool_calls[0].parse_error


def test_a_response_with_no_choices_is_a_broken_server_not_an_empty_answer():
    with pytest.raises(AssistantBackendError):
        b.normalize_openai({"usage": {}})


def test_anthropic_thinking_blocks_are_dropped_from_the_message():
    """Extended thinking is scratch space. Showing a user reasoning they did not ask for is noise,
    and feeding it back as assistant text would corrupt the transcript."""
    reply = b.normalize_anthropic({
        "stop_reason": "end_turn",
        "content": [{"type": "thinking", "thinking": "hmm"},
                    {"type": "text", "text": "Which number?"}]})
    assert reply.text == "Which number?"


def test_the_normalizers_work_on_sdk_objects_as_well_as_dicts():
    """The tested path and the shipped path must be the same path.

    Production hands these functions SDK response objects, not dicts. If the normalizer only
    understood mappings, every canned-payload test above would be testing nothing that ships."""
    class Obj:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    resp = Obj(model="claude", stop_reason="tool_use",
               content=[Obj(type="text", text="Let me look at your machine."),
                        Obj(type="tool_use", id="toolu_01xyz", name="scan_machine",
                            input={"refresh": False})],
               usage=Obj(input_tokens=130, output_tokens=20))
    assert b.normalize_anthropic(resp) == b.normalize_anthropic(ANTHROPIC_PAYLOAD)


# =============================================================================================
# Message and tool-schema translation
# =============================================================================================
def test_tool_schemas_are_accepted_in_either_dialect():
    from_openai = b.normalize_tools([tool_schema("plan_model", reference="string")])
    from_anthropic = b.normalize_tools([{"name": "plan_model", "description": "the plan_model tool",
                                         "input_schema": {"type": "object",
                                                          "properties": {"reference":
                                                                         {"type": "string"}}}}])
    assert from_openai == from_anthropic
    assert b.tool_name_of(from_openai[0]) == "plan_model"


def test_the_real_tool_registry_normalizes_the_same_from_every_dialect_it_renders():
    """The join between this module and ``forgeloop/fleet/assistant/tools.py``.

    The tool registry renders its schemas in three dialects; the backends must reduce all three to
    one canonical form, or a conversation would behave differently depending on which vendor the
    ladder happened to land on. Round-tripping back out to the Anthropic shape and in again must
    also be a fixed point, since that is what the Anthropic wire does on every single turn."""
    from forgeloop.fleet.assistant.tools import DIALECTS, render_schemas

    canonical = {d: b.normalize_tools(render_schemas(d)) for d in DIALECTS}
    reference = canonical[DIALECTS[0]]
    assert reference, "the registry rendered no tools"
    for dialect, tools in canonical.items():
        assert tools == reference, f"the {dialect!r} rendering normalizes differently"

    assert b.normalize_tools(b.to_anthropic_tools(reference)) == reference


def test_every_role_the_scripted_wizard_needs_resolves_against_the_real_registry():
    """The wizard matches tools by ROLE because it may not import the module that owns their names.
    That indirection is only safe if it actually finds them."""
    from forgeloop.fleet.assistant.tools import tool_names

    offered = list(tool_names())
    for role in ("scan", "recommend", "plan", "runtime_check", "runtime_install", "serve"):
        assert b._match_tool_name(offered, role), f"no real tool matches the {role!r} role"
    # ... and the two runtime roles must not collapse onto the same tool.
    assert b._match_tool_name(offered, "runtime_check") != b._match_tool_name(offered,
                                                                             "runtime_install")


def test_a_bare_name_becomes_a_zero_argument_tool_and_an_unnamed_entry_is_dropped():
    tools = b.normalize_tools(["stop_model", {"description": "no name here"}])
    assert [b.tool_name_of(t) for t in tools] == ["stop_model"]


def test_the_anthropic_translation_lifts_system_out_and_alternates_roles():
    """Three structural differences in one place. Consecutive same-role turns are a 400, not a
    stylistic wrinkle — and two tools running in a row produces them naturally."""
    system, messages = b.to_anthropic_messages([
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "one moment",
         "tool_calls": [{"id": "c1", "type": "function",
                         "function": {"name": "scan_machine", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "scan_machine", "content": "12 GB"},
        {"role": "tool", "tool_call_id": "c2", "name": "check_runtime", "content": "installed"},
    ])
    assert system == "rules"
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assistant_blocks = messages[1]["content"]
    assert assistant_blocks[0]["type"] == "text"
    assert assistant_blocks[1] == {"type": "tool_use", "id": "c1", "name": "scan_machine",
                                   "input": {}}
    # The two tool results merged into ONE user turn rather than two.
    assert len(messages[2]["content"]) == 2
    assert messages[2]["content"][0]["tool_use_id"] == "c1"


# =============================================================================================
# The text tool-call protocol
# =============================================================================================
def test_the_documented_call_line_is_parsed_and_removed_from_the_text():
    text, calls, notes = b.parse_text_tool_calls(
        'CALL plan_model {"reference": "Qwen/Qwen3-8B-GGUF"}')
    assert calls == [ToolCall(name="plan_model",
                              arguments={"reference": "Qwen/Qwen3-8B-GGUF"})]
    assert text == "", "protocol noise must not reach the user"
    assert notes == []


def test_a_call_line_with_narration_around_it_keeps_the_narration():
    text, calls, _notes = b.parse_text_tool_calls(
        "Let me check the machine.\nCALL scan_machine {}\n")
    assert [c.name for c in calls] == ["scan_machine"]
    assert text == "Let me check the machine."


def test_a_fenced_call_line_still_parses():
    """A model told to output one line will still occasionally wrap it in backticks."""
    _text, calls, _notes = b.parse_text_tool_calls("```\nCALL scan_machine {}\n```")
    assert [c.name for c in calls] == ["scan_machine"]


def test_a_bare_json_object_naming_a_tool_is_accepted_as_a_fallback():
    """Small models emit this unprompted often enough that refusing it would be pedantry at the
    user's expense."""
    _text, calls, _notes = b.parse_text_tool_calls(
        '{"tool": "recommend_models", "arguments": {"use_cases": ["coding"]}}')
    assert calls == [ToolCall(name="recommend_models", arguments={"use_cases": ["coding"]})]


def test_plain_prose_produces_no_calls():
    text, calls, _notes = b.parse_text_tool_calls("I will call the tool that scans your machine.")
    assert calls == []
    assert "scans your machine" in text


def test_the_done_token_becomes_an_empty_turn_rather_than_being_shown():
    text, calls, _notes = b.parse_text_tool_calls(p.TEXT_TOOL_DONE)
    assert text == "" and calls == []


def test_the_text_wire_flags_a_tool_that_does_not_exist():
    """The text protocol's characteristic failure. Recorded rather than dropped, so the loop can
    hand the model the real list back instead of silently doing nothing."""
    provider = FakeTextProvider("CALL make_me_a_sandwich {}")
    backend = b.ProviderBackend(
        provider, rung=RUNG_LOCAL, wire="text",
        description=b.BackendDescription(rung=RUNG_LOCAL, label="local", prompt_style="short"))
    reply = backend.respond([{"role": "user", "content": "hi"}], [tool_schema("scan_machine")])
    assert reply.tool_calls[0].parse_error
    assert "scan_machine" in reply.tool_calls[0].parse_error


# =============================================================================================
# ProviderBackend wiring
# =============================================================================================
def test_the_openai_wire_sends_a_full_conversation_with_tools():
    provider = FakeProvider(reply=OPENAI_PAYLOAD)
    backend = b.ProviderBackend(
        provider, rung=RUNG_MISTRAL,
        description=b.BackendDescription(rung=RUNG_MISTRAL, label="Mistral",
                                         model="mistral-small-latest", prompt_style="full"))
    assert backend.wire == "openai"
    reply = backend.respond([{"role": "user", "content": "hi"}], [tool_schema("scan_machine")])
    assert reply == b.normalize_openai(OPENAI_PAYLOAD)

    sent = provider.sent[0]
    assert sent["messages"][0]["role"] == "system"
    assert sent["tools"][0]["function"]["name"] == "scan_machine"
    assert sent["tool_choice"] == "auto"


def test_an_empty_tool_list_omits_the_key_entirely():
    """Several OpenAI-compatible servers reject ``tools: []`` outright, and none of them need it."""
    provider = FakeProvider(reply=OPENAI_PAYLOAD)
    backend = b.ProviderBackend(
        provider, rung=RUNG_MISTRAL,
        description=b.BackendDescription(rung=RUNG_MISTRAL, label="Mistral"))
    backend.respond([{"role": "user", "content": "hi"}], [])
    assert "tools" not in provider.sent[0]


def test_the_anthropic_wire_translates_both_directions():
    provider = FakeAnthropicProvider(reply=ANTHROPIC_PAYLOAD)
    backend = b.ProviderBackend(
        provider, rung=RUNG_ANTHROPIC,
        description=b.BackendDescription(rung=RUNG_ANTHROPIC, label="Anthropic",
                                         model="claude-sonnet-4-6"))
    assert backend.wire == "anthropic"
    reply = backend.respond([{"role": "user", "content": "hi"}], [tool_schema("scan_machine")])
    assert reply == b.normalize_openai(OPENAI_PAYLOAD)
    assert provider.kwargs["system"].startswith("You are ForgeLoop's setup assistant")
    assert provider.kwargs["tools"][0]["name"] == "scan_machine"
    assert "input_schema" in provider.kwargs["tools"][0]


def test_the_backend_chooses_the_prompt_and_the_caller_can_override_it():
    """Prompt CHOICE belongs to the backend — a 1B model needs the blunt one — but a caller who
    knows better keeps the right to override, so an existing system message always wins."""
    provider = FakeProvider(reply=OPENAI_PAYLOAD)
    backend = b.ProviderBackend(
        provider, rung=RUNG_LOCAL,
        description=b.BackendDescription(rung=RUNG_LOCAL, label="local", prompt_style="short"))
    backend.respond([{"role": "system", "content": "MY OWN RULES"},
                     {"role": "user", "content": "hi"}], [])
    assert provider.sent[0]["messages"][0]["content"] == "MY OWN RULES"


def test_a_small_model_on_a_real_tool_channel_is_never_told_to_write_calls_as_text():
    """The bug this split exists to prevent, asserted directly.

    A llama.cpp server started by the fleet DOES carry tool calls. Handing that transport the text
    protocol makes the model write ``CALL scan_machine {}`` as prose, the server returns it as
    message content, the normalizer sees no ``tool_calls``, and the call vanishes with no error
    anywhere. The prompt must match the transport."""
    provider = FakeProvider(reply=OPENAI_PAYLOAD)
    backend = b.ProviderBackend(
        provider, rung=RUNG_LOCAL,
        description=b.BackendDescription(rung=RUNG_LOCAL, label="local", prompt_style="short"))
    assert backend.native_tools is True
    backend.respond([{"role": "user", "content": "hi"}], [tool_schema("scan_machine")])
    system = provider.sent[0]["messages"][0]["content"]
    assert p.TEXT_TOOL_CALL_PREFIX not in system
    assert "Make the call through the tool mechanism" in system
    # ... and it still gets the blunt rules, not the essay.
    assert "You are not clever" in system


def test_a_small_model_gets_the_short_worked_example_not_the_long_one():
    """A small model's context is short; the whole worked conversation in front of the real one
    crowds out the rules it is supposed to be following. It gets the two turns that carry the safety
    floor and no more."""
    provider = FakeProvider(reply=OPENAI_PAYLOAD)
    backend = b.ProviderBackend(
        provider, rung=RUNG_LOCAL,
        description=b.BackendDescription(rung=RUNG_LOCAL, label="local", prompt_style="short"))
    backend.respond([{"role": "user", "content": "hi"}], [tool_schema("scan_machine")])
    spliced = len(provider.sent[0]["messages"]) - 2  # minus the system turn and the user's own
    assert spliced == len(p.few_shot_examples("short"))
    assert spliced < len(p.few_shot_examples("full"))


def test_a_text_only_transport_gets_the_text_protocol_and_no_spliced_turns():
    """The one case where the demonstration cannot be delivered structurally, so it goes in the
    prompt as a rendered transcript instead."""
    provider = FakeTextProvider("nothing to do")
    backend = b.ProviderBackend(
        provider, rung=RUNG_LOCAL, wire="text",
        description=b.BackendDescription(rung=RUNG_LOCAL, label="local", prompt_style="short"))
    assert backend.native_tools is False
    messages = backend.prepare([{"role": "user", "content": "hi"}], [tool_schema("scan_machine")])
    assert len(messages) == 2, "a text transport cannot carry an example tool call"
    system = messages[0]["content"]
    assert p.TEXT_TOOL_CALL_PREFIX in system
    assert "EXAMPLE OF THE RIGHT SHAPE" in system


def test_a_tool_call_written_as_prose_on_a_native_wire_is_recovered():
    """Small models do this constantly: they are sent a tool schema, ignore it, and answer in text.

    Without the recovery the turn looks like a model that said something odd and asked for nothing,
    and the setup stalls with no visible cause."""
    payload = {"choices": [{"finish_reason": "stop",
                            "message": {"content": "Right.\nCALL scan_machine {}"}}]}
    provider = FakeProvider(reply=payload)
    backend = b.ProviderBackend(
        provider, rung=RUNG_LOCAL,
        description=b.BackendDescription(rung=RUNG_LOCAL, label="local", prompt_style="short"))
    reply = backend.respond([{"role": "user", "content": "hi"}], [tool_schema("scan_machine")])
    assert [c.name for c in reply.tool_calls] == ["scan_machine"]
    assert reply.stop_reason == STOP_TOOL_USE
    assert reply.text == "Right."
    assert reply.notes, "a recovered turn must be visible, not magical"


def test_the_recovery_never_invents_a_call_out_of_a_sentence():
    """Narrow on purpose. A broad recovery would be worse than the bug it fixes."""
    tools = [tool_schema("scan_machine")]
    # A model that made a real call is never second-guessed.
    native = b.normalize_openai(OPENAI_PAYLOAD)
    assert b._recover_text_call(native, tools) is native
    # Prose about calling something is not a call.
    prose = BackendReply(text="I will CALL the tool that scans your machine.",
                         stop_reason=STOP_END_TURN)
    assert b._recover_text_call(prose, tools).tool_calls == ()
    # A recovered name that is not on offer is not honoured either.
    unknown = BackendReply(text="CALL make_me_a_sandwich {}", stop_reason=STOP_END_TURN)
    assert b._recover_text_call(unknown, tools).tool_calls == ()


def test_a_full_prompt_backend_splices_the_examples_in_as_real_turns():
    """A model imitates a transcript far more reliably than a description of one, and a tool-call
    example can only be expressed structurally."""
    provider = FakeProvider(reply=OPENAI_PAYLOAD)
    backend = b.ProviderBackend(
        provider, rung=RUNG_MISTRAL,
        description=b.BackendDescription(rung=RUNG_MISTRAL, label="Mistral", prompt_style="full"))
    backend.respond([{"role": "user", "content": "hi"}], [tool_schema("scan_machine")])
    messages = provider.sent[0]["messages"]
    assert len(messages) > 3
    assert any(m.get("tool_calls") for m in messages), "an example tool call must be demonstrated"


def test_the_example_tool_names_are_the_ones_actually_on_offer():
    """An example that calls a tool which does not exist is worse than no example."""
    backend = b.ProviderBackend(
        FakeProvider(reply=OPENAI_PAYLOAD), rung=RUNG_MISTRAL,
        description=b.BackendDescription(rung=RUNG_MISTRAL, label="Mistral"))
    messages = backend.prepare([{"role": "user", "content": "hi"}],
                               [tool_schema("scan_machine"), tool_schema("recommend_models")])
    called = [c["function"]["name"] for m in messages for c in (m.get("tool_calls") or [])]
    assert "scan_machine" in called
    assert "scan_hardware" not in called, "the placeholder must be replaced by the real name"


def test_the_wire_is_detected_from_what_the_provider_can_do():
    from forgeloop.providers.mock import MockProvider

    assert b.detect_wire(FakeProvider()) == "openai"
    assert b.detect_wire(FakeAnthropicProvider(reply={})) == "anthropic"
    assert b.detect_wire(MockProvider([])) == "text"


# =============================================================================================
# Rung (d): finding a small model on this disk
# =============================================================================================
def test_a_small_instruct_model_is_found_and_a_big_one_is_not(tmp_path):
    """The cap exists so that opening a chat window does not commandeer the graphics card for the
    70B the user downloaded for real work."""
    (tmp_path / "qwen2.5-0.5b-instruct-q4_k_m.gguf").write_bytes(b"x" * 1024)
    big = tmp_path / "Meta-Llama-3.1-70B-Instruct-Q4_K_M.gguf"
    big.write_bytes(b"x" * 1024)

    found = b.discover_local_assistant_models([tmp_path])
    names = [c.path for c in found]
    assert any("0.5b" in n.lower() for n in names)
    assert str(big) not in names


def test_instruction_tuned_models_are_preferred_and_the_order_is_deterministic(tmp_path):
    """A base model will not hold a conversation, and two runs on the same disk must agree."""
    (tmp_path / "llama-3.2-1b-base-q4_k_m.gguf").write_bytes(b"x" * 1024)
    (tmp_path / "llama-3.2-3b-instruct-q4_k_m.gguf").write_bytes(b"x" * 1024)
    (tmp_path / "qwen2.5-0.5b-instruct-q4_k_m.gguf").write_bytes(b"x" * 1024)

    first = b.discover_local_assistant_models([tmp_path])
    assert first[0].instruct is True
    # Within the cap, the more capable model comes first.
    assert first[0].params_total >= first[1].params_total
    assert [c.path for c in first] == [c.path for c in b.discover_local_assistant_models([tmp_path])]


def test_the_parameter_count_is_labelled_as_read_from_the_name(tmp_path):
    """Provenance travels with the number here too. It is a guess about a marketing string."""
    (tmp_path / "qwen2.5-0.5b-instruct-q4_k_m.gguf").write_bytes(b"x" * 1024)
    choice = b.discover_local_assistant_models([tmp_path])[0]
    assert choice.params_source == "name"
    assert choice.params_total > 0
    assert "estimated" not in choice.display_name.lower()


def test_the_display_name_hides_the_words_the_assistant_promised_not_to_say(tmp_path):
    """The raw file name leaks two of the banned bare terms, and the user does not need either of
    them to answer "shall I use this one?"."""
    (tmp_path / "Qwen_Qwen2.5-0.5B-Instruct-Q4_K_M-00001-of-00002.gguf").write_bytes(b"x" * 1024)
    choice = b.discover_local_assistant_models([tmp_path])[0]
    lowered = choice.display_name.lower()
    assert "gguf" not in lowered
    assert "q4_k_m" not in lowered
    assert "00001-of-00002" not in lowered
    assert choice.path.endswith(".gguf"), "the real path is still on the record"


def test_a_missing_or_unreadable_directory_is_a_miss_not_a_crash(tmp_path):
    """An unreadable cache is an ordinary state on a real machine and is never a reason to fail to
    greet the user."""
    assert b.discover_local_assistant_models([tmp_path / "nope"]) == []
    assert b.find_local_assistant_model.__doc__


def test_an_empty_file_is_never_a_model(tmp_path):
    (tmp_path / "qwen2.5-0.5b-instruct-q4_k_m.gguf").write_bytes(b"")
    assert b.discover_local_assistant_models([tmp_path]) == []


def test_the_local_backend_starts_nothing_until_it_is_asked_to():
    """Choosing a backend must never take the graphics card."""
    started = []
    choice = b.LocalModelChoice(path="x.gguf", display_name="x", size_bytes=1,
                                params_total=494_000_000, params_source="name", instruct=True)
    backend = b.LocalServerBackend(choice=choice, starter=lambda c: started.append(c))
    assert started == []
    assert backend.prompt_style == "short", "this is the tiny-model path"
    assert "Nothing is downloaded" in backend.describe().cost


def test_the_local_backend_delegates_to_the_openai_wire_once_started():
    """A llama.cpp server IS an OpenAI-compatible server; a second implementation of that path would
    be a second thing to keep correct."""
    class FakeSession:
        openai_base_url = "http://127.0.0.1:8080/v1"

        def stop(self):
            pass

    choice = b.LocalModelChoice(path="x.gguf", display_name="tiny", size_bytes=1,
                                params_total=494_000_000)
    backend = b.LocalServerBackend(choice=choice, starter=lambda c: FakeSession())
    assert backend.ensure_started() == "http://127.0.0.1:8080/v1"
    assert backend._inner is not None and backend._inner.wire == "openai"
    backend.stop()  # idempotent, never raises
    backend.stop()


# =============================================================================================
# Rung (e): the scripted wizard, offline, end to end
# =============================================================================================
CANNED_RESULTS = {
    "scan_machine": "Graphics card: NVIDIA RTX 3060, 12.0 GB of its own memory.\n"
                    "Main memory: 32.0 GB, 24.1 GB free.",
    "check_runtime": "The server program is not installed here. ForgeLoop would install the "
                     "Vulkan build.",
    "install_runtime": "Installed the server program into ForgeLoop's own folder.",
    "recommend_models": "1. Qwen2.5-Coder-7B-Instruct - 4.7 GB - estimated 34 words per second\n"
                        "2. Llama-3.2-3B-Instruct - 2.0 GB - estimated 61 words per second",
    "plan_model": "Downloads 4.7 GB once, leaving 205 GB free. Estimated 34 words per second "
                  "(estimated by arithmetic, not measured).",
    "start_model": "Running. Address: http://127.0.0.1:8080/v1",
}

REAL_TOOLS = [
    tool_schema("scan_machine", refresh="boolean"),
    tool_schema("check_runtime"),
    tool_schema("install_runtime", confirm="boolean"),
    tool_schema("recommend_models", use_cases="array", top="integer"),
    tool_schema("plan_model", reference="string", profile="string"),
    tool_schema("start_model", reference="string", confirm="boolean"),
]


def drive(wizard: ScriptedBackend, answers, tools=REAL_TOOLS, results=None, limit: int = 40):
    """Run a whole conversation offline and return ``(transcript, tool calls made)``.

    A tool result is a canned string, an answer is a canned user message, and nothing else exists —
    no network, no model, no clock. That this is possible at all is the point of the rung."""
    results = CANNED_RESULTS if results is None else results
    answers = iter(answers)
    messages = [{"role": "user", "content": "i want to run a model on my own computer"}]
    said, calls = [], []
    for _ in range(limit):
        reply = wizard.respond(messages, tools)
        said.append(reply.text)
        messages.append({
            "role": "assistant", "content": reply.text,
            "tool_calls": [{"id": c.id, "type": "function",
                            "function": {"name": c.name,
                                         "arguments": json.dumps(c.arguments, sort_keys=True)}}
                           for c in reply.tool_calls],
        })
        if reply.tool_calls:
            call = reply.tool_calls[0]
            calls.append((call.name, call.arguments))
            messages.append({"role": "tool", "tool_call_id": call.id, "name": call.name,
                             "content": results.get(call.name, "(no result)")})
            continue
        if wizard.done:
            break
        try:
            messages.append({"role": "user", "content": next(answers)})
        except StopIteration:
            break
    return said, calls


def test_the_scripted_backend_completes_a_full_setup_with_zero_network():
    """The whole feature, offline, with no model of any kind involved.

    A conversation that can be driven to a running server with no network, no key and no weights is
    a conversation a test suite can assert on end to end — which is the second reason this rung
    exists, after "the beginner has none of those things"."""
    wizard = ScriptedBackend()
    said, calls = drive(wizard, ["1", "yes", "yes", "1", "yes"])

    assert [name for name, _args in calls] == [
        "scan_machine", "check_runtime", "install_runtime",
        "recommend_models", "plan_model", "start_model"]
    assert wizard.done is True
    assert "Done." in said[-1]
    assert "http://127.0.0.1:8080/v1" in said[-1]


def test_the_arguments_it_sends_are_the_ones_the_tools_actually_declare():
    """The wizard does not own the tool definitions, so its scripted argument dict is a superset of
    plausible names, intersected with what each schema declares. Sending an argument a tool never
    declared is the one way that guess can do damage."""
    _said, calls = drive(ScriptedBackend(), ["1", "yes", "yes", "1", "yes"])
    by_name = dict(calls)
    assert by_name["recommend_models"] == {"use_cases": ["coding"]}
    assert by_name["plan_model"] == {"reference": "Qwen2.5-Coder-7B-Instruct"}
    assert by_name["start_model"] == {"reference": "Qwen2.5-Coder-7B-Instruct"}


def test_it_never_pre_answers_a_confirmation_on_the_users_behalf():
    """The tool layer asks the human directly and its ``confirm`` parameter is documented as ignored.
    A wizard that sent one anyway would be forging consent it was not given."""
    _said, calls = drive(ScriptedBackend(), ["1", "yes", "yes", "1", "yes"])
    for name, args in calls:
        for key in ("confirm", "confirmed", "yes", "approved"):
            assert key not in args, f"{name} was sent a fabricated {key}"


def test_it_repeats_the_tools_own_words_rather_than_summarizing_them():
    """The wizard has no model and therefore cannot summarize, which turns out to be the feature: it
    is structurally incapable of rounding "estimated 34" into "about 30", or of dropping the word
    "estimated", because it is not rewriting the sentence at all."""
    said, _calls = drive(ScriptedBackend(), ["1", "yes", "yes", "1", "yes"])
    transcript = "\n".join(said)
    for fragment in (CANNED_RESULTS["scan_machine"], CANNED_RESULTS["plan_model"],
                     CANNED_RESULTS["recommend_models"]):
        assert fragment in transcript
    assert "estimated" in transcript


def test_the_cost_is_stated_before_the_question_that_asks_permission():
    """A confirmation that arrives before the number is not consent. Order is the whole rule."""
    said, calls = drive(ScriptedBackend(), ["1", "yes", "yes", "1", "yes"])
    confirmation = next(t for t in said if "Shall I go ahead" in t)
    assert confirmation.index("4.7 GB") < confirmation.index("Shall I go ahead")
    assert "Nothing has been downloaded or started yet" in confirmation
    # And the start really did come after the plan that produced that number.
    names = [name for name, _ in calls]
    assert names.index("plan_model") < names.index("start_model")


def test_saying_no_at_the_confirmation_stops_before_anything_is_started():
    wizard = ScriptedBackend()
    said, calls = drive(wizard, ["1", "yes", "yes", "1", "no"])
    assert "start_model" not in [name for name, _ in calls]
    assert wizard.done is True
    assert "nothing was downloaded" in said[-1].lower()


def test_saying_no_early_stops_before_anything_is_looked_up():
    wizard = ScriptedBackend()
    _said, calls = drive(wizard, ["1", "no"])
    assert [name for name, _ in calls] == ["scan_machine"]
    assert wizard.done is True


def test_declining_the_runtime_install_skips_it_and_carries_on():
    """The one branch in the script, and it exists so that a machine which already has the server
    program is not asked to install it again."""
    _said, calls = drive(ScriptedBackend(), ["1", "yes", "no", "1", "yes"])
    names = [name for name, _ in calls]
    assert "install_runtime" not in names
    assert names == ["scan_machine", "check_runtime", "recommend_models", "plan_model",
                     "start_model"]


def test_agreeing_to_search_is_not_agreeing_to_download():
    """Consent is per-question, and the flags are separate so that it structurally cannot be
    otherwise.

    The dangerous shape is one shared ``confirmed`` flag: a yes to "shall I look for a model?" would
    then still be set when the pricing step was skipped, and the server would start on the strength
    of consent given to a different question. Here the pricing tool is absent, so the pricing
    question is never asked, so the start must not happen."""
    wizard = ScriptedBackend()
    _said, calls = drive(wizard, ["1", "yes", "yes", "1", "yes"],
                         tools=[tool_schema("scan_machine"), tool_schema("check_runtime"),
                                tool_schema("install_runtime"),
                                tool_schema("recommend_models", use_cases="array"),
                                tool_schema("start_model", reference="string")])
    names = [name for name, _ in calls]
    assert "start_model" not in names, "started without ever pricing it"
    assert wizard.state.approved_start is False


def test_nothing_is_planned_before_something_has_been_chosen():
    """The planning tool requires a model reference and would fail its own validation on an empty
    one — a wizard that called it anyway would show the user a tool error it caused itself."""
    wizard = ScriptedBackend()
    _said, calls = drive(wizard, ["1", "yes", "yes", "yes"],
                         tools=[tool_schema("scan_machine"), tool_schema("check_runtime"),
                                tool_schema("install_runtime"),
                                tool_schema("plan_model", reference="string")])
    assert "plan_model" not in [name for name, _ in calls]


def test_quitting_at_any_point_ends_it_cleanly():
    wizard = ScriptedBackend()
    said, calls = drive(wizard, ["1", "quit"])
    assert [name for name, _ in calls] == ["scan_machine"]
    assert "Stopped" in said[-1]
    assert wizard.done is True


def test_an_answer_it_cannot_parse_re_asks_the_same_question():
    """A wizard that silently repeats itself reads as broken; it has to say what went wrong."""
    wizard = ScriptedBackend()
    said, _calls = drive(wizard, ["what do you think?", "1", "yes", "yes", "1", "yes"])
    assert any("Sorry" in text for text in said)
    assert wizard.done is True, "a bad answer must not derail the conversation"


def test_it_only_offers_tools_that_are_actually_on_offer():
    """A surface may run the conversation with some tools switched off. The wizard skips those steps
    rather than calling something that does not exist."""
    wizard = ScriptedBackend()
    _said, calls = drive(wizard, ["1", "yes", "1", "yes"],
                         tools=[tool_schema("scan_machine"),
                                tool_schema("recommend_models", use_cases="array"),
                                tool_schema("plan_model", reference="string")])
    names = [name for name, _ in calls]
    assert "check_runtime" not in names and "install_runtime" not in names
    assert names == ["scan_machine", "recommend_models", "plan_model"]


def test_with_no_tools_at_all_it_still_talks_instead_of_crashing():
    wizard = ScriptedBackend()
    said, calls = drive(wizard, ["1", "yes", "yes", "yes"], tools=[])
    assert calls == []
    assert said[0].strip(), "it must still greet the user"


def test_a_recommendation_result_with_no_menu_does_not_reuse_the_previous_menu():
    """A number the user typed for one question must not select an option from a different one."""
    results = dict(CANNED_RESULTS)
    results["recommend_models"] = "Nothing in the catalog fits this machine."
    wizard = ScriptedBackend()
    said, calls = drive(wizard, ["1", "yes", "yes", "1", "1", "1"], results=results)
    assert "plan_model" not in [name for name, _ in calls]
    assert any("do not have a list" in text for text in said)


def test_the_menu_choice_keeps_the_model_name_and_drops_the_decoration():
    """A wizard that passed the whole decorated line back as a model reference would fail the
    lookup."""
    wizard = ScriptedBackend()
    _said, calls = drive(wizard, ["1", "yes", "yes", "2", "yes"])
    assert dict(calls)["plan_model"] == {"reference": "Llama-3.2-3B-Instruct"}


def test_the_use_case_menu_uses_real_catalog_labels():
    """The recommendation tool validates ``use_cases`` against the catalog's enum, so a made-up label
    is a hard error rather than a soft miss. The labels are literals in ``backends.py`` to keep the
    module cheap to import; this test is what makes that safe."""
    from forgeloop.fleet.catalog import USE_CASES

    for label, description in b._USE_CASES:
        assert label in USE_CASES, f"{label!r} is not a catalog use case"
        assert len(description.split()) >= 3


def test_it_says_out_loud_what_it_cannot_do():
    """Somebody should learn the wizard cannot parse a sentence by being told, not by typing one."""
    description = ScriptedBackend().describe()
    joined = " ".join(description.notes).lower()
    assert "cannot understand a sentence" in joined
    assert "nothing" in description.cost.lower()
    assert description.rung == RUNG_SCRIPTED


def test_reset_returns_it_to_the_first_question():
    wizard = ScriptedBackend()
    drive(wizard, ["1", "yes", "yes", "1", "yes"])
    assert wizard.done is True
    wizard.reset()
    assert wizard.done is False
    said, calls = drive(wizard, ["1", "yes", "yes", "1", "yes"])
    assert [name for name, _ in calls][0] == "scan_machine"
    assert "What do you mainly want the model for?" in said[0]


def test_the_same_inputs_always_produce_the_same_conversation():
    """Deterministic, like every other decision path in the fleet."""
    first = drive(ScriptedBackend(), ["1", "yes", "yes", "1", "yes"])
    second = drive(ScriptedBackend(), ["1", "yes", "yes", "1", "yes"])
    assert first == second


# =============================================================================================
# Descriptions
# =============================================================================================
@pytest.mark.parametrize("env,deps_over", [
    ({}, {}),
    ({MISTRAL_KEY_ENV: FAKE_MISTRAL_KEY}, {}),
    ({ANTHROPIC_KEY_ENV: FAKE_ANTHROPIC_KEY}, {}),
    ({}, {"find_local": lambda: b.LocalModelChoice(path="x.gguf", display_name="tiny",
                                                   size_bytes=1, params_total=494_000_000)}),
])
def test_every_backend_tells_the_user_what_it_costs(env, deps_over):
    """"Which brain is driving" is a thing the user is entitled to know before they start typing,
    and so is the bill."""
    backend = select_backend(env=env, deps=hermetic_deps(**deps_over))
    description = backend.describe()
    assert description.label.strip()
    assert description.cost.strip()
    assert description.privacy.strip()
    assert description.rung in dict(b.LADDER)
    rendered = description.format()
    assert "Cost:" in rendered and "Privacy:" in rendered
    assert description.to_dict()["rung"] == description.rung


def test_the_hosted_rungs_say_where_the_users_words_go_and_where_the_key_does_not():
    mistral = select_backend(env={MISTRAL_KEY_ENV: FAKE_MISTRAL_KEY}, deps=hermetic_deps())
    privacy = mistral.describe().privacy
    assert "Mistral" in privacy
    assert "goes nowhere else" in privacy
    assert MISTRAL_KEY_ENV in privacy
    assert "does not store it" in privacy

    anthropic = select_backend(env={ANTHROPIC_KEY_ENV: FAKE_ANTHROPIC_KEY}, deps=hermetic_deps())
    assert "billed" in anthropic.describe().cost.lower()


def test_the_free_rung_says_free_without_promising_something_mistral_controls():
    """Mistral's free tier is Mistral's to define and change. Promising it would be a claim ForgeLoop
    cannot verify — exactly the kind of thing the rest of this repo refuses to do."""
    description = select_backend(env={MISTRAL_KEY_ENV: FAKE_MISTRAL_KEY},
                                 deps=hermetic_deps()).describe()
    lowered = description.cost.lower()
    assert "free tier" in lowered
    assert "cannot promise" in lowered or "check your own account" in lowered


def test_the_mistral_rung_documents_the_key_handling_where_a_reader_will_find_it():
    """The requirement is on the docstring, so the docstring is what is asserted."""
    doc = (b._try_mistral.__doc__ or "").lower()
    assert "free tier" in doc
    assert "their own" in doc or "user's own" in doc
    assert "console.mistral.ai" in doc
    assert "never stores it" in doc
    assert "environment variable" in doc
    # ... and it must NOT tell anyone to type a key into a prompt.
    for phrase in ("paste", "type your key", "enter your key"):
        assert phrase not in doc


# =============================================================================================
# The prompts
# =============================================================================================
def test_there_is_a_short_variant_and_a_full_variant():
    variants = p.all_prompts()
    assert set(variants) >= {"full", "short"}
    assert len(variants["short"]) < len(variants["full"]), "the short one must actually be shorter"


@pytest.mark.parametrize("phrase", p.REQUIRED_RULE_PHRASES)
def test_every_prompt_variant_contains_every_safety_phrase(phrase):
    """The anti-erosion device.

    Prompts get edited: somebody shortens the short one, somebody rewrites the long one in a nicer
    voice, and the line that says "do not state a speed as fact" goes with it — silently, because no
    test in a normal suite looks at prose. Parametrized over :func:`prompts.all_prompts` so a third
    variant is covered the day it lands, not the day somebody remembers."""
    for style, body in p.all_prompts().items():
        assert phrase in body, f"the {style!r} prompt lost the rule phrase {phrase!r}"


def test_the_anti_fabrication_rule_is_present_and_says_what_to_do_instead():
    """Rule one, and the reason the whole file exists. A model that says "about 40 tok/s on a 3060"
    undoes the subsystem; the rule has to both forbid that AND name the alternative."""
    assert "never state a speed, a size or a fit as fact" in p.RULE_NO_FABRICATED_NUMBERS
    lowered = p.RULE_NO_FABRICATED_NUMBERS.lower()
    assert "tool" in lowered
    assert "estimated" in lowered and "measured" in lowered
    for style, body in p.all_prompts().items():
        assert "tool" in body.lower(), style


def test_the_confirmation_rule_puts_the_number_before_the_question():
    assert "say what it will cost, then ask" in p.RULE_CONFIRM_BEFORE_COST
    lowered = p.RULE_CONFIRM_BEFORE_COST.lower()
    assert "download" in lowered
    assert "wait" in lowered
    for style, body in p.all_prompts().items():
        assert "say what it will cost, then ask" in body, style


def test_the_no_invented_models_rule_names_the_alternative():
    assert "never invent a model name" in p.RULE_NO_INVENTED_MODELS
    assert "search" in p.RULE_NO_INVENTED_MODELS.lower()


def test_the_one_question_rule_is_in_both_variants():
    for style, body in p.all_prompts().items():
        assert "one question at a time" in body, style


def test_every_banned_word_arrives_with_its_definition_attached():
    """Telling a model "use plain language" produces plain-sounding language with "quantization"
    still in it. The rule has to be a lookup table, and the table has to be in the prompt."""
    assert p.BANNED_BARE_TERMS
    for style, body in p.all_prompts().items():
        for term in p.GLOSSARY:
            assert term.term in body, f"{style}: {term.term} missing"
            assert term.gloss in body, f"{style}: the definition of {term.term} is missing"


def test_the_glossary_covers_the_jargon_the_cli_refuses_to_say():
    """The assistant's mouth is held to the CLI's plain-view standard, not a looser one.

    Not an equality check, and deliberately so. The CLI BANS these words outright because its plain
    view is a report; the assistant is allowed to say them once it defines them, because a
    conversation can teach a word and its reader will meet that word again. So the glossary is a
    SUPERSET: every acronym the CLI refuses is in it, plus terms like "offload" and "context window"
    that the CLI never has occasion to print at all."""
    from forgeloop.fleet.cli import PLAIN_BANNED_TERMS

    glossary = " ".join(t.term.lower() for t in p.GLOSSARY)
    for acronym in ("gguf", "quantization", "vram", "kv"):
        assert acronym in PLAIN_BANNED_TERMS or acronym in " ".join(PLAIN_BANNED_TERMS)
        assert acronym in glossary, f"the CLI bans {acronym!r} but the glossary does not define it"
    # The superset half: the assistant defines words the CLI never prints.
    assert "offload" in glossary and "context window" in glossary


def test_the_short_prompt_gives_an_explicit_output_format():
    """A small model follows a demonstrated shape far more reliably than a described one."""
    assert p.TEXT_TOOL_CALL_PREFIX in p.SYSTEM_PROMPT_SHORT
    assert "One line. One tool." in p.SYSTEM_PROMPT_SHORT
    assert "EXAMPLE" in p.render_few_shot("short")


def test_the_short_prompt_is_orders_not_explanations():
    """Reasons are what a small model paraphrases instead of obeying."""
    assert "because" not in p.SYSTEM_PROMPT_SHORT.lower()
    assert "one tool per message" in p.SYSTEM_PROMPT_SHORT.lower()


def test_the_full_prompt_carries_the_reasons_the_short_one_drops():
    """A capable model extrapolates from a reason to the case the rule did not list."""
    assert len(p.SYSTEM_PROMPT_FULL) > len(p.SYSTEM_PROMPT_SHORT)
    assert "RULES" in p.SYSTEM_PROMPT_FULL
    assert "HOW TO REPORT A TOOL RESULT" in p.SYSTEM_PROMPT_FULL


def test_the_few_shot_examples_demonstrate_the_turn_shape():
    """Report-with-provenance, one question at a time, and cost-before-consent — in that order."""
    turns = p.few_shot_examples("full", names={"scan": "scan_machine",
                                               "recommend": "recommend_models",
                                               "serve": "start_model"})
    roles = [t["role"] for t in turns]
    assert roles[0] == "user"
    assert "tool" in roles, "a tool result must be demonstrated, not just a tool call"

    called = [c["function"]["name"] for t in turns for c in (t.get("tool_calls") or [])]
    assert called[0] == "scan_machine"
    assert "start_model" in called

    assistant_texts = [t["content"] for t in turns if t["role"] == "assistant" and t.get("content")]
    joined = "\n".join(assistant_texts)
    assert "estimated" in joined, "the example must carry the tool's provenance word through"
    assert "Shall I go ahead and download it?" in joined

    # Every question turn asks exactly one question.
    for text in assistant_texts:
        assert text.count("?") <= 1, f"more than one question in one turn:\n{text}"


@pytest.mark.parametrize("style", ["full", "short", "short_native"])
def test_an_assistant_turn_that_calls_a_tool_is_always_answered_by_a_tool_message(style):
    """A dangling tool call in an example teaches a model that results are optional.

    Checked for the trimmed variants too, because trimming is exactly how a call loses its result."""
    turns = p.few_shot_examples(style)
    for i, turn in enumerate(turns):
        for call in (turn.get("tool_calls") or []):
            assert i + 1 < len(turns), "the example ends on an unanswered tool call"
            nxt = turns[i + 1]
            assert nxt["role"] == "tool"
            assert nxt["tool_call_id"] == call["id"]


def test_the_short_examples_are_a_contiguous_slice_of_the_same_conversation():
    """Not a highlights reel. A discontiguous excerpt contains a user answering a question that is
    no longer in it, and an incoherent transcript is the wrong thing to hand a model whose main
    skill is imitating transcripts."""
    short = p.few_shot_examples("short")
    full = p.few_shot_examples("full")
    assert 0 < len(short) < len(full)
    start = full.index(short[0])
    assert full[start:start + len(short)] == short, "the short example is not one contiguous run"


def test_both_shapes_the_short_prompt_teaches_survive_the_trim():
    """Call-then-report-with-provenance, and cost-then-ask. If a trim drops either, the small-model
    prompt has lost the demonstration it depends on most."""
    turns = p.few_shot_examples("short")
    assert any(t.get("tool_calls") for t in turns), "no tool call demonstrated"
    assert any(t["role"] == "tool" for t in turns), "no tool result demonstrated"
    said = "\n".join(t.get("content") or "" for t in turns if t["role"] == "assistant")
    assert "estimated" in said
    assert "Shall I go ahead and download it?" in said
    assert said.index("4.7 GB") < said.index("Shall I go ahead and download it?")


def test_the_example_calls_would_actually_validate_against_the_real_tools():
    """An example is the thing a small model copies most literally.

    An illustrative-but-wrong argument name is therefore not a cosmetic slip — it teaches a call
    that fails validation every single time, and the model has no way to discover that from the
    prompt. Every argument in every example turn must be a property the real tool declares."""
    from forgeloop.fleet.assistant.tools import render_schemas

    declared = {t["function"]["name"]: set((t["function"].get("parameters") or {})
                                           .get("properties") or {})
                for t in b.normalize_tools(render_schemas("openai"))}
    names = {"scan": "scan_machine", "recommend": "recommend_models", "plan": "plan_model",
             "search": "search_models", "serve": "start_model"}
    checked = 0
    for turn in p.few_shot_examples("full", names=names):
        for call in (turn.get("tool_calls") or []):
            fn = call["function"]
            if fn["name"] not in declared:
                continue
            args = json.loads(fn["arguments"] or "{}")
            unknown = set(args) - declared[fn["name"]]
            assert not unknown, f"{fn['name']} example passes undeclared argument(s) {unknown}"
            checked += 1
    assert checked >= 2, "the example demonstrated no calls against real tools"


def test_the_examples_never_hard_code_a_tool_name_that_is_not_offered():
    """The examples module must not own names that ``tools.py`` owns; unmapped roles fall back to an
    obviously-generic placeholder rather than a plausibly-wrong real-looking one."""
    called = [c["function"]["name"]
              for t in p.few_shot_examples("full") for c in (t.get("tool_calls") or [])]
    assert called == ["scan_hardware", "recommend_models", "start_server"]
    remapped = [c["function"]["name"]
                for t in p.few_shot_examples("full", names={"scan": "scan_machine"})
                for c in (t.get("tool_calls") or [])]
    assert remapped[0] == "scan_machine"


def test_the_assembled_prompt_lists_the_tools_that_are_actually_available():
    text = p.system_prompt("full", tool_names=["scan_machine", "plan_model"],
                           tool_descriptions={"scan_machine": "look at this computer"})
    assert "scan_machine" in text and "plan_model" in text
    assert "look at this computer" in text
    assert "There are no others" in text


def test_an_empty_tool_list_is_stated_rather_than_left_to_be_guessed():
    """A real state — the surface may run with tools switched off — and a model that is not told
    will hallucinate calls."""
    text = p.system_prompt("full", tool_names=[])
    assert "(none)" in text


def test_an_unknown_prompt_style_falls_back_to_the_one_with_more_rules():
    """A prompt-selection typo must not take down a setup conversation, and the safe direction to
    fail in is the variant with more rules, not fewer."""
    assert p.system_prompt("nonsense").startswith(p.SYSTEM_PROMPT_FULL[:60])


def test_the_extra_block_is_appended_verbatim():
    text = p.system_prompt("short", extra="This machine has no internet connection.")
    assert text.endswith("This machine has no internet connection.")


# =============================================================================================
# Adversarial review (batch 13): the scripted wizard against the envelopes it ACTUALLY receives.
#
# `CANNED_RESULTS` above feeds the wizard pre-rendered prose ("1. Qwen2.5-Coder-7B-Instruct -
# 4.7 GB - ..."). Nothing in production produces that. A tool result reaches a backend as the JSON
# envelope `forgeloop.fleet.assistant.loop._envelope_text` writes — one line, no newlines, no
# numbered list anywhere in it. Driving the wizard with real envelopes is how the dead end below was
# found; keeping these tests is how it stays found.
# =============================================================================================
def _envelope(tool: str, result: dict, ok: bool = True) -> str:
    """Exactly what the conversation loop puts on the wire for a tool result."""
    return json.dumps({"tool": tool, "ok": ok, "consequence": "read_only", "result": result},
                      sort_keys=True)


REAL_ENVELOPES = {
    "scan_machine": _envelope("scan_machine", {
        "summary": "This machine has an NVIDIA RTX 3060 with 12.0 GB of memory on the graphics "
                   "card, 32.0 GB of system memory, 6 processor cores.",
        "fingerprint": "8f55ad5329fd", "cpu": {"model": "i7", "logical_cores": 12}}),
    "check_runtime": _envelope("check_runtime", {
        "installed": False, "backend_that_would_be_chosen": "cuda", "can_install": True,
        "binary": "", "version": "", "compiled_backends": []}),
    "install_runtime": _envelope("install_runtime", {
        "installed": True, "version": "b10587", "binary": "/cache/bin/llama-server"}),
    "recommend_models": _envelope("recommend_models", {
        "count": 2,
        "recommendations": [
            {"display_name": "Qwen3-4B", "reference": "Qwen/Qwen3-4B-GGUF",
             "download_bytes": 2103355175,
             "expected": {"decode_tps": 79.34, "basis": "analytic"},
             "estimate": {"breakdown": {"budget_binding": 4273995776, "kv_cache": 1206588001}}},
            {"display_name": "Llama-3.2-3B-Instruct",
             "reference": "bartowski/Llama-3.2-3B-Instruct-GGUF",
             "download_bytes": 2000000000,
             "expected": {"decode_tps": 61.0, "basis": "analytic"}},
        ]}),
    "plan_model": _envelope("plan_model", {
        "ok": True, "reference": "Qwen/Qwen3-4B-GGUF", "display_name": "Qwen3-4B",
        "would_download_bytes": 2103355175, "runtime_installed": True,
        "summary": "ForgeLoop will run Qwen3-4B on this machine."}),
    "start_model": _envelope("start_model", {
        "running": True, "endpoint": "http://127.0.0.1:8080/v1", "model": "Qwen/Qwen3-4B-GGUF"}),
}


def test_the_wizard_can_choose_a_model_from_the_envelope_it_really_receives():
    """THE dead end. ``_remember_options`` regexed for ``1. Name`` lines in a string that is a JSON
    document, so the menu was always empty: every number the user typed got "I do not have a list to
    choose from" — printed directly underneath a list — and the bottom rung, the one that is meant
    to work with no key, no model and no network, could never get past choosing a model."""
    wizard = ScriptedBackend()
    said, calls = drive(wizard, ["1", "yes", "yes", "1", "yes"], results=REAL_ENVELOPES)
    names = [name for name, _args in calls]
    assert "plan_model" in names, "the wizard never got past the menu"
    assert names == ["scan_machine", "check_runtime", "install_runtime",
                     "recommend_models", "plan_model", "start_model"]
    # And it selected the REFERENCE, not the display name — a display name handed to `plan_model`
    # fails the lookup one step later.
    assert dict(calls)["plan_model"]["reference"] == "Qwen/Qwen3-4B-GGUF"
    assert wizard.done is True


def test_the_wizard_shows_a_readable_menu_rather_than_the_raw_envelope():
    """It used to paste the whole envelope — thousands of characters of ``budget_binding`` and
    ``kv_cache`` — in front of somebody who had asked for help running a model."""
    said, _calls = drive(ScriptedBackend(), ["1", "yes", "yes", "1", "yes"],
                         results=REAL_ENVELOPES)
    menu = next(t for t in said if "Which number do you want" in t)
    assert "1. Qwen3-4B" in menu
    assert "Qwen/Qwen3-4B-GGUF" in menu, "the id the user has to be able to copy is missing"
    assert "budget_binding" not in menu and "kv_cache" not in menu, "raw envelope leaked through"
    # The estimated/measured framing survives the rendering, because that is the point of it.
    assert "ESTIMATED" in menu


def test_the_wizard_does_not_call_a_failed_setup_finished():
    """ForgeLoop's own scripted backend making an unearned success claim is worse than a model
    doing it — the loop's correction exists for the model, and this text is ForgeLoop speaking."""
    failed = dict(REAL_ENVELOPES)
    failed["start_model"] = json.dumps(
        {"tool": "start_model", "ok": False,
         "error": {"code": "plan_failed", "message": "the model is not in the local cache",
                   "hint": "download it first"}}, sort_keys=True)
    said, _calls = drive(ScriptedBackend(), ["1", "yes", "yes", "1", "yes"], results=failed)
    assert "That is the setup finished" not in said[-1]
    assert "did not work" in said[-1]
    assert "the model is not in the local cache" in said[-1], "the reason was not shown"


def test_a_long_field_is_shortened_rather_than_pasted_whole():
    """``plan_model``'s summary embeds the runtime probe's note, which lists every path it looked
    in. That dump was taken out of ``fleet scan``'s default view in this batch and left in here."""
    paths = "; ".join(f"C:/some/very/long/search/path/number-{n}/llama-server.exe"
                      for n in range(12))
    long_one = dict(REAL_ENVELOPES)
    long_one["plan_model"] = _envelope("plan_model", {
        "ok": True, "reference": "Qwen/Qwen3-4B-GGUF", "display_name": "Qwen3-4B",
        "summary": f"ForgeLoop will run Qwen3-4B here. Looked in: {paths}"})
    said, _calls = drive(ScriptedBackend(), ["1", "yes", "yes", "1", "yes"], results=long_one)
    priced = next(t for t in said if "Shall I go ahead" in t)
    assert "ForgeLoop shortened this" in priced
    assert "number-11" not in priced, "the whole path dump was printed anyway"
