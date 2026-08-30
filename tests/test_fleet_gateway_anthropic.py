"""Batch-14: the Anthropic <-> OpenAI translation layer (forgeloop/fleet/gateway/anthropic.py).

HERMETIC AND FAST BY CONSTRUCTION. The module under test is pure — dicts in, dicts out; text in,
text out — so there is nothing here to fake: no socket, no server, no model, no clock, no
monkeypatching. Every test is an assertion about a mapping.

The claims under test, in the order the module makes them:

* **The request direction is lossless where it can be and LOUD where it cannot.** System-as-a-list
  is joined rather than dropped; an image block is refused with a message that names the
  requirement instead of vanishing into a text-only model; a server-side tool is refused rather
  than stripped; ``max_tokens`` is enforced because Anthropic requires it and OpenAI does not.
* **One Anthropic message can become several OpenAI messages**, and the ORDER matters —
  ``tool_result`` blocks become ``role: "tool"`` messages that must precede the user's own text.
* **The response direction reuses the reasoning parser that already exists.** The three payload
  shapes that made ``forgeloop/fleet/bench.py`` grow ``split_generated`` — ``reasoning_content``,
  in-band ``<think>...</think>``, and the pre-filled-opener variant with only a closing tag — are
  fed through this module and asserted to arrive as a ``thinking`` block, because a second parser
  living here would be a second place to be wrong.
* **The stop-reason table is a table**, including the two rows that are judgement rather than
  rename: tool calls in the body beat ``finish_reason: "stop"`` on it, and an unrecognised value
  becomes ``end_turn`` rather than an unparseable response.
* **The streaming state machine emits a well-formed Anthropic DOCUMENT.** Every streaming test
  below runs its output through :class:`AnthropicSSEConsumer`, a miniature client that fails on any
  protocol violation an Anthropic SDK would fail on: a second ``message_start``, a block delta for
  a block that is not open, a non-contiguous index, a ``message_delta`` emitted while a block is
  still open, a missing ``content_block_stop``. So ordering is asserted on every test, not only the
  one named after it — and the reassembly assertion (deltas concatenate back to exactly the
  upstream text) is what proves the ordering is not merely legal but correct.

The SSE fixtures are captured-SHAPE, not captured bytes: they are hand-written to the exact frame
layout llama.cpp's OpenAI-compatible endpoint produces (``data: {json}`` per line, a first delta
carrying only ``role``, ``finish_reason`` on its own chunk, a usage-only chunk with an empty
``choices`` array, a terminating ``data: [DONE]``). Bytes from a live server would make this suite
depend on a GPU; the shape is the part the translator is sensitive to.

Three failure modes get their own tests because each one is invisible until it is in production:
a ``data:`` line split across two reads (feeding one character at a time), a stream that ends with
no ``[DONE]`` (the upstream died), and a first delta carrying only ``role`` with an empty
``content`` (which must not open a content block).
"""
from __future__ import annotations

import copy
import json

import pytest

from forgeloop.fleet.gateway import anthropic as A
from forgeloop.fleet.types import FleetError


# =============================================================================================
# A miniature Anthropic SSE client
# =============================================================================================
def parse_event(raw: str) -> tuple[str, dict]:
    """One emitted event -> ``(event_name, payload)``, asserting the FRAMING as it goes.

    The framing is load-bearing and easy to get subtly wrong: an Anthropic client reads the
    ``event:`` line, so an event whose ``event:`` name disagrees with the ``type`` inside its JSON
    is a bug that only shows up in one of the two clients that read it. Both are checked here."""
    assert raw.endswith("\n\n"), f"event is not terminated by a blank line: {raw!r}"
    assert raw.count("\n\n") == 1, f"event contains an embedded blank line: {raw!r}"
    head, body = raw[:-2].split("\n", 1)
    assert head.startswith("event: "), raw
    assert body.startswith("data: "), raw
    name = head[len("event: "):]
    payload = json.loads(body[len("data: "):])
    assert payload.get("type") == name, f"event line says {name!r}, JSON says {payload.get('type')!r}"
    return name, payload


class AnthropicSSEConsumer:
    """The client half of the contract: it parses the document and refuses malformed ones.

    This is deliberately strict. The value of the streaming translator is entirely in whether a
    real Anthropic SDK can parse what it emits, and the SDK's parser is a state machine over block
    indices — so this one is too, and every assertion below is a failure the SDK would also have."""

    def __init__(self) -> None:
        self.order: list[str] = []
        self.blocks: dict[int, dict] = {}
        self.message: dict | None = None
        self.stop_reason: object = "<never-set>"
        self.stop_sequence: object = "<never-set>"
        self.usage: dict | None = None
        self.error: dict | None = None
        self.stopped: bool = False
        self._open: int | None = None

    def feed(self, events) -> "AnthropicSSEConsumer":
        for raw in events:
            self._one(raw)
        return self

    def _one(self, raw: str) -> None:
        name, payload = parse_event(raw)
        assert not self.stopped, f"{name} arrived after message_stop"
        self.order.append(name)

        if name == "message_start":
            assert self.message is None, "message_start emitted twice"
            self.message = payload["message"]
        elif name == "ping":
            pass
        elif name == "content_block_start":
            assert self.message is not None, "content_block_start before message_start"
            assert self._open is None, "a content block opened while another was still open"
            index = payload["index"]
            assert index == len(self.blocks), (
                f"content block indices must run 0,1,2...; got {index} after {len(self.blocks)}")
            self._open = index
            self.blocks[index] = {"start": payload["content_block"],
                                  "text": "", "thinking": "", "partial_json": ""}
        elif name == "content_block_delta":
            index = payload["index"]
            assert self._open == index, f"delta for block {index} while {self._open} was open"
            delta = payload["delta"]
            kind = delta["type"]
            if kind == "text_delta":
                self.blocks[index]["text"] += delta["text"]
            elif kind == "thinking_delta":
                self.blocks[index]["thinking"] += delta["thinking"]
            elif kind == "input_json_delta":
                self.blocks[index]["partial_json"] += delta["partial_json"]
            else:
                raise AssertionError(f"unknown content_block_delta type {kind!r}")
        elif name == "content_block_stop":
            assert self._open == payload["index"], "content_block_stop for a block that is not open"
            self._open = None
        elif name == "message_delta":
            assert self.message is not None, "message_delta before message_start"
            assert self._open is None, "message_delta while a content block was still open"
            self.stop_reason = payload["delta"]["stop_reason"]
            self.stop_sequence = payload["delta"]["stop_sequence"]
            self.usage = payload["usage"]
        elif name == "message_stop":
            assert self.usage is not None, "message_stop without a preceding message_delta"
            self.stopped = True
        elif name == "error":
            self.error = payload["error"]
        else:
            raise AssertionError(f"unknown event {name!r}")

    # -- convenience ---------------------------------------------------------------------------
    @property
    def text(self) -> str:
        """Every ``text_delta`` concatenated, in block order — what a user would see."""
        return "".join(b["text"] for i, b in sorted(self.blocks.items()))

    @property
    def thinking(self) -> str:
        return "".join(b["thinking"] for i, b in sorted(self.blocks.items()))

    @property
    def kinds(self) -> list[str]:
        return [b["start"]["type"] for i, b in sorted(self.blocks.items())]

    def assert_closed(self) -> None:
        assert self._open is None, "the document ended with a content block still open"
        assert self.stopped, "the document never reached message_stop"


def run_stream(fragments, **kwargs) -> tuple[A.OpenAIStreamToAnthropic, AnthropicSSEConsumer]:
    """Feed fragments through the translator and through the strict consumer. Always calls finish."""
    stream = A.OpenAIStreamToAnthropic(**kwargs)
    consumer = AnthropicSSEConsumer()
    for fragment in fragments:
        consumer.feed(stream.feed(fragment))
    consumer.feed(stream.finish())
    return stream, consumer


def chunk(**payload) -> str:
    """One OpenAI SSE frame, in llama.cpp's exact layout."""
    return "data: " + json.dumps(payload) + "\n\n"


def delta_chunk(delta: dict, *, finish=None, cid: str = "chatcmpl-t1") -> str:
    return chunk(id=cid, object="chat.completion.chunk", created=1, model="qwen",
                 choices=[{"index": 0, "delta": delta, "finish_reason": finish}])


DONE = "data: [DONE]\n\n"


# =============================================================================================
# Request: system prompts
# =============================================================================================
def base_request(**overrides) -> dict:
    body = {"model": "claude-sonnet-4-5", "max_tokens": 128,
            "messages": [{"role": "user", "content": "hello"}]}
    body.update(overrides)
    return body


def test_a_string_system_prompt_becomes_the_first_openai_message():
    out = A.messages_to_openai(base_request(system="be terse"))
    assert out["messages"][0] == {"role": "system", "content": "be terse"}
    assert out["messages"][1]["role"] == "user"


def test_a_list_of_system_blocks_is_joined_rather_than_truncated():
    """The list form exists for cache_control breakpoints. There is no cache, so the halves join."""
    body = base_request(system=[{"type": "text", "text": "part one"},
                                {"type": "text", "text": "part two",
                                 "cache_control": {"type": "ephemeral"}}])
    out = A.messages_to_openai(body)
    assert out["messages"][0]["content"] == "part one" + A.TEXT_BLOCK_SEPARATOR + "part two"
    assert "cache_control" not in json.dumps(out)


def test_a_non_text_system_block_is_refused_and_says_why():
    body = base_request(system=[{"type": "image", "source": {"type": "url", "url": "x"}}])
    with pytest.raises(A.AnthropicTranslationError) as excinfo:
        A.messages_to_openai(body)
    assert "system block" in str(excinfo.value)
    assert excinfo.value.status == 400


def test_an_absent_or_empty_system_prompt_adds_no_system_message():
    """An empty system turn is not neutral — it is a template rendering an empty section."""
    assert A.messages_to_openai(base_request())["messages"][0]["role"] == "user"
    assert A.messages_to_openai(base_request(system=""))["messages"][0]["role"] == "user"
    assert A.messages_to_openai(base_request(system=[]))["messages"][0]["role"] == "user"
    assert A.system_to_message(None) is None


# =============================================================================================
# Request: required and renamed scalars
# =============================================================================================
@pytest.mark.parametrize("value", [None, 0, -1, "many", 1.5e400])
def test_max_tokens_is_required_because_anthropic_requires_it(value):
    body = base_request()
    if value is None:
        body.pop("max_tokens")
    else:
        body["max_tokens"] = value
    with pytest.raises(A.AnthropicTranslationError) as excinfo:
        A.messages_to_openai(body)
    assert "max_tokens" in str(excinfo.value)
    assert excinfo.value.status == 400
    assert excinfo.value.error_type == "invalid_request_error"


def test_stop_sequences_becomes_stop():
    out = A.messages_to_openai(base_request(stop_sequences=["END", "\n\n"]))
    assert out["stop"] == ["END", "\n\n"]


def test_an_empty_stop_sequence_list_emits_no_stop_field():
    assert "stop" not in A.messages_to_openai(base_request(stop_sequences=[]))


def test_a_malformed_stop_sequence_list_is_refused():
    with pytest.raises(A.AnthropicTranslationError):
        A.messages_to_openai(base_request(stop_sequences=[1, 2]))


def test_sampling_parameters_pass_through():
    out = A.messages_to_openai(base_request(temperature=0.2, top_p=0.9, top_k=40))
    assert out["temperature"] == pytest.approx(0.2)
    assert out["top_p"] == pytest.approx(0.9)
    assert out["top_k"] == 40
    assert "temperature" not in A.messages_to_openai(base_request())


def test_temperature_zero_survives_because_it_is_the_one_that_matters():
    """`if temperature:` is the obvious simplification, and it silently drops greedy decoding."""
    assert A.messages_to_openai(base_request(temperature=0.0))["temperature"] == 0.0


def test_stream_is_forwarded_in_both_directions():
    assert A.messages_to_openai(base_request(stream=True))["stream"] is True
    assert A.messages_to_openai(base_request(stream=False))["stream"] is False
    assert "stream" not in A.messages_to_openai(base_request())


def test_include_usage_is_opt_in_and_only_applies_to_streaming():
    """An unverified upstream extension is off by default; the stream degrades honestly without."""
    assert "stream_options" not in A.messages_to_openai(base_request(stream=True))
    with_opt = A.messages_to_openai(base_request(stream=True), include_usage=True)
    assert with_opt["stream_options"] == {"include_usage": True}
    assert "stream_options" not in A.messages_to_openai(base_request(), include_usage=True)


def test_the_model_can_be_replaced_with_the_locally_loaded_one():
    out = A.messages_to_openai(base_request(), model="qwen3-4b")
    assert out["model"] == "qwen3-4b"
    assert A.messages_to_openai(base_request())["model"] == "claude-sonnet-4-5"


def test_a_request_with_no_model_is_refused():
    body = base_request()
    body.pop("model")
    with pytest.raises(A.AnthropicTranslationError):
        A.messages_to_openai(body)


@pytest.mark.parametrize("messages", [None, [], "hello", [{"role": "user"}],
                                      [{"role": "user", "content": None}]])
def test_a_malformed_messages_array_is_refused(messages):
    body = base_request()
    if messages is None:
        body.pop("messages")
    else:
        body["messages"] = messages
    with pytest.raises(A.AnthropicTranslationError):
        A.messages_to_openai(body)


@pytest.mark.parametrize("role", ["user", "assistant"])
def test_an_empty_content_array_is_refused_rather_than_vanishing(role):
    """A turn that translates to no OpenAI message would disappear from the conversation."""
    body = base_request(messages=[{"role": role, "content": []}])
    with pytest.raises(A.AnthropicTranslationError) as excinfo:
        A.messages_to_openai(body)
    assert "empty 'content'" in str(excinfo.value)


def test_a_system_role_inside_messages_is_hoisted_rather_than_refused():
    """Spec-correct strictness here made the gateway unusable by the client it exists to serve.

    Anthropic puts the system prompt in the top-level `system` field and allows only
    'user'/'assistant' in `messages`, so refusing a system-role message is the letter of the API.
    Claude Code sends one anyway (observed on its generate_session_title call), and a 400 there
    means the whole tool cannot talk to us at all. Downstream it is a `system` message either way,
    so hoisting costs nothing and preserves the caller's ordering.
    """
    body = base_request(system="top-level", messages=[{"role": "system", "content": "in-array"},
                                                      {"role": "user", "content": "hi"}])
    out = A.messages_to_openai(body)
    assert [(m["role"], m["content"]) for m in out["messages"]] == [
        ("system", "top-level"), ("system", "in-array"), ("user", "hi")]


def test_a_system_role_message_alone_still_produces_a_usable_request():
    """The Claude Code shape exactly: no top-level system, one system turn in the array."""
    out = A.messages_to_openai(base_request(messages=[{"role": "system", "content": "only"},
                                                      {"role": "user", "content": "go"}]))
    assert out["messages"][0] == {"role": "system", "content": "only"}


def test_the_incoming_body_is_never_mutated():
    """A gateway hands the same parsed dict to a logger and to this function."""
    body = base_request(system=[{"type": "text", "text": "s"}], stop_sequences=["E"],
                        tools=[{"name": "t", "input_schema": {"type": "object"}}],
                        messages=[{"role": "user", "content": [{"type": "text", "text": "hi"}]}])
    before = copy.deepcopy(body)
    A.messages_to_openai(body, model="other")
    assert body == before


def test_a_non_object_body_is_refused():
    with pytest.raises(A.AnthropicTranslationError):
        A.messages_to_openai(["not", "a", "body"])  # type: ignore[arg-type]


def test_the_platform_fields_are_dropped_quietly_and_completely():
    """These are the ones that "silently do nothing" — so assert that nothing is what they do.

    Dropping them must neither crash the translation (a Claude tool sends `metadata` on every
    request) nor leak them to an upstream that has no idea what they mean."""
    body = base_request(metadata={"user_id": "u-12345"},
                        thinking={"type": "enabled", "budget_tokens": 2048},
                        service_tier="priority", container="c-1", mcp_servers=[{"url": "x"}],
                        betas=["computer-use-2025-01-24"])
    out = A.messages_to_openai(body)
    rendered = json.dumps(out)
    for leaked in ("u-12345", "budget_tokens", "priority", "mcp_servers", "computer-use"):
        assert leaked not in rendered
    assert out["messages"][-1]["content"] == "hello"


# =============================================================================================
# Request: content blocks
# =============================================================================================
def test_a_single_text_block_becomes_a_plain_string():
    """The shape every OpenAI-compatible server accepts, including the ones predating parts."""
    body = base_request(messages=[{"role": "user",
                                   "content": [{"type": "text", "text": "hi"}]}])
    assert A.messages_to_openai(body)["messages"][0]["content"] == "hi"


def test_several_text_blocks_keep_their_boundaries_as_openai_parts():
    body = base_request(messages=[{"role": "user", "content": [
        {"type": "text", "text": "one"}, {"type": "text", "text": "two"}]}])
    assert A.messages_to_openai(body)["messages"][0]["content"] == [
        {"type": "text", "text": "one"}, {"type": "text", "text": "two"}]


IMAGE_BLOCK = {"type": "image",
               "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"}}


def test_image_blocks_are_refused_by_default_with_an_actionable_message():
    """Silently dropping an image means the model answers confidently about text it never saw."""
    body = base_request(messages=[{"role": "user", "content": [
        {"type": "text", "text": "what is this"}, IMAGE_BLOCK]}])
    with pytest.raises(A.AnthropicTranslationError) as excinfo:
        A.messages_to_openai(body)
    message = str(excinfo.value)
    assert "1 image block" in message
    assert "mmproj" in message
    assert "allow_images" in message
    assert excinfo.value.status == 400


def test_a_base64_image_becomes_a_data_uri_when_opted_in():
    body = base_request(messages=[{"role": "user", "content": [IMAGE_BLOCK]}])
    parts = A.messages_to_openai(body, allow_images=True)["messages"][0]["content"]
    assert parts == [{"type": "image_url",
                      "image_url": {"url": "data:image/png;base64,QUJD"}}]


def test_a_url_image_source_is_passed_through_when_opted_in():
    body = base_request(messages=[{"role": "user", "content": [
        {"type": "image", "source": {"type": "url", "url": "https://example.invalid/a.png"}}]}])
    parts = A.messages_to_openai(body, allow_images=True)["messages"][0]["content"]
    assert parts[0]["image_url"]["url"] == "https://example.invalid/a.png"


def test_a_files_api_image_source_is_refused_even_when_images_are_allowed():
    body = base_request(messages=[{"role": "user", "content": [
        {"type": "image", "source": {"type": "file", "file_id": "file_1"}}]}])
    with pytest.raises(A.AnthropicTranslationError) as excinfo:
        A.messages_to_openai(body, allow_images=True)
    assert "Files API" in str(excinfo.value)


def test_a_malformed_image_source_is_refused():
    body = base_request(messages=[{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "data": "QUJD"}}]}])
    with pytest.raises(A.AnthropicTranslationError):
        A.messages_to_openai(body, allow_images=True)


def test_a_document_block_is_refused_and_names_the_files_api():
    body = base_request(messages=[{"role": "user", "content": [
        {"type": "document", "source": {"type": "file", "file_id": "f"}}]}])
    with pytest.raises(A.AnthropicTranslationError) as excinfo:
        A.messages_to_openai(body)
    assert "Files API" in str(excinfo.value)


def test_an_unknown_block_type_names_the_type_it_could_not_translate():
    body = base_request(messages=[{"role": "user", "content": [{"type": "hologram"}]}])
    with pytest.raises(A.AnthropicTranslationError) as excinfo:
        A.messages_to_openai(body)
    assert "hologram" in str(excinfo.value)


# =============================================================================================
# Request: tool use, both directions of the conversation
# =============================================================================================
TOOL_TURN = [
    {"role": "user", "content": "weather in Berlin?"},
    {"role": "assistant", "content": [
        {"type": "text", "text": "checking"},
        {"type": "tool_use", "id": "toolu_01", "name": "get_weather",
         "input": {"city": "Berlin"}}]},
    {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "toolu_01", "content": "12C"},
        {"type": "text", "text": "and tomorrow?"}]},
]


def test_an_assistant_tool_use_block_becomes_an_openai_tool_call():
    out = A.messages_to_openai(base_request(messages=TOOL_TURN))
    assistant = out["messages"][1]
    assert assistant["role"] == "assistant"
    assert assistant["content"] == "checking"
    call = assistant["tool_calls"][0]
    assert call["id"] == "toolu_01"
    assert call["type"] == "function"
    assert call["function"]["name"] == "get_weather"
    # arguments is a STRING on the OpenAI side; that rename is the whole point of the mapping.
    assert json.loads(call["function"]["arguments"]) == {"city": "Berlin"}


def test_a_tool_result_becomes_its_own_tool_message_placed_before_the_user_text():
    """OpenAI requires each result to directly follow the assistant turn that requested it."""
    out = A.messages_to_openai(base_request(messages=TOOL_TURN))
    roles = [m["role"] for m in out["messages"]]
    assert roles == ["user", "assistant", "tool", "user"]
    assert out["messages"][2] == {"role": "tool", "tool_call_id": "toolu_01", "content": "12C"}
    assert out["messages"][3]["content"] == "and tomorrow?"


def test_a_user_turn_of_only_tool_results_produces_no_empty_user_message():
    body = base_request(messages=[
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "t1", "name": "f", "input": {}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]}])
    roles = [m["role"] for m in A.messages_to_openai(body)["messages"]]
    assert roles == ["user", "assistant", "tool"]


def test_a_tool_result_content_block_list_is_flattened():
    body = base_request(messages=[{"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t1",
         "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]}])
    assert A.messages_to_openai(body)["messages"][0]["content"] == "a" + A.TEXT_BLOCK_SEPARATOR + "b"


def test_a_failed_tool_result_is_marked_because_openai_has_no_error_flag():
    body = base_request(messages=[{"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t1", "content": "boom", "is_error": True}]}])
    content = A.messages_to_openai(body)["messages"][0]["content"]
    assert content == A.TOOL_RESULT_ERROR_PREFIX + "boom"


def test_an_image_inside_a_tool_result_is_refused_because_there_is_nowhere_to_put_it():
    body = base_request(messages=[{"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t1", "content": [IMAGE_BLOCK]}]}])
    with pytest.raises(A.AnthropicTranslationError) as excinfo:
        A.messages_to_openai(body, allow_images=True)
    assert "tool-result message is a bare string" in str(excinfo.value)


def test_a_tool_result_without_an_id_is_refused():
    body = base_request(messages=[{"role": "user", "content": [
        {"type": "tool_result", "content": "x"}]}])
    with pytest.raises(A.AnthropicTranslationError):
        A.messages_to_openai(body)


def test_a_tool_use_block_with_a_non_object_input_is_refused():
    body = base_request(messages=[{"role": "assistant", "content": [
        {"type": "tool_use", "id": "t", "name": "f", "input": "raw"}]}])
    with pytest.raises(A.AnthropicTranslationError):
        A.messages_to_openai(body)


def test_a_thinking_block_travels_back_in_llama_cpps_own_field():
    body = base_request(messages=[{"role": "assistant", "content": [
        {"type": "thinking", "thinking": "let me see", "signature": "sig"},
        {"type": "redacted_thinking", "data": "ciphertext"},
        {"type": "text", "text": "answer"}]}])
    assistant = A.messages_to_openai(body)["messages"][0]
    assert assistant["reasoning_content"] == "let me see"
    assert assistant["content"] == "answer"
    # redacted_thinking is ciphertext only Anthropic can read; forwarding it is forwarding noise.
    assert "ciphertext" not in json.dumps(assistant)


def test_an_image_in_an_assistant_turn_is_refused():
    body = base_request(messages=[{"role": "assistant", "content": [IMAGE_BLOCK]}])
    with pytest.raises(A.AnthropicTranslationError):
        A.messages_to_openai(body, allow_images=True)


# =============================================================================================
# Request: tool definitions and tool_choice
# =============================================================================================
def test_input_schema_becomes_function_parameters():
    schema = {"type": "object", "properties": {"city": {"type": "string"}},
              "required": ["city"]}
    body = base_request(tools=[{"name": "get_weather", "description": "look it up",
                                "input_schema": schema}])
    tools = A.messages_to_openai(body)["tools"]
    assert tools == [{"type": "function",
                      "function": {"name": "get_weather", "parameters": schema,
                                   "description": "look it up"}}]


def test_a_tool_without_a_description_omits_the_field_rather_than_sending_an_empty_one():
    body = base_request(tools=[{"name": "f", "input_schema": {"type": "object"}}])
    assert "description" not in A.messages_to_openai(body)["tools"][0]["function"]


@pytest.mark.parametrize("tool", [
    {"type": "web_search_20250305", "name": "web_search", "max_uses": 5},
    {"type": "computer_20241022", "name": "computer", "display_width_px": 1024},
    {"type": "bash_20250124", "name": "bash"},
    {"type": "text_editor_20250124", "name": "str_replace_editor"},
])
def test_a_server_side_tool_is_refused_rather_than_silently_stripped(tool):
    """Stripping it leaves a model that has been told it can search the web, and cannot."""
    with pytest.raises(A.AnthropicTranslationError) as excinfo:
        A.messages_to_openai(base_request(tools=[tool]))
    message = str(excinfo.value)
    assert tool["name"] in message
    assert "server-side tool" in message


def test_a_tool_with_no_schema_at_all_is_refused():
    with pytest.raises(A.AnthropicTranslationError):
        A.messages_to_openai(base_request(tools=[{"name": "f"}]))


@pytest.mark.parametrize("given,expected", [
    ({"type": "auto"}, "auto"),
    ({"type": "any"}, "required"),
    ({"type": "none"}, "none"),
    ({"type": "tool", "name": "f"}, {"type": "function", "function": {"name": "f"}}),
    ("auto", "auto"),
    ("required", "required"),
])
def test_the_tool_choice_table(given, expected):
    """`any` -> `required` is the row worth checking: Anthropic's `any` is not OpenAI's `auto`."""
    body = base_request(tools=[{"name": "f", "input_schema": {"type": "object"}}],
                        tool_choice=given)
    assert A.messages_to_openai(body)["tool_choice"] == expected


def test_disable_parallel_tool_use_lands_on_the_sibling_field_with_the_sense_inverted():
    body = base_request(tool_choice={"type": "auto", "disable_parallel_tool_use": True})
    out = A.messages_to_openai(body)
    assert out["tool_choice"] == "auto"
    assert out["parallel_tool_calls"] is False
    body = base_request(tool_choice={"type": "auto", "disable_parallel_tool_use": False})
    assert A.messages_to_openai(body)["parallel_tool_calls"] is True
    assert "parallel_tool_calls" not in A.messages_to_openai(base_request(
        tool_choice={"type": "auto"}))


@pytest.mark.parametrize("bad", [{"type": "wizard"}, {"type": "tool"}, "sometimes", 7])
def test_an_unknown_tool_choice_is_refused(bad):
    with pytest.raises(A.AnthropicTranslationError):
        A.messages_to_openai(base_request(tool_choice=bad))


def test_no_tool_choice_emits_no_tool_choice():
    assert "tool_choice" not in A.messages_to_openai(base_request())
    assert A.tool_choice_to_openai(None) == (None, None)


# =============================================================================================
# Response: OpenAI ChatCompletion -> Anthropic Message
# =============================================================================================
def completion(**overrides) -> dict:
    body = {"id": "chatcmpl-abc123", "object": "chat.completion", "created": 1, "model": "qwen",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}}
    body.update(overrides)
    return body


def test_a_content_string_becomes_a_content_block_list():
    out = A.openai_to_messages(completion(), model="fleet")
    assert out["type"] == "message"
    assert out["role"] == "assistant"
    assert out["model"] == "fleet"
    assert out["content"] == [{"type": "text", "text": "hello"}]
    assert out["stop_reason"] == "end_turn"
    assert out["stop_sequence"] is None


def test_usage_is_renamed_not_recomputed():
    out = A.openai_to_messages(completion(), model="fleet")
    assert out["usage"] == {"input_tokens": 11, "output_tokens": 7}


def test_usage_falls_back_to_llama_cpps_own_timings_block():
    body = completion(timings={"prompt_n": 42, "predicted_n": 9})
    body.pop("usage")
    assert A.openai_to_messages(body, model="fleet")["usage"] == {
        "input_tokens": 42, "output_tokens": 9}


def test_missing_usage_reports_zero_because_the_clients_schema_requires_an_integer():
    body = completion()
    body.pop("usage")
    assert A.openai_to_messages(body, model="fleet")["usage"] == {
        "input_tokens": 0, "output_tokens": 0}


@pytest.mark.parametrize("finish,expected", [
    ("stop", "end_turn"),
    ("length", "max_tokens"),
    ("tool_calls", "tool_use"),
    ("function_call", "tool_use"),
    ("content_filter", "refusal"),
    (None, "end_turn"),
    ("", "end_turn"),
    ("eos", "end_turn"),
])
def test_the_stop_reason_table(finish, expected):
    body = completion()
    body["choices"][0]["finish_reason"] = finish
    assert A.openai_to_messages(body, model="fleet")["stop_reason"] == expected


def test_tool_calls_in_the_body_beat_finish_reason_stop_on_it():
    """llama.cpp has been seen answering a tool-calling turn with finish_reason 'stop'."""
    body = completion()
    body["choices"][0]["message"]["tool_calls"] = [
        {"id": "call_1", "type": "function",
         "function": {"name": "f", "arguments": '{"a":1}'}}]
    assert A.openai_to_messages(body, model="fleet")["stop_reason"] == "tool_use"


def test_a_stopping_word_recovers_the_stop_sequence_anthropic_would_have_reported():
    body = completion()
    body["choices"][0]["stopping_word"] = "END"
    out = A.openai_to_messages(body, model="fleet")
    assert out["stop_reason"] == "stop_sequence"
    assert out["stop_sequence"] == "END"


def test_reasoning_content_becomes_a_thinking_block_before_the_text_block():
    body = completion()
    body["choices"][0]["message"] = {"role": "assistant", "content": "42",
                                     "reasoning_content": "17 plus 25"}
    blocks = A.openai_to_messages(body, model="fleet")["content"]
    assert [b["type"] for b in blocks] == ["thinking", "text"]
    assert blocks[0]["thinking"] == "17 plus 25"
    assert blocks[0]["signature"] == ""      # a local model has no attestation to offer
    assert blocks[1]["text"] == "42"


@pytest.mark.parametrize("content,visible,thought", [
    ("<think>why</think>42", "42", "why"),
    ("why</think>42", "42", "why"),          # template pre-filled the opening tag
    ("<think>ran out", "", "ran out"),       # budget exhausted mid-thought
])
def test_in_band_think_markers_are_parsed_by_the_helper_bench_already_owns(content, visible, thought):
    """Three shapes observed from llama.cpp; the parser is imported, never re-written."""
    body = completion()
    body["choices"][0]["message"] = {"role": "assistant", "content": content}
    blocks = A.openai_to_messages(body, model="fleet")["content"]
    got = {b["type"]: b for b in blocks}
    assert got.get("thinking", {}).get("thinking", "") == thought
    assert got.get("text", {}).get("text", "") == visible


def test_a_reasoning_only_response_still_produces_a_message():
    """The exact payload that made bench.py report a working Qwen3 as degenerate."""
    body = completion()
    body["choices"][0]["message"] = {"role": "assistant", "content": "",
                                     "reasoning_content": "thinking hard"}
    out = A.openai_to_messages(body, model="fleet")
    assert [b["type"] for b in out["content"]] == ["thinking"]


def test_an_entirely_empty_response_yields_an_empty_content_list():
    body = completion()
    body["choices"][0]["message"] = {"role": "assistant", "content": ""}
    assert A.openai_to_messages(body, model="fleet")["content"] == []


def test_tool_calls_become_tool_use_blocks_with_parsed_input():
    body = completion()
    body["choices"][0]["finish_reason"] = "tool_calls"
    body["choices"][0]["message"] = {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_a", "type": "function",
         "function": {"name": "get_weather", "arguments": '{"city":"Berlin"}'}},
        {"id": "call_b", "type": "function",
         "function": {"name": "clock", "arguments": ""}}]}
    out = A.openai_to_messages(body, model="fleet")
    assert out["stop_reason"] == "tool_use"
    assert out["content"] == [
        {"type": "tool_use", "id": "call_a", "name": "get_weather", "input": {"city": "Berlin"}},
        {"type": "tool_use", "id": "call_b", "name": "clock", "input": {}}]


def test_the_deprecated_function_call_spelling_is_normalised():
    body = completion()
    body["choices"][0]["message"] = {"role": "assistant", "content": None,
                                     "function_call": {"name": "f", "arguments": '{"x":1}'}}
    blocks = A.openai_to_messages(body, model="fleet")["content"]
    assert blocks[0]["type"] == "tool_use"
    assert blocks[0]["name"] == "f"
    assert blocks[0]["input"] == {"x": 1}
    assert blocks[0]["id"].startswith("toolu_")


@pytest.mark.parametrize("arguments", ['{"a": ', '[1,2]', '"a string"', 17])
def test_malformed_tool_arguments_fail_loudly_rather_than_calling_a_tool_with_nothing(arguments):
    """An empty `input` would make the client run the tool with no arguments: a silent wrong action."""
    body = completion()
    body["choices"][0]["message"] = {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c", "type": "function", "function": {"name": "f", "arguments": arguments}}]}
    with pytest.raises(A.AnthropicTranslationError) as excinfo:
        A.openai_to_messages(body, model="fleet")
    assert excinfo.value.status == 502


def test_a_pre_parsed_arguments_object_is_accepted():
    body = completion()
    body["choices"][0]["message"] = {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c", "type": "function", "function": {"name": "f", "arguments": {"a": 1}}}]}
    assert A.openai_to_messages(body, model="fleet")["content"][0]["input"] == {"a": 1}


def test_the_message_id_is_derived_from_the_upstreams_own_id():
    """So a reply can be traced to a llama.cpp log line without correlating timestamps."""
    assert A.openai_to_messages(completion(), model="fleet")["id"] == "msg_abc123"


def test_the_message_id_is_deterministic_when_the_upstream_offers_none():
    body = completion()
    body.pop("id")
    first = A.openai_to_messages(body, model="fleet")["id"]
    second = A.openai_to_messages(body, model="fleet")["id"]
    assert first == second and first.startswith("msg_")


def test_an_explicit_message_id_wins():
    assert A.openai_to_messages(completion(), model="fleet",
                                message_id="msg_custom")["id"] == "msg_custom"


def test_a_non_object_upstream_response_is_a_502_not_a_crash():
    with pytest.raises(A.AnthropicTranslationError) as excinfo:
        A.openai_to_messages("not json", model="fleet")  # type: ignore[arg-type]
    assert excinfo.value.status == 502


def test_a_response_with_no_choices_still_produces_a_valid_message():
    assert A.openai_to_messages({"id": "chatcmpl-x", "choices": []},
                                model="fleet")["content"] == []


# =============================================================================================
# Streaming: the happy path, and the reassembly contract
# =============================================================================================
HELLO_STREAM = [
    delta_chunk({"role": "assistant", "content": ""}),
    delta_chunk({"content": "Hel"}),
    delta_chunk({"content": "lo, "}),
    delta_chunk({"content": "world"}),
    delta_chunk({}, finish="stop"),
    chunk(id="chatcmpl-t1", choices=[],
          usage={"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12}),
    DONE,
]


def test_the_streamed_document_has_the_documented_event_order():
    _, consumer = run_stream(HELLO_STREAM, model="fleet")
    assert consumer.order == [
        "message_start", "ping",
        "content_block_start",
        "content_block_delta", "content_block_delta", "content_block_delta",
        "content_block_stop",
        "message_delta", "message_stop",
    ]
    consumer.assert_closed()


def test_a_consumer_reassembling_the_deltas_gets_exactly_the_original_text():
    _, consumer = run_stream(HELLO_STREAM, model="fleet")
    assert consumer.text == "Hello, world"
    assert consumer.kinds == ["text"]
    assert consumer.stop_reason == "end_turn"
    assert consumer.usage == {"output_tokens": 3, "input_tokens": 9}


def test_message_start_carries_the_identity_the_client_parses():
    stream, consumer = run_stream(HELLO_STREAM, model="fleet")
    assert consumer.message["id"] == "msg_t1" == stream.message_id
    assert consumer.message["role"] == "assistant"
    assert consumer.message["model"] == "fleet"
    assert consumer.message["content"] == []
    assert consumer.message["usage"] == {"input_tokens": 0, "output_tokens": 0}


def test_an_empty_first_delta_carrying_only_role_opens_no_content_block():
    """OpenAI's first chunk is a role announcement. A block opened for it would never be filled."""
    stream = A.OpenAIStreamToAnthropic(model="fleet")
    events = stream.feed(delta_chunk({"role": "assistant", "content": ""}))
    names = [parse_event(e)[0] for e in events]
    assert names == ["message_start", "ping"]
    events = stream.feed(delta_chunk({"role": "assistant"}))
    assert events == []


def test_a_data_line_split_across_reads_is_reassembled_before_it_is_parsed():
    """TCP will split a 4 KB tool-argument line. A line-oriented translator corrupts exactly those."""
    body = "".join(HELLO_STREAM)
    stream = A.OpenAIStreamToAnthropic(model="fleet")
    consumer = AnthropicSSEConsumer()
    for character in body:
        consumer.feed(stream.feed(character))
    consumer.feed(stream.finish())
    assert consumer.text == "Hello, world"
    assert consumer.stop_reason == "end_turn"
    consumer.assert_closed()


def test_an_arbitrary_split_point_produces_the_identical_document():
    body = "".join(HELLO_STREAM)
    reference = AnthropicSSEConsumer()
    stream_a = A.OpenAIStreamToAnthropic(model="fleet")
    reference.feed(stream_a.feed(body))
    reference.feed(stream_a.finish())

    for cut in (1, 17, 60, 123, len(body) - 1):
        stream_b = A.OpenAIStreamToAnthropic(model="fleet")
        consumer = AnthropicSSEConsumer()
        consumer.feed(stream_b.feed(body[:cut]))
        consumer.feed(stream_b.feed(body[cut:]))
        consumer.feed(stream_b.finish())
        assert consumer.order == reference.order, f"split at {cut}"
        assert consumer.text == reference.text, f"split at {cut}"


def test_the_whole_body_fed_at_once_works_the_same():
    _, consumer = run_stream(["".join(HELLO_STREAM)], model="fleet")
    assert consumer.text == "Hello, world"
    consumer.assert_closed()


def test_crlf_line_endings_and_comment_keepalives_are_tolerated():
    fragments = [": keepalive\r\n",
                 delta_chunk({"content": "a"}).replace("\n", "\r\n"),
                 "event: chunk\r\n",
                 delta_chunk({}, finish="stop").replace("\n", "\r\n"),
                 "data: [DONE]\r\n\r\n"]
    _, consumer = run_stream(fragments, model="fleet")
    assert consumer.text == "a"
    consumer.assert_closed()


# =============================================================================================
# Streaming: the endings
# =============================================================================================
def test_a_stream_that_ends_without_done_is_closed_so_the_client_is_not_left_waiting():
    """"The agent hung" is a much worse bug than "the agent errored"."""
    stream, consumer = run_stream(HELLO_STREAM[:4], model="fleet")   # dies mid-answer
    consumer.assert_closed()
    assert consumer.text == "Hello, world"
    assert consumer.stop_reason is None, "a cut-off turn must not claim it ended"
    assert stream.truncated is True
    assert consumer.order[-3:] == ["content_block_stop", "message_delta", "message_stop"]


def test_done_without_a_finish_reason_is_a_clean_ending():
    stream, consumer = run_stream([delta_chunk({"content": "x"}), DONE], model="fleet")
    assert consumer.stop_reason == "end_turn"
    assert stream.truncated is False


def test_a_stream_that_never_started_still_produces_a_complete_document():
    stream, consumer = run_stream([], model="fleet")
    assert consumer.order == ["message_start", "ping", "message_delta", "message_stop"]
    assert consumer.usage == {"output_tokens": 0}
    assert stream.usage_basis == "none"
    assert consumer.message["id"].startswith("msg_")


def test_finish_is_idempotent_and_feed_after_it_is_inert():
    stream = A.OpenAIStreamToAnthropic(model="fleet")
    first = stream.finish()
    assert first and stream.finish() == []
    assert stream.feed(delta_chunk({"content": "late"})) == []
    assert stream.finished is True


def test_done_terminates_the_document_and_later_frames_are_ignored():
    stream = A.OpenAIStreamToAnthropic(model="fleet")
    stream.feed(delta_chunk({"content": "x"}))
    stream.feed(DONE + delta_chunk({"content": "after"}))
    assert stream.finished is True
    assert stream.feed(delta_chunk({"content": "later"})) == []


def test_a_mid_stream_error_becomes_an_anthropic_error_event_and_stops_there():
    """An errored stream did not produce a message; claiming a stop reason would be a fabrication."""
    fragments = [delta_chunk({"content": "partial"}),
                 chunk(error={"type": "server_error", "message": "context shift failed"})]
    stream = A.OpenAIStreamToAnthropic(model="fleet")
    consumer = AnthropicSSEConsumer()
    for fragment in fragments:
        consumer.feed(stream.feed(fragment))
    consumer.feed(stream.finish())
    assert consumer.order == ["message_start", "ping", "content_block_start",
                              "content_block_delta", "content_block_stop", "error"]
    assert consumer.error == {"type": "server_error", "message": "context shift failed"}
    assert consumer.stopped is False
    assert stream.error is not None and stream.finished is True


def test_an_error_object_without_a_type_still_produces_a_parseable_error_event():
    stream = A.OpenAIStreamToAnthropic(model="fleet")
    events = stream.feed(chunk(error={"detail": "no type field"}))
    _, payload = parse_event(events[-1])
    assert payload["error"]["type"] == "api_error"
    assert isinstance(payload["error"]["message"], str)


@pytest.mark.parametrize("line", ["data: {not json}\n\n", "data: [1,2,3]\n\n"])
def test_one_corrupt_frame_is_skipped_rather_than_destroying_the_stream(line):
    stream, consumer = run_stream([delta_chunk({"content": "a"}), line,
                                   delta_chunk({"content": "b"}), DONE], model="fleet")
    assert consumer.text == "ab"
    assert stream.warnings, "a skipped frame must be recorded, not swallowed"
    consumer.assert_closed()


def test_ping_can_be_suppressed_for_a_gateway_that_wants_minimal_output():
    _, consumer = run_stream(HELLO_STREAM, model="fleet", emit_ping=False)
    assert "ping" not in consumer.order
    consumer.assert_closed()


# =============================================================================================
# Streaming: reasoning, tools and usage
# =============================================================================================
def test_reasoning_then_text_produces_two_correctly_indexed_blocks():
    fragments = [delta_chunk({"role": "assistant"}),
                 delta_chunk({"reasoning_content": "17 + "}),
                 delta_chunk({"reasoning_content": "25"}),
                 delta_chunk({"content": "42"}),
                 delta_chunk({}, finish="stop"), DONE]
    _, consumer = run_stream(fragments, model="fleet")
    assert consumer.kinds == ["thinking", "text"]
    assert consumer.thinking == "17 + 25"
    assert consumer.text == "42"
    consumer.assert_closed()


def test_the_alternate_reasoning_field_name_is_understood():
    """The field list is imported from bench.py, so a second spelling is learned once."""
    fragments = [delta_chunk({"reasoning": "alt"}), delta_chunk({}, finish="stop"), DONE]
    _, consumer = run_stream(fragments, model="fleet")
    assert consumer.thinking == "alt"


TOOL_STREAM = [
    delta_chunk({"role": "assistant"}),
    delta_chunk({"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                                 "function": {"name": "get_weather", "arguments": ""}}]}),
    delta_chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"ci'}}]}),
    delta_chunk({"tool_calls": [{"index": 0, "function": {"arguments": 'ty":"Ber'}}]}),
    delta_chunk({"tool_calls": [{"index": 0, "function": {"arguments": 'lin"}'}}]}),
    delta_chunk({}, finish="tool_calls"),
    DONE,
]


def test_a_streamed_tool_call_reassembles_into_exactly_the_original_arguments():
    _, consumer = run_stream(TOOL_STREAM, model="fleet")
    assert consumer.kinds == ["tool_use"]
    start = consumer.blocks[0]["start"]
    assert start == {"type": "tool_use", "id": "call_1", "name": "get_weather", "input": {}}
    assert consumer.blocks[0]["partial_json"] == '{"city":"Berlin"}'
    assert json.loads(consumer.blocks[0]["partial_json"]) == {"city": "Berlin"}
    assert consumer.stop_reason == "tool_use"
    consumer.assert_closed()


def test_text_before_a_tool_call_closes_its_block_first():
    fragments = [delta_chunk({"content": "checking"}),
                 delta_chunk({"tool_calls": [{"index": 0, "id": "c1", "type": "function",
                                              "function": {"name": "f", "arguments": "{}"}}]}),
                 delta_chunk({}, finish="tool_calls"), DONE]
    _, consumer = run_stream(fragments, model="fleet")
    assert consumer.kinds == ["text", "tool_use"]
    assert consumer.order.index("content_block_stop") < consumer.order.index("content_block_start", 3)
    consumer.assert_closed()


def test_two_parallel_tool_calls_become_two_blocks():
    fragments = [
        delta_chunk({"tool_calls": [{"index": 0, "id": "c0", "type": "function",
                                     "function": {"name": "a", "arguments": '{"x":1}'}}]}),
        delta_chunk({"tool_calls": [{"index": 1, "id": "c1", "type": "function",
                                     "function": {"name": "b", "arguments": '{"y":2}'}}]}),
        delta_chunk({}, finish="tool_calls"), DONE]
    _, consumer = run_stream(fragments, model="fleet")
    assert consumer.kinds == ["tool_use", "tool_use"]
    assert consumer.blocks[0]["start"]["name"] == "a"
    assert consumer.blocks[1]["start"]["name"] == "b"
    assert consumer.blocks[1]["partial_json"] == '{"y":2}'
    consumer.assert_closed()


def test_a_tool_fragment_arriving_before_its_name_is_recorded_not_dropped():
    fragments = [delta_chunk({"tool_calls": [{"index": 0, "function": {"arguments": "{}"}}]}),
                 delta_chunk({}, finish="tool_calls"), DONE]
    stream, consumer = run_stream(fragments, model="fleet")
    assert consumer.kinds == ["tool_use"]
    assert consumer.blocks[0]["start"]["id"].startswith("toolu_")
    assert any("function name" in w for w in stream.warnings)


def test_a_hostile_tool_call_index_cannot_crash_the_stream():
    """The index is upstream JSON; an unhashable one used as a dict key would raise mid-stream."""
    fragments = [delta_chunk({"tool_calls": [{"index": ["nope"], "id": "c", "type": "function",
                                              "function": {"name": "f", "arguments": "{}"}}]}),
                 delta_chunk({}, finish="tool_calls"), DONE]
    _, consumer = run_stream(fragments, model="fleet")
    assert consumer.kinds == ["tool_use"]
    assert consumer.blocks[0]["partial_json"] == "{}"
    consumer.assert_closed()


def test_output_tokens_fall_back_to_the_fragment_count_and_say_so():
    """Same approximation, and the same caveat, that bench.py records for an unstreamed count."""
    fragments = [delta_chunk({"content": "a"}), delta_chunk({"content": "b"}),
                 delta_chunk({}, finish="stop"), DONE]
    stream, consumer = run_stream(fragments, model="fleet")
    assert consumer.usage == {"output_tokens": 2}
    assert stream.usage_basis == "chunk_count"
    assert any("fragment count" in w for w in stream.warnings)


def test_a_streamed_timings_block_counts_as_an_upstream_report():
    fragments = [delta_chunk({"content": "a"}),
                 chunk(id="chatcmpl-t1", choices=[],
                       timings={"prompt_n": 5, "predicted_n": 31}),
                 DONE]
    stream, consumer = run_stream(fragments, model="fleet")
    assert consumer.usage == {"output_tokens": 31, "input_tokens": 5}
    assert stream.usage_basis == "upstream"


def test_a_known_prompt_size_is_reported_on_message_start():
    stream, consumer = run_stream([delta_chunk({"content": "a"}), DONE],
                                  model="fleet", input_tokens=77)
    assert consumer.message["usage"]["input_tokens"] == 77
    assert consumer.usage["input_tokens"] == 77


def test_a_streamed_stopping_word_is_reported_as_a_stop_sequence():
    fragments = [delta_chunk({"content": "a"}),
                 chunk(id="chatcmpl-t1",
                       choices=[{"index": 0, "delta": {}, "finish_reason": "stop",
                                 "stopping_word": "END"}]),
                 DONE]
    _, consumer = run_stream(fragments, model="fleet")
    assert consumer.stop_reason == "stop_sequence"
    assert consumer.stop_sequence == "END"


@pytest.mark.parametrize("frame", [
    'data: {"choices":null}\n\n',
    'data: {"choices":[]}\n\n',
    'data: {"choices":[{"index":0}]}\n\n',
    'data: {"choices":["not an object"]}\n\n',
    'data: {}\n\n',
])
def test_a_structurally_odd_frame_does_not_derail_the_document(frame):
    stream, consumer = run_stream([frame, delta_chunk({"content": "a"}),
                                   delta_chunk({}, finish="stop"), DONE], model="fleet")
    assert consumer.text == "a"
    consumer.assert_closed()


def test_an_unlabelled_choice_is_still_the_stream():
    """A server that streams one completion may not bother to set choices[].index."""
    fragments = ['data: {"choices":[{"delta":{"content":"x"}}]}\n\n', DONE]
    _, consumer = run_stream(fragments, model="fleet")
    assert consumer.text == "x"


# =============================================================================================
# Two things the translator must not let through
# =============================================================================================
def test_model_output_cannot_forge_sse_frames():
    """The upstream is a language model, and a model can emit anything — including this file.

    An SSE frame ends at a blank line, so a text delta containing a raw newline would terminate the
    event early and let generated text impersonate a `message_stop` or an `error`. json.dumps
    escapes control characters, which is exactly why the payload is never hand-assembled; this test
    is what stops someone "simplifying" that away."""
    hostile = ("done\n\nevent: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
               "event: error\ndata: {\"type\":\"error\"}")
    _, consumer = run_stream([delta_chunk({"content": hostile}),
                              delta_chunk({}, finish="stop"), DONE], model="fleet")
    # parse_event already asserted every frame has exactly one blank line, at the end.
    assert consumer.order.count("message_stop") == 1
    assert consumer.error is None
    assert consumer.text == hostile      # delivered verbatim, as data, inside one text block
    consumer.assert_closed()


def test_no_request_supplied_url_reaches_the_upstream_body_without_the_image_opt_in():
    """The one place a request could make the UPSTREAM fetch a host of the caller's choosing."""
    body = base_request(messages=[{"role": "user", "content": [
        {"type": "text", "text": "look"},
        {"type": "image", "source": {"type": "url", "url": "http://169.254.169.254/latest/meta"}}]}])
    with pytest.raises(A.AnthropicTranslationError):
        A.messages_to_openai(body)
    allowed = json.dumps(A.messages_to_openai(body, allow_images=True))
    assert "169.254.169.254" in allowed, "the opt-in is the only path, and it is explicit"


# =============================================================================================
# The adapter the gateway's HTTP half calls
# =============================================================================================
def test_the_adapter_exposes_the_three_names_the_gateway_looks_for():
    """The seam is duck-typed by name in gateway/server.py; a spelling drift here is a 501 there."""
    translator = A.GatewayTranslator(model="qwen3-4b")
    for name in ("to_openai_request", "from_openai_response", "to_anthropic_events"):
        assert callable(getattr(translator, name, None)), name


def test_the_adapter_binds_the_model_and_the_image_policy_once():
    translator = A.GatewayTranslator(model="qwen3-4b")
    assert translator.to_openai_request(base_request())["model"] == "qwen3-4b"
    assert A.openai_to_messages(completion(), model="qwen3-4b")["model"] == "qwen3-4b"
    assert translator.from_openai_response(completion())["model"] == "qwen3-4b"

    body = base_request(messages=[{"role": "user", "content": [IMAGE_BLOCK]}])
    with pytest.raises(A.AnthropicTranslationError):
        translator.to_openai_request(body)
    permissive = A.GatewayTranslator(model="qwen3-4b", allow_images=True)
    assert permissive.to_openai_request(body)["messages"][0]["content"][0]["type"] == "image_url"


def test_to_anthropic_events_is_a_generator_and_stays_lazy():
    """Its output is written to the client socket as it yields; one list() kills streaming."""
    import inspect
    assert inspect.isgeneratorfunction(A.GatewayTranslator.to_anthropic_events)

    consumed = []

    def source():
        for text in ("a", "b", "c"):
            consumed.append(text)
            yield {"id": "chatcmpl-lazy", "choices": [{"index": 0, "delta": {"content": text}}]}

    events = A.GatewayTranslator(model="fleet").to_anthropic_events(source())
    first = next(events)
    assert first[0] == "message_start"
    assert consumed == ["a"], "the whole upstream was drained before the first event was emitted"


def test_the_adapters_events_form_the_same_document_the_text_path_produces():
    chunks = [json.loads(frame[len("data: "):]) for frame in HELLO_STREAM if frame != DONE]
    events = list(A.GatewayTranslator(model="fleet").to_anthropic_events(iter(chunks)))
    consumer = AnthropicSSEConsumer()
    consumer.feed([A.sse_event(name, payload) for name, payload in events])
    assert consumer.text == "Hello, world"
    assert consumer.stop_reason == "end_turn"
    consumer.assert_closed()


def test_an_upstream_that_raises_still_gets_its_document_closed_before_the_error_escapes():
    def source():
        yield {"id": "chatcmpl-x", "choices": [{"index": 0, "delta": {"content": "half"}}]}
        raise RuntimeError("the model server went away")

    events = []
    with pytest.raises(RuntimeError):
        for event in A.GatewayTranslator(model="fleet").to_anthropic_events(source()):
            events.append(event)
    consumer = AnthropicSSEConsumer()
    consumer.feed([A.sse_event(name, payload) for name, payload in events])
    consumer.assert_closed()
    assert consumer.text == "half"
    assert consumer.stop_reason is None


def test_a_client_that_hangs_up_does_not_raise_generator_ignored_generatorexit():
    """Yielding the closing events from a `finally` would turn a disconnect into a gateway error."""
    def source():
        while True:
            yield {"id": "chatcmpl-x", "choices": [{"index": 0, "delta": {"content": "."}}]}

    events = A.GatewayTranslator(model="fleet").to_anthropic_events(source())
    next(events), next(events), next(events)
    events.close()          # what the interpreter does when the consumer stops reading


def test_two_concurrent_streams_through_one_translator_do_not_share_block_indices():
    translator = A.GatewayTranslator(model="fleet")
    one = translator.to_anthropic_events(iter([
        {"id": "chatcmpl-1", "choices": [{"index": 0, "delta": {"content": "one"}}]}]))
    two = translator.to_anthropic_events(iter([
        {"id": "chatcmpl-2", "choices": [{"index": 0, "delta": {"content": "two"}}]}]))
    for stream, expected in ((one, "one"), (two, "two")):
        consumer = AnthropicSSEConsumer()
        consumer.feed([A.sse_event(n, p) for n, p in stream])
        assert consumer.text == expected
        assert consumer.kinds == ["text"]      # each starts its own document at index 0
        consumer.assert_closed()


def test_push_and_feed_are_two_doors_into_one_state_machine():
    """A gateway that already parsed the SSE must not have to re-serialize it to use this."""
    chunks = [json.loads(frame[len("data: "):]) for frame in HELLO_STREAM if frame != DONE]
    pushed = A.OpenAIStreamToAnthropic(model="fleet")
    from_push = []
    for parsed in chunks:
        from_push.extend(pushed.push(parsed))
    from_push.extend(pushed.finish_events())

    fed = A.OpenAIStreamToAnthropic(model="fleet")
    from_feed = []
    for frame in HELLO_STREAM:
        from_feed.extend(fed.feed_events(frame))
    from_feed.extend(fed.finish_events())

    assert from_push == from_feed
    assert [A.sse_event(n, p) for n, p in from_feed] == [
        A.sse_event(n, p) for n, p in from_push]


def test_push_is_inert_once_the_document_is_closed():
    stream = A.OpenAIStreamToAnthropic(model="fleet")
    stream.finish_events()
    assert stream.push({"choices": [{"index": 0, "delta": {"content": "late"}}]}) == []
    assert stream.push("not a mapping") == []  # type: ignore[arg-type]


# =============================================================================================
# Error envelopes
# =============================================================================================
@pytest.mark.parametrize("status,expected", [
    (400, "invalid_request_error"),
    (401, "authentication_error"),
    (403, "permission_error"),
    (404, "not_found_error"),
    (413, "request_too_large"),
    (429, "rate_limit_error"),
    (500, "api_error"),
    (529, "overloaded_error"),
    (418, "invalid_request_error"),   # unlisted 4xx
    (599, "api_error"),               # unlisted 5xx
])
def test_the_anthropic_error_envelope_uses_the_type_the_client_maps_to_an_exception(status, expected):
    body = A.error_envelope(status, "nope")
    assert body == {"type": "error", "error": {"type": expected, "message": "nope"}}
    assert A.anthropic_error_type(status) == expected


def test_the_openai_error_envelope_keeps_the_param_and_code_keys_the_clients_expect():
    body = A.error_envelope(401, "nope", dialect="openai")
    assert body == {"error": {"message": "nope", "type": "invalid_request_error",
                              "param": None, "code": "invalid_api_key"}}
    assert set(A.error_envelope(500, "x", dialect="openai")["error"]) == {
        "message", "type", "param", "code"}


def test_a_401_body_says_nothing_about_whether_the_key_exists():
    """A message that differs for unknown vs revoked keys is an enumeration oracle."""
    for dialect in ("anthropic", "openai"):
        rendered = json.dumps(A.error_envelope(401, "invalid API key", dialect=dialect))
        assert "unknown" not in rendered.lower()
        assert "revoked" not in rendered.lower()
        assert "expired" not in rendered.lower()


def test_an_unknown_dialect_is_a_programming_error_not_a_silent_default():
    with pytest.raises(ValueError):
        A.error_envelope(400, "x", dialect="grpc")


def test_a_translation_error_renders_itself_in_either_dialect():
    error = A.AnthropicTranslationError("bad block", status=400)
    assert error.to_envelope() == {
        "type": "error", "error": {"type": "invalid_request_error", "message": "bad block"}}
    assert error.to_envelope("openai")["error"]["message"] == "bad block"


def test_a_translation_error_is_a_fleet_error_so_one_except_clause_catches_the_stage():
    assert issubclass(A.AnthropicTranslationError, FleetError)


# =============================================================================================
# The honest limits, as data
# =============================================================================================
@pytest.mark.parametrize("needle", [
    "server-side tools", "citations", "Files API", "prompt caching", "Batch API",
    "extended thinking parameter", "images", "metadata.user_id", "tool_result.is_error",
])
def test_every_feature_the_module_promises_to_name_is_actually_named(needle):
    names = [item.feature for item in A.unsupported_features()]
    assert needle in names


def test_each_limit_says_what_happens_to_the_request():
    for item in A.unsupported_features():
        assert item.effect in ("refused", "dropped", "absent"), item
        assert len(item.detail) > 40, item      # a one-word "no" helps nobody


def test_the_printable_limits_are_grouped_by_consequence():
    text = A.format_limits()
    assert "REFUSED" in text and "DROPPED" in text and "ABSENT" in text
    assert "server-side tools" in text
    assert text.index("REFUSED") < text.index("DROPPED") < text.index("ABSENT")


# ---------------------------------------------------------------------------------------------
# ... and the same list, driven against the translator.
#
# The tests above check that the list is well-FORMED — the names are there, the effects are legal
# words, the printing groups them. None of them checks that the list is TRUE. A documented
# incompatibility that the code does not actually have is the worst kind of documentation: it is
# the kind somebody plans around. Every entry below drives the real translator with the feature it
# names and asserts the effect it claims, and `test_every_documented_limit_is_exercised_here` fails
# if an entry is added without one.
# ---------------------------------------------------------------------------------------------
def _refused(body: dict, **kwargs) -> str:
    with pytest.raises(A.AnthropicTranslationError) as excinfo:
        A.messages_to_openai(body, **kwargs)
    return str(excinfo.value)


def _translated(body: dict, **kwargs) -> str:
    """The OpenAI request as JSON text, for "this string does not appear anywhere in it"."""
    return json.dumps(A.messages_to_openai(body, **kwargs), sort_keys=True)


def test_refused_server_side_tools_really_are_refused():
    message = _refused(base_request(tools=[{"type": "web_search_20250305", "name": "web_search"}]))
    assert "server-side tool" in message


def test_refused_files_api_really_is_refused_in_both_of_its_shapes():
    document = _refused(base_request(messages=[{"role": "user", "content": [
        {"type": "document", "source": {"type": "file", "file_id": "file_123"}}]}]))
    assert "Files API" in document
    file_image = _refused(base_request(messages=[{"role": "user", "content": [
        {"type": "image", "source": {"type": "file", "file_id": "file_123"}}]}]),
        allow_images=True)
    assert "Files API" in file_image


def test_refused_images_really_are_refused_unless_allow_images_is_set():
    body = base_request(messages=[{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA"}}]}])
    assert "image" in _refused(copy.deepcopy(body)).lower()
    # And the escape hatch the entry names actually exists, or "unless" is a lie.
    allowed = A.messages_to_openai(copy.deepcopy(body), allow_images=True)
    assert allowed["messages"][0]["content"][0]["type"] == "image_url"


def test_dropped_prompt_caching_leaves_no_cache_control_anywhere():
    """Every place Anthropic accepts a breakpoint: system, content block, and tool."""
    body = base_request(
        system=[{"type": "text", "text": "be terse", "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": [
            {"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}]}],
        tools=[{"name": "t", "input_schema": {"type": "object"},
                "cache_control": {"type": "ephemeral"}}],
    )
    assert "cache_control" not in _translated(body)


def test_dropped_extended_thinking_parameter_is_not_forwarded():
    body = base_request(thinking={"type": "enabled", "budget_tokens": 4096})
    assert "thinking" not in _translated(body)
    assert "budget_tokens" not in _translated(body)


def test_dropped_metadata_user_id_is_not_forwarded():
    body = base_request(metadata={"user_id": "a-real-user-identifier"})
    assert "a-real-user-identifier" not in _translated(body)


def test_dropped_tool_result_is_error_becomes_a_prefix_and_not_a_field():
    """The entry claims two things: the flag is lost AND the content is marked instead."""
    body = base_request(messages=[{"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "toolu_1", "content": "boom", "is_error": True}]}])
    out = A.messages_to_openai(body)
    tool_message = next(m for m in out["messages"] if m["role"] == "tool")
    assert "is_error" not in _translated(body)
    assert tool_message["content"] == A.TOOL_RESULT_ERROR_PREFIX + "boom"


def test_dropped_platform_fields_are_not_forwarded():
    body = base_request(service_tier="priority", container="ctr_1",
                        mcp_servers=[{"type": "url", "url": "https://example"}],
                        betas=["some-beta"])
    text = _translated(body)
    for leaked in ("service_tier", "priority", "container", "mcp_servers", "example", "betas"):
        assert leaked not in text, leaked


def test_absent_citations_are_never_produced():
    out = A.openai_to_messages(
        {"choices": [{"message": {"role": "assistant", "content": "sourced"},
                      "finish_reason": "stop"}]}, model="m")
    assert "citations" not in json.dumps(out)


def test_absent_thinking_signatures_are_empty_strings_not_invented_ones():
    out = A.openai_to_messages(
        {"choices": [{"message": {"role": "assistant", "content": "answer",
                                  "reasoning_content": "pondering"},
                      "finish_reason": "stop"}]}, model="m")
    thinking = next(b for b in out["content"] if b["type"] == "thinking")
    assert thinking["signature"] == "", "a fabricated attestation would be worse than none"


def test_absent_stop_sequence_is_reported_only_when_the_upstream_volunteers_it():
    without = A.openai_to_messages(
        {"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}]}, model="m")
    assert without["stop_sequence"] is None and without["stop_reason"] == "end_turn"
    with_word = A.openai_to_messages(
        {"choices": [{"message": {"content": "x"}, "finish_reason": "stop",
                      "stopping_word": "END"}]}, model="m")
    assert with_word["stop_sequence"] == "END" and with_word["stop_reason"] == "stop_sequence"


def test_absent_in_band_think_markers_are_parsed_when_whole_and_not_when_streaming():
    """The entry draws a line between the two paths. Both sides of it are asserted, because the
    claim is not "we never parse them" — it is "we parse them in the response and not in the
    stream", and a reader planning around that needs both halves to be true."""
    whole = A.openai_to_messages(
        {"choices": [{"message": {"content": "<think>pondering</think>answer"},
                      "finish_reason": "stop"}]}, model="m")
    assert [b["type"] for b in whole["content"]] == ["thinking", "text"]

    stream = A.OpenAIStreamToAnthropic(model="m", emit_ping=False)
    events = stream.push({"choices": [{"index": 0, "delta": {"content": "<think>pondering"}}]})
    deltas = [payload["delta"]["text"] for name, payload in events
              if name == "content_block_delta"]
    assert deltas == ["<think>pondering"], "a marker split across chunks cannot be detected"


def test_absent_batch_api_has_no_route():
    """``/v1/messages/batches`` is not implemented, which the gateway expresses as a 404 rather
    than by translating a batch into something it is not."""
    from forgeloop.fleet.gateway import server as server_mod

    assert "/v1/messages/batches" not in server_mod.UPSTREAM_PATHS
    assert "/v1/messages/batches" not in server_mod.BODY_ROUTES


#: Every entry in :data:`UNSUPPORTED_FEATURES`, mapped to the test above that drives it. The map is
#: the point: a new limit added to the documented list with no test is a claim nobody checked.
_LIMIT_TESTS = {
    "server-side tools": "test_refused_server_side_tools_really_are_refused",
    "Files API": "test_refused_files_api_really_is_refused_in_both_of_its_shapes",
    "images": "test_refused_images_really_are_refused_unless_allow_images_is_set",
    "prompt caching": "test_dropped_prompt_caching_leaves_no_cache_control_anywhere",
    "extended thinking parameter": "test_dropped_extended_thinking_parameter_is_not_forwarded",
    "metadata.user_id": "test_dropped_metadata_user_id_is_not_forwarded",
    "tool_result.is_error": "test_dropped_tool_result_is_error_becomes_a_prefix_and_not_a_field",
    "platform fields": "test_dropped_platform_fields_are_not_forwarded",
    "citations": "test_absent_citations_are_never_produced",
    "thinking signatures": "test_absent_thinking_signatures_are_empty_strings_not_invented_ones",
    "stop_sequence reporting":
        "test_absent_stop_sequence_is_reported_only_when_the_upstream_volunteers_it",
    "in-band <think> markers while streaming":
        "test_absent_in_band_think_markers_are_parsed_when_whole_and_not_when_streaming",
    "Batch API": "test_absent_batch_api_has_no_route",
}


def test_every_documented_limit_is_exercised_here():
    """The documented list and the tests that prove it must not drift apart in either direction."""
    documented = {item.feature for item in A.unsupported_features()}
    assert documented == set(_LIMIT_TESTS), (
        f"undriven: {sorted(documented - set(_LIMIT_TESTS))}; "
        f"stale: {sorted(set(_LIMIT_TESTS) - documented)}")
    missing = [name for name in _LIMIT_TESTS.values() if name not in globals()]
    assert not missing, f"the map names tests that do not exist: {missing}"


# =============================================================================================
# Round trip
# =============================================================================================
def test_a_full_tool_using_turn_survives_both_directions():
    """The shape a Claude-SDK agent actually produces, out and back."""
    request = {
        "model": "claude-sonnet-4-5", "max_tokens": 512,
        "system": [{"type": "text", "text": "You are terse."}],
        "messages": TOOL_TURN,
        "tools": [{"name": "get_weather", "description": "look it up",
                   "input_schema": {"type": "object",
                                    "properties": {"city": {"type": "string"}}}}],
        "tool_choice": {"type": "auto"},
        "temperature": 0.0, "stop_sequences": ["END"],
    }
    upstream = A.messages_to_openai(request, model="qwen3-4b")
    assert [m["role"] for m in upstream["messages"]] == [
        "system", "user", "assistant", "tool", "user"]
    assert upstream["model"] == "qwen3-4b"
    assert upstream["max_tokens"] == 512

    response = {
        "id": "chatcmpl-round1", "choices": [{
            "index": 0,
            "message": {"role": "assistant", "reasoning_content": "need the forecast",
                        "content": None,
                        "tool_calls": [{"id": "call_9", "type": "function",
                                        "function": {"name": "get_weather",
                                                     "arguments": '{"city":"Berlin"}'}}]},
            "finish_reason": "tool_calls"}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 24},
    }
    message = A.openai_to_messages(response, model="qwen3-4b")
    assert message["id"] == "msg_round1"
    assert [b["type"] for b in message["content"]] == ["thinking", "tool_use"]
    assert message["content"][1]["input"] == {"city": "Berlin"}
    assert message["stop_reason"] == "tool_use"
    assert message["usage"] == {"input_tokens": 120, "output_tokens": 24}

    # And the client's next turn — feeding that tool_use straight back — translates again.
    followup = dict(request)
    followup["messages"] = list(TOOL_TURN) + [
        {"role": "assistant", "content": message["content"]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_9",
                                      "content": "18C"}]}]
    roles = [m["role"] for m in A.messages_to_openai(followup)["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "user", "assistant", "tool"]
