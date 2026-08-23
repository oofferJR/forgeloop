"""Where the setup assistant's intelligence comes from — an ordered ladder that always lands.

The setup assistant exists so that somebody who has never configured a model runtime can talk their
way to a running local server. That means a conversation, and a conversation usually means a
language model. But the user we are building for is, by definition, the user with no model: they
have no local server (that is what they came here for), and they may have no API key, no account and
no network. **A setup flow that requires a model in order to install a model is a circular
dependency**, and the resolution is this file.

``select_backend`` walks five rungs, in order, and stops at the first one that can actually run.
Every rung is documented with what it costs the person sitting in front of the machine, because
"which brain is driving" is a thing they are entitled to know before they start typing:

===== =============================== =========================================================
rung  what it is                       what it costs the user
===== =============================== =========================================================
a     an explicit ``--model`` / config whatever that provider charges. It is their existing
      key from ``configs/models.yaml`` ForgeLoop model, so an existing user's boss model just works.
b     ``MISTRAL_API_KEY`` is set       nothing on Mistral's free tier. Their own key, their own
                                       account. Prompts leave the machine and go to Mistral.
c     ``ANTHROPIC_API_KEY`` is set     real money, per token, on their account.
d     a small model already on disk    nothing but electricity, and the graphics card for as long
                                       as the server runs. Nothing leaves the machine.
e     no model at all                  nothing. A fixed script of fixed questions. Works offline,
                                       works with no key, and understands numbers and yes/no only.
===== =============================== =========================================================

**Rung (e) is the load-bearing one.** It is not a degraded mode that we tolerate; it is the reason
the feature is shippable. Setup is never gated behind a credential or a download, the whole
conversation is testable with no network and no model, and every rung above it is an *upgrade* to a
path that already worked. If the ladder ever grows a rung that can fail, it goes above (e), never
below it.

**One reply shape, three wire formats.** ``respond(messages, tools) -> BackendReply`` is the only
method the conversation loop calls, and :class:`BackendReply` carries text, tool calls, or both. The
three wire formats that reach this file —

* OpenAI-flavoured ``choices[0].message.tool_calls`` with JSON-string arguments (Mistral, a local
  llama.cpp server, vLLM, Ollama, OpenAI itself),
* Anthropic ``content`` blocks with ``tool_use`` entries and real dict inputs,
* the scripted wizard's synthetic calls, which come from a Python data structure and no wire at all

— are normalized HERE, by :func:`normalize_openai`, :func:`normalize_anthropic` and
:meth:`ScriptedBackend.respond`. The conversation loop never learns that vendors differ. This is
worth stating as a design rule because the alternative is the usual one: an ``if provider ==`` in
the loop, then a second one in the renderer, then a third in the logger, and eventually a bug that
only reproduces on one vendor.

The canonical INTERNAL shape is the OpenAI-flavoured one (a flat ``messages`` list, ``tool_calls``
on the assistant turn, a ``role: "tool"`` message carrying the result). It was chosen because two of
the three wires already speak it, so exactly one translation exists
(:func:`to_anthropic_messages`) instead of two.

**The prompt follows the transport, not the rung.** Each backend also chooses which system prompt it
sends, because the conversation loop has no business knowing that a 0.5B needs blunter rules than a
frontier model. Two things decide it: :attr:`AssistantBackend.prompt_style` (how capable the model
is) and :attr:`AssistantBackend.native_tools` (whether the wire can carry a real tool call). The
second is not a refinement — a small model told to type ``CALL scan_machine {}`` on a transport that
HAS a tool channel writes prose, the normalizer sees no call, and the request disappears with no
error raised anywhere. :func:`_recover_text_call` catches that when it happens anyway, which for a
1B model is often.

**Honest limitations.**

* Rung (d) auto-selects only a model that is **already on this disk**. The fleet could of course
  plan and download a small model, but doing that silently because the user opened a chat would
  spend gigabytes of their connection without asking, which is the one thing the assistant's own
  prompt forbids it from doing. A model that is not here yet is offered as a choice, never taken as
  a default. Getting one onto the disk is the tool layer's ``download_model``, which has its own
  human confirmation; once it is there this rung finds it on the next run.
* Rung (d) also starts a server, which takes the graphics card. That happens lazily, on the first
  :meth:`AssistantBackend.respond`, and :meth:`LocalServerBackend.ensure_started` is exposed so a
  surface can do it in the open with a confirmation instead.
* The local-model discovery in :func:`discover_local_assistant_models` reads parameter counts out of
  FILE NAMES via :func:`forgeloop.fleet.inspect.profile_from_name`. That is a guess about a marketing
  string and it is labelled as one on the record it returns. It does not open the files, because the
  point of this path is to be fast enough to run while deciding whether to say hello.
* Nothing here measures anything, and nothing here should ever be the source of a number the user
  sees. Backends route; the tools measure.

PURE STDLIB at module scope, and nothing at module scope does I/O. Every provider, every fleet stage
that touches the world and every third-party SDK is imported inside the function that needs it, so
importing this module on a machine with no keys, no network and nothing installed costs only
:mod:`json`, :mod:`os`, :mod:`re`, :mod:`dataclasses`, :mod:`pathlib`, :mod:`typing` and this
package's own leaf modules. ``tests/test_fleet_imports.py`` enforces both halves of that.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from forgeloop.fleet.assistant import prompts as prompts_mod
from forgeloop.fleet.types import FleetError
from forgeloop.fleet.util import fmt_bytes

__all__ = [
    "ANTHROPIC_KEY_ENV",
    "ASSISTANT_BASE_URL_ENV",
    "ASSISTANT_MODEL_ENV",
    "LADDER",
    "MAX_ASSISTANT_PARAMS",
    "MISTRAL_KEY_ENV",
    "RUNG_ANTHROPIC",
    "RUNG_CONFIGURED",
    "RUNG_LOCAL",
    "RUNG_MISTRAL",
    "RUNG_SCRIPTED",
    "STOP_END_TURN",
    "STOP_MAX_TOKENS",
    "STOP_TOOL_USE",
    "AssistantBackend",
    "AssistantBackendError",
    "BackendDeps",
    "BackendDescription",
    "BackendReply",
    "LocalModelChoice",
    "LocalServerBackend",
    "ProviderBackend",
    "ScriptedBackend",
    "ToolCall",
    "Usage",
    "detect_wire",
    "discover_local_assistant_models",
    "find_local_assistant_model",
    "normalize_anthropic",
    "normalize_openai",
    "normalize_tools",
    "parse_text_tool_calls",
    "select_backend",
    "to_anthropic_messages",
    "to_anthropic_tools",
    "tool_name_of",
]


class AssistantBackendError(FleetError):
    """A backend could not be built or could not answer.

    Subclasses :class:`~forgeloop.fleet.types.FleetError` like everything else in the fleet, so a
    surface can catch one thing. Raised for an EXPLICIT choice that cannot be honoured (the user
    asked for a specific model key and it is not resolvable); never raised by the automatic ladder,
    which steps down instead."""


# =============================================================================================
# Environment variables and rung names
# =============================================================================================
#: The two hosted credentials the ladder looks for. Read, never written, never logged.
MISTRAL_KEY_ENV: str = "MISTRAL_API_KEY"
ANTHROPIC_KEY_ENV: str = "ANTHROPIC_API_KEY"

#: Point the assistant at an OpenAI-compatible server that is ALREADY running (``forgeloop fleet
#: serve`` in another terminal, an existing Ollama or LM Studio, a box on the network). Set it and
#: rung (d) connects instead of launching anything: no plan, no download, no process.
ASSISTANT_BASE_URL_ENV: str = "FORGELOOP_ASSISTANT_BASE_URL"

#: The model name to send to that server, and the override for the hosted rungs' default model.
ASSISTANT_MODEL_ENV: str = "FORGELOOP_ASSISTANT_MODEL"

RUNG_CONFIGURED: str = "configured"
RUNG_MISTRAL: str = "mistral"
RUNG_ANTHROPIC: str = "anthropic"
RUNG_LOCAL: str = "local"
RUNG_SCRIPTED: str = "scripted"

#: The ladder, in order, as ``(rung, one-line cost to the user)``. Exported so a surface can print
#: "here is how the assistant decides what to use" without duplicating the order — a second copy of
#: an ordered list is a second copy that goes stale.
LADDER: Tuple[Tuple[str, str], ...] = (
    (RUNG_CONFIGURED,
     "a model you already configured in ForgeLoop; it costs whatever that model costs you"),
    (RUNG_MISTRAL,
     f"Mistral's hosted API using the key in {MISTRAL_KEY_ENV}; free on Mistral's free tier"),
    (RUNG_ANTHROPIC,
     f"Anthropic's API using the key in {ANTHROPIC_KEY_ENV}; billed to your account per message"),
    (RUNG_LOCAL,
     "a small model already on this disk, served locally; free, private, uses the graphics card"),
    (RUNG_SCRIPTED,
     "no model at all: fixed questions in a fixed order; free, works offline, always available"),
)

#: The largest model rung (d) will pick up automatically, in parameters. A model bigger than this is
#: a model the user probably wants for real work, and commandeering it to run a setup wizard would
#: take their graphics card for the wrong job. A PRIOR chosen to cover the catalogue's ``tiny`` and
#: ``small`` tiers (0.5B through ~4B); it is not derived from any measurement of assistant quality.
MAX_ASSISTANT_PARAMS: int = 5_000_000_000

#: Fallback ceiling when a file name yields no parameter count: 3.5 GiB of weights is roughly a 4-6B
#: model at four bits. Also a prior, also not measured, and only consulted when the name told us
#: nothing.
_MAX_ASSISTANT_FILE_BYTES: int = int(3.5 * (1024 ** 3))

#: Cap on how many candidate files the disk scan will look at. Directory walks on a drive full of
#: weights should not turn a greeting into a five-second pause; the scan is sorted before the cap is
#: applied so the truncation is deterministic rather than filesystem-order-dependent.
_MAX_SCANNED_FILES: int = 400


# =============================================================================================
# The normalized reply shape
# =============================================================================================
#: Canonical stop reasons. Every wire's vocabulary maps onto these three (or the empty string for
#: "the wire did not say"), so a conversation loop can branch on one set of constants.
STOP_END_TURN: str = "end_turn"
STOP_TOOL_USE: str = "tool_use"
STOP_MAX_TOKENS: str = "max_tokens"

_OPENAI_STOP = {
    "stop": STOP_END_TURN,
    "eos": STOP_END_TURN,
    "tool_calls": STOP_TOOL_USE,
    "function_call": STOP_TOOL_USE,
    "length": STOP_MAX_TOKENS,
    "max_tokens": STOP_MAX_TOKENS,
    "model_length": STOP_MAX_TOKENS,
}
_ANTHROPIC_STOP = {
    "end_turn": STOP_END_TURN,
    "stop_sequence": STOP_END_TURN,
    "tool_use": STOP_TOOL_USE,
    "max_tokens": STOP_MAX_TOKENS,
}


@dataclass(frozen=True)
class Usage:
    """Token counts, when the wire reported them. Zeros mean "not reported", not "zero tokens"."""

    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class ToolCall:
    """One request from the model to run one tool, with its arguments already parsed.

    ``arguments`` is always a dict. The OpenAI dialect ships them as a JSON *string* and the
    Anthropic dialect as a real object; both land here as a dict so no caller ever writes
    ``json.loads`` on a model's output — which matters because a small model's JSON is the single
    most common thing to be malformed, and one parser with one error path is far better than three.

    ``parse_error`` is non-empty exactly when the arguments could not be parsed. It is a COMPARED
    field: a call whose arguments failed to parse is genuinely not the same call as one whose
    arguments parsed, and a normalizer that quietly turned garbage into ``{}`` would hide that.
    ``raw_arguments`` keeps the original text for an error message and is NOT compared, because it is
    a wire artefact — Anthropic never had a string in the first place.

    ``id`` is not compared either, for the same reason and with a sharper consequence. It is a
    correlation token minted by whoever produced the turn — ``call_abc123`` from one vendor,
    ``toolu_01...`` from another, ``scripted_scan`` from the wizard — and it says nothing about what
    the model asked for. Two turns that request the same tool with the same arguments ARE the same
    turn, and equality that said otherwise would make "every wire normalizes to the same object" a
    claim no test could check without first rewriting the ids, which is a test arranging its own
    result. The id still travels on the object, is still required to be non-empty, and is still what
    the follow-up tool-result message points at."""

    id: str = field(default="", compare=False)
    name: str = ""
    arguments: Dict[str, Any] = field(default_factory=dict)
    parse_error: str = ""
    raw_arguments: str = field(default="", compare=False, repr=False)

    def ok(self) -> bool:
        """True when this call has a name and arguments that parsed."""
        return bool(self.name) and not self.parse_error


@dataclass
class BackendReply:
    """One turn from whichever brain is driving — text, tool calls, or both.

    Text and tool calls are not exclusive. Every wire here can return a sentence AND a tool request
    in the same turn ("Let me look at your machine." + a call), and the assistant's prompt asks for
    exactly that shape, so flattening one into the other would throw away the narration the user is
    supposed to read.

    **Which fields are compared, and why it matters.** ``text``, ``tool_calls`` and ``stop_reason``
    are the semantic content of a turn and take part in equality. ``model``, ``usage`` and ``raw``
    do not. That asymmetry is the thing that makes "the same conversation over three different
    vendors produces the same object" a statement you can assert on — and
    ``tests/test_fleet_assistant_backends.py`` does assert it, from canned payloads in all three
    dialects. If ``model`` were compared, that test could only ever check field-by-field, and the
    normalizers would be free to drift in some field nobody happened to list.

    ``notes`` is also uncompared: it holds ForgeLoop's own remarks about the turn (a malformed tool
    call, an empty response), which are diagnostics about the wire rather than content of the turn.
    """

    text: str = ""
    tool_calls: Tuple[ToolCall, ...] = ()
    stop_reason: str = ""
    model: str = field(default="", compare=False)
    usage: Usage = field(default_factory=Usage, compare=False)
    notes: Tuple[str, ...] = field(default=(), compare=False)
    raw: Any = field(default=None, compare=False, repr=False)

    @property
    def wants_tool(self) -> bool:
        """True when the model asked for at least one tool to run."""
        return bool(self.tool_calls)

    @property
    def is_empty(self) -> bool:
        """True when the turn carried neither text nor a tool call — a dead turn.

        Worth a named property because it is the failure a small model produces most often, and the
        conversation loop's correct response (re-prompt once, then fall back) is different from its
        response to an exception."""
        return not self.text.strip() and not self.tool_calls

    def first_call(self) -> Optional[ToolCall]:
        """The one tool call the assistant is supposed to make per turn, or ``None``."""
        return self.tool_calls[0] if self.tool_calls else None


# =============================================================================================
# Tolerant accessors — the same normalizer must work on a dict and on an SDK object
# =============================================================================================
def _get(obj: Any, key: str, default: Any = None) -> Any:
    """``obj[key]`` for mappings, ``obj.key`` for objects, ``default`` for neither.

    The normalizers below are tested against canned JSON dicts (hermetic, no SDK installed) and run
    in production against SDK response objects (``anthropic.types.Message``, ``requests``' parsed
    JSON, a pydantic model). One accessor means the tested code path and the shipped code path are
    the same code path, which is the only way the canned-payload tests are worth anything."""
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _text_of(content: Any) -> str:
    """Flatten a message ``content`` to plain text, whatever shape it arrived in.

    Handles: a plain string; ``None`` (which is what the OpenAI dialect sends alongside tool calls);
    a list of ``{"type": "text", "text": ...}`` blocks (Anthropic, and some OpenAI-compatible servers
    for multimodal turns); and a single block object. Anything else is stringified rather than
    dropped, because losing a model's words to an unexpected container is worse than showing an odd
    line."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, Mapping):
        return str(content.get("text") or "")
    if isinstance(content, (list, tuple)):
        parts: List[str] = []
        for block in content:
            kind = _get(block, "type", "text")
            if kind in ("text", "input_text", "output_text"):
                parts.append(str(_get(block, "text", "") or ""))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    got = _get(content, "text", None)
    return str(got) if got is not None else str(content)


def _parse_arguments(raw: Any) -> Tuple[Dict[str, Any], str, str]:
    """``(arguments, parse_error, raw_text)`` from whatever a wire put in the arguments slot.

    Three real shapes arrive here: a JSON string (the OpenAI dialect's contract), a dict (the
    Anthropic dialect, and llama.cpp's server when it decodes the grammar itself), and an empty
    string or ``None`` for a no-argument call.

    A JSON string that does not parse is NOT coerced into ``{}``. It becomes ``({}, "<why>", raw)``,
    so the conversation loop can hand the model back its own error and let it retry, which is a far
    better outcome than running a tool with silently-dropped arguments. A JSON string that parses to
    something other than an object is the same kind of failure and is treated the same way."""
    if raw is None or raw == "":
        return {}, "", ""
    if isinstance(raw, Mapping):
        return dict(raw), "", ""
    text = raw if isinstance(raw, str) else str(raw)
    try:
        parsed = json.loads(text)
    except (ValueError, TypeError) as exc:
        return {}, f"arguments were not valid JSON: {exc}", text
    if not isinstance(parsed, Mapping):
        return {}, (f"arguments must be a JSON object, got "
                    f"{type(parsed).__name__}"), text
    return dict(parsed), "", text


# =============================================================================================
# Normalizers — one per wire format
# =============================================================================================
def normalize_openai(payload: Any) -> BackendReply:
    """An OpenAI-dialect chat-completions response -> :class:`BackendReply`.

    Covers Mistral's hosted API, a llama.cpp server's ``/v1`` surface, vLLM, Ollama's compatibility
    endpoint and OpenAI itself — one function, because the shape is the same and a per-vendor
    normalizer is a per-vendor bug.

    Deliberately forgiving about the places servers differ in practice: ``content`` may be ``null``
    when there are tool calls, may be a list of blocks, and may be missing entirely; ``tool_calls``
    entries may carry the function under ``function`` or flat; ``arguments`` may be a JSON string or
    an already-decoded object; ``id`` may be absent (llama.cpp has shipped builds that omit it),
    in which case a deterministic ``call_<n>`` is synthesized so the follow-up ``tool`` message has
    something to point at.

    Deliberately strict about one thing: a response with no ``choices`` raises
    :class:`AssistantBackendError`. That is a broken server, not an empty answer, and pretending it
    was an empty answer would send the conversation loop into a retry of something that will never
    work."""
    choices = _get(payload, "choices") or []
    if not choices:
        seen = sorted(payload) if isinstance(payload, Mapping) else type(payload).__name__
        raise AssistantBackendError(
            "the model server returned no choices; that is a malformed response, not an empty "
            f"answer (what came back instead: {seen})"
        )
    choice = choices[0]
    message = _get(choice, "message") or {}

    text = _text_of(_get(message, "content"))
    notes: List[str] = []
    calls: List[ToolCall] = []
    for i, raw_call in enumerate(_get(message, "tool_calls") or []):
        fn = _get(raw_call, "function") or raw_call
        name = str(_get(fn, "name", "") or "")
        args, err, raw_args = _parse_arguments(_get(fn, "arguments"))
        call_id = str(_get(raw_call, "id", "") or "") or f"call_{i + 1}"
        if err:
            notes.append(f"tool call {name or '?'}: {err}")
        calls.append(ToolCall(id=call_id, name=name, arguments=args,
                              parse_error=err, raw_arguments=raw_args))

    finish = str(_get(choice, "finish_reason", "") or "").strip().lower()
    stop = _OPENAI_STOP.get(finish, STOP_TOOL_USE if calls else (STOP_END_TURN if finish else ""))

    usage_raw = _get(payload, "usage") or {}
    usage = Usage(
        input_tokens=int(_get(usage_raw, "prompt_tokens", 0) or 0),
        output_tokens=int(_get(usage_raw, "completion_tokens", 0) or 0),
    )
    return BackendReply(
        text=text.strip(),
        tool_calls=tuple(calls),
        stop_reason=stop,
        model=str(_get(payload, "model", "") or ""),
        usage=usage,
        notes=tuple(notes),
        raw=payload,
    )


def normalize_anthropic(payload: Any) -> BackendReply:
    """An Anthropic messages response -> :class:`BackendReply`.

    The Anthropic wire is block-structured rather than field-structured: ``content`` is a list where
    a ``text`` block and a ``tool_use`` block sit side by side, and ``tool_use.input`` is already a
    decoded object. Text blocks are concatenated in order (a model may emit several around a tool
    call) and ``tool_use`` blocks become :class:`ToolCall` in the order they appeared, so the
    resulting object is indistinguishable from the one the OpenAI normalizer builds for the same
    logical turn.

    Works on both a plain dict (what the tests feed it) and an SDK ``Message`` object (what
    production feeds it) — see :func:`_get`."""
    blocks = _get(payload, "content") or []
    if isinstance(blocks, (str, Mapping)):
        blocks = [blocks]

    text_parts: List[str] = []
    calls: List[ToolCall] = []
    notes: List[str] = []
    for i, block in enumerate(blocks):
        if isinstance(block, str):
            text_parts.append(block)
            continue
        kind = str(_get(block, "type", "") or "")
        if kind == "text":
            text_parts.append(str(_get(block, "text", "") or ""))
        elif kind == "tool_use":
            name = str(_get(block, "name", "") or "")
            args, err, raw_args = _parse_arguments(_get(block, "input"))
            call_id = str(_get(block, "id", "") or "") or f"call_{len(calls) + 1}"
            if err:
                notes.append(f"tool call {name or '?'}: {err}")
            calls.append(ToolCall(id=call_id, name=name, arguments=args,
                                  parse_error=err, raw_arguments=raw_args))
        elif kind == "thinking":
            # Extended-thinking blocks are the model's scratch space, not its message. Dropping them
            # is correct: showing a user reasoning they did not ask for is noise, and feeding it back
            # as assistant text would corrupt the transcript.
            continue

    raw_stop = str(_get(payload, "stop_reason", "") or "").strip().lower()
    stop = _ANTHROPIC_STOP.get(raw_stop, STOP_TOOL_USE if calls else (STOP_END_TURN if raw_stop else ""))

    usage_raw = _get(payload, "usage") or {}
    usage = Usage(
        input_tokens=int(_get(usage_raw, "input_tokens", 0) or 0),
        output_tokens=int(_get(usage_raw, "output_tokens", 0) or 0),
    )
    return BackendReply(
        text="".join(text_parts).strip(),
        tool_calls=tuple(calls),
        stop_reason=stop,
        model=str(_get(payload, "model", "") or ""),
        usage=usage,
        notes=tuple(notes),
        raw=payload,
    )


#: A text-protocol tool call: the prefix, a name, then the rest of the line as JSON. Anchored to the
#: start of a line so a mention of the word inside a sentence cannot trigger it.
_TEXT_CALL_RE = re.compile(
    r"^[ \t>*-]*" + re.escape(prompts_mod.TEXT_TOOL_CALL_PREFIX.strip()) + r"[ \t]+"
    r"([A-Za-z_][A-Za-z0-9_.-]*)[ \t]*(.*)$",
    re.MULTILINE,
)

#: The other shape small models produce unprompted: a bare JSON object naming a tool. Accepted as a
#: fallback because rejecting it would fail a call the model plainly meant to make.
_TEXT_JSON_KEYS: Tuple[str, ...] = ("tool", "tool_name", "name", "function")


def parse_text_tool_calls(text: str) -> Tuple[str, List[ToolCall], List[str]]:
    """Read the text tool-call protocol out of a model's plain prose.

    Returns ``(remaining_text, calls, notes)``. Needed for the third of the wire situations: a
    provider ForgeLoop can only reach through
    :meth:`~forgeloop.providers.base.LLMProvider.complete`, and any small local model whose server
    build has no native tool-call support. The protocol is defined in
    :data:`forgeloop.fleet.assistant.prompts.TEXT_TOOL_CALL_PREFIX` and demonstrated by the few-shot
    examples, so instruction and example agree by construction.

    Two shapes are accepted, in priority order: the documented ``CALL <name> {json}`` line, and a
    bare JSON object with a ``tool``/``name`` key (which small models emit unprompted often enough
    that refusing it would be pedantry at the user's expense). Fenced code blocks are unwrapped
    first, because a model told to output one line will still occasionally wrap it in backticks.

    The matched line is REMOVED from the returned text. Leaving it in would print protocol noise to
    a user who is supposed to be having a conversation."""
    body = str(text or "")
    notes: List[str] = []

    # Unwrap fenced blocks: keep their contents, drop the fence markers.
    body = re.sub(r"^[ \t]*```[A-Za-z0-9_-]*[ \t]*$", "", body, flags=re.MULTILINE)

    calls: List[ToolCall] = []
    consumed: List[Tuple[int, int]] = []
    for match in _TEXT_CALL_RE.finditer(body):
        name = match.group(1)
        args, err, raw_args = _parse_arguments((match.group(2) or "").strip() or None)
        if err:
            notes.append(f"tool call {name}: {err}")
        calls.append(ToolCall(id=f"call_{len(calls) + 1}", name=name, arguments=args,
                              parse_error=err, raw_arguments=raw_args))
        consumed.append(match.span())

    if not calls:
        stripped = body.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            parsed, err, _raw = _parse_arguments(stripped)
            if not err:
                for key in _TEXT_JSON_KEYS:
                    name = parsed.get(key)
                    if isinstance(name, str) and name.strip():
                        raw_args = parsed.get("arguments", parsed.get("input", {}))
                        args, arg_err, arg_raw = _parse_arguments(raw_args)
                        if arg_err:
                            notes.append(f"tool call {name}: {arg_err}")
                        calls.append(ToolCall(id="call_1", name=name.strip(), arguments=args,
                                              parse_error=arg_err, raw_arguments=arg_raw))
                        consumed.append((0, len(body)))
                        break

    for start, end in reversed(consumed):
        body = body[:start] + body[end:]

    cleaned = "\n".join(line.rstrip() for line in body.splitlines() if line.strip())
    if cleaned.strip() == prompts_mod.TEXT_TOOL_DONE:
        cleaned = ""
    return cleaned.strip(), calls, notes


# =============================================================================================
# Tool schemas — accept either dialect, emit either dialect
# =============================================================================================
def tool_name_of(tool: Any) -> str:
    """The name of a tool schema in either dialect, or ``""``.

    OpenAI nests it under ``function``; Anthropic puts it at the top level. ForgeLoop's own tool
    registry may hand over either (it renders both), so every consumer here goes through this."""
    if isinstance(tool, str):
        return tool
    fn = _get(tool, "function")
    if fn is not None:
        got = _get(fn, "name")
        if got:
            return str(got)
    got = _get(tool, "name")
    return str(got) if got else ""


def normalize_tools(tools: Optional[Sequence[Any]]) -> List[Dict[str, Any]]:
    """Any tool-schema list -> the canonical OpenAI function shape, order preserved.

    Accepts the OpenAI shape (``{"type": "function", "function": {...}}``), the Anthropic shape
    (``{"name", "description", "input_schema"}``), and a bare name string (which becomes a
    zero-argument tool — useful for the scripted backend and for tests). Unnamed entries are dropped
    rather than passed on, because a nameless tool cannot be called and would only produce a
    confusing error one layer deeper."""
    out: List[Dict[str, Any]] = []
    for tool in tools or []:
        name = tool_name_of(tool)
        if not name:
            continue
        if isinstance(tool, str):
            out.append({"type": "function",
                        "function": {"name": name, "description": "",
                                     "parameters": {"type": "object", "properties": {}}}})
            continue
        fn = _get(tool, "function")
        if fn is not None:
            params = _get(fn, "parameters") or {"type": "object", "properties": {}}
            desc = str(_get(fn, "description", "") or "")
        else:
            params = _get(tool, "input_schema") or _get(tool, "parameters") or {
                "type": "object", "properties": {}}
            desc = str(_get(tool, "description", "") or "")
        out.append({"type": "function",
                    "function": {"name": name, "description": desc,
                                 "parameters": dict(params) if isinstance(params, Mapping) else params}})
    return out


def to_anthropic_tools(tools: Optional[Sequence[Any]]) -> List[Dict[str, Any]]:
    """Canonical tool schemas -> the Anthropic ``{"name", "description", "input_schema"}`` shape."""
    return [
        {"name": t["function"]["name"],
         "description": t["function"].get("description", ""),
         "input_schema": t["function"].get("parameters") or {"type": "object", "properties": {}}}
        for t in normalize_tools(tools)
    ]


def to_anthropic_messages(messages: Sequence[Mapping[str, Any]]) -> Tuple[str, List[Dict[str, Any]]]:
    """Canonical messages -> ``(system_text, anthropic_messages)``.

    Three structural differences are handled here and nowhere else:

    1. **System is a parameter, not a message.** Every ``role: "system"`` message is pulled out and
       joined; Anthropic takes it as the ``system=`` argument.
    2. **Tool results are user turns.** The canonical ``role: "tool"`` message becomes a ``user``
       turn containing a ``tool_result`` block pointing back at the ``tool_use`` id.
    3. **Roles must alternate.** Consecutive same-role turns are merged, which happens naturally as
       soon as two tools run in a row (two ``tool`` messages become two user turns). The API rejects
       consecutive same-role messages, so merging is not tidiness — it is the difference between a
       working call and a 400."""
    system_parts: List[str] = []
    out: List[Dict[str, Any]] = []

    for msg in messages or []:
        role = str(_get(msg, "role", "") or "")
        if role == "system":
            text = _text_of(_get(msg, "content"))
            if text.strip():
                system_parts.append(text.strip())
            continue

        if role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": str(_get(msg, "tool_call_id", "") or _get(msg, "id", "") or ""),
                "content": _text_of(_get(msg, "content")),
            }
            _append_anthropic(out, "user", [block])
            continue

        if role == "assistant":
            blocks: List[Dict[str, Any]] = []
            text = _text_of(_get(msg, "content"))
            if text.strip():
                blocks.append({"type": "text", "text": text})
            for i, call in enumerate(_get(msg, "tool_calls") or []):
                fn = _get(call, "function") or call
                args, _err, _raw = _parse_arguments(_get(fn, "arguments"))
                blocks.append({
                    "type": "tool_use",
                    "id": str(_get(call, "id", "") or f"call_{i + 1}"),
                    "name": str(_get(fn, "name", "") or ""),
                    "input": args,
                })
            if blocks:
                _append_anthropic(out, "assistant", blocks)
            continue

        text = _text_of(_get(msg, "content"))
        if text.strip():
            _append_anthropic(out, "user", [{"type": "text", "text": text}])

    return "\n\n".join(system_parts), out


def _append_anthropic(out: List[Dict[str, Any]], role: str, blocks: List[Dict[str, Any]]) -> None:
    """Append blocks, merging into the previous turn when the role repeats (see (3) above)."""
    if out and out[-1]["role"] == role:
        out[-1]["content"].extend(blocks)
        return
    out.append({"role": role, "content": list(blocks)})


def _render_transcript(messages: Sequence[Mapping[str, Any]]) -> str:
    """Canonical messages -> one plain-text transcript, for a provider with no chat surface.

    The last resort, used by :class:`ProviderBackend` when the only thing a provider exposes is
    ``complete(system, user)``. Lossy by nature: role structure becomes labels. Tool calls render in
    the same ``CALL <name> {json}`` form the model is being asked to emit, so the transcript it reads
    and the output it is asked to produce use one vocabulary."""
    lines: List[str] = []
    for msg in messages or []:
        role = str(_get(msg, "role", "") or "")
        if role == "system":
            continue
        text = _text_of(_get(msg, "content")).strip()
        calls = _get(msg, "tool_calls") or []
        if role == "assistant":
            if text:
                lines.append(f"Assistant: {text}")
            for call in calls:
                fn = _get(call, "function") or call
                args = _get(fn, "arguments")
                rendered = args if isinstance(args, str) else json.dumps(args or {}, sort_keys=True)
                lines.append(f"Assistant: {prompts_mod.TEXT_TOOL_CALL_PREFIX}"
                             f"{_get(fn, 'name', '')} {rendered}")
        elif role == "tool":
            name = str(_get(msg, "name", "") or "tool")
            lines.append(f"Tool result ({name}): {text}")
        elif text:
            lines.append(f"User: {text}")
    lines.append("Assistant:")
    return "\n".join(lines)


# =============================================================================================
# What the user is told about the brain that is driving
# =============================================================================================
@dataclass(frozen=True)
class BackendDescription:
    """What to tell the user about which brain is driving and what it costs them.

    A record rather than a string because two audiences need it in two shapes: a person reads
    :meth:`format`, and ``--json`` (and the test suite) needs the fields. ``cost`` is written in the
    second person and in concrete terms — "billed to your account per message", not "paid tier" —
    because the whole point is that somebody who does not know what an API is can tell whether this
    is going to charge them."""

    rung: str
    label: str
    model: str = ""
    cost: str = ""
    privacy: str = ""
    credential_env: str = ""
    prompt_style: str = "full"
    network: bool = False
    notes: Tuple[str, ...] = ()

    def format(self) -> str:
        """The paragraph a surface prints when the conversation starts."""
        head = f"{self.label}" + (f" ({self.model})" if self.model else "")
        lines = [head]
        if self.cost:
            lines.append(f"  Cost: {self.cost}")
        if self.privacy:
            lines.append(f"  Privacy: {self.privacy}")
        for note in self.notes:
            lines.append(f"  Note: {note}")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        """A JSON-safe view, for ``--json`` surfaces and for logging which rung was taken."""
        return {
            "rung": self.rung,
            "label": self.label,
            "model": self.model,
            "cost": self.cost,
            "privacy": self.privacy,
            "credential_env": self.credential_env,
            "prompt_style": self.prompt_style,
            "network": self.network,
            "notes": list(self.notes),
        }

    def __str__(self) -> str:  # pragma: no cover - delegation
        return self.format()


# =============================================================================================
# The backend interface
# =============================================================================================
class AssistantBackend:
    """One method the conversation loop calls, one method the surface prints.

    Subclasses implement :meth:`respond`. Everything else — prompt selection, the system-message
    guarantee, the description — is provided here so that a new rung cannot accidentally ship
    without them.

    **The system-message guarantee.** :meth:`respond` implementations call :meth:`prepare` first,
    which prepends this backend's system prompt when the caller did not supply one. Prompt CHOICE
    belongs to the backend (a 1B local model needs the short, blunt prompt; a frontier model needs
    the full one) and the conversation loop must not have to know which — but a caller who does know
    better keeps the right to override, so an existing ``system`` message always wins."""

    #: Which rung of the ladder this is; one of the ``RUNG_*`` constants.
    rung: str = ""
    #: ``"full"`` or ``"short"`` — which variant in :mod:`forgeloop.fleet.assistant.prompts`.
    prompt_style: str = "full"
    #: Can this backend's transport carry a real tool call? False only for the text-protocol wire.
    #: It selects between the two small-model prompts, and getting it wrong loses tool calls — see
    #: :data:`forgeloop.fleet.assistant.prompts.SYSTEM_PROMPT_SHORT_NATIVE`.
    native_tools: bool = True
    #: The model identifier to show the user. Empty for the scripted backend, which has none.
    model: str = ""

    def respond(self, messages: Sequence[Mapping[str, Any]],
                tools: Optional[Sequence[Any]] = None) -> BackendReply:
        """One turn. Never returns ``None``; raises :class:`AssistantBackendError` on a broken wire."""
        raise NotImplementedError

    def describe(self) -> BackendDescription:
        """What the user should be told about this backend and what it costs."""
        raise NotImplementedError

    # -- shared helpers ------------------------------------------------------------------------
    def system_prompt(self, tools: Optional[Sequence[Any]] = None) -> str:
        """This backend's system prompt, with the live tool list spliced in.

        The tool names come from the tools actually offered for THIS turn rather than from a
        registry, so a surface that switches tools off mid-conversation gets a prompt that agrees
        with reality."""
        canonical = normalize_tools(tools)
        names = [t["function"]["name"] for t in canonical]
        descriptions = {t["function"]["name"]: t["function"].get("description", "")
                        for t in canonical}
        return prompts_mod.system_prompt(
            self.prompt_style,
            tool_names=names,
            tool_descriptions=descriptions,
            example_names=_example_role_names(canonical),
            native_tools=self.native_tools,
        )

    def prepare(self, messages: Sequence[Mapping[str, Any]],
                tools: Optional[Sequence[Any]] = None) -> List[Dict[str, Any]]:
        """The message list with a system message guaranteed, and the few-shot turns spliced in.

        The examples are inserted as REAL conversation turns wherever the transport can carry them,
        because a model imitates a transcript far more reliably than a description of one and a
        tool-call example can only be expressed structurally in the wire's own shape. How MANY turns
        follows the prompt style: the full variant gets the whole worked conversation, the short one
        gets the two turns that carry the safety floor, because a small model's context is short and
        a long fake conversation in front of the real one crowds out the rules it should be obeying.

        The text-protocol wire gets no spliced turns at all — it has no structural way to represent
        a tool call — and :func:`forgeloop.fleet.assistant.prompts.system_prompt` puts a rendered
        transcript inside the system prompt for it instead."""
        given = list(messages or [])
        if any(str(_get(m, "role", "")) == "system" for m in given):
            return given
        head: List[Dict[str, Any]] = [{"role": "system", "content": self.system_prompt(tools)}]
        if self.native_tools:
            head.extend(prompts_mod.few_shot_examples(
                self.prompt_style, names=_example_role_names(normalize_tools(tools))))
        return head + given


def _example_role_names(canonical_tools: Sequence[Mapping[str, Any]]) -> Dict[str, str]:
    """Map the few-shot examples' tool ROLES onto the tool names actually on offer.

    The examples in :mod:`forgeloop.fleet.assistant.prompts` refer to roles (``scan``, ``recommend``,
    ``serve``) because that module must not hard-code names owned by
    :mod:`forgeloop.fleet.assistant.tools`. This is the join. A role with no match is left out and
    the example falls back to its documented placeholder — which is better than pointing the model at
    a real-looking name that does not exist."""
    offered = [str(t["function"]["name"]) for t in canonical_tools]
    out: Dict[str, str] = {}
    for role in ("scan", "search", "recommend", "plan", "serve"):
        match = _match_tool_name(offered, role)
        if match:
            out[role] = match
    return out


#: Role -> (exact names in preference order, substring keywords). The scripted wizard and the
#: few-shot mapper both need "which of the offered tools is the hardware scan", and neither may
#: import :mod:`forgeloop.fleet.assistant.tools` to find out: that module owns the names, this one
#: owns the conversation, and a hard import would make renaming a tool a cross-module breakage.
#: Exact matches are tried first; keywords are the fallback and are matched against the offered
#: names in the order the surface offered them, so the result is deterministic.
_TOOL_ROLES: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]] = {
    "scan": (("scan_machine", "scan_hardware", "fleet_scan", "scan", "hardware",
              "describe_machine", "machine_info", "system_info"),
             ("scan", "hardware", "machine")),
    "search": (("search_models", "search", "find_models", "find_model"), ("search", "find")),
    "inspect": (("inspect_model", "model_info", "inspect"), ("inspect",)),
    "recommend": (("recommend_models", "recommend", "suggest_models", "suggest"),
                  ("recommend", "suggest", "shortlist")),
    "plan": (("plan_model", "plan", "make_plan", "check_fit"), ("plan",)),
    "runtime_check": (("check_runtime", "runtime_status", "runtime_check"),
                      ("check_runtime", "runtime_status")),
    "runtime_install": (("install_runtime", "ensure_runtime", "runtime_install", "setup_runtime"),
                        ("install_runtime", "install")),
    "download": (("download_model", "download", "fetch_model"), ("download", "fetch")),
    "serve": (("start_model", "start_server", "serve_model", "serve", "start", "launch",
               "run_model"), ("start", "serve", "launch")),
    "stop": (("stop_model", "stop_server", "stop"), ("stop",)),
    "status": (("session_status", "server_status", "status"), ("status",)),
    "config": (("write_config", "save_config", "render_fleet_config", "write_fleet_config"),
               ("config",)),
}


def _match_tool_name(offered: Sequence[str], role: str) -> str:
    """The offered tool name that plays ``role``, or ``""``.

    Exact aliases are tried in their listed order first; then each keyword in its listed order is
    matched as a substring against the offered names in the order the surface offered them. Both
    loops are ordered rather than "first hit wins over the whole set", because ``install`` and
    ``check_runtime`` both appear in a registry that has ``check_runtime`` AND ``install_runtime``,
    and a role that grabbed whichever came first alphabetically would call the wrong one."""
    aliases, keywords = _TOOL_ROLES.get(role, ((), ()))
    lowered = {n.lower(): n for n in offered}
    for alias in aliases:
        if alias in lowered:
            return lowered[alias]
    for keyword in keywords:
        for name in offered:
            if keyword in name.lower():
                return name
    return ""


# =============================================================================================
# Rungs (a)-(d): a backend over an LLMProvider
# =============================================================================================
class ProviderBackend(AssistantBackend):
    """A backend over any :class:`~forgeloop.providers.base.LLMProvider`, on the best wire it has.

    Three wires, chosen once at construction and never re-decided mid-conversation:

    * ``"openai"`` — the provider exposes an OpenAI-compatible chat transport
      (:class:`~forgeloop.providers.openai_compatible.OpenAICompatibleProvider` and its Mistral
      subclass). ForgeLoop sends a full ``messages`` array with ``tools`` and reads ``tool_calls``
      back. This is the good path.
    * ``"anthropic"`` — the provider holds an Anthropic SDK client. Messages are translated by
      :func:`to_anthropic_messages`, tools by :func:`to_anthropic_tools`.
    * ``"text"`` — the provider offers nothing but ``complete(system, user)``. The conversation is
      flattened into a transcript and tool calls travel as the text protocol in
      :mod:`forgeloop.fleet.assistant.prompts`. Lossy, and the reason the short prompt exists.

    **On reaching past ``complete()``.** The OpenAI path calls the provider's own ``post_chat`` when
    it has one and its ``_post`` transport otherwise. That is a deliberate reach into a
    single-underscore method, and the alternative was worse: ``complete()`` collapses a whole
    conversation into one system string and one user string and has no way to express a tool schema
    or return a tool call, so honouring its signature would have meant writing a second HTTP client
    inside the fleet. Reusing the transport keeps ONE implementation of the ``requests``/``urllib``
    fallback, ONE retry policy and ONE set of headers. ``post_chat`` exists on
    :class:`~forgeloop.providers.mistral.MistralProvider` precisely so that this reach is a public
    call on the path where a credential is involved."""

    def __init__(
        self,
        provider: Any,
        *,
        rung: str,
        description: BackendDescription,
        wire: str = "",
        max_tokens: int = 2048,
    ):
        self.provider = provider
        self.rung = rung
        self._description = description
        self.prompt_style = description.prompt_style
        self.model = description.model or str(getattr(provider, "model", "") or "")
        self.max_tokens = int(max_tokens)
        self.wire = wire or detect_wire(provider)
        self.native_tools = self.wire != "text"

    def describe(self) -> BackendDescription:
        return self._description

    def respond(self, messages: Sequence[Mapping[str, Any]],
                tools: Optional[Sequence[Any]] = None) -> BackendReply:
        prepared = self.prepare(messages, tools)
        canonical_tools = normalize_tools(tools)
        if self.wire == "anthropic":
            return self._respond_anthropic(prepared, canonical_tools)
        if self.wire == "openai":
            return self._respond_openai(prepared, canonical_tools)
        return self._respond_text(prepared, canonical_tools)

    # -- wires ---------------------------------------------------------------------------------
    def _respond_openai(self, messages: List[Dict[str, Any]],
                        tools: List[Dict[str, Any]]) -> BackendReply:
        payload: Dict[str, Any] = {
            "messages": [dict(m) for m in messages],
            "max_tokens": self.max_tokens,
        }
        # An empty `tools: []` is not the same as no `tools` key: several OpenAI-compatible servers
        # reject the empty list outright, and none of them need it.
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        post = getattr(self.provider, "post_chat", None)
        if callable(post):
            data = post(payload)
        else:
            from forgeloop.providers.retry import with_retries

            body = dict(payload)
            body.setdefault("model", getattr(self.provider, "model", ""))
            body.setdefault("temperature", getattr(self.provider, "temperature", 0.0))
            data = with_retries(lambda: self.provider._post(body))
        return _recover_text_call(normalize_openai(data), tools)

    def _respond_anthropic(self, messages: List[Dict[str, Any]],
                           tools: List[Dict[str, Any]]) -> BackendReply:
        from forgeloop.providers.retry import with_retries

        client = getattr(self.provider, "_client", None)
        if client is None:
            raise AssistantBackendError(
                "the Anthropic provider has no client; ForgeLoop cannot use it for the assistant"
            )
        system, converted = to_anthropic_messages(messages)
        kwargs: Dict[str, Any] = {
            "model": self.model or getattr(self.provider, "model", ""),
            "max_tokens": self.max_tokens,
            "messages": converted,
        }
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = to_anthropic_tools(tools)
        resp = with_retries(lambda: client.messages.create(**kwargs))
        return _recover_text_call(normalize_anthropic(resp), tools)

    def _respond_text(self, messages: List[Dict[str, Any]],
                      tools: List[Dict[str, Any]]) -> BackendReply:
        system = ""
        for msg in messages:
            if str(_get(msg, "role", "")) == "system":
                system = _text_of(_get(msg, "content"))
                break
        transcript = _render_transcript(messages)
        resp = self.provider.complete(system, transcript)
        text, calls, notes = parse_text_tool_calls(getattr(resp, "text", "") or "")

        known = {t["function"]["name"] for t in tools}
        if known:
            for call in calls:
                if call.name not in known and not call.parse_error:
                    # A named tool that does not exist is the text protocol's characteristic
                    # failure. Recorded rather than dropped, so the loop can hand the model the
                    # real list back instead of silently doing nothing.
                    call.parse_error = (f"there is no tool called {call.name!r}; "
                                        f"available: {', '.join(sorted(known))}")
                    notes.append(call.parse_error)

        return BackendReply(
            text=text,
            tool_calls=tuple(calls),
            stop_reason=STOP_TOOL_USE if calls else STOP_END_TURN,
            model=str(getattr(resp, "model", "") or self.model),
            usage=Usage(input_tokens=int(getattr(resp, "input_tokens", 0) or 0),
                        output_tokens=int(getattr(resp, "output_tokens", 0) or 0)),
            notes=tuple(notes),
            raw=resp,
        )


def _recover_text_call(reply: BackendReply, tools: Sequence[Mapping[str, Any]]) -> BackendReply:
    """Rescue a tool call a model wrote as PROSE on a transport that had a real tool channel.

    Small models do this constantly. A 1B instruct model served by llama.cpp is sent a ``tools``
    schema, ignores it, and answers ``CALL scan_machine {}`` as ordinary content — because writing
    text is what it is good at. Without this the turn looks to the conversation loop like a model
    that said something odd and asked for nothing, and the setup stalls with no visible cause.

    The recovery is deliberately narrow, because a broad one would be worse than the bug. It runs
    only when the reply carried NO native tool calls (a model that made a real call is never second
    guessed), only when the recovered name is one of the tools actually on offer (so a sentence
    about calling something cannot become a call), and it leaves the reply untouched otherwise. A
    recovered turn is marked in :attr:`BackendReply.notes` so the behaviour is visible rather than
    magical.

    It is not a licence to skip :data:`forgeloop.fleet.assistant.prompts.SYSTEM_PROMPT_SHORT_NATIVE`:
    the prompt is what stops this happening, and this is what catches it when the prompt does not."""
    if reply.tool_calls:
        return reply
    text = reply.text or ""
    if prompts_mod.TEXT_TOOL_CALL_PREFIX.strip() not in text:
        return reply
    cleaned, calls, _notes = parse_text_tool_calls(text)
    known = {t["function"]["name"] for t in tools}
    calls = [c for c in calls if c.name in known and not c.parse_error]
    if not calls:
        return reply
    return replace(
        reply,
        text=cleaned,
        tool_calls=tuple(calls),
        stop_reason=STOP_TOOL_USE,
        notes=reply.notes + (
            f"the model wrote its tool call as text instead of calling it; ForgeLoop read "
            f"{', '.join(c.name for c in calls)} out of the message",),
    )


def detect_wire(provider: Any) -> str:
    """Which wire this provider speaks: ``"openai"``, ``"anthropic"`` or ``"text"``.

    Duck-typed rather than isinstance-checked, deliberately. ``forgeloop/fleet`` may not import a
    provider module at module scope (the fleet has to load on a machine where nothing is installed),
    and a runtime isinstance check would need exactly that import. Capability detection also has the
    better failure mode: a future provider that grows a ``post_chat`` gets the good wire for free,
    and anything unrecognized falls back to the text protocol, which always works."""
    if callable(getattr(provider, "post_chat", None)):
        return "openai"
    if getattr(provider, "_client", None) is not None and str(
            getattr(provider, "name", "")) == "anthropic":
        return "anthropic"
    if callable(getattr(provider, "_post", None)) and getattr(provider, "base_url", None):
        return "openai"
    return "text"


# =============================================================================================
# Rung (d): a small model that is already on this disk
# =============================================================================================
@dataclass(frozen=True)
class LocalModelChoice:
    """A model file the assistant could use, found on this disk without touching the network.

    ``params_total`` and ``params_source`` carry the provenance the fleet insists on everywhere
    else: ``"name"`` means the count was parsed out of the FILE NAME — a guess about a marketing
    string, per :func:`forgeloop.fleet.inspect.profile_from_name` — and ``"unknown"`` means even that
    failed and only the file size was available. Neither is a measurement. Nothing here opens the
    file, because this runs while deciding whether to say hello."""

    path: str
    display_name: str
    size_bytes: int = 0
    params_total: int = 0
    params_source: str = "unknown"
    instruct: bool = False

    def size_note(self) -> str:
        """A plain sentence about the file's size, with no unit anyone has to decode."""
        gib = self.size_bytes / float(1024 ** 3)
        return f"{gib:.1f} GB on disk"


def discover_local_assistant_models(
    roots: Optional[Sequence[Path]] = None,
    *,
    env: Optional[Mapping[str, str]] = None,
) -> List[LocalModelChoice]:
    """Small model files already present on this machine, best candidate first. Never raises.

    Looks in the fleet's own models directory and in the ``huggingface_hub`` cache — the two places
    weights actually land — for ``.gguf`` files, then filters to what is small enough to run a setup
    wizard without commandeering the machine (:data:`MAX_ASSISTANT_PARAMS`, with
    :data:`_MAX_ASSISTANT_FILE_BYTES` as the fallback when the name yields no parameter count).

    Ranking is deterministic and stated plainly: instruction-tuned before base models (a base model
    will not hold a conversation), then LARGER parameter counts before smaller ones (within the cap,
    more capable is better for the one job this model has), then smaller files, then path order.
    Ties broken on the path string so two runs on the same disk agree.

    Never raises and never prints. An unreadable directory, a permissions error, a symlink loop and
    a missing cache are all ordinary states on a real machine, and none of them is a reason to fail
    to greet the user — the ladder simply steps down to the scripted rung.

    **Duplication note for the surface owner:** ``forgeloop/fleet/cli.py`` has a private
    ``_cached_models`` that walks the same directory for the ``forgeloop fleet cache`` listing. This
    function answers a different question (which files could drive a conversation, ranked) and takes
    a wider set of roots, so they are not the same query — but if the two ever need to agree, this
    one is the public function and the private one should call it."""
    scanned: List[Path] = []
    for root in _assistant_scan_roots(roots, env):
        try:
            if not root.is_dir():
                continue
            scanned.extend(sorted(root.rglob("*.gguf")))
        except OSError:
            continue
        except Exception:  # noqa: BLE001 - a recursion/symlink surprise is a miss, not a crash
            continue
        if len(scanned) >= _MAX_SCANNED_FILES:
            break

    seen: set = set()
    out: List[LocalModelChoice] = []
    for path in scanned[:_MAX_SCANNED_FILES]:
        try:
            resolved = str(path.resolve())
        except OSError:
            resolved = str(path)
        if resolved in seen:
            continue
        seen.add(resolved)
        choice = _choice_for(path)
        if choice is not None:
            out.append(choice)

    out.sort(key=lambda c: (0 if c.instruct else 1, -c.params_total, c.size_bytes, c.path))
    return out


def _assistant_scan_roots(roots: Optional[Sequence[Path]],
                          env: Optional[Mapping[str, str]]) -> List[Path]:
    """The directories :func:`discover_local_assistant_models` walks, in order. Never raises."""
    if roots is not None:
        return [Path(r) for r in roots]
    found: List[Path] = []
    try:
        from forgeloop.fleet import cache as cache_mod

        found.append(cache_mod.models_dir())
        found.append(cache_mod.hf_cache_dir(env))
    except Exception:  # noqa: BLE001 - no cache layout is a miss, not a crash
        pass
    return found


def _choice_for(path: Path) -> Optional[LocalModelChoice]:
    """A :class:`LocalModelChoice` for this file, or ``None`` if it is too big or unreadable."""
    try:
        size = int(path.stat().st_size)
    except OSError:
        return None
    if size <= 0:
        return None

    name = path.name
    params, source = 0, "unknown"
    try:
        from forgeloop.fleet import inspect as inspect_mod

        profile = inspect_mod.profile_from_name(name)
        params = int(getattr(profile, "params_total", 0) or 0)
        if params > 0:
            source = "name"
    except Exception:  # noqa: BLE001 - a name we cannot parse is a name we do not know
        params, source = 0, "unknown"

    if params > 0:
        if params > MAX_ASSISTANT_PARAMS:
            return None
    elif size > _MAX_ASSISTANT_FILE_BYTES:
        return None

    low = name.lower()
    instruct = any(tag in low for tag in ("instruct", "-it-", "chat", "-it.", "sft"))
    return LocalModelChoice(
        path=str(path),
        display_name=_friendly_file_name(name),
        size_bytes=size,
        params_total=params,
        params_source=source,
        instruct=instruct,
    )


_FILE_NOISE_RE = re.compile(
    r"(?:[._-](?:I?Q\d[A-Z0-9_]*|f16|f32|bf16))|(?:-\d{5}-of-\d{5})|(?:\.gguf$)",
    re.IGNORECASE,
)


def _friendly_file_name(name: str) -> str:
    """A model file name with the format tag, the shard suffix and the extension removed.

    Cosmetic and lossy on purpose, for the same reason
    :attr:`forgeloop.fleet.plan.Plan.display_name` is: the raw name leaks two of the words the
    assistant has promised not to say bare, and the user does not need them to answer "shall I use
    this one?". The real path is on the record."""
    cleaned = _FILE_NOISE_RE.sub("", str(name)).strip("._- ")
    return cleaned.replace("_", " ").strip() or str(name)


def find_local_assistant_model(
    *, env: Optional[Mapping[str, str]] = None
) -> Optional[LocalModelChoice]:
    """The best already-present small model, or ``None``. Convenience over
    :func:`discover_local_assistant_models`."""
    found = discover_local_assistant_models(env=env)
    return found[0] if found else None


class LocalServerBackend(AssistantBackend):
    """A small local model, served by the fleet, driving the conversation.

    Free, private and offline once the file is on the disk — and the rung that makes the whole
    "tiny heavily-prompt-engineered model" idea work, which is why :attr:`prompt_style` is fixed to
    ``"short"``: the model behind this may be a 0.5B, and the short prompt is the one written for it.

    **Starting is lazy and it is not free.** Launching a server takes the graphics card for as long
    as it runs and takes seconds to load. Nothing starts at construction; the server comes up on the
    first :meth:`respond`, or earlier if the surface calls :meth:`ensure_started` so it can show a
    spinner and a confirmation. Once started, the turn is delegated to a
    :class:`ProviderBackend` on the OpenAI wire, because a llama.cpp server IS an OpenAI-compatible
    server and a second implementation of that path would be a second thing to keep correct.

    Never downloads. This backend is only ever selected for a file that is already present, or
    pointed at a server that is already running (:data:`ASSISTANT_BASE_URL_ENV`)."""

    rung = RUNG_LOCAL
    prompt_style = "short"

    def __init__(
        self,
        *,
        choice: Optional[LocalModelChoice] = None,
        base_url: str = "",
        served_model: str = "",
        description: Optional[BackendDescription] = None,
        starter: Optional[Callable[[LocalModelChoice], Any]] = None,
        max_tokens: int = 1024,
    ):
        if choice is None and not base_url:
            raise AssistantBackendError(
                "a local assistant backend needs either a model file on this disk or the URL of a "
                f"server that is already running (set {ASSISTANT_BASE_URL_ENV})"
            )
        self.choice = choice
        self.base_url = base_url
        self.model = served_model or (choice.display_name if choice else "local model")
        self.max_tokens = int(max_tokens)
        self._starter = starter
        self._session: Any = None
        self._inner: Optional[ProviderBackend] = None
        self._description = description or _local_description(choice, base_url, self.model)

    def describe(self) -> BackendDescription:
        return self._description

    def ensure_started(self) -> str:
        """Make sure there is a server to talk to and return its ``/v1`` base URL.

        Idempotent. Exposed publicly so a surface can do the expensive, visible thing — launching a
        server — in the open, with its own progress display and its own confirmation, instead of
        having it happen invisibly inside the first reply."""
        if self._inner is not None:
            return self.base_url
        if not self.base_url:
            if self.choice is None:  # pragma: no cover - constructor forbids this combination
                raise AssistantBackendError("no model and no server URL")
            start = self._starter if self._starter is not None else _default_local_starter
            self._session = start(self.choice)
            self.base_url = str(getattr(self._session, "openai_base_url", "") or "")
            if not self.base_url:
                raise AssistantBackendError(
                    "ForgeLoop started a local server but it did not report an address")
        from forgeloop.providers.openai_compatible import OpenAICompatibleProvider

        provider = OpenAICompatibleProvider(
            model=self.model,
            base_url=self.base_url,
            # A local server needs no bearer token, and forwarding a stray OPENAI_API_KEY to
            # 127.0.0.1 would be a small credential leak for no benefit. Same reasoning as the
            # `fleet` branch of forgeloop/providers/registry.py.
            api_key="",
            max_tokens=self.max_tokens,
            temperature=0.0,
            # Local generation on a modest box is slow; a 120 s default turns a working-but-slow
            # endpoint into a mysterious timeout.
            timeout=300,
        )
        self._inner = ProviderBackend(provider, rung=self.rung, description=self._description,
                                      wire="openai", max_tokens=self.max_tokens)
        return self.base_url

    def stop(self) -> None:
        """Stop the server this backend started, if it started one. Idempotent; never raises."""
        session, self._session, self._inner = self._session, None, None
        if session is None:
            return
        try:
            session.stop()
        except Exception:  # noqa: BLE001 - shutdown must not raise
            pass

    def respond(self, messages: Sequence[Mapping[str, Any]],
                tools: Optional[Sequence[Any]] = None) -> BackendReply:
        self.ensure_started()
        assert self._inner is not None  # ensure_started sets it or raises
        return self._inner.respond(messages, tools)


def _default_local_starter(choice: LocalModelChoice) -> Any:
    """Launch a fleet session for an already-downloaded file. Imported lazily, by design.

    ``allow_download=False`` and ``offline=True`` are not belt-and-braces; they are the contract of
    this rung. The file is already here — that is the only reason this rung was chosen — and a
    planner that wandered off to the network to check for a better one would spend the user's
    connection during what is supposed to be a greeting."""
    from forgeloop.fleet import session as session_mod

    return session_mod.start(choice.path, offline=True, allow_download=False)


def _local_description(choice: Optional[LocalModelChoice], base_url: str,
                       model: str) -> BackendDescription:
    """The plain-language description for the local rung, in both its shapes."""
    if base_url and choice is None:
        return BackendDescription(
            rung=RUNG_LOCAL,
            label="A model on a server that is already running",
            model=model,
            cost="Nothing. ForgeLoop connects to the server you already have; it starts nothing "
                 "and downloads nothing.",
            privacy="Nothing leaves that server.",
            prompt_style="short",
            network=False,
            notes=(f"Address taken from {ASSISTANT_BASE_URL_ENV}.",),
        )
    assert choice is not None
    provenance = ("its size was read from the file name, not measured"
                  if choice.params_source == "name" else "its size was not identified")
    return BackendDescription(
        rung=RUNG_LOCAL,
        label="A small model already on this computer",
        model=choice.display_name,
        cost="Nothing to run. ForgeLoop starts a server on this machine when the assistant first "
             "answers; it will use the graphics card for as long as it runs. Nothing is downloaded.",
        privacy="Nothing leaves this machine.",
        prompt_style="short",
        network=False,
        notes=(f"Found at {choice.path} ({choice.size_note()}; {provenance}).",
               "A small model is blunt. It follows a short set of rules and asks one thing at a "
               "time; if it gets confused, the fixed-question version is always available."),
    )


# =============================================================================================
# Rung (e): no model at all
# =============================================================================================
@dataclass
class _WizardState:
    """Everything the scripted wizard remembers between turns. Plain data, no behaviour."""

    use_case: str = ""
    options: Dict[int, str] = field(default_factory=dict)
    chosen: str = ""
    #: The two consent answers, kept SEPARATE on purpose. One flag reused for both would mean that
    #: agreeing to "shall I look for a model?" also counted as agreeing to "shall I download 4.7 GB
    #: and start a server?" whenever the pricing step was skipped. Consent is per-question.
    continue_search: bool = False
    approved_start: bool = False
    install_runtime: bool = False
    #: Keys of steps that could not run because the surface offered no tool for them. Later steps
    #: consult this so the wizard does not ask a question about a check that never happened.
    skipped: set = field(default_factory=set)
    last_result: str = ""
    last_tool: str = ""


@dataclass(frozen=True)
class _Step:
    """One rung of the fixed script.

    ``kind`` is ``"ask"`` (say something, ask one question, wait for the user), ``"tool"`` (say one
    sentence and emit one synthetic tool call, wait for the result) or ``"final"`` (say something and
    stop). ``role`` names the tool ROLE for a tool step — resolved against the tools actually offered
    at :meth:`ScriptedBackend.respond` time, never hard-coded to a name this module does not own."""

    key: str
    kind: str
    text: Callable[[_WizardState], str]
    role: str = ""
    args: Optional[Callable[[_WizardState], Dict[str, Any]]] = None
    accept: Optional[Callable[[_WizardState, str], str]] = None
    skip_text: str = ""
    #: Run this step only when the predicate holds, else skip straight past it. Every guard in the
    #: script answers the same question — "does this step still make sense given what has actually
    #: happened?" — and they exist because a surface may offer any subset of the tools. Without them
    #: a missing tool does not merely skip its own step: the QUESTION about that step still gets
    #: asked, eats the answer meant for the next question, and puts the whole remaining script one
    #: turn out of step. One of them (``serve``) is also the consent gate.
    when: Optional[Callable[[_WizardState], bool]] = None


_YES = {"y", "yes", "yeah", "yep", "yup", "ok", "okay", "sure", "go", "go ahead", "do it",
        "please", "please do", "continue", "fine", "alright", "right", "affirmative", "1"}
_NO = {"n", "no", "nope", "nah", "not now", "stop", "don't", "dont", "cancel", "0"}
_QUIT = {"quit", "exit", "bye", "goodbye", "nevermind", "never mind", "cancel", "abort"}
_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
             "one": 1, "two": 2, "three": 3, "four": 4, "five": 5}

_OPTION_RE = re.compile(r"^[ \t]*(\d+)[.)\]][ \t]+(.+?)[ \t]*$", re.MULTILINE)
_NUMBER_RE = re.compile(r"\b(\d{1,2})\b")


def _norm(text: str) -> str:
    """Lowercased, punctuation-trimmed user input. The wizard's entire natural-language ability."""
    return re.sub(r"[^a-z0-9 ]+", " ", str(text or "").lower()).strip()


def _parse_yes_no(text: str) -> Optional[bool]:
    """``True``/``False``/``None`` from a user's reply. ``None`` means "could not tell"."""
    norm = _norm(text)
    if not norm:
        return None
    if norm in _YES or norm.split()[0] in _YES:
        return True
    if norm in _NO or norm.split()[0] in _NO:
        return False
    for phrase in ("go ahead", "do it", "yes please", "sounds good"):
        if phrase in norm:
            return True
    for phrase in ("not now", "no thanks", "no thank"):
        if phrase in norm:
            return False
    return None


def _parse_choice(text: str, limit: int) -> Optional[int]:
    """A 1-based menu choice from a user's reply, or ``None``."""
    norm = _norm(text)
    if not norm:
        return None
    for word, value in _ORDINALS.items():
        if word in norm.split():
            if 1 <= value <= limit:
                return value
    match = _NUMBER_RE.search(norm)
    if match:
        value = int(match.group(1))
        if 1 <= value <= limit:
            return value
    return None


#: The menu the wizard offers, as ``(catalog label, plain-language description)``.
#:
#: The left column must be a real key of :data:`forgeloop.fleet.catalog.USE_CASES`, because the
#: recommendation tool validates its ``use_cases`` argument against that enum and a made-up label is
#: a hard error rather than a soft miss. They are written as literals here rather than imported so
#: that this module keeps costing nothing to import — and
#: ``tests/test_fleet_assistant_backends.py`` asserts every one of them is still a real catalog
#: label, so a rename over in the catalog fails a test instead of failing a user's setup.
_USE_CASES: Tuple[Tuple[str, str], ...] = (
    ("coding", "Writing and explaining code"),
    ("general", "General questions and chat"),
    ("writing", "Writing longer pieces of text"),
    ("math", "Maths and homework"),
)


def _greet_text(_state: _WizardState) -> str:
    options = "\n".join(f"  {i}. {label}" for i, (_key, label) in enumerate(_USE_CASES, 1))
    return (
        "I can set up an AI model that runs on this computer, so it costs nothing to use and "
        "nothing you type leaves the machine.\n"
        "I am the fixed-question version of this assistant: no model is driving me, so I ask a set "
        "list of questions and I only understand numbers and yes/no.\n"
        "\n"
        "What do you mainly want the model for?\n"
        f"{options}\n"
        "Type the number."
    )


def _accept_use_case(state: _WizardState, text: str) -> str:
    choice = _parse_choice(text, len(_USE_CASES))
    if choice is None:
        return f"Sorry — I only understand a number here. Type 1 to {len(_USE_CASES)}."
    state.use_case = _USE_CASES[choice - 1][0]
    return ""


def _accept_runtime(state: _WizardState, text: str) -> str:
    """Read the user's answer about installing the server program.

    The wizard cannot read the tool's verdict itself — it has no model, and a keyword search for
    "not installed" in someone else's prose is the kind of brittle guess this repo does not ship. So
    the tool's exact words are shown and the HUMAN decides. That is slower than an inference and it
    is the honest version: the person can read "already installed" as easily as we could, and unlike
    us they cannot be wrong about it."""
    answer = _parse_yes_no(text)
    if answer is None:
        return "Sorry — please answer yes or no."
    state.install_runtime = bool(answer)
    return ""


def _accept_yes_scan(state: _WizardState, text: str) -> str:
    answer = _parse_yes_no(text)
    if answer is None:
        return "Sorry — please answer yes or no."
    state.continue_search = bool(answer)
    return ""


def _accept_option(state: _WizardState, text: str) -> str:
    limit = max(state.options) if state.options else 0
    if not limit:
        return "I do not have a list to choose from. Type 'quit' to stop."
    choice = _parse_choice(text, limit)
    if choice is None or choice not in state.options:
        return f"Sorry — type a number between 1 and {limit}."
    state.chosen = state.options[choice]
    return ""


def _accept_go_ahead(state: _WizardState, text: str) -> str:
    answer = _parse_yes_no(text)
    if answer is None:
        return "Sorry — please answer yes or no. Nothing is downloaded until you say yes."
    state.approved_start = bool(answer)
    return ""


#: Envelope list keys that mean "a menu of models", in the order they are looked for. Closed on
#: purpose: a wizard that numbered whatever list it happened to find would eventually offer the user
#: a choice between three ``caveats``.
_MENU_KEYS: Tuple[str, ...] = ("recommendations", "results", "options")

#: Per item, the fields that could BE a model reference, best first. ``reference`` is what
#: ``plan_model`` and ``download_model`` take; the rest are what other tools happen to call it.
_REFERENCE_KEYS: Tuple[str, ...] = ("reference", "repo_id", "model_id", "model")


def _envelope_ok(text: str) -> bool:
    """Did the last tool call SUCCEED? Unreadable or absent counts as no.

    The wizard's closing sentence turns on this. "Unknown means no" is the right default for a
    sentence that would otherwise congratulate somebody on a setup that did not happen."""
    try:
        data = json.loads(text or "")
    except (TypeError, ValueError):
        return False
    return isinstance(data, Mapping) and data.get("ok") is True


def _envelope_result(text: str) -> Optional[Mapping[str, Any]]:
    """The ``result`` object out of an ``invoke`` envelope, or ``None`` if this is not one.

    Returns ``None`` for anything that is not a successful envelope — unparseable text, an envelope
    with ``ok: false``, a result that is not an object. Every caller then falls back to printing the
    text as it stands, which is the safe direction: showing a raw envelope is ugly, and showing a
    *misread* one is wrong."""
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return None
    if not isinstance(data, Mapping) or data.get("ok") is not True:
        return None
    result = data.get("result")
    return result if isinstance(result, Mapping) else None


def _menu_from_envelope(text: str) -> Dict[int, str]:
    """``{1: "Qwen/Qwen3-4B-GGUF", ...}`` out of a tool envelope carrying a list of models."""
    result = _envelope_result(text)
    if result is None:
        return {}
    for key in _MENU_KEYS:
        items = result.get(key)
        if not isinstance(items, (list, tuple)) or not items:
            continue
        found: Dict[int, str] = {}
        for index, item in enumerate(items, start=1):
            if not isinstance(item, Mapping):
                continue
            for field_name in _REFERENCE_KEYS:
                value = str(item.get(field_name) or "").strip()
                if value:
                    found[index] = value
                    break
        if found:
            return found
    return {}


def _menu_lines(text: str) -> str:
    """The menu as numbered lines a person can read, or ``""`` when there is no menu.

    Every part of every line is a field COPIED from the envelope, with the envelope's own
    ``estimated``/``not measured`` framing attached to the number it belongs to. Nothing is rounded,
    combined, ranked or reworded: this is field selection, not summarizing, which is the only kind
    of rendering a backend with no model is entitled to do. A field that is absent is simply not
    printed rather than filled in."""
    result = _envelope_result(text)
    if result is None:
        return ""
    items: Any = None
    for key in _MENU_KEYS:
        candidate = result.get(key)
        if isinstance(candidate, (list, tuple)) and candidate:
            items = candidate
            break
    if items is None:
        return ""
    lines: List[str] = []
    for index, item in enumerate(items, start=1):
        if not isinstance(item, Mapping):
            continue
        reference = next((str(item.get(k) or "").strip() for k in _REFERENCE_KEYS
                          if str(item.get(k) or "").strip()), "")
        if not reference:
            continue
        name = str(item.get("display_name") or "").strip() or reference
        parts: List[str] = []
        size = item.get("download_bytes")
        if isinstance(size, (int, float)) and not isinstance(size, bool) and size > 0:
            parts.append(f"{fmt_bytes(int(size))} to download")
        expected = item.get("expected")
        if isinstance(expected, Mapping):
            tps = expected.get("decode_tps")
            if isinstance(tps, (int, float)) and not isinstance(tps, bool) and tps > 0:
                # "tokens", not "words". Every other print site in the fleet says tokens
                # (cli._rate_words, plan._rate_words, and cli.py's tok/s de-jargoning entry), and a
                # token is not a word — English averages well under one word per token, so "words"
                # both contradicts the rest of the output and overstates the rate the user will
                # perceive. De-jargoning may simplify a unit's NAME; it may not change the unit.
                parts.append(f"about {int(round(float(tps)))} tokens a second, ESTIMATED "
                             f"({expected.get('basis') or 'not measured'}) — nothing has been run "
                             f"on this machine yet")
        lines.append(f"  {index}. {name}" + (f"\n       {'; '.join(parts)}" if parts else ""))
        if name != reference:
            lines.append(f"       {reference}")
    return "\n".join(lines)


def _report(state: _WizardState, lead: str, tail: str) -> str:
    """Lead sentence, the tool's own result, then the next question.

    **The middle is the tool's data, not the wizard's opinion of it.** The wizard has no model and
    therefore cannot summarize, which is a feature: it is structurally incapable of rounding
    "estimated 34 words per second" into "about 30", or of dropping the word "estimated", because it
    is not writing a sentence at all — it copies named fields.

    It used to paste the raw JSON envelope, which is the same idea taken past the point where it
    serves anyone: several thousand characters of ``budget_binding`` and ``kv_cache`` in front of
    somebody who asked for help running a model. Where the envelope carries a MENU, the numbered
    lines are printed instead (see :func:`_menu_lines`) — the same fields, one per line, with their
    estimated-versus-measured labels still attached. Anything this function does not recognise still
    goes through verbatim, so a result is never silently hidden."""
    raw = (state.last_result or "").strip()
    body = _menu_lines(raw) or _headline_lines(raw) or raw
    if not body:
        body = "(the tool returned nothing)"
    return f"{lead}\n\n{body}\n\n{tail}"


#: Envelope fields worth printing on their own line, and the label to print them under. Ordered, and
#: CLOSED: a wizard that printed every field it found is what produced the several-thousand-character
#: dumps this table replaces. A field not listed here is not hidden — it is in the transcript, and
#: ``--json`` emits the whole envelope — it is merely not put in front of a beginner.
_HEADLINE_FIELDS: Tuple[Tuple[str, str], ...] = (
    ("summary", ""),
    ("display_name", "Model"),
    ("reference", "Reference"),
    ("installed", "Already installed"),
    ("version", "Version"),
    ("binary", "Program"),
    ("backend_that_would_be_chosen", "Build it would use"),
    ("endpoint", "Address"),
    ("running", "Running"),
    ("path", "Where"),
    ("would_download_bytes", "Still to download"),
    ("download_bytes", "To download"),
    ("note", ""),
)

#: Fields in :data:`_HEADLINE_FIELDS` whose value is a byte count and should be formatted as one.
_BYTE_FIELDS: frozenset = frozenset({"would_download_bytes", "download_bytes"})


def _headline_lines(text: str) -> str:
    """A tool envelope as a few labelled lines, or ``""`` when it is not one this can render.

    Field selection, not summarizing — the same rule :func:`_menu_lines` follows. Values are copied;
    only byte counts are formatted, and only into the units the rest of the fleet already prints.

    A FAILED envelope renders its error and hint instead, because that is the part of a failure a
    person can act on. The alternative was what used to happen: ``plan_model`` failing offline
    printed its whole envelope, including the runtime probe's twelve search paths, at somebody who
    had asked for help running a model — the same debugging dump that was taken out of
    ``forgeloop fleet scan``'s default view in this batch and left in here."""
    try:
        data = json.loads(text or "")
    except (TypeError, ValueError):
        return ""
    if not isinstance(data, Mapping) or "ok" not in data:
        return ""
    if data.get("ok") is not True:
        error = data.get("error")
        error = error if isinstance(error, Mapping) else {}
        parts = [str(error.get("message") or "").strip(), str(error.get("hint") or "").strip()]
        return "\n".join(f"  {p}" for p in parts if p) or "  (the tool reported a failure)"
    result = data.get("result")
    if not isinstance(result, Mapping):
        return ""
    lines: List[str] = []
    for name, label in _HEADLINE_FIELDS:
        if name not in result:
            continue
        value = result[name]
        if value is None or value == "" or value == []:
            continue
        if name in _BYTE_FIELDS:
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                continue
            value = fmt_bytes(int(value)) if value > 0 else "nothing"
        elif isinstance(value, bool):
            value = "yes" if value else "no"
        elif not isinstance(value, (str, int, float)):
            continue
        for index, line in enumerate(_capped(str(value)).splitlines()):
            prefix = (f"  {label}: " if label else "  ") if index == 0 else "    "
            lines.append(f"{prefix}{line}")
    return "\n".join(lines)


#: Characters of one headline value shown to a person. The planner's ``summary`` embeds the runtime
#: probe's note, and that note lists every path it looked in — twelve absolute paths, over a
#: thousand characters, in front of somebody who asked for help running a model. ``forgeloop fleet
#: plan`` condenses the same note in its own default view; this backend cannot reuse that function
#: (it lives in the CLI and this module may not import it), so it caps instead and says where the
#: whole thing is.
_HEADLINE_VALUE_CHARS: int = 420


def _capped(value: str) -> str:
    """One headline value, trimmed at a sentence-ish boundary, with the cut declared."""
    if len(value) <= _HEADLINE_VALUE_CHARS:
        return value
    head = value[:_HEADLINE_VALUE_CHARS]
    cut = max(head.rfind(". "), head.rfind("; "), head.rfind(", "))
    if cut > _HEADLINE_VALUE_CHARS // 2:
        head = head[:cut + 1]
    return head.rstrip() + " ... (ForgeLoop shortened this; the whole text is in the setup log)"


#: Step key -> the :class:`_WizardState` flag that step's answer sets. These are the CONSENT
#: questions: answering no ends the conversation instead of advancing it. Data rather than an inline
#: check, so that adding a consent point is one edit in one place and a test can assert that every
#: "shall I" question is in here. The values are distinct flags, never one shared one — see
#: :class:`_WizardState`.
_DECLINE_KEYS: Dict[str, str] = {"report_scan": "continue_search", "confirm": "approved_start"}

#: The fixed script, in order. It is the same journey the model-driven backends are prompted to
#: take — find out what they want, look at the machine, make sure the server program exists, get a
#: shortlist, choose, price it, confirm, start — so the surface, the tool layer and the confirmation
#: flow have exactly one shape to support whether or not a model is driving.
#:
#: The runtime check sits BEFORE the model choice on purpose: discovering that nothing can be served
#: on this machine is much cheaper before a user has picked a model and agreed to a download than
#: after. The plan step sits immediately before the confirmation step, also on purpose, because the
#: confirmation quotes ``last_result`` and the number the user is consenting to has to be the plan's.
_SCRIPT: Tuple[_Step, ...] = (
    _Step(key="greet", kind="ask", text=_greet_text, accept=_accept_use_case),
    _Step(
        key="scan", kind="tool", role="scan",
        text=lambda s: "Let me look at what this computer has.",
        args=lambda s: {},
        skip_text="I cannot check this machine from here, so I will go straight to the models.",
    ),
    _Step(
        key="report_scan", kind="ask", accept=_accept_yes_scan,
        text=lambda s: _report(
            s,
            "Here is what the check found. These are the tool's own words, and where it says "
            "estimated it means arithmetic rather than something it measured:",
            "Shall I carry on and find a model that fits? (yes/no)"),
    ),
    _Step(
        key="runtime_check", kind="tool", role="runtime_check",
        text=lambda s: "Checking whether the program that actually runs models is installed.",
        args=lambda s: {},
        skip_text="I cannot check the server program from here.",
    ),
    _Step(
        key="runtime_ask", kind="ask", accept=_accept_runtime,
        # Never ask about a check that did not happen. Without this guard a surface running with the
        # runtime tools switched off would show "(the tool returned nothing)" and then ask the user
        # to decide about it — and, worse, would consume the answer meant for the next question,
        # putting the whole rest of the script one turn out of step.
        when=lambda s: "runtime_check" not in s.skipped,
        text=lambda s: _report(
            s,
            "Here is what it said about the server program:",
            "If that says it is NOT installed, answer yes and I will install it — that downloads a "
            "program into ForgeLoop's own folder and you will be asked to agree before anything "
            "happens. If it says it is already installed, answer no. (yes/no)"),
    ),
    _Step(
        key="runtime_install", kind="tool", role="runtime_install",
        when=lambda s: s.install_runtime,
        text=lambda s: "Installing the server program.",
        # No confirmation flag is sent. The tool's own `confirm` parameter is documented as ignored
        # — ForgeLoop asks the human directly and refuses until they answer — and a wizard that
        # tried to pre-answer that question would be forging consent it was not given.
        args=lambda s: {},
        skip_text="I cannot install the server program from here.",
    ),
    _Step(
        key="recommend", kind="tool", role="recommend",
        text=lambda s: "Looking for models that fit this machine.",
        # Both spellings are offered and the schema filter keeps whichever the tool declares: the
        # registry's parameter is `use_cases` (a list), but this wizard must not break if a future
        # tool takes a single `use_case`.
        args=lambda s: {"use_cases": [s.use_case or "general"], "use_case": s.use_case or "general"},
        skip_text="I cannot search for models from here.",
    ),
    _Step(
        key="choose", kind="ask", accept=_accept_option,
        when=lambda s: "recommend" not in s.skipped,
        text=lambda s: _report(
            s,
            "These fit. Any speed below is the tool's estimate, not something measured on this "
            "machine:",
            "Which number do you want? Type the number."),
    ),
    _Step(
        key="plan", kind="tool", role="plan",
        # Nothing to plan until something was chosen. The planning tool requires a model reference
        # and would fail its own validation with an empty one.
        when=lambda s: bool(s.chosen),
        text=lambda s: f"Working out exactly what running {s.chosen} would involve.",
        args=lambda s: {"reference": s.chosen, "model": s.chosen},
        skip_text="I cannot work out the details from here.",
    ),
    _Step(
        key="confirm", kind="ask", accept=_accept_go_ahead,
        when=lambda s: bool(s.chosen) and "plan" not in s.skipped,
        text=lambda s: _report(
            s,
            "This is what it would cost, in the tool's own numbers:",
            "Nothing has been downloaded or started yet. Shall I go ahead? (yes/no)"),
    ),
    _Step(
        key="serve", kind="tool", role="serve",
        # THE consent gate. It reads `approved_start` and nothing else, so no earlier yes to any
        # other question can reach it — including the yes that agreed to look for a model, and
        # including the case where the pricing step was skipped and never asked at all.
        when=lambda s: s.approved_start,
        text=lambda s: "Starting. This can take a few minutes the first time.",
        args=lambda s: {"reference": s.chosen, "model": s.chosen},
        skip_text="I cannot start a server from here.",
    ),
    _Step(
        key="done", kind="final",
        # The closing sentence is chosen from the RESULT, not printed unconditionally. A wizard that
        # says "that is the setup finished" after the tool it just ran came back `ok: false` is
        # making the exact unearned success claim the conversation loop exists to catch a model
        # making — and worse, because it is ForgeLoop's own words. The loop's checklist prints the
        # truth underneath either way; this stops the two from contradicting each other.
        text=lambda s: _report(
            s,
            "Done. Here is what it reported:",
            ("That is the setup finished. If you want to change anything, start me again."
             if _envelope_ok(s.last_result) else
             "That did not work, and I have no more steps to try — I am the fixed-question "
             "version, so I cannot work around it. The checklist below says what did get done. "
             "`forgeloop doctor` shows what this machine is missing.")),
    ),
)

_DECLINE_STEP = _Step(
    key="declined", kind="final",
    text=lambda s: ("No problem — nothing was downloaded and nothing was started. "
                    "Run this again whenever you want to pick it up."),
)

_QUIT_STEP = _Step(
    key="stopped", kind="final",
    text=lambda s: ("Stopped. Nothing was downloaded and nothing was started."),
)


class ScriptedBackend(AssistantBackend):
    """The bottom rung: a deterministic wizard with no model behind it.

    **Why this is mandatory rather than a nicety.** Every other rung can be absent. A brand-new user
    has no local model (that is what they came for), may have no API key, and may be on a machine
    with no outbound network. If setup required any of those, the feature would be unavailable to
    exactly the person it was built for. This backend removes the possibility of that failure: it is
    always constructible, it never touches the network, and it walks the same steps in the same order
    as the model-driven path — so the surface, the tools and the confirmation flow all have one
    shape to support instead of two.

    It is also what makes the whole feature testable. A conversation you can drive to completion with
    no network, no key and no model is a conversation a test suite can assert on end to end.

    **What it can and cannot do, stated plainly.** It understands a menu number, yes/no, and "quit".
    It cannot understand a sentence, it cannot answer a question that is not in the script, and it
    cannot react to something surprising in a tool result — it prints the tool's own text and asks
    the next scripted question. That is the honest cost of having no model, and
    :meth:`describe` says so to the user rather than letting them discover it by typing a sentence.

    **The one stateful backend.** A wizard has a position in its script, and this one keeps it in
    ``self``. It is still deterministic — the same inputs in the same order always produce the same
    outputs — and :meth:`reset` returns it to the start. State is advanced by what arrives: a user
    message answers the pending question, a ``role: "tool"`` message satisfies the pending call.

    **Synthetic tool calls are the third wire format.** They come from a Python dict, not a wire, and
    they arrive at the conversation loop as the same :class:`BackendReply` with the same
    :class:`ToolCall` objects the hosted vendors produce. Arguments are filtered against the tool's
    declared JSON-schema properties (see :meth:`_arguments_for`), because this backend must guess
    argument NAMES for tools it does not own, and sending an argument the tool never declared is the
    one way that guess can do damage."""

    rung = RUNG_SCRIPTED
    prompt_style = "short"
    model = ""

    def __init__(self, *, notes: Sequence[str] = (), script: Sequence[_Step] = _SCRIPT):
        self._script: Tuple[_Step, ...] = tuple(script)
        self._notes: Tuple[str, ...] = tuple(str(n) for n in notes if str(n).strip())
        self._cursor = 0
        self._awaiting = ""
        self._override: Optional[_Step] = None
        self.state = _WizardState()

    # -- interface -----------------------------------------------------------------------------
    def describe(self) -> BackendDescription:
        return BackendDescription(
            rung=RUNG_SCRIPTED,
            label="No model — fixed questions",
            model="",
            cost="Nothing at all. No account, no key, no download, no internet connection.",
            privacy="Nothing leaves this machine, because nothing is sent anywhere.",
            prompt_style="short",
            network=False,
            notes=self._notes + (
                "I ask a set list of questions in a set order. I understand a number, yes or no, "
                "and 'quit'. I cannot understand a sentence.",
                "Everything I tell you about your machine or about a model comes straight from the "
                "tool that checked it — I do not know anything myself.",
            ),
        )

    @property
    def done(self) -> bool:
        """True once the wizard has reached a final step and said its last word."""
        return self._cursor >= len(self._script) or (
            self._override is not None and self._awaiting == "done")

    def reset(self) -> None:
        """Back to the first question, with an empty state. For a surface that restarts a session."""
        self._cursor = 0
        self._awaiting = ""
        self._override = None
        self.state = _WizardState()

    def respond(self, messages: Sequence[Mapping[str, Any]],
                tools: Optional[Sequence[Any]] = None) -> BackendReply:
        canonical = normalize_tools(tools)
        offered = [t["function"]["name"] for t in canonical]

        last = self._last_message(messages)
        role = str(_get(last, "role", "") or "") if last is not None else ""

        if role == "user":
            text = _text_of(_get(last, "content"))
            if _norm(text) in _QUIT:
                return self._finish(_QUIT_STEP)
            if self._awaiting == "answer":
                step = self._current()
                problem = step.accept(self.state, text) if step.accept else ""
                if problem:
                    # Re-ask. The same question, prefixed with what went wrong: a wizard that
                    # silently repeats itself reads as broken.
                    return BackendReply(text=f"{problem}\n\n{step.text(self.state)}",
                                        stop_reason=STOP_END_TURN)
                flag = _DECLINE_KEYS.get(step.key)
                if flag is not None and not getattr(self.state, flag):
                    return self._finish(_DECLINE_STEP)
                self._advance()
        elif role == "tool":
            self.state.last_result = _text_of(_get(last, "content"))
            self.state.last_tool = str(_get(last, "name", "") or "")
            self._remember_options()
            if self._awaiting == "result":
                self._advance()

        return self._emit(canonical, offered)

    # -- machinery -----------------------------------------------------------------------------
    def _current(self) -> _Step:
        index = min(self._cursor, len(self._script) - 1)
        return self._script[index]

    def _advance(self) -> None:
        self._cursor += 1
        self._awaiting = ""

    def _finish(self, step: _Step) -> BackendReply:
        self._override = step
        self._awaiting = "done"
        self._cursor = len(self._script)
        return BackendReply(text=step.text(self.state), stop_reason=STOP_END_TURN)

    def _emit(self, canonical: Sequence[Mapping[str, Any]], offered: Sequence[str]) -> BackendReply:
        notes: List[str] = []
        # Bounded: at most one pass over the script, so a tool step that keeps being skipped cannot
        # spin. Every iteration either returns or advances the cursor.
        for _ in range(len(self._script) + 1):
            if self._cursor >= len(self._script):
                return BackendReply(
                    text="That is everything I know how to do. Start me again to go through it "
                         "once more.",
                    stop_reason=STOP_END_TURN, notes=tuple(notes))
            step = self._current()

            if step.when is not None and not step.when(self.state):
                # Skipping leaves `last_result` and `skipped` alone: this step is not being skipped
                # for want of a tool, it is being skipped because it no longer applies, and the next
                # step should still quote whatever the user was actually shown.
                self._advance()
                continue

            if step.kind == "ask":
                self._awaiting = "answer"
                return BackendReply(text=step.text(self.state), stop_reason=STOP_END_TURN,
                                    notes=tuple(notes))

            if step.kind == "final":
                self._awaiting = "done"
                text = step.text(self.state)
                self._cursor = len(self._script)
                return BackendReply(text=text, stop_reason=STOP_END_TURN, notes=tuple(notes))

            name = _match_tool_name(offered, step.role)
            if not name:
                notes.append(f"no tool available for step {step.key!r}")
                self.state.skipped.add(step.key)
                self.state.last_result = step.skip_text or ""
                self._advance()
                continue

            schema = next((t for t in canonical if t["function"]["name"] == name), None)
            self._awaiting = "result"
            return BackendReply(
                text=step.text(self.state),
                tool_calls=(ToolCall(id=f"scripted_{step.key}", name=name,
                                     arguments=self._arguments_for(step, schema)),),
                stop_reason=STOP_TOOL_USE,
                notes=tuple(notes),
            )
        return BackendReply(text="", stop_reason=STOP_END_TURN, notes=tuple(notes))

    def _arguments_for(self, step: _Step, schema: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
        """The arguments for a synthetic call, filtered against the tool's declared properties.

        The wizard does not own the tool definitions, so a step offers a SUPERSET of plausible
        argument names — ``reference`` and ``model`` for the model, ``use_cases`` and ``use_case``
        for the kind of work — and this method keeps only the ones the tool's own JSON schema
        declares. Sending an argument a tool never declared is the one way that guess can do damage,
        and the schema is the only authority on which spelling is real.

        **No step ever offers a confirmation flag, and that is a rule rather than an oversight.**
        The consequential tools in :mod:`forgeloop.fleet.assistant.tools` document their ``confirm``
        parameter as ignored: ForgeLoop asks the human directly and refuses until they answer. A
        wizard that sent ``confirm: true`` anyway would be asserting consent it was never given, on
        a channel designed to make exactly that impossible. Asserted by
        ``test_it_never_pre_answers_a_confirmation_on_the_users_behalf``.

        When the tool declares no schema at all, the candidates are passed through unfiltered: that
        is the only way an undeclared tool can work, and it is the tool's own validation that decides
        what is acceptable — this backend is not the last line of defence and must not pretend to be.
        """
        candidates = {k: v for k, v in (step.args(self.state) if step.args else {}).items()
                      if v not in ("", None)}
        params = ((schema or {}).get("function") or {}).get("parameters") or {}
        props = params.get("properties") if isinstance(params, Mapping) else None
        if not isinstance(props, Mapping) or not props:
            return candidates
        return {k: v for k, v in candidates.items() if k in props}

    def _remember_options(self) -> None:
        """Build the numbered menu the "which one?" step selects from, out of the last tool result.

        **Structured first, text second, and that order is the bug fix.** A tool result reaches this
        backend as the JSON envelope :func:`forgeloop.fleet.assistant.loop._envelope_text` puts on
        the wire — one line of JSON, no newlines, no ``1. Name`` anywhere in it. The text rule below
        was written against a *rendered* listing that nothing on this path produces, so it matched
        nothing, ``options`` stayed empty forever, and the wizard answered every number with "I do
        not have a list to choose from" while printing a list directly underneath. The bottom rung —
        the one that is supposed to work with no key, no model and no network — could not get past
        choosing a model at all.

        Reading the envelope also gets the RIGHT string. The text rule took a display name
        (``Qwen3-4B``); what this menu feeds into is a model REFERENCE, and the envelope carries
        ``reference`` (``Qwen/Qwen3-4B-GGUF``) as its own field. A display name handed to
        ``plan_model`` would have failed the lookup one step later.

        The text rule is kept underneath as the fallback for a surface whose tool returns prose."""
        text = self.state.last_result or ""
        found = _menu_from_envelope(text)
        if not found:
            for match in _OPTION_RE.finditer(text):
                index = int(match.group(1))
                label = match.group(2).strip()
                name = re.split(r"\s+[—–-]\s+|\s{2,}|,|\(", label, maxsplit=1)[0].strip()
                if name and index not in found:
                    found[index] = name
        # Unconditional replacement, including with an empty dict. A result with no numbered list
        # must CLEAR the previous one: silently offering the last menu again would let a number the
        # user typed for one question select an option from a different one.
        self.state.options = found

    @staticmethod
    def _last_message(messages: Sequence[Mapping[str, Any]]) -> Optional[Mapping[str, Any]]:
        """The last non-system message, or ``None``. System turns never advance the wizard."""
        for msg in reversed(list(messages or [])):
            if str(_get(msg, "role", "") or "") != "system":
                return msg
        return None


# =============================================================================================
# Selection
# =============================================================================================
@dataclass
class BackendDeps:
    """Injection seam for everything :func:`select_backend` reaches outside itself.

    Every field defaults to ``None``, meaning "use the real implementation, imported lazily at the
    moment it is needed". Supplying one replaces it. This is what makes the ladder testable: a test
    can prove that rung (c) is chosen for a given environment without an Anthropic SDK, a key or a
    socket, and — more importantly — can prove that a rung is NOT chosen when its credential is
    missing, which is the assertion that actually protects the user."""

    #: ``key -> LLMProvider`` for rung (a). Defaults to
    #: :func:`forgeloop.providers.registry.resolve_provider`.
    resolve_provider: Optional[Callable[[str], Any]] = None
    #: The set of model keys defined in the models config. Defaults to
    #: :func:`forgeloop.providers.registry.available_model_keys`.
    model_keys: Optional[Callable[[], Any]] = None
    #: ``(model, env) -> provider`` for rung (b). Defaults to
    #: :class:`forgeloop.providers.mistral.MistralProvider`.
    mistral_factory: Optional[Callable[[str, Mapping[str, str]], Any]] = None
    #: ``model -> provider`` for rung (c). Defaults to
    #: :class:`forgeloop.providers.anthropic_provider.AnthropicProvider`.
    anthropic_factory: Optional[Callable[[str], Any]] = None
    #: Find an already-present small model for rung (d). Defaults to
    #: :func:`find_local_assistant_model`.
    find_local: Optional[Callable[[], Optional[LocalModelChoice]]] = None
    #: Launch a server for that model. Defaults to :func:`_default_local_starter`.
    start_local: Optional[Callable[[LocalModelChoice], Any]] = None


#: The default model for rung (c). Matches
#: :class:`forgeloop.providers.anthropic_provider.AnthropicProvider`'s own default, so the two do not
#: drift; overridable per-run with :data:`ASSISTANT_MODEL_ENV`.
_DEFAULT_ANTHROPIC_MODEL: str = "claude-sonnet-4-6"


def select_backend(
    prefer: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None,
    deps: Optional[BackendDeps] = None,
) -> AssistantBackend:
    """Walk the ladder and return the first backend that can actually run.

    ``prefer`` is the user's explicit choice — ``forgeloop fleet setup --model boss``. Any key in
    ``configs/models.yaml`` works, so an existing ForgeLoop user's configured boss model drives the
    setup conversation without them configuring anything twice. The rung names themselves
    (``mistral``, ``anthropic``, ``local``, ``scripted``) are also accepted, so a user can pin the
    offline wizard or force the local path; a models.yaml key WINS over a rung name of the same
    spelling, because that is the documented meaning of the flag.

    **An explicit choice that cannot be honoured raises** :class:`AssistantBackendError`. The
    automatic ladder steps down silently, but a user who named a model and got something else would
    have no way to notice — and the failure they are most likely to hit (a key that is not set) is
    exactly the one they need told to them.

    ``env`` defaults to :data:`os.environ`, read at call time rather than at import, so a test or a
    host process can change it without reloading anything. ``deps`` is the injection seam; see
    :class:`BackendDeps`.

    **A rung is never taken on the strength of a credential that is absent.** Each rung checks its
    own environment variable for a non-empty value before it constructs anything, and construction
    failures (no SDK installed, a key the provider rejects at build time) drop through to the next
    rung with a note that the user is shown. The bottom rung cannot fail, so this function always
    returns a backend and never returns ``None``."""
    source: Mapping[str, str] = os.environ if env is None else env
    dependencies = deps if deps is not None else BackendDeps()

    if str(prefer or "").strip():
        return _from_preference(str(prefer).strip(), source, dependencies)

    reasons: List[str] = []
    for attempt in (_try_mistral, _try_anthropic, _try_local):
        backend, why = attempt(source, dependencies)
        if backend is not None:
            return backend
        if why:
            reasons.append(why)
    return ScriptedBackend(notes=reasons)


def _from_preference(prefer: str, env: Mapping[str, str],
                     deps: BackendDeps) -> AssistantBackend:
    """Rung (a), plus the rung-name aliases. Raises rather than silently substituting."""
    # A models.yaml key wins over a rung alias of the same spelling: `--model` means "this model
    # key" first and "this rung" second, and a user who named a key meant the key.
    keys = _model_keys(deps)
    if prefer in keys:
        provider = _resolve_provider(deps, prefer)
        model = str(getattr(provider, "model", "") or prefer)
        provider_name = str(getattr(provider, "name", "") or "")
        return ProviderBackend(
            provider,
            rung=RUNG_CONFIGURED,
            description=BackendDescription(
                rung=RUNG_CONFIGURED,
                label=f"Your own configured model '{prefer}'",
                model=model,
                cost="Whatever this model costs you. It is the one you already set up in "
                     "ForgeLoop, so ForgeLoop does not know its price and will not guess.",
                privacy=("Your messages go wherever this model runs."
                         if provider_name != "mock" else "Nothing leaves this machine."),
                prompt_style="full",
                network=provider_name not in ("mock",),
                notes=(f"Chosen because you asked for it by name (--model {prefer}).",),
            ),
        )

    alias = prefer.strip().lower()
    if alias == RUNG_SCRIPTED:
        return ScriptedBackend(notes=("Chosen because you asked for the fixed-question version.",))
    if alias == RUNG_MISTRAL:
        backend, why = _try_mistral(env, deps)
        if backend is not None:
            return backend
        raise AssistantBackendError(why or "Mistral is not available")
    if alias == RUNG_ANTHROPIC:
        backend, why = _try_anthropic(env, deps)
        if backend is not None:
            return backend
        raise AssistantBackendError(why or "Anthropic is not available")
    if alias == RUNG_LOCAL:
        backend, why = _try_local(env, deps)
        if backend is not None:
            return backend
        raise AssistantBackendError(why or "no local model is available")

    known = ", ".join(sorted(keys)[:8]) if keys else "(none defined)"
    raise AssistantBackendError(
        f"'{prefer}' is not a model key in your models config and not one of the assistant's own "
        f"choices ({RUNG_MISTRAL}, {RUNG_ANTHROPIC}, {RUNG_LOCAL}, {RUNG_SCRIPTED}). "
        f"Model keys defined: {known}."
    )


def _model_keys(deps: BackendDeps) -> set:
    """The model keys from the config, or an empty set. Never raises.

    A missing, unreadable or malformed ``models.yaml`` is a normal state for a first-time user, and
    it must not stop the assistant from starting — it only means rung (a) is unavailable."""
    getter = deps.model_keys
    if getter is None:
        def getter() -> Any:  # type: ignore[misc]
            from forgeloop.providers.registry import available_model_keys

            return available_model_keys()
    try:
        return set(getter() or ())
    except Exception:  # noqa: BLE001 - no config is not an error here
        return set()


def _resolve_provider(deps: BackendDeps, key: str) -> Any:
    """Build the provider for a model key, turning any failure into an actionable error."""
    resolver = deps.resolve_provider
    if resolver is None:
        def resolver(name: str) -> Any:  # type: ignore[misc]
            from forgeloop.providers.registry import resolve_provider

            return resolve_provider(name)
    try:
        return resolver(key)
    except Exception as exc:  # noqa: BLE001 - re-raised as the fleet's own error type
        raise AssistantBackendError(
            f"ForgeLoop could not build the model you asked for ('{key}'): {exc}"
        ) from exc


def _try_mistral(env: Mapping[str, str],
                 deps: BackendDeps) -> Tuple[Optional[AssistantBackend], str]:
    """Rung (b): Mistral's hosted API. **FREE TIER.**

    Taken only when ``MISTRAL_API_KEY`` holds a non-empty value. The key is **the user's own**: they
    create it themselves at ``console.mistral.ai``, they set it as an environment variable, and
    ForgeLoop reads that variable at call time. **ForgeLoop never stores it, never writes it to a
    config file or a cache, never logs it, and never transmits it anywhere except Mistral's own
    API** as the bearer token on the request — see :mod:`forgeloop.providers.mistral`, which is also
    where the redaction that keeps it out of error messages lives. There is no prompt anywhere in
    ForgeLoop that accepts a key as typed input, and there should never be one: a secret typed into
    a terminal lands in shell history, and a tool that asks for one teaches a habit that phishing
    exploits. It is an environment variable, set the same way you set any other.

    Cost to the user: nothing, if their Mistral account is on the free tier — which is Mistral's
    decision and not something ForgeLoop can verify or promise. On a paid account it bills normally.
    :meth:`BackendDescription.format` says both of those things out loud before the conversation
    starts.

    Returns ``(None, reason)`` rather than raising when the key is absent or the provider will not
    build, so the ladder can step down. The reason is shown to the user, and it is scrubbed of the
    key before it is returned."""
    key = str(env.get(MISTRAL_KEY_ENV, "") or "").strip()
    if not key:
        return None, (f"{MISTRAL_KEY_ENV} is not set, so ForgeLoop did not use Mistral's free "
                      f"models. You can create a key at console.mistral.ai and set that variable.")

    factory = deps.mistral_factory
    if factory is None:
        def factory(model: str, environ: Mapping[str, str]) -> Any:  # type: ignore[misc]
            from forgeloop.providers.mistral import MistralProvider

            return MistralProvider(model=model, env=environ)

    model = str(env.get(ASSISTANT_MODEL_ENV, "") or "").strip() or _mistral_default_model()
    try:
        provider = factory(model, env)
    except Exception as exc:  # noqa: BLE001 - a rung that will not build is a rung we skip
        return None, _safe_reason("Mistral", exc, key)

    return ProviderBackend(
        provider,
        rung=RUNG_MISTRAL,
        description=BackendDescription(
            rung=RUNG_MISTRAL,
            label="Mistral's hosted model",
            model=model,
            cost="Nothing, on Mistral's free tier. That tier is Mistral's to define and change, so "
                 "ForgeLoop cannot promise it — check your own account. On a paid account this is "
                 "billed per message.",
            privacy="What you type in this conversation is sent to Mistral's API. It goes nowhere "
                    "else. Your key came from the MISTRAL_API_KEY environment variable and "
                    "ForgeLoop does not store it, log it or send it anywhere but Mistral.",
            credential_env=MISTRAL_KEY_ENV,
            prompt_style="full",
            network=True,
        ),
    ), ""


def _mistral_default_model() -> str:
    """The Mistral model the assistant uses by default, from the provider that owns the list."""
    try:
        from forgeloop.providers.mistral import assistant_default_model

        return assistant_default_model()
    except Exception:  # noqa: BLE001 - the provider module is the authority; this is the floor
        return "mistral-small-latest"


def _try_anthropic(env: Mapping[str, str],
                   deps: BackendDeps) -> Tuple[Optional[AssistantBackend], str]:
    """Rung (c): the existing :class:`~forgeloop.providers.anthropic_provider.AnthropicProvider`.

    Taken only when ``ANTHROPIC_API_KEY`` holds a non-empty value AND the ``anthropic`` SDK is
    importable — the provider raises on both conditions and this rung treats either as "not
    available" rather than as a failure, because a missing optional dependency is not an error on a
    machine that never asked for it.

    Cost to the user: real money, per token, on their account. Below Mistral in the ladder purely on
    price; nothing else about the ordering is a quality judgement."""
    key = str(env.get(ANTHROPIC_KEY_ENV, "") or "").strip()
    if not key:
        return None, f"{ANTHROPIC_KEY_ENV} is not set, so ForgeLoop did not use Anthropic's models."

    factory = deps.anthropic_factory
    if factory is None:
        def factory(model: str) -> Any:  # type: ignore[misc]
            from forgeloop.providers.anthropic_provider import AnthropicProvider

            return AnthropicProvider(model=model)

    model = str(env.get(ASSISTANT_MODEL_ENV, "") or "").strip() or _DEFAULT_ANTHROPIC_MODEL
    try:
        provider = factory(model)
    except Exception as exc:  # noqa: BLE001
        return None, _safe_reason("Anthropic", exc, key)

    return ProviderBackend(
        provider,
        rung=RUNG_ANTHROPIC,
        description=BackendDescription(
            rung=RUNG_ANTHROPIC,
            label="Anthropic's hosted model",
            model=model,
            cost="This is billed to your Anthropic account, per message. A setup conversation is "
                 "short, but it is not free.",
            privacy="What you type in this conversation is sent to Anthropic's API. It goes nowhere "
                    "else. Your key came from the ANTHROPIC_API_KEY environment variable.",
            credential_env=ANTHROPIC_KEY_ENV,
            prompt_style="full",
            network=True,
        ),
    ), ""


def _try_local(env: Mapping[str, str],
               deps: BackendDeps) -> Tuple[Optional[AssistantBackend], str]:
    """Rung (d): a small model this machine can already serve. Free and private.

    Two ways in. If :data:`ASSISTANT_BASE_URL_ENV` names a server that is already running, ForgeLoop
    connects to it and starts nothing. Otherwise it looks for a small model file already on this
    disk (:func:`find_local_assistant_model`) and, if it finds one, prepares to serve it — lazily,
    on the first reply, so that merely choosing a backend never takes the graphics card.

    **This rung never downloads.** The fleet could plan and fetch a 0.5B model in a minute or two,
    and that would be a perfectly good assistant — but spending gigabytes of somebody's connection
    because they opened a chat window is precisely the behaviour the assistant's own prompt forbids
    it from having. A model that is not here yet is something to offer, not something to assume —
    and the way it gets here is the tool layer's ``download_model``, behind its own human
    confirmation. ``prefer="local"`` forces this rung, but it forces it to look, not to fetch: with
    nothing on the disk and no server running it raises rather than starting a download.

    This is the "tiny heavily-prompt-engineered model" path, so the backend it returns is fixed to
    the SHORT prompt: the model behind it may be a 0.5B, and at that size the prompt is doing most of
    the work."""
    base_url = str(env.get(ASSISTANT_BASE_URL_ENV, "") or "").strip()
    if base_url:
        served = str(env.get(ASSISTANT_MODEL_ENV, "") or "").strip() or "local model"
        return LocalServerBackend(base_url=base_url, served_model=served), ""

    finder = deps.find_local
    if finder is None:
        def finder() -> Optional[LocalModelChoice]:  # type: ignore[misc]
            return find_local_assistant_model(env=env)

    try:
        choice = finder()
    except Exception as exc:  # noqa: BLE001 - a failed disk scan is a miss, not a crash
        return None, f"ForgeLoop could not look for a local model on this disk ({exc})."

    if choice is None:
        return None, ("There is no small model on this computer yet, so ForgeLoop did not start "
                      "one. It will not download anything without asking.")

    starter = deps.start_local
    return LocalServerBackend(choice=choice, starter=starter), ""


def _safe_reason(vendor: str, exc: BaseException, secret: str) -> str:
    """A skip reason with any credential scrubbed out of it.

    Belt and braces over :class:`~forgeloop.providers.mistral.MistralProvider`'s own redaction: this
    string is destined for the user's screen and for :attr:`BackendDescription.notes`, and it is
    built from an exception raised by code this module does not own — a third-party SDK, a transport
    library. A message with a key in it is a key on the screen and, from there, in a bug report."""
    try:
        text = str(exc)
    except Exception:  # noqa: BLE001
        text = type(exc).__name__
    if secret:
        text = text.replace(secret, "***redacted***")
    return f"ForgeLoop could not use {vendor}: {text}"
