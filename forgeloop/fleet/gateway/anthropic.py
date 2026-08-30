"""Anthropic ``/v1/messages`` <-> OpenAI ``/v1/chat/completions`` — shape only, no transport.

A tool written against the Anthropic SDK sends a ``POST /v1/messages`` body and expects a Message
back. llama.cpp's server speaks ``POST /v1/chat/completions`` and answers with a ChatCompletion.
The two describe the same conversation and agree on almost nothing about how to spell it: the
system prompt is a top-level field in one and a message in the other, ``max_tokens`` is mandatory in
one and optional in the other, tool schemas sit at different depths, the token counters have
different names, and the streaming protocols are not variations on a theme — they are different
event grammars with different numbers of events. This module is the dictionary between them.

**It is pure.** Every public function here takes dicts and returns dicts (or, for the stream, takes
text and returns text). Nothing opens a socket, reads a file, starts a thread, or looks at a clock.
The gateway owns transport — which port, which key, which upstream — and this module owns shape,
and the split is what makes the hard half testable: the streaming state machine below is driven in
the test suite by captured-shape SSE fixtures fed one fragment at a time, with no server running.

--------------------------------------------------------------------------------------------
The request direction, and the four decisions inside it
--------------------------------------------------------------------------------------------

:func:`messages_to_openai` is mostly mechanical renaming, with four judgement calls worth stating
out loud because a reader will otherwise assume the opposite:

1. **System becomes a message, and a list of system blocks is JOINED.** Anthropic's ``system`` is a
   top-level string *or* a list of text blocks; the list form exists almost entirely so a caller can
   put a ``cache_control`` breakpoint between two halves of a long prompt. Prompt caching does not
   exist here (see the limits below), so the breakpoint has nothing to mark and the blocks are
   joined with :data:`TEXT_BLOCK_SEPARATOR` — a blank line, because the blocks were authored as
   separate sections and a blank line is the separator that preserves that boundary without
   inventing punctuation the model will read as content. A non-text block in ``system`` is an error,
   never a silent drop.

2. **Images are refused by default.** An ``image`` block translates cleanly on paper — base64 source
   to a ``data:`` URI in an OpenAI ``image_url`` part — and then fails at the model, because
   llama-server only accepts image parts when a multimodal projector was loaded at launch. Passing
   them through by default would mean a user's screenshot vanishes into a text-only Qwen and the
   model answers confidently about nothing. So the default is a clear 400 naming the requirement,
   and ``allow_images=True`` is the deliberate opt-in. That opt-in also carries a second cost worth
   knowing: an image block with a ``url`` source becomes a URL that the UPSTREAM server would fetch,
   which is a request the gateway did not make to a host the gateway did not choose. Loopback
   llama.cpp does not fetch URLs, but that is a property of today's upstream, not a guarantee.

3. **One Anthropic message can become several OpenAI messages.** Anthropic puts ``tool_result``
   blocks inside a *user* message; OpenAI requires each result to be its own ``role: "tool"``
   message carrying the ``tool_call_id``, placed immediately after the assistant turn that asked for
   it. So a user message holding two results and a sentence of text becomes three OpenAI messages,
   results first. Getting that order wrong produces a server-side template error rather than a wrong
   answer, which is at least loud, but it is still wrong.

4. **Thinking survives the round trip, in llama.cpp's own spelling.** An assistant ``thinking``
   block is written back as ``reasoning_content`` on the OpenAI assistant message — the exact field
   llama-server emits when it parses a reasoning span out (:data:`forgeloop.fleet.bench.REASONING_FIELDS`).
   A server that does not understand the field ignores it; a server that does gets the history it
   produced. ``redacted_thinking`` cannot follow, because its payload is ciphertext only Anthropic
   can read.

--------------------------------------------------------------------------------------------
The response direction, and why it does not parse reasoning itself
--------------------------------------------------------------------------------------------

:func:`openai_to_messages` turns one ChatCompletion into one Message: content string to a block
LIST, tool calls to ``tool_use`` blocks, ``finish_reason`` to ``stop_reason``, ``prompt_tokens`` /
``completion_tokens`` to ``input_tokens`` / ``output_tokens``, plus the synthesized ``id`` /
``type`` / ``role`` an Anthropic client's parser requires.

The reasoning split is **imported, not reimplemented**. :func:`forgeloop.fleet.bench.split_generated`
already solved it, and solved it against three real payload shapes observed on this repo's own
machine: reasoning in ``message.reasoning_content``, reasoning wrapped in ``<think>...</think>``
inside ``content``, and reasoning with only a closing ``</think>`` because the chat template
pre-filled the opener. A second parser here would be a second place to be wrong, and the second
place is always the one that does not get fixed. The visible half becomes a ``text`` block and the
reasoning half becomes a ``thinking`` block, in that order (Anthropic puts thinking first, so the
block order is thinking, then text, then tool_use).

The ``stop_reason`` table, in full::

    OpenAI finish_reason   Anthropic stop_reason   note
    --------------------   ---------------------   ---------------------------------------------
    "stop"                 "end_turn"              unless tool calls are present -> "tool_use"
    "length"               "max_tokens"
    "tool_calls"           "tool_use"
    "function_call"        "tool_use"              the deprecated single-call spelling
    "content_filter"       "refusal"
    missing / null         "end_turn"              a finished body with no reason is a finished turn
    anything else          "end_turn"              see below

The last row is a deliberate lie of the smallest possible size. ``stop_reason`` is a closed
enumeration in the Anthropic client's schema, so forwarding an unrecognised value does not degrade
the client, it makes the response unparseable and the tool reports a bug in itself. ``end_turn`` is
the value that costs the least when it is wrong. The override on the first row is not cosmetic
either: llama.cpp has been observed to report ``finish_reason: "stop"`` on a response that contains
tool calls, and a client that trusts ``stop_reason`` to decide whether to run a tool would silently
never run it.

``stop_sequence`` is the one field that genuinely cannot be recovered: OpenAI's schema has no place
to say *which* stop string matched, and the matched text has already been trimmed out of the
content, so it cannot be inferred from the output either. It is reported only when the upstream
volunteers llama.cpp's ``stopping_word``; otherwise the reason is ``end_turn`` where Anthropic would
have said ``stop_sequence``, and ``stop_sequence`` is ``null``.

--------------------------------------------------------------------------------------------
Streaming: two grammars, one state machine
--------------------------------------------------------------------------------------------

OpenAI streams a flat sequence of near-identical chunks, each carrying a fragment in
``choices[0].delta``, and terminates with the literal line ``data: [DONE]``. Anthropic streams a
*structured document*: exactly one ``message_start``, then for each content block a
``content_block_start`` / ``content_block_delta``\\ * / ``content_block_stop`` triple with an
explicit index, then one ``message_delta`` carrying the stop reason and the output token count, then
``message_stop`` — with ``ping`` events allowed anywhere as keepalives. The Anthropic SDK is a
*parser* of that document, not a text accumulator: it tracks which block is open and which index it
belongs to. Emit the events in the wrong order, or forget a ``content_block_stop``, and the client
does not print garbled text — it raises, or it hangs.

:class:`OpenAIStreamToAnthropic` is therefore an incremental state machine rather than a transform.
It accepts arbitrary text fragments (``feed`` does its own line buffering, because a ``data:`` line
*will* arrive split across two socket reads and a line-oriented translator would corrupt exactly one
token in a hundred, which is the worst possible failure rate — rare enough to ship, common enough to
matter), opens a content block lazily on the first fragment that actually carries text, switches
blocks when the upstream switches between reasoning, text and tool arguments, and guarantees the
document is closed exactly once by whichever of these happens first: ``[DONE]``, an upstream error
object, or the caller invoking :meth:`~OpenAIStreamToAnthropic.finish` because the connection died.

That last case is the one that decides whether the feature is real. An upstream that dies mid-answer
leaves an Anthropic client waiting on a ``content_block_stop`` that will never come, and "the agent
hung" is a much worse bug than "the agent errored". :meth:`~OpenAIStreamToAnthropic.finish` closes
the open block, sends ``message_delta`` with ``stop_reason: null`` — null, not ``end_turn``, because
the turn did not end, it was cut off, and ``stop_reason`` is nullable in the client's schema — and
sends ``message_stop``. :attr:`~OpenAIStreamToAnthropic.truncated` says which of the two happened,
so the gateway can log it.

Two smaller asymmetries have honest answers rather than clever ones:

* **``message_start`` must carry ``input_tokens`` before anything has counted them.** OpenAI reports
  usage on the LAST chunk (or not at all). So ``message_start`` reports whatever the constructor was
  told — 0 when the gateway knows nothing — and the true counts ride on ``message_delta``, where
  Anthropic also carries usage. A client that reads usage from ``message_start`` gets a floor, not a
  fabrication.
* **``output_tokens`` when the upstream never reports usage.** The count falls back to the number of
  text fragments forwarded, and :attr:`~OpenAIStreamToAnthropic.usage_basis` becomes
  ``"chunk_count"`` so the caller can tell the difference. One SSE chunk is usually one token and is
  not guaranteed to be; this is the same approximation, with the same caveat,
  :mod:`forgeloop.fleet.bench` records as ``"token count approximated by streamed chunk count"``.

--------------------------------------------------------------------------------------------
WHAT DOES NOT TRANSLATE — read this before pointing a Claude tool at a local model
--------------------------------------------------------------------------------------------

The machine-readable version is :data:`UNSUPPORTED_FEATURES` and :func:`format_limits`; the CLI
prints it. In prose, and complete:

* **Server-side tool execution.** ``web_search``, ``code_execution``, ``computer_use``, ``bash`` and
  ``text_editor`` are executed by Anthropic's infrastructure, not by the model. There is no
  infrastructure here. A request declaring one is REFUSED, not quietly stripped, because stripping
  it produces a model that has been told it can search the web and cannot.
* **Citations.** ``citations`` on a document block, and the ``citations`` delta in the stream, have
  no counterpart. Nothing is emitted.
* **The Files API.** ``document`` blocks and ``file`` image sources reference objects uploaded to
  Anthropic. A request containing one is refused.
* **Prompt caching.** ``cache_control`` breakpoints are dropped and
  ``cache_creation_input_tokens`` / ``cache_read_input_tokens`` are never reported. llama.cpp has
  its own prompt-prefix cache which is unrelated, automatic, and not controllable from the request.
* **The Batch API** (``/v1/messages/batches``) is not implemented at all. This module translates one
  request at a time.
* **Extended thinking as a REQUEST parameter.** ``thinking: {"type": "enabled", ...}`` is dropped:
  whether a local model reasons is decided by the model and by how the server was launched
  (``--jinja``, ``--reasoning-format``), not per request. A reasoning model reasons whether or not
  the flag was sent, and its reasoning IS returned, as a ``thinking`` block.
* **Thinking signatures.** Emitted ``thinking`` blocks carry ``signature: ""``. The signature is
  Anthropic's cryptographic attestation; a local model has none. Such a block round-trips through
  this gateway but would be rejected by the real Anthropic API.
* **In-band ``<think>`` markers while STREAMING.** Non-streamed responses have their markers parsed
  (via ``split_generated``); a stream does not, because a marker can be split across two chunks and
  detecting that requires buffering text that streaming exists to deliver immediately. On a build
  that leaves markers in ``content``, the markers appear inside the ``text`` block. The fix is at
  launch: a server started with ``--jinja`` emits ``reasoning_content`` and this module maps it to a
  ``thinking`` block correctly.
* **Images depend entirely on the loaded model** — see decision 2 above.
* **``metadata.user_id``** is dropped. It exists for Anthropic's abuse monitoring; forwarding a
  user identifier to a local process buys nothing and spreads an identifier.
* **``tool_result.is_error``** has no representation on an OpenAI ``tool`` message, so the content
  is prefixed with :data:`TOOL_RESULT_ERROR_PREFIX` — visible to the model, which is the point,
  and a modification of the text, which is why it is named here.
* **``service_tier``, ``container``, ``mcp_servers``, ``betas``** and any other Anthropic platform
  field are dropped.

PURE STDLIB.
"""
from __future__ import annotations

import json
from collections.abc import Mapping as _ABCMapping
from collections.abc import Sequence as _ABCSequence
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from forgeloop.fleet.bench import REASONING_FIELDS, split_generated
from forgeloop.fleet.gateway import server as _server
from forgeloop.fleet.types import FleetError
from forgeloop.fleet.util import short_hash

__all__ = [
    "AnthropicTranslationError",
    "Unsupported",
    "UNSUPPORTED_FEATURES",
    "unsupported_features",
    "format_limits",
    "DIALECT_ANTHROPIC",
    "DIALECT_OPENAI",
    "ANTHROPIC_ERROR_TYPES",
    "OPENAI_ERROR_TYPES",
    "OPENAI_ERROR_CODES",
    "anthropic_error_type",
    "error_envelope",
    "TEXT_BLOCK_SEPARATOR",
    "TOOL_RESULT_ERROR_PREFIX",
    "STOP_REASON_MAP",
    "messages_to_openai",
    "tools_to_openai",
    "tool_choice_to_openai",
    "system_to_message",
    "openai_to_messages",
    "stop_reason_for",
    "sse_event",
    "Event",
    "OpenAIStreamToAnthropic",
    "GatewayTranslator",
]


# =============================================================================================
# Errors
# =============================================================================================
class AnthropicTranslationError(FleetError):
    """A request or response that cannot be expressed in the other dialect without lying.

    Carries the HTTP ``status`` the gateway should answer with and the Anthropic ``error_type``
    string, so the gateway never has to re-derive them from the message text. :meth:`to_envelope`
    renders the body in either dialect.

    The message is written for the person whose tool just failed: it names the block or field that
    could not be translated and, where one exists, the way to make it work. It never contains a key,
    a token, an upstream URL or a filesystem path — this string is echoed verbatim to an HTTP client
    and the client may log it anywhere."""

    def __init__(self, message: str, *, status: int = 400,
                 error_type: Optional[str] = None) -> None:
        super().__init__(message)
        self.status: int = int(status)
        self.error_type: str = error_type or anthropic_error_type(status)

    def to_envelope(self, dialect: str = "anthropic") -> Dict[str, Any]:
        """This failure as a response body in the caller's own dialect."""
        return error_envelope(self.status, str(self), dialect=dialect,
                              error_type=self.error_type if dialect == DIALECT_ANTHROPIC else None)


# =============================================================================================
# The honest limits, as data
# =============================================================================================
@dataclass(frozen=True)
class Unsupported:
    """One Anthropic feature that does not survive the trip to a local model.

    ``effect`` is the single most important field and takes exactly three values, because the only
    question a user has is *what happens to my request*:

    * ``"refused"``  — the request fails with a 400 that names the feature. Nothing is silent.
    * ``"dropped"``  — the field is removed and the request proceeds without it.
    * ``"absent"``   — nothing is refused and nothing is dropped; the capability simply never
                       appears in a response, so a client looking for it finds nothing.
    """

    feature: str
    effect: str
    detail: str


#: Every Anthropic capability that this translation cannot carry, with what happens to it. Data
#: rather than prose so the CLI can print it, a test can assert it stays complete, and a user can
#: read it without reading this file.
UNSUPPORTED_FEATURES: Tuple[Unsupported, ...] = (
    Unsupported(
        "server-side tools", "refused",
        "web_search, code_execution, computer_use, bash and text_editor run on Anthropic's "
        "servers. A local endpoint has nowhere to run them, so a request declaring one is "
        "rejected rather than stripped — a model told it can search the web, and cannot, is "
        "worse than an error.",
    ),
    Unsupported(
        "citations", "absent",
        "Citation blocks and citation deltas are never produced. A client that renders citations "
        "will render none.",
    ),
    Unsupported(
        "Files API", "refused",
        "document blocks and file-id image sources point at objects stored by Anthropic. There is "
        "no local equivalent to dereference.",
    ),
    Unsupported(
        "prompt caching", "dropped",
        "cache_control breakpoints are removed and cache_creation_input_tokens / "
        "cache_read_input_tokens are never reported. llama.cpp's own prompt-prefix reuse is "
        "automatic and unrelated to these fields.",
    ),
    Unsupported(
        "Batch API", "absent",
        "/v1/messages/batches is not implemented. This layer translates one request at a time.",
    ),
    Unsupported(
        "extended thinking parameter", "dropped",
        "thinking={'type':'enabled','budget_tokens':N} is dropped. Whether a local model reasons "
        "is decided by the model and by the server's launch flags (--jinja, --reasoning-format), "
        "not per request. Reasoning that IS produced is returned as a thinking block.",
    ),
    Unsupported(
        "thinking signatures", "absent",
        "thinking blocks are emitted with signature=''. The signature is Anthropic's attestation "
        "of its own output; a local model has none, and such a block would be rejected if replayed "
        "to the real Anthropic API.",
    ),
    Unsupported(
        "in-band <think> markers while streaming", "absent",
        "A non-streamed response has <think> markers parsed out. A stream does not, because a "
        "marker can split across chunks and detecting that means buffering the text streaming "
        "exists to deliver immediately. Launch the server with --jinja so it emits "
        "reasoning_content, which does map to a thinking block.",
    ),
    Unsupported(
        "images", "refused",
        "Image blocks are rejected unless allow_images is set, because llama-server accepts image "
        "parts only when a multimodal projector was loaded at launch. Without one the image is "
        "dropped by the server and the model answers about text it never saw.",
    ),
    Unsupported(
        "metadata.user_id", "dropped",
        "Exists for Anthropic's abuse monitoring. Forwarding a user identifier to a local process "
        "buys nothing and spreads an identifier.",
    ),
    Unsupported(
        "tool_result.is_error", "dropped",
        "An OpenAI tool message has no error flag, so the flag itself is lost and the content is "
        "prefixed with a marker instead. The model still learns the call failed; the text is not "
        "byte-identical to what the client sent.",
    ),
    Unsupported(
        "stop_sequence reporting", "absent",
        "OpenAI has no field for WHICH stop string matched and the matched text is already trimmed "
        "from the content, so it cannot be inferred. Reported only when the upstream volunteers "
        "llama.cpp's stopping_word; otherwise stop_reason is end_turn and stop_sequence is null.",
    ),
    Unsupported(
        "platform fields", "dropped",
        "service_tier, container, mcp_servers and betas describe Anthropic's platform and have no "
        "local meaning.",
    ),
)


def unsupported_features() -> Tuple[Unsupported, ...]:
    """:data:`UNSUPPORTED_FEATURES`, as a function so callers do not import a module constant."""
    return UNSUPPORTED_FEATURES


def format_limits() -> str:
    """The limits as a printable block, grouped by what happens to the request.

    Grouped by ``effect`` and not by feature name, because the user's question is "will this fail
    loudly or quietly?" and the answer should not require reading thirteen lines to find out."""
    order = ("refused", "dropped", "absent")
    headings = {
        "refused": "REFUSED — the request fails with a 400 naming the feature",
        "dropped": "DROPPED — removed from the request, which then proceeds",
        "absent": "ABSENT — never refused, never produced; a client looking for it finds nothing",
    }
    lines: List[str] = []
    for effect in order:
        items = [u for u in UNSUPPORTED_FEATURES if u.effect == effect]
        if not items:
            continue
        if lines:
            lines.append("")
        lines.append(headings[effect])
        for item in items:
            lines.append("  - {}: {}".format(item.feature, item.detail))
    return "\n".join(lines)


# =============================================================================================
# Error envelopes — one failure, two dialects
# =============================================================================================
DIALECT_ANTHROPIC = "anthropic"
DIALECT_OPENAI = "openai"

#: The error taxonomies. **Imported, not restated.**
#:
#: :mod:`forgeloop.fleet.gateway.server` owns them, and the direction of that dependency is the only
#: one available: the server must keep serving every OpenAI route when this module is missing or
#: broken (see the package docstring), so it cannot import this file — but this file may import it,
#: and does. Until Batch 14 both modules carried a full copy of both tables and the two had drifted
#: apart on six statuses: this one said a 503 was ``api_error`` while the gateway that actually
#: emits 503s said ``overloaded_error``, and the OpenAI 5xx type differed too. One table, one
#: answer, whichever layer renders the body.
ANTHROPIC_ERROR_TYPES: Dict[int, str] = _server.ANTHROPIC_ERROR_TYPES
OPENAI_ERROR_TYPES: Dict[int, str] = _server.OPENAI_ERROR_TYPES

#: OpenAI's machine-readable ``code``, where one is conventional. ``invalid_api_key`` on a 401 is
#: the string several client libraries and CLIs match on to print "check your API key" instead of
#: a stack trace.
OPENAI_ERROR_CODES: Dict[int, str] = _server.OPENAI_ERROR_CODES


def anthropic_error_type(status: int) -> str:
    """HTTP status -> Anthropic error ``type``, with a documented fallback for unlisted statuses.

    Delegates to :func:`forgeloop.fleet.gateway.server.anthropic_error_type`; see the note on the
    tables above for why that module and not this one is the owner."""
    return _server.anthropic_error_type(status)


def error_envelope(status: int, message: str, *, dialect: str = DIALECT_ANTHROPIC,
                   error_type: Optional[str] = None) -> Dict[str, Any]:
    """One error, rendered in the dialect the CLIENT speaks.

    The gateway serves two endpoints from one process, and an error body in the wrong shape is
    worse than no body: the SDK's own parser fails on it and the user sees a JSONDecodeError or a
    ``KeyError: 'error'`` instead of "invalid API key". So a request that arrived at
    ``/v1/messages`` gets ``{"type": "error", "error": {"type": ..., "message": ...}}`` and a
    request that arrived at ``/v1/chat/completions`` gets
    ``{"error": {"message": ..., "type": ..., "param": null, "code": ...}}`` — both with the
    ``param``/``code`` keys present-but-null that the OpenAI clients expect to exist.

    ``message`` is echoed to the client verbatim. Never pass a key, a token, an upstream URL or a
    filesystem path into it: an authentication failure in particular must say only that the
    credential was not accepted, and must read identically whether the key was unknown, revoked or
    expired — anything else is an oracle a caller can use to enumerate valid keys."""
    if dialect not in (DIALECT_ANTHROPIC, DIALECT_OPENAI):
        # Checked HERE and not in the shared renderer: an unknown dialect is a programming error in
        # a translator, and the server's renderer takes a `style` it has already validated by
        # routing. Silently defaulting would ship an OpenAI body to an Anthropic SDK.
        raise ValueError("unknown dialect {!r}: expected {!r} or {!r}".format(
            dialect, DIALECT_ANTHROPIC, DIALECT_OPENAI))
    # The rendering is the server's, so a body produced here and a body produced by the HTTP layer
    # for the same failure are byte-identical. `error_type` is only meaningful in the Anthropic
    # dialect (OpenAI's type is derived from the status), which is the same asymmetry
    # `AnthropicTranslationError.to_envelope` already encodes.
    return _server.error_envelope(
        _server.STYLE_ANTHROPIC if dialect == DIALECT_ANTHROPIC else _server.STYLE_OPENAI,
        status=int(status), message=str(message),
        error_type=str(error_type or "") if dialect == DIALECT_ANTHROPIC else "")


# =============================================================================================
# Shared helpers
# =============================================================================================
#: How multiple text blocks are joined when the destination field can only hold one string. A blank
#: line: the blocks were authored as separate sections, and a blank line preserves that boundary
#: without inserting punctuation the model would read as content.
TEXT_BLOCK_SEPARATOR: str = "\n\n"

#: Prefix stamped on a ``tool_result`` whose ``is_error`` is true. An OpenAI ``tool`` message is a
#: bare string with no error flag, so the choice is between telling the model the call failed and
#: not telling it. This tells it, and says so in :data:`UNSUPPORTED_FEATURES` because it modifies
#: text the client sent.
TOOL_RESULT_ERROR_PREFIX: str = "[error] "

#: Anthropic message roles. ``system`` is deliberately absent: it is a top-level field there, and a
#: ``system`` entry inside ``messages`` is a client that thinks it is talking to OpenAI.
_ANTHROPIC_ROLES: Tuple[str, ...] = ("user", "assistant")

_SAFE_ID_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_")


def _is_map(value: Any) -> bool:
    return isinstance(value, _ABCMapping)


def _is_seq(value: Any) -> bool:
    """A real sequence — a list or tuple. Explicitly NOT a string, which is iterable and would
    otherwise be silently treated as a list of one-character blocks."""
    return isinstance(value, _ABCSequence) and not isinstance(value, (str, bytes, bytearray))


def _as_int(value: Any) -> Optional[int]:
    """Coerce to a plain int, or ``None``. Rejects bools (``True`` is an int in Python and a token
    count of ``True`` is a bug travelling in disguise) and anything non-finite."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if f != f or f in (float("inf"), float("-inf")):
        return None
    return int(f)


def _as_number(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if f == f and f not in (float("inf"), float("-inf")) else None


def _sanitize_id(raw: Any, *, prefix: str, fallback_parts: Sequence[Any]) -> str:
    """Build an id that is derived from the upstream's own id where possible.

    Derivation beats randomness here for one practical reason: a support request that says "the
    reply with id ``msg_abc123`` was wrong" can be matched to the llama.cpp log line for
    ``chatcmpl-abc123`` without correlating timestamps. It is also deterministic, which is what lets
    the tests assert on it. When the upstream volunteers nothing usable, a short hash of the caller-
    supplied parts stands in — still deterministic, still unique per distinct response."""
    if isinstance(raw, str) and raw:
        core = raw[len("chatcmpl-"):] if raw.startswith("chatcmpl-") else raw
        cleaned = "".join(ch for ch in core if ch in _SAFE_ID_CHARS)[:64]
        if cleaned:
            return prefix + cleaned
    return prefix + short_hash(*fallback_parts)


# =============================================================================================
# Request: Anthropic /v1/messages -> OpenAI /v1/chat/completions
# =============================================================================================
def system_to_message(system: Any) -> Optional[Dict[str, Any]]:
    """Anthropic's top-level ``system`` -> an OpenAI ``role: "system"`` message, or ``None``.

    Accepts the string form and the list-of-blocks form. The list is joined with
    :data:`TEXT_BLOCK_SEPARATOR`; ``cache_control`` on a block is dropped (there is no prompt cache
    to break); a non-text block raises, because a caller who put an image in the system prompt needs
    to know it did not arrive, and a system prompt is exactly the place where a silent drop is
    least likely to be noticed and most likely to matter.

    Returns ``None`` for a missing or empty system prompt rather than an empty system message: an
    empty system turn is not neutral, it is a chat template rendering an empty section."""
    if system is None:
        return None
    if isinstance(system, str):
        return {"role": "system", "content": system} if system else None
    if not _is_seq(system):
        raise AnthropicTranslationError(
            "system must be a string or a list of text blocks, not {}".format(
                type(system).__name__))
    parts: List[str] = []
    for block in system:
        if isinstance(block, str):
            parts.append(block)
            continue
        if not _is_map(block):
            raise AnthropicTranslationError(
                "each system block must be an object with type='text'")
        kind = block.get("type")
        if kind != "text":
            raise AnthropicTranslationError(
                "system block of type {!r} cannot be translated: a local chat template has one "
                "system slot and it holds text. Move non-text content into a user message.".format(
                    kind))
        text = block.get("text")
        if not isinstance(text, str):
            raise AnthropicTranslationError("system text block is missing its 'text' string")
        parts.append(text)
    joined = TEXT_BLOCK_SEPARATOR.join(p for p in parts if p)
    return {"role": "system", "content": joined} if joined else None


def _image_part(block: Mapping[str, Any]) -> Dict[str, Any]:
    """One Anthropic ``image`` block -> one OpenAI ``image_url`` part.

    Only reached with ``allow_images=True``. ``base64`` sources become a ``data:`` URI, which keeps
    the bytes inside the request and is the only source type that cannot reach the network. ``url``
    sources are passed through and are the reason images are opt-in: the fetch would be performed by
    the UPSTREAM process, to a host chosen by the request body. ``file`` sources reference the Files
    API and are refused."""
    source = block.get("source")
    if not _is_map(source):
        raise AnthropicTranslationError("image block is missing its 'source' object")
    kind = source.get("type")
    if kind == "base64":
        media = source.get("media_type")
        data = source.get("data")
        if not isinstance(media, str) or not isinstance(data, str):
            raise AnthropicTranslationError(
                "base64 image source needs both 'media_type' and 'data' strings")
        return {"type": "image_url",
                "image_url": {"url": "data:{};base64,{}".format(media, data)}}
    if kind == "url":
        url = source.get("url")
        if not isinstance(url, str) or not url:
            raise AnthropicTranslationError("url image source needs a 'url' string")
        return {"type": "image_url", "image_url": {"url": url}}
    if kind == "file":
        raise AnthropicTranslationError(
            "image source type 'file' refers to Anthropic's Files API, which has no local "
            "equivalent. Send the image as a base64 source instead.")
    raise AnthropicTranslationError("unknown image source type {!r}".format(kind))


def _refuse_images(count: int) -> "AnthropicTranslationError":
    return AnthropicTranslationError(
        "this request carries {} image block(s), which are not translated by default. "
        "llama-server accepts image parts only when the loaded model is multimodal AND the server "
        "was launched with a matching mmproj projector; without one the server drops the image and "
        "the model answers about text it never saw, which is worse than this error. Set "
        "allow_images=True to translate them into OpenAI image_url parts and let the upstream "
        "decide.".format(count))


def _blocks_to_text(blocks: Any, *, where: str) -> str:
    """Flatten a block list into one string, refusing anything that is not text.

    Used where the destination is a bare string with no part structure: an OpenAI ``tool`` message,
    and the assistant's own content."""
    if isinstance(blocks, str):
        return blocks
    if not _is_seq(blocks):
        raise AnthropicTranslationError("{} must be a string or a list of blocks".format(where))
    parts: List[str] = []
    for block in blocks:
        if isinstance(block, str):
            parts.append(block)
            continue
        if not _is_map(block):
            raise AnthropicTranslationError("{}: every block must be an object".format(where))
        kind = block.get("type")
        if kind == "text":
            text = block.get("text")
            if not isinstance(text, str):
                raise AnthropicTranslationError("{}: text block has no 'text'".format(where))
            parts.append(text)
        elif kind == "image":
            raise AnthropicTranslationError(
                "{}: an image cannot be carried here. OpenAI's tool-result message is a bare "
                "string with no part structure, so there is nowhere for image bytes to go.".format(
                    where))
        else:
            raise AnthropicTranslationError(
                "{}: block type {!r} cannot be translated".format(where, kind))
    return TEXT_BLOCK_SEPARATOR.join(p for p in parts if p)


def _tool_use_to_call(block: Mapping[str, Any]) -> Dict[str, Any]:
    """An assistant ``tool_use`` block -> an OpenAI ``tool_calls`` entry.

    The direction that matters is ``input`` (an object) becoming ``arguments`` (a JSON *string*).
    OpenAI made tool arguments a string so they could be streamed as text; the object must therefore
    be re-serialized, and a client that sends a non-object ``input`` is rejected rather than
    coerced, because ``json.dumps("hello")`` is valid JSON that no tool schema will accept."""
    call_id = block.get("id")
    name = block.get("name")
    payload = block.get("input")
    if not isinstance(call_id, str) or not call_id:
        raise AnthropicTranslationError("tool_use block is missing its 'id'")
    if not isinstance(name, str) or not name:
        raise AnthropicTranslationError("tool_use block is missing its 'name'")
    if payload is None:
        payload = {}
    if not _is_map(payload):
        raise AnthropicTranslationError(
            "tool_use 'input' must be a JSON object, not {}".format(type(payload).__name__))
    return {"id": call_id, "type": "function",
            "function": {"name": name,
                         "arguments": json.dumps(dict(payload), ensure_ascii=False)}}


def _user_message(role: str, content: Any, *, allow_images: bool) -> List[Dict[str, Any]]:
    """One Anthropic user turn -> the OpenAI messages it becomes, IN ORDER.

    Tool results come out first and as their own ``role: "tool"`` messages, because OpenAI requires
    each result to directly follow the assistant turn that requested it; anything else the user said
    follows in a single ``user`` message. A user turn that is nothing but tool results produces no
    user message at all, which is correct — inventing an empty one adds a blank turn to the
    template."""
    out: List[Dict[str, Any]] = []
    if isinstance(content, str):
        return [{"role": role, "content": content}]
    if not _is_seq(content):
        raise AnthropicTranslationError(
            "message content must be a string or a list of blocks, not {}".format(
                type(content).__name__))

    parts: List[Dict[str, Any]] = []
    images = 0
    for block in content:
        if isinstance(block, str):
            parts.append({"type": "text", "text": block})
            continue
        if not _is_map(block):
            raise AnthropicTranslationError("every content block must be an object")
        kind = block.get("type")
        if kind == "text":
            text = block.get("text")
            if not isinstance(text, str):
                raise AnthropicTranslationError("text block has no 'text' string")
            parts.append({"type": "text", "text": text})
        elif kind == "image":
            images += 1
            if not allow_images:
                continue
            parts.append(_image_part(block))
        elif kind == "tool_result":
            call_id = block.get("tool_use_id")
            if not isinstance(call_id, str) or not call_id:
                raise AnthropicTranslationError("tool_result block is missing 'tool_use_id'")
            body = block.get("content")
            text = "" if body is None else _blocks_to_text(body, where="tool_result content")
            if block.get("is_error") is True:
                text = TOOL_RESULT_ERROR_PREFIX + text
            out.append({"role": "tool", "tool_call_id": call_id, "content": text})
        elif kind == "document":
            raise AnthropicTranslationError(
                "document blocks belong to Anthropic's Files API and have no local equivalent. "
                "Extract the text and send it as a text block.")
        elif kind in ("thinking", "redacted_thinking"):
            raise AnthropicTranslationError(
                "a {!r} block belongs to an assistant turn, not a user turn".format(kind))
        else:
            raise AnthropicTranslationError(
                "content block type {!r} cannot be translated to an OpenAI chat message".format(
                    kind))

    if images and not allow_images:
        raise _refuse_images(images)

    if parts:
        if len(parts) == 1 and parts[0].get("type") == "text":
            # A single text block becomes a plain string: the shape every OpenAI-compatible server
            # accepts, including the older ones that never learned the parts array.
            out.append({"role": role, "content": parts[0]["text"]})
        else:
            out.append({"role": role, "content": parts})
    return out


def _assistant_message(content: Any) -> List[Dict[str, Any]]:
    """One Anthropic assistant turn -> exactly one OpenAI assistant message.

    Text, thinking and tool_use blocks collapse into one message with three fields, which is how
    OpenAI models a turn: ``content`` for the prose, ``tool_calls`` for the calls, and
    ``reasoning_content`` for the chain of thought (llama.cpp's own spelling — see
    :data:`forgeloop.fleet.bench.REASONING_FIELDS`). ``redacted_thinking`` is dropped: its payload is
    ciphertext only Anthropic can decrypt, so forwarding it would send the local model a blob of
    noise."""
    if isinstance(content, str):
        return [{"role": "assistant", "content": content}]
    if not _is_seq(content):
        raise AnthropicTranslationError(
            "assistant content must be a string or a list of blocks, not {}".format(
                type(content).__name__))

    texts: List[str] = []
    thoughts: List[str] = []
    calls: List[Dict[str, Any]] = []
    for block in content:
        if isinstance(block, str):
            texts.append(block)
            continue
        if not _is_map(block):
            raise AnthropicTranslationError("every content block must be an object")
        kind = block.get("type")
        if kind == "text":
            text = block.get("text")
            if not isinstance(text, str):
                raise AnthropicTranslationError("text block has no 'text' string")
            texts.append(text)
        elif kind == "thinking":
            thought = block.get("thinking")
            if isinstance(thought, str) and thought:
                thoughts.append(thought)
        elif kind == "redacted_thinking":
            continue  # ciphertext for Anthropic's eyes; nothing local can read it
        elif kind == "tool_use":
            calls.append(_tool_use_to_call(block))
        elif kind == "image":
            raise AnthropicTranslationError(
                "an assistant turn cannot carry an image: no chat template renders one, and the "
                "model did not produce it")
        else:
            raise AnthropicTranslationError(
                "assistant content block type {!r} cannot be translated".format(kind))

    message: Dict[str, Any] = {
        "role": "assistant",
        "content": TEXT_BLOCK_SEPARATOR.join(t for t in texts if t),
    }
    if thoughts:
        message["reasoning_content"] = TEXT_BLOCK_SEPARATOR.join(thoughts)
    if calls:
        message["tool_calls"] = calls
    return [message]


def tools_to_openai(tools: Any) -> List[Dict[str, Any]]:
    """Anthropic tool definitions -> OpenAI function definitions.

    The rename is one level of nesting: ``{"name", "description", "input_schema"}`` becomes
    ``{"type": "function", "function": {"name", "description", "parameters"}}``. The schema itself is
    JSON Schema on both sides and travels untouched.

    A tool with no ``input_schema`` is a SERVER tool — Anthropic's ``web_search_*``,
    ``computer_*``, ``bash_*``, ``text_editor_*``, ``code_execution_*`` — declared by version string
    and executed by Anthropic's own infrastructure. There is nothing to forward and nothing here to
    run it, so it is refused. Dropping it instead would leave the model believing it has a tool that
    silently never works, which is the failure mode this whole module exists to avoid."""
    if tools is None:
        return []
    if not _is_seq(tools):
        raise AnthropicTranslationError("'tools' must be a list")
    out: List[Dict[str, Any]] = []
    for tool in tools:
        if not _is_map(tool):
            raise AnthropicTranslationError("every tool must be an object")
        name = tool.get("name")
        schema = tool.get("input_schema")
        declared = tool.get("type")
        if declared not in (None, "custom") or not _is_map(schema):
            raise AnthropicTranslationError(
                "tool {!r} is a server-side tool (type={!r}): it is executed by Anthropic's "
                "infrastructure, not by the model, and a local endpoint has nowhere to run it. "
                "Remove it, or replace it with a custom tool your own client executes.".format(
                    name if isinstance(name, str) else "<unnamed>", declared))
        if not isinstance(name, str) or not name:
            raise AnthropicTranslationError("every tool needs a 'name'")
        function: Dict[str, Any] = {"name": name, "parameters": dict(schema)}
        description = tool.get("description")
        if isinstance(description, str) and description:
            function["description"] = description
        out.append({"type": "function", "function": function})
    return out


def tool_choice_to_openai(choice: Any) -> Tuple[Any, Optional[bool]]:
    """Anthropic ``tool_choice`` -> ``(openai_tool_choice, parallel_tool_calls)``.

    The table, which is small and entirely non-obvious::

        {"type": "auto"}              -> "auto"
        {"type": "any"}               -> "required"     # "any tool, but you must call one"
        {"type": "none"}              -> "none"
        {"type": "tool", "name": "f"} -> {"type": "function", "function": {"name": "f"}}

    ``any`` -> ``required`` is the pair a reader should check: Anthropic's ``any`` means *some* tool
    must be called, which is exactly OpenAI's ``required``, and not its ``auto``.

    ``disable_parallel_tool_use`` is returned separately because it lands on a different level of the
    OpenAI body — ``parallel_tool_calls`` is a sibling of ``tool_choice``, not a member of it — and
    with the sense inverted. ``None`` means the caller said nothing and the field is omitted."""
    if choice is None:
        return None, None
    if isinstance(choice, str):
        # Not Anthropic's shape, but a client that sends OpenAI's string form is unambiguous and
        # refusing it would be pedantry.
        if choice in ("auto", "none", "required"):
            return choice, None
        raise AnthropicTranslationError("unknown tool_choice {!r}".format(choice))
    if not _is_map(choice):
        raise AnthropicTranslationError("'tool_choice' must be an object")

    parallel: Optional[bool] = None
    if choice.get("disable_parallel_tool_use") is True:
        parallel = False
    elif choice.get("disable_parallel_tool_use") is False:
        parallel = True

    kind = choice.get("type")
    if kind == "auto":
        return "auto", parallel
    if kind == "any":
        return "required", parallel
    if kind == "none":
        return "none", parallel
    if kind == "tool":
        name = choice.get("name")
        if not isinstance(name, str) or not name:
            raise AnthropicTranslationError("tool_choice type='tool' needs a 'name'")
        return {"type": "function", "function": {"name": name}}, parallel
    raise AnthropicTranslationError("unknown tool_choice type {!r}".format(kind))


def messages_to_openai(body: Mapping[str, Any], *, model: Optional[str] = None,
                       allow_images: bool = False,
                       include_usage: bool = False) -> Dict[str, Any]:
    """An Anthropic ``POST /v1/messages`` body -> an OpenAI ``chat/completions`` body.

    ``body`` is never mutated; every container in the result is freshly built, so a gateway can hand
    the same parsed request to a logger and to this function without them interfering.

    Parameters
    ----------
    model:
        Replaces the client's ``model``. A Claude-SDK tool sends something like
        ``claude-sonnet-4-5``; the local server has exactly one model loaded and does not know that
        name. llama-server ignores the field entirely, but a gateway that knows what it loaded
        should say so — the name comes back in the response and ends up in the user's logs.
    allow_images:
        Translate ``image`` blocks instead of refusing them. Off by default; see the module
        docstring for the two reasons (the model may not be multimodal, and a ``url`` source turns
        the upstream into the fetcher).
    include_usage:
        Add ``stream_options: {"include_usage": true}`` to a streaming request. Off by default and
        deliberately: it is an OpenAI streaming extension, this repo has not verified that the
        installed llama.cpp build accepts it, and a server that validates unknown fields answers a
        request carrying it with a 400 — which would break streaming entirely in exchange for a
        token count the stream translator already degrades honestly without (see
        :attr:`OpenAIStreamToAnthropic.usage_basis`). Turn it on for an upstream known to support it.

    Raises
    ------
    AnthropicTranslationError
        For anything that cannot be expressed without lying: a missing ``max_tokens``, an image
        block without the opt-in, a server-side tool, a document block, an unknown block type. Each
        carries ``status`` and ``error_type`` for :func:`error_envelope`.
    """
    if not _is_map(body):
        raise AnthropicTranslationError("request body must be a JSON object")

    target_model = model if model else body.get("model")
    if not isinstance(target_model, str) or not target_model:
        raise AnthropicTranslationError("'model' is required")

    raw_messages = body.get("messages")
    if not _is_seq(raw_messages):
        raise AnthropicTranslationError("'messages' is required and must be a list")
    if not raw_messages:
        raise AnthropicTranslationError("'messages' must contain at least one message")

    # max_tokens is REQUIRED by Anthropic and optional in OpenAI. Enforcing it here rather than
    # letting it through keeps the two dialects honest in the direction that matters: a client that
    # forgot it gets Anthropic's error, not an unbounded local generation that runs until the
    # context fills.
    max_tokens = _as_int(body.get("max_tokens"))
    if max_tokens is None or max_tokens <= 0:
        raise AnthropicTranslationError(
            "'max_tokens' is required and must be a positive integer (Anthropic requires it on "
            "every /v1/messages request)")

    out: Dict[str, Any] = {"model": target_model, "max_tokens": max_tokens}
    messages: List[Dict[str, Any]] = []

    system_message = system_to_message(body.get("system"))
    if system_message is not None:
        messages.append(system_message)

    for entry in raw_messages:
        if not _is_map(entry):
            raise AnthropicTranslationError("every message must be an object")
        role = entry.get("role")
        if role == "system":
            # COMPATIBILITY AFFORDANCE, added because a real client broke on the strict reading.
            #
            # The Anthropic API is clear that a system prompt is the top-level `system` field and
            # that messages carry only 'user'/'assistant', so refusing a system-role message is
            # spec-correct. It is also useless: Claude Code sends one (observed on its
            # generate_session_title call), and a 400 there means the whole tool cannot talk to us
            # at all. Being right about the grammar while being unusable by the client this gateway
            # exists to serve is the wrong trade.
            #
            # So: hoist it into the system position instead of rejecting it. Downstream this is a
            # `system` message either way — `system_to_message` already produced one from the
            # top-level field — so an in-array system message simply appends there, preserving the
            # caller's ordering relative to the other turns. That is also what every
            # OpenAI-compatible shim does with the reverse mapping, so the round trip is stable.
            hoisted = system_to_message(entry.get("content"))
            if hoisted is not None:
                messages.append(hoisted)
            continue
        if role not in _ANTHROPIC_ROLES:
            raise AnthropicTranslationError(
                "message role {!r} is not valid: Anthropic messages are 'user' or 'assistant', "
                "and the system prompt is the top-level 'system' field".format(role))
        content = entry.get("content")
        if content is None:
            raise AnthropicTranslationError("message is missing its 'content'")
        if _is_seq(content) and not content:
            # Anthropic rejects an empty content array, and so must this: a turn that translates to
            # no OpenAI message at all would vanish from the conversation silently, which is the
            # one failure mode nothing downstream can detect.
            raise AnthropicTranslationError(
                "a {} message has an empty 'content' array; a turn with no content cannot be "
                "translated into anything the model would see".format(role))
        if role == "assistant":
            messages.extend(_assistant_message(content))
        else:
            messages.extend(_user_message(role, content, allow_images=allow_images))

    out["messages"] = messages

    stops = body.get("stop_sequences")
    if stops is not None:
        if not _is_seq(stops) or not all(isinstance(s, str) for s in stops):
            raise AnthropicTranslationError("'stop_sequences' must be a list of strings")
        if stops:
            out["stop"] = list(stops)

    temperature = _as_number(body.get("temperature"))
    if temperature is not None:
        out["temperature"] = temperature
    top_p = _as_number(body.get("top_p"))
    if top_p is not None:
        out["top_p"] = top_p
    top_k = _as_int(body.get("top_k"))
    if top_k is not None:
        # OpenAI has no top_k. llama.cpp accepts it as an extension on this endpoint, and a sampler
        # setting the caller explicitly chose is worth forwarding; a strict OpenAI-only server would
        # reject the unknown field, which is why this is documented rather than assumed.
        out["top_k"] = top_k

    if body.get("stream") is True:
        out["stream"] = True
        if include_usage:
            out["stream_options"] = {"include_usage": True}
    elif body.get("stream") is False:
        out["stream"] = False

    tools = tools_to_openai(body.get("tools"))
    if tools:
        out["tools"] = tools
    choice, parallel = tool_choice_to_openai(body.get("tool_choice"))
    if choice is not None:
        out["tool_choice"] = choice
    if parallel is not None:
        out["parallel_tool_calls"] = parallel

    return out


# =============================================================================================
# Response: OpenAI chat/completions -> Anthropic Message
# =============================================================================================
#: ``finish_reason`` -> ``stop_reason``. See the module docstring for the two rows that are
#: judgement rather than rename (the ``"stop"`` override when tool calls are present, and the
#: fallback for an unrecognised value).
STOP_REASON_MAP: Dict[str, str] = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "content_filter": "refusal",
}

#: What an unrecognised, missing or null ``finish_reason`` becomes on a COMPLETE response.
#: ``stop_reason`` is a closed enumeration in the Anthropic client's schema: an unknown value is not
#: a degraded response, it is an unparseable one.
DEFAULT_STOP_REASON: str = "end_turn"


def stop_reason_for(finish_reason: Any, *, has_tool_calls: bool = False) -> str:
    """One ``finish_reason`` -> one ``stop_reason``, applying the whole table in one place.

    ``has_tool_calls`` exists because llama.cpp has been observed to answer a tool-calling turn with
    ``finish_reason: "stop"``. A client that trusts ``stop_reason`` to decide whether to execute a
    tool would then never execute it — a silent failure in the one place agents cannot tolerate
    one — so the presence of tool calls in the body wins over the label on it."""
    if has_tool_calls:
        return "tool_use"
    if isinstance(finish_reason, str) and finish_reason:
        return STOP_REASON_MAP.get(finish_reason, DEFAULT_STOP_REASON)
    return DEFAULT_STOP_REASON


def _tool_calls_of(message: Mapping[str, Any]) -> List[Mapping[str, Any]]:
    """Tool calls off an OpenAI message, including the deprecated single-call spelling.

    ``function_call`` was OpenAI's first design and is still emitted by some proxies. Normalising it
    into the list shape here means the block builder below has exactly one case to handle."""
    calls = message.get("tool_calls")
    if _is_seq(calls):
        return [c for c in calls if _is_map(c)]
    legacy = message.get("function_call")
    if _is_map(legacy):
        return [{"id": None, "type": "function", "function": legacy}]
    return []


def _tool_use_block(call: Mapping[str, Any], *, position: int,
                    seed: str) -> Dict[str, Any]:
    """One OpenAI tool call -> one Anthropic ``tool_use`` block.

    ``arguments`` is a JSON *string* on the OpenAI side and an object on the Anthropic side, so it
    is parsed here. Three outcomes, each deliberate:

    * empty or whitespace -> ``{}``. A no-argument call is legitimate and llama.cpp spells it ``""``.
    * valid JSON object -> itself.
    * anything else -> :class:`AnthropicTranslationError` with a 502. This is the one place the
      response direction refuses rather than degrades, because the alternatives are worse: an empty
      ``input`` makes the client call the tool with no arguments, which is a silent wrong action,
      and Anthropic's schema has nowhere to put a raw string. A hard error at least tells the user
      the local model emitted a malformed call, which is a real and reportable model behaviour.
    """
    function = call.get("function") if _is_map(call.get("function")) else {}
    name = function.get("name")
    if not isinstance(name, str) or not name:
        raise AnthropicTranslationError(
            "the upstream returned a tool call with no function name", status=502)
    raw = function.get("arguments")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        payload: Any = {}
    elif _is_map(raw):
        payload = dict(raw)  # some proxies pre-parse the object; accept it rather than re-serialize
    elif isinstance(raw, str):
        try:
            payload = json.loads(raw)
        except ValueError:
            raise AnthropicTranslationError(
                "the upstream returned tool call {!r} whose arguments are not valid JSON. The "
                "local model emitted a malformed call; a stricter grammar (llama.cpp's "
                "--grammar/--json-schema) or a different template usually fixes it.".format(name),
                status=502) from None
        if not _is_map(payload):
            raise AnthropicTranslationError(
                "the upstream returned tool call {!r} whose arguments are valid JSON but not an "
                "object; Anthropic's tool_use.input must be an object".format(name), status=502)
        payload = dict(payload)
    else:
        raise AnthropicTranslationError(
            "the upstream returned tool call {!r} with arguments of type {}".format(
                name, type(raw).__name__), status=502)

    call_id = call.get("id")
    if not isinstance(call_id, str) or not call_id:
        call_id = _sanitize_id(None, prefix="toolu_", fallback_parts=(seed, name, position))
    return {"type": "tool_use", "id": call_id, "name": name, "input": payload}


def openai_to_messages(resp: Mapping[str, Any], *, model: str,
                       message_id: Optional[str] = None) -> Dict[str, Any]:
    """An OpenAI ChatCompletion -> an Anthropic Message.

    Only ``choices[0]`` is translated. Anthropic's Message has no representation for a second
    candidate: ``n > 1`` is not part of the ``/v1/messages`` API at all, so there is nothing to map
    the extra choices onto, and inventing a container for them would produce a body no Anthropic
    client can parse.

    The content block list is built in Anthropic's order — ``thinking``, then ``text``, then
    ``tool_use`` — and empty halves produce no block rather than an empty one. A response with
    nothing in it at all yields ``content: []``, which is valid and is what actually happened.

    The reasoning split is delegated to :func:`forgeloop.fleet.bench.split_generated`, which already
    handles the dedicated ``reasoning_content`` field, in-band ``<think>...</think>``, and the
    pre-filled-opener variant that emits only ``</think>``. See the module docstring for why there
    is not a second parser here.

    ``message_id`` overrides the synthesized id. When it is not given the id is derived from the
    upstream's ``chatcmpl-*`` id so a reply can be traced back to a line in the server log, and
    falls back to a hash of the response when the upstream gave no id — deterministic either way."""
    if not _is_map(resp):
        raise AnthropicTranslationError("upstream response was not a JSON object", status=502)

    choices = resp.get("choices")
    choice: Mapping[str, Any] = {}
    if _is_seq(choices):
        for candidate in choices:
            if _is_map(candidate):
                choice = candidate
                break
    message = choice.get("message") if _is_map(choice.get("message")) else {}

    generated = split_generated({"choices": [{"message": dict(message)}]})

    calls = _tool_calls_of(message)
    seed = str(resp.get("id") or "")
    blocks: List[Dict[str, Any]] = []
    if generated.reasoning.strip():
        # signature="" is not an oversight: Anthropic's signature attests that Anthropic produced
        # the thinking, and a local model cannot produce one. Named in UNSUPPORTED_FEATURES.
        blocks.append({"type": "thinking", "thinking": generated.reasoning, "signature": ""})
    if generated.visible:
        blocks.append({"type": "text", "text": generated.visible})
    for position, call in enumerate(calls):
        blocks.append(_tool_use_block(call, position=position, seed=seed))

    stop_sequence: Optional[str] = None
    for holder in (choice, resp):
        word = holder.get("stopping_word") if _is_map(holder) else None
        if isinstance(word, str) and word:
            stop_sequence = word
            break

    if stop_sequence is not None:
        stop_reason = "stop_sequence"
    else:
        stop_reason = stop_reason_for(choice.get("finish_reason"), has_tool_calls=bool(calls))

    usage = resp.get("usage") if _is_map(resp.get("usage")) else {}
    timings = resp.get("timings") if _is_map(resp.get("timings")) else {}
    # usage first, llama.cpp's own timings block second. Both are the server's count; neither is
    # ours. When there is neither, 0 means "the upstream did not say" — the Anthropic client's
    # schema requires an integer here, so the honest options are 0 or an unparseable response.
    input_tokens = _as_int(usage.get("prompt_tokens"))
    if input_tokens is None:
        input_tokens = _as_int(timings.get("prompt_n"))
    output_tokens = _as_int(usage.get("completion_tokens"))
    if output_tokens is None:
        output_tokens = _as_int(timings.get("predicted_n"))

    return {
        "id": message_id or _sanitize_id(
            resp.get("id"), prefix="msg_",
            fallback_parts=(model, generated.text, len(blocks))),
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": blocks,
        "stop_reason": stop_reason,
        "stop_sequence": stop_sequence,
        "usage": {"input_tokens": max(0, input_tokens or 0),
                  "output_tokens": max(0, output_tokens or 0)},
    }


# =============================================================================================
# Streaming: OpenAI SSE -> Anthropic SSE
# =============================================================================================
def sse_event(event: str, payload: Mapping[str, Any]) -> str:
    """One Anthropic SSE event, framed and ready to write to a socket.

    Anthropic names every event twice — once in the ``event:`` line and once as ``type`` inside the
    JSON — and its clients read the ``event:`` line. Both are emitted. The JSON is dumped compactly
    and, critically, with escaped control characters: a raw newline inside a ``data:`` payload would
    terminate the event early and hand the client half a message. ``json.dumps`` escapes them, which
    is the entire reason the payload is never hand-assembled."""
    return "event: {}\ndata: {}\n\n".format(
        event, json.dumps(dict(payload), ensure_ascii=False, separators=(",", ":")))


#: One Anthropic SSE event before it is framed: ``(event_name, payload)``.
#:
#: The state machine works in these pairs and :func:`sse_event` turns a pair into wire bytes,
#: because the two halves have different consumers. A gateway that writes its own
#: ``event:``/``data:`` frames — :class:`GatewayTranslator` exists for exactly that — wants the
#: pair and would otherwise have to parse back text this module had just produced; a gateway that
#: owns nothing but a socket wants the frame. Splitting them costs one list comprehension.
Event = Tuple[str, Dict[str, Any]]

#: ``[DONE]`` — OpenAI's end-of-stream sentinel, which is not JSON and must be matched literally.
SSE_DONE: str = "[DONE]"

_BLOCK_TEXT = "text"
_BLOCK_THINKING = "thinking"
_BLOCK_TOOL = "tool_use"


class OpenAIStreamToAnthropic:
    """Incremental translator from an OpenAI SSE stream to an Anthropic SSE stream.

    Feed it bytes-worth of decoded text as they arrive; it returns zero or more complete Anthropic
    SSE events each time. It is a state machine and not a transform because the two protocols
    disagree about structure, not spelling: OpenAI emits a flat run of interchangeable chunks,
    Anthropic emits a document with opened and closed blocks that its client parses positionally.

    Usage::

        stream = OpenAIStreamToAnthropic(model="fleet")
        for fragment in upstream_body:              # any size, any split
            for event in stream.feed(fragment):
                write(event)
        for event in stream.finish():               # closes whatever is still open
            write(event)

    :meth:`finish` is safe and necessary to call unconditionally: it is a no-op once the stream has
    already terminated itself with ``[DONE]``, and it is the ONLY thing standing between a dropped
    upstream connection and a client blocked forever on a ``content_block_stop``.

    **Guarantees.** Across any sequence of ``feed`` calls followed by one ``finish``:

    * exactly one ``message_start``, first, even if nothing was ever fed;
    * every ``content_block_start`` has a matching ``content_block_stop`` with the same index;
    * indices are assigned in the order blocks open, starting at 0, with no gaps;
    * exactly one ``message_delta`` and one ``message_stop``, last, in that order — unless the
      upstream sent an error object, in which case an ``error`` event terminates the stream
      instead, which is what Anthropic's own API does;
    * concatenating every ``text_delta`` reproduces the upstream's ``content`` exactly, and
      concatenating every ``input_json_delta`` reproduces each tool call's ``arguments`` exactly.

    **What it does not do.** It does not parse in-band ``<think>`` markers (a marker can split
    across chunks; see the module docstring), it does not emit ``signature_delta`` for thinking
    blocks (there is no signature), and it does not merge multiple upstream choices — ``choices[0]``
    is the stream, because Anthropic's protocol has one message."""

    def __init__(self, *, model: str, message_id: Optional[str] = None,
                 input_tokens: int = 0, emit_ping: bool = True) -> None:
        self.model: str = model
        self.emit_ping: bool = bool(emit_ping)
        #: Best known prompt-token count at ``message_start`` time. Usually 0: OpenAI reports usage
        #: at the END of a stream, and ``message_start`` is the first event out. The real number
        #: rides on ``message_delta``.
        self.input_tokens: int = max(0, int(input_tokens))
        #: ``"upstream"`` when a usage or timings block was seen, ``"chunk_count"`` when the output
        #: token count is the number of text fragments forwarded (one chunk is USUALLY one token and
        #: is not guaranteed to be), ``"none"`` when nothing was streamed at all.
        self.usage_basis: str = "none"
        #: Non-fatal oddities: an unparseable ``data:`` line, a tool-argument fragment that arrived
        #: before its id and name. The gateway can log these; they never abort the stream.
        self.warnings: List[str] = []
        #: The upstream error object, if the stream carried one.
        self.error: Optional[Dict[str, Any]] = None

        self._explicit_id = message_id
        self._buffer: str = ""
        self._started: bool = False
        self._finished: bool = False
        self._saw_done: bool = False
        self._message_id: Optional[str] = message_id
        self._next_index: int = 0
        self._open_key: Optional[Tuple[str, Any]] = None
        self._open_index: int = -1
        self._finish_reason: Optional[str] = None
        self._stop_sequence: Optional[str] = None
        self._tools: Dict[Any, Dict[str, str]] = {}
        self._upstream_output_tokens: Optional[int] = None
        self._upstream_input_tokens: Optional[int] = None
        self._text_deltas: int = 0

    # -- introspection --------------------------------------------------------------------------
    @property
    def finished(self) -> bool:
        """Has the Anthropic document been closed? ``feed`` returns nothing after this is true."""
        return self._finished

    @property
    def truncated(self) -> bool:
        """Did the stream end without the upstream saying why?

        True when the document was closed by :meth:`finish` with neither a ``finish_reason`` nor a
        ``[DONE]`` — i.e. the connection died mid-answer. The emitted ``stop_reason`` is ``null`` in
        that case, and this flag is how the gateway knows to log it as a failure rather than a turn.
        """
        return self._finished and self._finish_reason is None and not self._saw_done

    @property
    def message_id(self) -> Optional[str]:
        """The id put on ``message_start``; ``None`` until the first event is emitted."""
        return self._message_id

    # -- feeding --------------------------------------------------------------------------------
    def feed_events(self, chunk: str) -> List["Event"]:
        """Consume any fragment of the upstream body; return the ``(name, payload)`` pairs it made.

        ``chunk`` may be a whole line, several lines, or half of one. Line reassembly happens here
        because it is the only place that can do it: a ``data:`` line carrying a 4 KB tool-argument
        fragment will be split by TCP, and a translator that assumed whole lines would emit
        malformed JSON for exactly those requests — rare enough to pass a smoke test, common enough
        to break real tool use.

        Anything that is not a ``data:`` line is ignored: ``event:`` lines (OpenAI does not send
        them, but proxies do), ``id:`` and ``retry:`` lines, blank separators, and ``:`` comment
        keepalives. An unparseable ``data:`` payload is recorded in :attr:`warnings` and skipped
        rather than raised — one corrupt frame must not destroy a stream that is otherwise fine.

        One deliberate simplification: the SSE specification allows an event to be split over
        several ``data:`` lines that the client concatenates, and this parser treats each ``data:``
        line as a complete frame instead. No OpenAI-compatible server in this family emits the
        multi-line form — one JSON object per line is the whole convention — and supporting it would
        mean holding every frame until a blank line arrives, which adds a round trip of latency to
        the common case to serve a case that does not occur."""
        if self._finished or not chunk:
            return []
        self._buffer += chunk
        out: List[Event] = []
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            out.extend(self._line(line))
            if self._finished:
                # Everything after [DONE] or an error is the upstream's business, not the client's.
                self._buffer = ""
                break
        return out

    def feed(self, sse_line: str) -> List[str]:
        """:meth:`feed_events`, framed as Anthropic SSE text ready to write to a socket.

        The method a gateway that owns the socket calls. It is line-buffered exactly as
        :meth:`feed_events` is — the parameter is named for the common case and is under no
        obligation to actually be one line."""
        return [sse_event(name, payload) for name, payload in self.feed_events(sse_line)]

    def push(self, chunk: Mapping[str, Any]) -> List["Event"]:
        """Consume one ALREADY-PARSED OpenAI chunk dict; return the pairs it produced.

        The entry point for a gateway that parses the upstream SSE itself —
        ``forgeloop.fleet.gateway.server.iter_sse_chunks`` does, lazily, as the bytes arrive — so
        that a chunk is not serialized back to text just to be parsed again here. ``[DONE]`` has no
        dict form, so a caller on this path ends the stream with :meth:`finish_events` rather than
        by pushing a sentinel."""
        if self._finished or not _is_map(chunk):
            return []
        return self._chunk(chunk)

    def _line(self, raw: str) -> List["Event"]:
        line = raw.strip()
        if not line or line.startswith(":"):
            return []
        if not line.startswith("data:"):
            return []
        payload = line[len("data:"):].strip()
        if not payload:
            return []
        if payload == SSE_DONE:
            self._saw_done = True
            return self.finish_events()
        try:
            obj = json.loads(payload)
        except ValueError:
            self.warnings.append("skipped an SSE data line that was not valid JSON")
            return []
        if not _is_map(obj):
            self.warnings.append("skipped an SSE data line that was not a JSON object")
            return []
        return self._chunk(obj)

    # -- chunk handling -------------------------------------------------------------------------
    def _chunk(self, obj: Mapping[str, Any]) -> List["Event"]:
        out: List[Event] = []
        err = obj.get("error")
        if _is_map(err):
            return self._fail(dict(err))

        out.extend(self._start(obj))
        self._capture_usage(obj)

        choice = self._choice(obj)
        if choice is not None:
            reason = choice.get("finish_reason")
            if isinstance(reason, str) and reason:
                self._finish_reason = reason
            word = choice.get("stopping_word")
            if isinstance(word, str) and word:
                self._stop_sequence = word

            delta = choice.get("delta") if _is_map(choice.get("delta")) else {}

            # Order within one chunk is reasoning -> content -> tool calls, which is the order a
            # reasoning model produces them and therefore the order the blocks must open in.
            thought = self._reasoning_of(delta)
            if thought:
                out.extend(self._ensure(
                    (_BLOCK_THINKING, None),
                    {"type": "thinking", "thinking": ""}))
                out.append(("content_block_delta", {
                    "type": "content_block_delta", "index": self._open_index,
                    "delta": {"type": "thinking_delta", "thinking": thought}}))
                self._text_deltas += 1

            body = delta.get("content")
            if isinstance(body, str) and body:
                out.extend(self._ensure(
                    (_BLOCK_TEXT, None), {"type": "text", "text": ""}))
                out.append(("content_block_delta", {
                    "type": "content_block_delta", "index": self._open_index,
                    "delta": {"type": "text_delta", "text": body}}))
                self._text_deltas += 1

            out.extend(self._tool_deltas(delta))

        return out

    @staticmethod
    def _choice(obj: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
        """``choices[0]``, tolerating the usage-only final chunk whose ``choices`` is ``[]``.

        Prefers the entry whose ``index`` is 0 and falls back to the first object, because a server
        that streams a single completion may or may not bother to label it."""
        choices = obj.get("choices")
        if not _is_seq(choices):
            return None
        first: Optional[Mapping[str, Any]] = None
        for entry in choices:
            if not _is_map(entry):
                continue
            if first is None:
                first = entry
            if _as_int(entry.get("index")) == 0:
                return entry
        return first

    @staticmethod
    def _reasoning_of(delta: Mapping[str, Any]) -> str:
        """The chain-of-thought fragment on a streamed delta, under whichever name it arrived.

        The field list is :data:`forgeloop.fleet.bench.REASONING_FIELDS`, imported rather than
        restated so a third spelling only has to be learned once."""
        for key in REASONING_FIELDS:
            value = delta.get(key)
            if isinstance(value, str) and value:
                return value
        return ""

    def _tool_deltas(self, delta: Mapping[str, Any]) -> List["Event"]:
        """Streamed tool calls -> ``tool_use`` blocks and ``input_json_delta`` fragments.

        OpenAI sends the id and name once, on the first fragment for a given ``index``, and then
        sends argument text with nothing else. So the id/name are remembered per index and the
        Anthropic block is opened when that index is first seen. Anthropic's protocol has no
        equivalent of OpenAI's index, only the position of the block, which is why the two are kept
        in a map rather than assumed equal — a stream that opens tool index 1 before index 0 still
        produces correctly indexed blocks."""
        calls = delta.get("tool_calls")
        if not _is_seq(calls):
            return []
        out: List[Event] = []
        for entry in calls:
            if not _is_map(entry):
                continue
            # Coerced to an int rather than used raw: the value is upstream JSON, and a dict lookup
            # on an unhashable one (a list, an object) would raise TypeError inside the stream.
            key: Any = _as_int(entry.get("index"))
            if key is None:
                key = len(self._tools)
            function = entry.get("function") if _is_map(entry.get("function")) else {}

            known = self._tools.get(key)
            if known is None:
                call_id = entry.get("id")
                name = function.get("name")
                if not isinstance(call_id, str) or not call_id:
                    call_id = "toolu_" + short_hash(self._message_id or self.model, key)
                if not isinstance(name, str) or not name:
                    name = ""
                    self.warnings.append(
                        "a tool-call fragment arrived before its function name; the tool_use block "
                        "was opened with an empty name")
                known = {"id": call_id, "name": name}
                self._tools[key] = known

            out.extend(self._ensure(
                (_BLOCK_TOOL, key),
                {"type": "tool_use", "id": known["id"], "name": known["name"], "input": {}}))

            arguments = function.get("arguments")
            if isinstance(arguments, str) and arguments:
                out.append(("content_block_delta", {
                    "type": "content_block_delta", "index": self._open_index,
                    "delta": {"type": "input_json_delta", "partial_json": arguments}}))
        return out

    def _capture_usage(self, obj: Mapping[str, Any]) -> None:
        """Remember whatever the upstream said about token counts, from either field it uses."""
        usage = obj.get("usage") if _is_map(obj.get("usage")) else {}
        timings = obj.get("timings") if _is_map(obj.get("timings")) else {}
        completion = _as_int(usage.get("completion_tokens"))
        if completion is None:
            completion = _as_int(timings.get("predicted_n"))
        prompt = _as_int(usage.get("prompt_tokens"))
        if prompt is None:
            prompt = _as_int(timings.get("prompt_n"))
        if completion is not None:
            self._upstream_output_tokens = completion
        if prompt is not None:
            self._upstream_input_tokens = prompt

    # -- block bookkeeping ----------------------------------------------------------------------
    def _ensure(self, key: Tuple[str, Any], block: Mapping[str, Any]) -> List["Event"]:
        """Make ``key`` the open block, closing whatever else was open first."""
        if self._open_key == key:
            return []
        out = self._close_block()
        index = self._next_index
        self._next_index += 1
        self._open_key = key
        self._open_index = index
        out.append(("content_block_start", {
            "type": "content_block_start", "index": index, "content_block": dict(block)}))
        return out

    def _close_block(self) -> List["Event"]:
        if self._open_key is None:
            return []
        index = self._open_index
        self._open_key = None
        self._open_index = -1
        return [("content_block_stop", {"type": "content_block_stop", "index": index})]

    def _start(self, obj: Optional[Mapping[str, Any]] = None) -> List["Event"]:
        """Emit ``message_start`` (and one ``ping``) exactly once, as late as possible.

        As late as possible because the upstream's own id is worth having in the Anthropic id, and
        it only arrives with the first chunk. Once, because an Anthropic client treats a second
        ``message_start`` as a protocol error."""
        if self._started:
            return []
        self._started = True
        if self._message_id is None:
            upstream = obj.get("id") if _is_map(obj) else None
            self._message_id = _sanitize_id(
                upstream, prefix="msg_", fallback_parts=(self.model, "stream"))
        events: List[Event] = [("message_start", {
            "type": "message_start",
            "message": {
                "id": self._message_id,
                "type": "message",
                "role": "assistant",
                "model": self.model,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": self.input_tokens, "output_tokens": 0},
            }})]
        if self.emit_ping:
            events.append(("ping", {"type": "ping"}))
        return events

    def _fail(self, error: Mapping[str, Any]) -> List["Event"]:
        """Terminate the document with an ``error`` event, the way Anthropic's own API does.

        Open blocks are closed first so a client that is mid-parse is left in a consistent state,
        but no ``message_delta``/``message_stop`` follows: an errored stream did not produce a
        message, and claiming a stop reason for it would be a fabrication."""
        payload = dict(error)
        kind = payload.get("type")
        if not isinstance(kind, str) or not kind:
            payload["type"] = "api_error"
        if not isinstance(payload.get("message"), str):
            payload["message"] = "the upstream reported an error"
        self.error = payload
        out = self._close_block()
        out.append(("error", {"type": "error", "error": payload}))
        self._finished = True
        self._buffer = ""
        return out

    # -- termination ----------------------------------------------------------------------------
    def finish_events(self) -> List["Event"]:
        """Close the document. Idempotent, and safe to call on a stream that never started.

        Called by ``[DONE]`` and by the gateway when the upstream connection ends. The
        ``stop_reason`` it reports distinguishes three endings, and the distinction is the point:

        ==============================  ===================  ==================================
        ending                          stop_reason          why
        ==============================  ===================  ==================================
        a ``finish_reason`` was seen    the mapped value     the server said why it stopped
        ``[DONE]`` but no reason        ``end_turn``         the server said it was done
        neither (connection dropped)    ``null``             the turn did not end; it was cut
        ==============================  ===================  ==================================

        The third row is why this method exists. Emitting ``end_turn`` there would tell an agent
        that a truncated answer is a complete one, and the agent would act on half a sentence.
        """
        if self._finished:
            return []
        out: List[Event] = self._start()
        out.extend(self._close_block())

        if self._stop_sequence is not None:
            stop_reason: Optional[str] = "stop_sequence"
        elif self._finish_reason is not None:
            stop_reason = stop_reason_for(self._finish_reason,
                                          has_tool_calls=bool(self._tools))
        elif self._saw_done:
            stop_reason = "tool_use" if self._tools else DEFAULT_STOP_REASON
        else:
            stop_reason = None

        if self._upstream_output_tokens is not None:
            output_tokens = self._upstream_output_tokens
            self.usage_basis = "upstream"
        elif self._text_deltas:
            output_tokens = self._text_deltas
            self.usage_basis = "chunk_count"
            self.warnings.append(
                "no usage block in the stream: output_tokens is the streamed fragment count, "
                "which is usually but not always one token per fragment")
        else:
            output_tokens = 0
            self.usage_basis = "none"

        usage: Dict[str, Any] = {"output_tokens": max(0, output_tokens)}
        if self._upstream_input_tokens is not None:
            usage["input_tokens"] = max(0, self._upstream_input_tokens)
        elif self.input_tokens:
            usage["input_tokens"] = self.input_tokens

        out.append(("message_delta", {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": self._stop_sequence},
            "usage": usage}))
        out.append(("message_stop", {"type": "message_stop"}))
        self._finished = True
        self._buffer = ""
        return out

    def finish(self) -> List[str]:
        """:meth:`finish_events`, framed as Anthropic SSE text. Idempotent, like what it wraps.

        Call it unconditionally when the upstream body ends. It is the only thing that closes a
        document the upstream abandoned, and a client waiting on a ``content_block_stop`` that never
        arrives does not time out — it hangs."""
        return [sse_event(name, payload) for name, payload in self.finish_events()]


# =============================================================================================
# The adapter the gateway's HTTP half asks for
# =============================================================================================
class GatewayTranslator:
    """This module's three mappings, bound to one model, behind the names the gateway looks for.

    :mod:`forgeloop.fleet.gateway.server` takes a ``translator`` object and calls three methods on
    it — ``to_openai_request``, ``from_openai_response``, ``to_anthropic_events``. Those are the
    HTTP layer's names for the seam, and they are not this module's names, because this module is
    named after the two API dialects it maps between and the gateway is named after the direction
    data flows through it. Both spellings are right in their own file, so the adapter lives here
    rather than either name being bent to the other.

    It also carries the state the free functions take as keyword arguments — the local model's
    name, and whether images are allowed — because the gateway has that configuration once, at
    construction, and should not repeat it on every request.

    ``to_anthropic_events`` is **a generator, and must stay one.** It is handed the gateway's lazy
    iterator of upstream chunks and its output is written to the client socket as it yields, so one
    ``list(chunks)`` anywhere in it would turn streaming into buffering end to end — with byte-
    identical output, which is why no test can catch it and this paragraph exists instead."""

    def __init__(self, *, model: str, allow_images: bool = False,
                 include_usage: bool = False, emit_ping: bool = True) -> None:
        self.model = model
        self.allow_images = bool(allow_images)
        self.include_usage = bool(include_usage)
        self.emit_ping = bool(emit_ping)

    def to_openai_request(self, body: Mapping[str, Any]) -> Dict[str, Any]:
        """Anthropic ``/v1/messages`` body -> OpenAI ``chat/completions`` body."""
        return messages_to_openai(body, model=self.model, allow_images=self.allow_images,
                                  include_usage=self.include_usage)

    def from_openai_response(self, body: Mapping[str, Any]) -> Dict[str, Any]:
        """OpenAI ChatCompletion -> Anthropic Message."""
        return openai_to_messages(body, model=self.model)

    def to_anthropic_events(self, chunks):
        """Lazily map parsed OpenAI chunks to ``(event_name, payload)`` pairs.

        One :class:`OpenAIStreamToAnthropic` per call, so two concurrent requests through the same
        translator cannot share block indices — the gateway holds one translator for the whole
        process, and a state machine on ``self`` would interleave two users' streams into one
        unparseable document.

        The closing events are emitted on both endings a client can survive: a clean end of the
        upstream iterator, and an exception from it (the model server died mid-answer), where they
        are yielded before the exception is re-raised so the client gets a terminated message rather
        than a hang.

        The third ending is handled by NOT handling it. When the consumer stops reading — the client
        disconnected — Python throws ``GeneratorExit`` in here, and there is nobody left to send a
        ``message_stop`` to. ``GeneratorExit`` derives from ``BaseException`` rather than
        ``Exception``, so the clause below deliberately does not catch it and the generator simply
        ends. This is why the closing events are *not* in a ``finally``: yielding from a ``finally``
        while a ``GeneratorExit`` is unwinding raises ``RuntimeError: generator ignored
        GeneratorExit``, turning a client that hung up into an exception in the gateway."""
        stream = OpenAIStreamToAnthropic(model=self.model, emit_ping=self.emit_ping)
        try:
            for chunk in chunks:
                for event in stream.push(chunk):
                    yield event
        except Exception:
            for event in stream.finish_events():
                yield event
            raise
        for event in stream.finish_events():
            yield event
