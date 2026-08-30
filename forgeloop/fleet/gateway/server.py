"""The fleet gateway — an authenticated local front door in front of a running llama-server.

``forgeloop fleet serve`` launches ``llama-server`` on loopback and gets, for free, an
OpenAI-compatible surface at ``http://127.0.0.1:PORT/v1`` and a ``--api-key`` flag. So the obvious
question is why this module exists at all instead of pointing OpenCode at llama-server directly.
There are exactly three answers, and every one of them is a thing llama-server structurally cannot
do. If a fourth reason is ever needed, it belongs here; if these three ever stop being true, this
module should be deleted rather than kept for the sake of symmetry.

1. **Live key revocation.** ``llama-server`` reads ``--api-key`` / ``--api-key-file`` **once, at
   startup**, into an in-memory list. Revoking a key therefore means restarting the server, which
   means unloading and reloading the weights — thirty seconds to several minutes of a machine doing
   nothing, and every other client dropped, because one API key leaked into a pasted log. The
   gateway asks a keystore on **every request**, so a revoked key stops working on the next request
   with no restart and no interruption to anyone else. That is the difference between a credential
   system a user will actually rotate and one they will not.

2. **The Anthropic-shaped endpoint.** A large amount of good software is written against the
   Anthropic SDK and speaks ``POST /v1/messages`` with ``x-api-key``, a ``system`` string beside the
   message list, and a stream of named SSE events (``message_start``, ``content_block_delta``,
   ``message_stop``). ``llama-server`` speaks none of that and never will — it is an OpenAI-shaped
   server by design. This module owns the HTTP plumbing for ``/v1/messages``; a **sibling module
   owns the actual translation** (see :class:`Translator`), because request/response shape mapping
   is a pure function over dictionaries and has no business being tangled up with sockets.

3. **Per-key usage accounting.** ``llama-server`` knows how many tokens it produced. It does not
   know *who* asked, because to it every request is the same anonymous caller holding the same
   single key. The gateway is the only component that sees identity and traffic at the same time,
   so it is the only place per-key counters can be kept (:class:`UsageRecord`, :meth:`Gateway.usage`).

Everything else here follows from being a proxy that sits on an authentication boundary.

**The upstream is fixed at construction. Full stop.** :class:`Gateway` takes one
``upstream_base_url``, validates that it is loopback, and stores it. No URL, host, path or scheme
from a request body, a header, a query string or a request target ever reaches the outbound call —
the outbound path is picked from :data:`UPSTREAM_PATHS`, a frozen set, by the router, and
:class:`HttpUpstream` refuses any path that is not a member of it. That makes "can this be turned
into an open forward proxy for arbitrary URLs" not a question about how carefully the routing code
was written but a question about whether a string is in a frozenset. An absolute-form request line
(``POST http://example.com/v1/chat/completions HTTP/1.1`` — a literal forward-proxy request, which
``http.server`` hands to the handler verbatim in ``self.path``) is rejected before routing, and
``CONNECT`` is refused by name.

**Streaming is the feature, not a mode.** ``stream: true`` is how every chat client renders tokens
as they arrive, and a proxy that buffers a response and re-emits it at the end converts a model
producing its first token in 200 ms into a UI that shows nothing for thirty seconds and then
everything at once. The relay here is incremental by construction:

  * the upstream body is pulled with ``HTTPResponse.read1`` and never ``read`` — ``read(n)`` on a
    chunked response **blocks until it has n bytes**, which is precisely the buffering this module
    exists to avoid, and it is the single easiest way to write a "streaming" proxy that does not
    stream;
  * each piece is written and flushed immediately, framed as one HTTP chunk;
  * ``Accept-Encoding: identity`` is sent upstream so nothing can arrive gzipped (a compressor is a
    buffer wearing a disguise);
  * ``TCP_NODELAY`` is set on the client socket, because Nagle's algorithm exists specifically to
    hold small writes back and an SSE token is a small write;
  * the upstream's ``Content-Type`` is relayed rather than invented, so ``text/event-stream`` stays
    ``text/event-stream``.

The only assertion that proves any of this is one that observes a client receiving a chunk *before
the upstream has finished producing the response*, which is what ``tests/test_fleet_gateway.py``
does with a gated fake upstream. Response-body equality proves nothing.

**Honest limitations, stated up front.**

* ``/health`` reports that *the gateway* is listening and able to answer. It deliberately does not
  ask the upstream (see :meth:`_GatewayHandler._handle_health`), so a green ``/health`` with a dead
  model is a reachable state. ``GET /v1/models`` is the authenticated probe that answers "is a model
  actually loaded".
* Usage counters live in this process and die with it. The gateway does not persist them, because
  the keystore owns durable state and a proxy that quietly writes files is a proxy that surprises
  people. Token counts are recorded only when the upstream volunteers a ``usage`` block; streaming
  responses usually do not, so ``UsageRecord.completion_tokens`` under-counts and says so rather
  than estimating.
* Request bodies are buffered in memory up to :data:`DEFAULT_MAX_BODY_BYTES` before being forwarded.
  Streaming the request body straight through would be better for very large embedding batches and
  worse for everything else: a client that stalls halfway through a body would hold an upstream
  connection open for as long as it liked. Bounded buffering is the safer trade and is named here so
  nobody has to discover it from a memory graph.
* The gateway does not compare API keys. It asks the keystore, and the keystore is where
  ``hmac.compare_digest`` and the stored hashes live. What this module can and does guarantee is
  that a *failure* costs about the same work regardless of why it failed (:func:`_equalize`) and
  that the answer is byte-identical for a missing, malformed, unknown and revoked key.
* There is no TLS here. The listener is plaintext HTTP because its default address is ``127.0.0.1``,
  where TLS protects against nothing that plaintext does not (a process that can read your loopback
  traffic can read your process memory). Binding to a routable address is possible, gated, and
  documented in :meth:`Gateway.exposure_notice` as what it is: plaintext credentials on a LAN.

PURE STDLIB.
"""
from __future__ import annotations

import hashlib
import hmac
import http.client
import http.server
import ipaddress
import json
import os
import re
import socket
import socketserver
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    Union,
    runtime_checkable,
)

from forgeloop.fleet.keys import redact_keys
from forgeloop.fleet.security import is_credential_like
from forgeloop.fleet.types import FleetError

# =============================================================================================
# Policy constants
# =============================================================================================
#: The default bind address, and the only one that needs no argument, no flag and no explanation.
#: Everything else is an exposure decision — see :meth:`Gateway.exposure_notice`.
DEFAULT_HOST: str = "127.0.0.1"

#: The exact set of upstream paths this gateway will ever dial. :class:`HttpUpstream` refuses
#: anything else, which is what makes "could this be an open proxy?" a set-membership question
#: rather than a code-review question. Adding a route means adding it here on purpose.
UPSTREAM_PATHS: frozenset = frozenset({
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/embeddings",
    "/v1/models",
})

#: The CLIENT-facing routes that read a request body. A separate set from :data:`UPSTREAM_PATHS`
#: because they answer a different question and are not the same list: ``/v1/messages`` is a client
#: route with a body that this gateway never dials, and ``/v1/models`` is an upstream path with no
#: body. Used by :meth:`_GatewayHandler._dispatch` to decide, before a single response byte is
#: written, whether the connection can be reused — a body that will not be read is a body that stays
#: in the socket, and a reused connection then starts parsing in the middle of it.
BODY_ROUTES: frozenset = frozenset({
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/embeddings",
    "/v1/messages",
})

#: Seconds allowed for the TCP connect to the upstream. The upstream is a child process on
#: loopback, so a connect that takes longer than this is not slow, it is gone — a real loopback
#: connect completes in microseconds or fails immediately with ECONNREFUSED. A policy prior, not a
#: measurement.
DEFAULT_CONNECT_TIMEOUT_S: float = 10.0

#: Seconds of **silence** allowed on the upstream socket. This is an inactivity budget, not a
#: total-duration budget: it is applied as a socket timeout, so a generation that streams tokens for
#: ten minutes never trips it while a server that wedges trips it after this long. Ten minutes is
#: deliberately generous because a large model doing prefill on a CPU-offloaded context can be quiet
#: for minutes before its first token, and killing that request would be worse than waiting. A
#: policy prior.
DEFAULT_READ_TIMEOUT_S: float = 600.0

#: Seconds an idle keep-alive connection is held before the gateway closes it. Editor plugins park
#: connections; without this, parked connections would occupy worker slots forever. A policy prior.
DEFAULT_IDLE_TIMEOUT_S: float = 90.0

#: Concurrent connections served at once. An editor plugin opens a handful (completion, chat,
#: embeddings), a browser tab opens several more, and a couple of agent frameworks on top of that
#: still fits comfortably. **At the bound the gateway answers 503 immediately with ``Retry-After``
#: rather than queueing**: a request queued behind a sixty-second generation is indistinguishable
#: from a hang, and a client that is told "busy" can retry while a client that is hung cannot. A
#: policy prior, not a measurement.
DEFAULT_MAX_WORKERS: int = 32

#: How long a connection may wait for a free worker slot before it is refused. Long enough that a
#: burst which clears in milliseconds is served, short enough that nobody experiences it as a hang.
DEFAULT_OVERFLOW_WAIT_S: float = 0.25

#: Largest request body accepted, in bytes. A policy limit rather than a measurement: far above any
#: real chat turn or embedding batch, while still bounding what one authenticated client can make
#: the gateway allocate at once. Exceeding it is a 413 that names the limit.
DEFAULT_MAX_BODY_BYTES: int = 64 * 1024 * 1024

#: Ceiling on a single relay read, not a batch size. ``read1`` returns whatever has already arrived,
#: so a 3-byte SSE delta is forwarded as 3 bytes; this only caps the largest single copy.
RELAY_CHUNK_BYTES: int = 65536

#: Largest response body the gateway will keep a copy of purely to parse a ``usage`` block out of
#: it. Above this the bytes are still relayed — only the accounting is skipped, because holding a
#: 200 MB embedding response in memory to count tokens would be a worse bug than missing counters.
USAGE_PARSE_LIMIT_BYTES: int = 1024 * 1024

#: Longest single SSE line tolerated from the upstream while re-framing events for
#: ``/v1/messages``. A server that sends a megabyte without a newline is malfunctioning, and an
#: unbounded line assembler is an unbounded allocation.
MAX_SSE_LINE_BYTES: int = 4 * 1024 * 1024

#: How often :meth:`Gateway.stop` re-checks whether in-flight requests have finished, and how often
#: the accept loop wakes to notice a shutdown. Small because test suites start and stop many
#: gateways and a 0.5 s teardown times thirty tests is fifteen seconds of nothing.
POLL_INTERVAL_S: float = 0.05

#: The ``Server:`` header. Fixed rather than ``http.server``'s default, which announces the exact
#: Python and ``BaseHTTP`` versions to anyone who asks — free reconnaissance in exchange for nothing.
SERVER_TOKEN: str = "forgeloop-fleet-gateway"

#: The bucket usage is recorded under when authentication is disabled.
ANONYMOUS_KEY_ID: str = "anonymous"

#: The bucket used when a keystore accepts a key but will not say which one it was. Never the key.
UNKNOWN_KEY_ID: str = "unknown"

#: The one and only answer to a failed authentication, byte-identical for a missing header, a
#: malformed header, an unknown key and a revoked key. A message that distinguishes them is an
#: oracle: "unknown key" versus "revoked key" tells an attacker which of their guesses was once real.
AUTH_FAILED_MESSAGE: str = (
    "invalid api key — send it as 'Authorization: Bearer <key>' or 'x-api-key: <key>'"
)

#: Appended to :data:`AUTH_FAILED_MESSAGE` when the caller put a key in the query string. This
#: reveals nothing the caller does not already know (they typed it), and without it the user stares
#: at a 401 while looking straight at a key they believe they sent.
QUERY_KEY_REFUSED_HINT: str = (
    "a key was supplied in the query string and was ignored: query strings are written to server "
    "logs, browser history and proxy logs, so this gateway never accepts one — resend it as a header"
)

#: Query parameter names that are treated as an attempted (and refused) credential.
QUERY_KEY_PARAMS: Tuple[str, ...] = ("api_key", "api-key", "key", "access_token")


# =============================================================================================
# Errors
# =============================================================================================
class GatewayError(FleetError):
    """A gateway that cannot be configured or started safely.

    Raised at construction (a non-loopback upstream, a routable bind without the flag or without a
    key, ``require_auth`` with no keystore) and by :class:`HttpUpstream` when asked for a path
    outside :data:`UPSTREAM_PATHS`. It is deliberately a *configuration* error and never a
    per-request error: a request failure is an HTTP status with an SDK-shaped envelope, because the
    client is a program that needs a machine-readable answer, not a Python traceback.

    Its message never contains a key. Nothing in this module puts a credential into an exception,
    a repr, a log line or a JSON body — see the module docstring."""


# =============================================================================================
# The three seams: keystore, translator, upstream
# =============================================================================================
@runtime_checkable
class KeyStoreLike(Protocol):
    """What the gateway needs from a keystore, which is startlingly little.

    ``verify(presented) -> record | None``. A truthy return authorizes the request; ``None`` or any
    falsey value denies it. The record is opaque to the gateway except that it will look for a
    ``key_id`` / ``id`` attribute (or mapping entry) to label usage counters with — and if it finds
    none it uses :data:`UNKNOWN_KEY_ID` rather than, under any circumstance, the key itself.

    A **plain callable** with the same signature is also accepted, so a test can pass a lambda and
    the CLI can pass ``store.authenticate`` if the keystore spells its verifier differently. That is
    the whole contract: the gateway does not enumerate keys, does not read the keystore file, and
    does not hold plaintext. Hashing, ``hmac.compare_digest`` and revocation semantics belong to the
    keystore, which is a sibling module for exactly that reason.

    Two optional extras, used only when present:

    * ``active_count() -> int`` (or ``__len__``, or ``list()``/``list_keys()`` returning a sized
      collection) — asked once, at :meth:`Gateway.start`, and only when binding to a routable
      address, to enforce "never publish an unauthenticated model to a network". If none of those
      answer, the remote bind is **refused**, because the only safe response to "I cannot confirm
      there is a key" is not to open the port.
    * nothing else. Usage accounting lives in the gateway."""

    def verify(self, presented: str) -> Any:  # pragma: no cover - protocol
        ...


class Translator(Protocol):
    """The Anthropic <-> OpenAI shape mapping, owned by a sibling module.

    The split is deliberate and load-bearing: **this module owns HTTP, the translator owns
    dictionaries.** Everything the translator does is a pure function over parsed JSON, which means
    it can be tested exhaustively against recorded payloads with no sockets, and this module can be
    tested for streaming behaviour with a translator that does nothing interesting.

    Three methods. The first name given is canonical; the aliases exist because the translator is
    written in parallel with this file against this docstring, and a reasonable spelling difference
    should not be a 500:

    * ``to_openai_request(body) -> Mapping`` (aliases ``anthropic_to_openai``,
      ``translate_request``) — an Anthropic ``/v1/messages`` body in, an OpenAI
      ``/v1/chat/completions`` body out. Whatever it returns is what gets sent upstream; the gateway
      does not add to it or second-guess it beyond forcing ``stream`` to match what the client asked
      for, because a translator that flipped streaming on or off would silently break the client's
      framing.
    * ``from_openai_response(body) -> Mapping`` (aliases ``openai_to_anthropic``,
      ``translate_response``) — a non-streaming completion in, an Anthropic ``Message`` out.
    * ``to_anthropic_events(chunks) -> Iterator[(event_name, payload)]`` (aliases ``stream_events``,
      ``translate_stream``) — OPTIONAL. Parsed OpenAI SSE chunk dicts in, named Anthropic SSE events
      out. Absent means ``stream: true`` on ``/v1/messages`` answers 501 with an Anthropic-shaped
      envelope rather than pretending.

    **The streaming method must be a generator.** It is handed a lazy iterator and its output is
    written to the socket as it yields. If it materializes its input into a list — one ``list(...)``,
    one ``for`` loop that collects — streaming is dead end to end and every test in this file still
    passes, because the bytes are identical and only the timing changed. This module cannot enforce
    that, so it is written down here instead."""

    def to_openai_request(self, body: Mapping[str, Any]) -> Mapping[str, Any]:  # pragma: no cover
        ...

    def from_openai_response(self, body: Mapping[str, Any]) -> Mapping[str, Any]:  # pragma: no cover
        ...


#: Method names looked for on a :class:`Translator`, canonical spelling first.
_TO_OPENAI_NAMES: Tuple[str, ...] = ("to_openai_request", "anthropic_to_openai", "translate_request")
_FROM_OPENAI_NAMES: Tuple[str, ...] = ("from_openai_response", "openai_to_anthropic",
                                       "translate_response")
_TO_EVENTS_NAMES: Tuple[str, ...] = ("to_anthropic_events", "stream_events", "translate_stream")


def _translator_method(translator: Any, names: Sequence[str]) -> Optional[Callable[..., Any]]:
    """First callable attribute of ``translator`` named in ``names``, or ``None``."""
    for name in names:
        fn = getattr(translator, name, None)
        if callable(fn):
            return fn
    return None


# =============================================================================================
# Addresses
# =============================================================================================
def is_loopback_host(host: str) -> bool:
    """Is ``host`` an address that only this machine can reach? Conservative: unknown names are not.

    Real parsing via :mod:`ipaddress` rather than a ``startswith("127.")`` check, because the
    loopback block is ``127.0.0.0/8`` (``127.5.5.5`` is loopback) and IPv6 loopback is ``::1`` and
    neither is what a prefix test says. ``0.0.0.0`` and ``::`` parse fine and are correctly NOT
    loopback — they are the addresses that publish a server to every interface, which is the exact
    case this function exists to catch.

    ``localhost`` is accepted on the standard assumption that it resolves into the loopback block.
    That is an assumption about the machine's name resolution, not a fact this function verifies, and
    it is the one place here that could be wrong on a host with a hostile ``hosts`` file. Any other
    name returns ``False`` without a DNS lookup: resolving it would make an address check depend on
    the network, and a wrong answer in the cautious direction costs a configuration error while a
    wrong answer in the other direction publishes a model."""
    h = str(host or "").strip().strip("[]").lower()
    if not h:
        return False
    if h in ("localhost", "localhost.localdomain", "ip6-localhost"):
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def normalize_upstream(base_url: str) -> Tuple[str, str, int]:
    """Validate ``base_url`` and split it into ``(scheme, host, port)``. Loopback only.

    Accepts both spellings that exist in this codebase — the server root
    (``http://127.0.0.1:11455``) and the OpenAI base (``http://127.0.0.1:11455/v1``) — and discards
    any path either way, because the outbound path is chosen from :data:`UPSTREAM_PATHS` and never
    composed from user input. Accepting both is not sloppiness: ``Session.base_url`` and
    ``Session.openai_base_url`` are both in circulation, and the failure mode of getting it wrong is
    a request to ``/v1/v1/chat/completions``, which returns a 404 that looks exactly like a dead
    model server. :mod:`forgeloop.fleet.session` makes the same point about the same ``/v1``.

    Refused, each with a reason the user can act on:

    * a non-loopback host — the gateway is a front door for a local child process, and a proxy that
      will dial a routable address on request is an open forward proxy with extra steps;
    * a scheme other than ``http``/``https``;
    * userinfo (``http://user:pass@host``) — a credential in a URL is a credential in a log;
    * a query or fragment — there is nothing they could mean here, so they are a sign the caller is
      passing something other than a base URL."""
    raw = str(base_url or "").strip()
    if not raw:
        raise GatewayError("upstream base URL is empty; pass the llama-server root, "
                           "e.g. http://127.0.0.1:11455")
    if "://" not in raw:
        raw = "http://" + raw
    parts = urllib.parse.urlsplit(raw)
    scheme = (parts.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise GatewayError(f"upstream scheme {scheme!r} is not supported; use http or https")
    if parts.username or parts.password:
        raise GatewayError("upstream URL must not embed a username or password — a credential in a "
                           "URL ends up in every log that records the URL")
    if parts.query or parts.fragment:
        raise GatewayError("upstream URL must be a base URL with no query string or fragment")
    try:
        host = parts.hostname or ""
    except ValueError as exc:  # malformed IPv6 literal
        raise GatewayError(f"upstream URL {base_url!r} is not a valid URL: {exc}") from exc
    if not host:
        raise GatewayError(f"upstream URL {base_url!r} has no host")
    if not is_loopback_host(host):
        raise GatewayError(
            f"upstream host {host!r} is not loopback. The fleet gateway is a front door for a local "
            "model server and proxies to 127.0.0.1 only; pointing it at a routable address would "
            "make it a forward proxy for somebody else's endpoint"
        )
    try:
        port = parts.port
    except ValueError as exc:
        raise GatewayError(f"upstream port is not a number: {exc}") from exc
    if port is None:
        port = 443 if scheme == "https" else 80
    if not (0 < int(port) < 65536):
        raise GatewayError(f"upstream port {port!r} is out of range")
    return scheme, host, int(port)


def _format_authority(host: str, port: int) -> str:
    """``host:port``, with brackets when the host is an IPv6 literal."""
    h = str(host)
    if ":" in h and not h.startswith("["):
        h = f"[{h}]"
    return f"{h}:{int(port)}"


# =============================================================================================
# Header policy
# =============================================================================================
#: Request headers forwarded upstream. An ALLOWLIST, mirroring
#: :func:`forgeloop.fleet.security.sandbox_env`: the allowlist is the mechanism, and the credential
#: check below is the backstop that catches a careless addition to it. A denylist alone would have to
#: enumerate every header that will ever carry a secret, and the interesting one is always the one
#: nobody thought of — ``Cookie``, ``X-Api-Key``, ``Proxy-Authorization``, the next vendor's header.
#:
#: ``Accept-Encoding`` is deliberately absent and is replaced with ``identity`` on the way out. A
#: gzipped response cannot be relayed token by token, because a compressor is a buffer with a better
#: name: it emits nothing until it has enough input to be worth emitting. Forwarding the client's
#: ``Accept-Encoding: gzip`` would silently turn this into a buffering proxy on exactly the requests
#: where buffering is most visible.
FORWARDED_REQUEST_HEADERS: Tuple[str, ...] = ("content-type", "accept")

#: Response headers relayed back to the client. Also an allowlist. ``Set-Cookie`` is not on it: a
#: model server has no business setting cookies, and a proxy that faithfully relays one into an API
#: client is a proxy that will one day relay a session into the wrong place. Framing headers
#: (``Content-Length``, ``Transfer-Encoding``) are not relayed either — they describe the upstream's
#: framing, and this hop does its own.
RELAYED_RESPONSE_HEADERS: Tuple[str, ...] = ("content-type", "content-encoding", "cache-control")

#: Hop-by-hop headers. RFC 9110 §7.6.1: these describe a single connection and must never be
#: forwarded across one. Enforced rather than merely documented — :func:`forwardable_request_headers`
#: filters the allowlist through this tuple, exactly as it filters it through
#: :func:`_header_is_credential`. Neither check can fire against today's two-entry allowlist, and
#: both exist for the same reason: the day somebody adds ``connection`` or ``te`` to
#: :data:`FORWARDED_REQUEST_HEADERS`, the framing of the upstream request must not become the
#: client's to choose. A constant that is only commentary is a constant that drifts.
HOP_BY_HOP_HEADERS: Tuple[str, ...] = (
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "proxy-connection",
    "te", "trailer", "transfer-encoding", "upgrade",
)


def _header_is_credential(name: str) -> bool:
    """Does this header name look like it carries a secret?

    Delegates to :func:`forgeloop.fleet.security.is_credential_like`, which is the repo's single list
    of credential-shaped names, after translating hyphens to underscores. That translation is not
    cosmetic: the shared list contains ``API_KEY``, and ``X-Api-Key`` — the header the Anthropic SDK
    sends — contains no underscore, so without the swap the most important header on this boundary
    would sail straight past the check. Keeping a second list here instead would mean two lists to
    hold in step, and the one that gets forgotten is always the one that mattered."""
    return is_credential_like(str(name).replace("-", "_"))


def forwardable_request_headers(headers: Mapping[str, str]) -> Dict[str, str]:
    """The subset of ``headers`` that may cross to the upstream: allowlist, then credential check.

    The credential check and the :data:`HOP_BY_HOP_HEADERS` check are both redundant by construction
    today — neither ``content-type`` nor ``accept`` is credential-shaped or hop-by-hop — and that is
    the point. They are there so that the day someone adds a header to
    :data:`FORWARDED_REQUEST_HEADERS` without thinking it through, a credential-shaped one is
    dropped rather than quietly forwarded, and a framing header does not become the client's to
    choose. Same structure and same reasoning as :func:`forgeloop.fleet.security.sandbox_env`.

    A value containing CR or LF is dropped rather than sanitized: it can only be an attempt to forge
    an extra header on the upstream request, and there is no version of it worth repairing."""
    lowered: Dict[str, str] = {}
    for key in headers:
        lowered.setdefault(str(key).lower(), str(headers[key]))
    out: Dict[str, str] = {}
    for name in FORWARDED_REQUEST_HEADERS:
        if _header_is_credential(name) or name in HOP_BY_HOP_HEADERS:
            continue
        value = lowered.get(name)
        if value is None:
            continue
        if "\r" in value or "\n" in value:
            continue
        out[name] = value
    return out


# =============================================================================================
# The upstream transport
# =============================================================================================
class UpstreamUnavailable(Exception):
    """The upstream could not be reached or died on us. Becomes a 502."""


class UpstreamTimeout(Exception):
    """The upstream accepted the connection and then went quiet for too long. Becomes a 504."""


@dataclass
class UpstreamResponse:
    """One in-flight upstream response, read incrementally.

    :meth:`read` is the whole reason this is a class rather than a tuple. It calls
    ``http.client.HTTPResponse.read1``, which returns whatever bytes have already arrived, and
    **never** ``read(n)``, which on a chunked response blocks until it has collected exactly ``n``
    bytes. Swapping one for the other changes no test that only compares response bodies and turns
    this gateway into the buffering proxy the module docstring promises it is not.

    :meth:`close` is idempotent and closes the underlying connection as well as the response,
    because a proxy that leaks a socket per abandoned stream runs out of file descriptors during the
    exact incident that caused the abandonment."""

    status: int = 0
    reason: str = ""
    headers: Tuple[Tuple[str, str], ...] = ()
    _raw: Any = None
    _conn: Any = None
    _closed: bool = False

    def header(self, name: str, default: Optional[str] = None) -> Optional[str]:
        """Case-insensitive header lookup; ``default`` when absent."""
        want = str(name).lower()
        for key, value in self.headers:
            if key.lower() == want:
                return value
        return default

    @property
    def content_length(self) -> Optional[int]:
        """The declared body length, or ``None`` for a chunked / close-delimited body.

        ``None`` is not an error and is not zero — it is how llama.cpp announces an SSE stream, and
        it is what makes the relay choose chunked framing instead of a length."""
        raw = self.header("content-length")
        if raw is None:
            return None
        try:
            value = int(str(raw).strip())
        except ValueError:
            return None
        return value if value >= 0 else None

    @property
    def content_type(self) -> str:
        """The media type without parameters, lowercased. ``""`` when the upstream sent none."""
        raw = self.header("content-type") or ""
        return str(raw).split(";", 1)[0].strip().lower()

    @property
    def is_event_stream(self) -> bool:
        """Is this an SSE body? Decided by the upstream's own ``Content-Type``, never guessed."""
        return self.content_type == "text/event-stream"

    def read(self, size: int = RELAY_CHUNK_BYTES) -> bytes:
        """Up to ``size`` bytes, returning as soon as ANY have arrived. ``b""`` at end of body.

        Raises :class:`UpstreamTimeout` when the socket goes quiet for longer than the read budget
        and :class:`UpstreamUnavailable` when the connection breaks. Both are distinguishable
        because a client deserves a different answer for "your model is thinking too long" than for
        "your model died"."""
        if self._raw is None or self._closed:
            return b""
        try:
            reader = getattr(self._raw, "read1", None)
            if callable(reader):
                return reader(size)
            return self._raw.read(size)  # pragma: no cover - every stdlib response has read1
        except (socket.timeout, TimeoutError) as exc:
            raise UpstreamTimeout(str(exc) or "upstream read timed out") from exc
        except (http.client.HTTPException, OSError, ValueError) as exc:
            raise UpstreamUnavailable(str(exc) or type(exc).__name__) from exc

    def close(self) -> None:
        """Release the response and its connection. Idempotent, never raises."""
        self._closed = True
        for obj in (self._raw, self._conn):
            if obj is None:
                continue
            try:
                obj.close()
            except Exception:
                pass
        self._raw = None
        self._conn = None


class Upstream(Protocol):
    """The outbound seam: one method, and it cannot be handed a URL.

    ``open(method, path, body, headers, connect_timeout_s, read_timeout_s)``. ``path`` must be a
    member of :data:`UPSTREAM_PATHS`; the host, port and scheme are properties of the transport
    instance, decided once when the :class:`Gateway` was constructed. There is no parameter through
    which a request could name a destination, which is the structural version of the promise in the
    module docstring.

    Implementations must raise :class:`UpstreamUnavailable` for a transport failure and
    :class:`UpstreamTimeout` for a timeout, and must not raise anything else for a normal HTTP error
    status — a 500 from llama-server is a response to relay, not an exception to swallow."""

    def open(self, method: str, path: str, *, body: Optional[bytes],
             headers: Mapping[str, str], connect_timeout_s: float,
             read_timeout_s: float) -> UpstreamResponse:  # pragma: no cover - protocol
        ...


class HttpUpstream:
    """The real transport: one ``http.client`` connection per request, to a fixed loopback address.

    **A fresh connection per request, deliberately.** Connection pooling across a thread pool needs
    a pool with locking, eviction and health checks, and it would buy microseconds: a loopback TCP
    handshake never leaves the kernel. Meanwhile a pooled connection that the upstream closed
    between requests produces an intermittent, unreproducible failure — the single most expensive
    class of bug in a proxy. Correctness over a micro-optimization.

    **Two timeouts, applied to two different things.** ``connect_timeout_s`` covers establishing the
    TCP connection; once connected the socket timeout is lowered to ``read_timeout_s``, which then
    governs the wait for response headers and the gap between body chunks. That is why a ten-minute
    generation does not trip the read budget while a wedged server does: the budget is per read, not
    per request. ``http.client`` exposes only one timeout knob, so the two are applied in sequence
    rather than configured at once.

    **The path allowlist is the open-proxy defence.** :meth:`open` refuses any path not in
    :data:`UPSTREAM_PATHS` with a :class:`GatewayError` before a socket is created. Not a warning,
    not a normalization — a refusal, because the alternative is a proxy whose safety depends on
    every future edit to the router being careful."""

    def __init__(self, base_url: str) -> None:
        self.scheme, self.host, self.port = normalize_upstream(base_url)
        #: The normalized origin, for display. Never composed with anything from a request.
        self.origin: str = f"{self.scheme}://{_format_authority(self.host, self.port)}"

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return f"HttpUpstream({self.origin!r})"

    def _connect(self, connect_timeout_s: float) -> Any:
        if self.scheme == "https":
            import ssl  # imported here: a plaintext loopback gateway must not pay for it

            context = ssl.create_default_context()
            return http.client.HTTPSConnection(self.host, self.port, timeout=connect_timeout_s,
                                               context=context)
        return http.client.HTTPConnection(self.host, self.port, timeout=connect_timeout_s)

    def open(self, method: str, path: str, *, body: Optional[bytes] = None,
             headers: Optional[Mapping[str, str]] = None,
             connect_timeout_s: float = DEFAULT_CONNECT_TIMEOUT_S,
             read_timeout_s: float = DEFAULT_READ_TIMEOUT_S) -> UpstreamResponse:
        """Dial the fixed upstream and return the response with its body still unread."""
        if path not in UPSTREAM_PATHS:
            raise GatewayError(
                f"refusing to proxy to {path!r}: the fleet gateway dials only "
                f"{', '.join(sorted(UPSTREAM_PATHS))} on its fixed upstream, and the path is chosen "
                "by the router rather than taken from the request"
            )
        out_headers = dict(headers or {})
        # Never negotiated, always identity: see FORWARDED_REQUEST_HEADERS for why a compressor
        # would quietly destroy streaming.
        out_headers["accept-encoding"] = "identity"
        out_headers["connection"] = "close"
        if body is not None:
            out_headers["content-length"] = str(len(body))

        conn = self._connect(connect_timeout_s)
        try:
            # Phase 1 — connect. EVERY failure here, timeout included, is 502 rather than 504.
            # That is not a simplification, it is what the two statuses mean: 502 is "I could not
            # reach the upstream", 504 is "I reached it and it would not answer in time". And it is
            # load-bearing on Windows, where connecting to a closed loopback port does not produce
            # ECONNREFUSED at all — the SYN is dropped and the connect times out after a couple of
            # seconds. Classifying that as 504 would tell a user whose llama-server is not running
            # that their model is slow, which is the wrong thing to go and investigate.
            try:
                conn.connect()
            except (http.client.HTTPException, OSError) as exc:
                raise UpstreamUnavailable(str(exc) or type(exc).__name__) from exc

            sock = getattr(conn, "sock", None)
            if sock is not None:
                # Phase 2 — the socket's own budget takes over: time to response headers, then the
                # gap between body chunks. Per read, never per request, which is why a ten-minute
                # generation that keeps producing tokens never trips it.
                sock.settimeout(read_timeout_s)
                try:
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except (OSError, AttributeError):  # pragma: no cover - platform dependent
                    pass
            conn.request(method, path, body=body, headers=out_headers)
            raw = conn.getresponse()
        except (socket.timeout, TimeoutError) as exc:
            _close_quietly(conn)
            raise UpstreamTimeout(str(exc) or "upstream did not respond in time") from exc
        except (http.client.HTTPException, OSError) as exc:
            _close_quietly(conn)
            raise UpstreamUnavailable(str(exc) or type(exc).__name__) from exc
        except BaseException:
            _close_quietly(conn)
            raise
        return UpstreamResponse(
            status=int(raw.status),
            reason=str(raw.reason or ""),
            headers=tuple((str(k), str(v)) for k, v in raw.getheaders()),
            _raw=raw,
            _conn=conn,
        )


def _close_quietly(obj: Any) -> None:
    """``obj.close()`` with every failure swallowed. Cleanup must never mask the original error."""
    try:
        if obj is not None:
            obj.close()
    except Exception:
        pass


# =============================================================================================
# Error envelopes
# =============================================================================================
#: The two wire dialects this gateway speaks errors in.
STYLE_OPENAI: str = "openai"
STYLE_ANTHROPIC: str = "anthropic"

#: HTTP status -> OpenAI ``error.type``. The OpenAI SDKs branch on this field, and a client that
#: gets a JSON body it cannot destructure raises a parse error instead of "invalid api key", which
#: is how a user ends up debugging their HTTP library instead of their API key.
#:
#: **This is the one table.** :mod:`forgeloop.fleet.gateway.anthropic` used to carry a second copy
#: of both taxonomies, and they had already drifted apart on six statuses (429, 500-504, 408) —
#: which is what two modules written in parallel by two people always do. The translator now imports
#: these, and the missing entries each table had (429, 422, 529) were merged in here.
OPENAI_ERROR_TYPES: Dict[int, str] = {
    400: "invalid_request_error", 401: "invalid_request_error", 403: "invalid_request_error",
    404: "invalid_request_error", 405: "invalid_request_error", 411: "invalid_request_error",
    413: "invalid_request_error", 415: "invalid_request_error", 422: "invalid_request_error",
    429: "rate_limit_error", 500: "api_error",
    501: "api_error", 502: "api_error", 503: "api_error", 504: "api_error",
}

#: HTTP status -> Anthropic ``error.type``, from the documented error taxonomy.
#:
#: ``503 -> overloaded_error`` is deliberate and is the one place this departs from Anthropic's own
#: table (which uses 529 for that). The only 503 this gateway emits is its own concurrency limiter
#: refusing a connection, which is precisely "overloaded", and an Anthropic SDK RETRIES an
#: ``overloaded_error`` — mapping it to ``api_error`` would tell the client to give up on a
#: condition that clears in milliseconds. 529 is mapped too, for an upstream that produces one.
ANTHROPIC_ERROR_TYPES: Dict[int, str] = {
    400: "invalid_request_error", 401: "authentication_error", 403: "permission_error",
    404: "not_found_error", 405: "invalid_request_error", 411: "invalid_request_error",
    413: "request_too_large", 415: "invalid_request_error", 422: "invalid_request_error",
    429: "rate_limit_error", 500: "api_error",
    501: "api_error", 502: "api_error", 503: "overloaded_error", 504: "api_error",
    529: "overloaded_error",
}

#: OpenAI's machine-readable ``code`` for the statuses where one is conventional, used when the
#: caller does not supply a more specific one. ``invalid_api_key`` on a 401 is the string several
#: client libraries and CLIs match on to print "check your API key" instead of a stack trace.
OPENAI_ERROR_CODES: Dict[int, str] = {
    401: "invalid_api_key",
    429: "rate_limit_exceeded",
}

#: Private aliases kept because the module used to spell them this way.
_OPENAI_TYPES = OPENAI_ERROR_TYPES
_ANTHROPIC_TYPES = ANTHROPIC_ERROR_TYPES


#: Statuses a translator is allowed to ask for. A translator is a plug-in object — it may be one
#: somebody else wrote — so the number it hands back is checked before it becomes an HTTP status
#: line rather than trusted. A translator that asks for 200 on a failure, or for 999, gets the
#: caller's default and the failure is still reported.
_TRANSLATOR_STATUSES: Tuple[int, ...] = (400, 413, 415, 422, 429, 500, 501, 502, 503, 504)


def _translator_status(exc: Any, *, default: int) -> int:
    """The HTTP status a translation failure asked for, or ``default``.

    Duck-typed on purpose. :class:`forgeloop.fleet.gateway.anthropic.AnthropicTranslationError`
    carries ``status``, but this module must not import that one (the whole package has to keep
    serving when the translator is missing — see the package docstring), and a third-party
    translator is free to raise its own exception type with the same attribute.

    A real ``int`` and nothing else: coercing ``"413"`` would mean a translator that builds its
    status from string formatting silently works here and fails the moment the string is not a
    number, and a ``bool`` is an ``int`` in Python (``True`` would become status 1)."""
    value = getattr(exc, "status", None)
    if not isinstance(value, int) or isinstance(value, bool):
        return default
    return value if value in _TRANSLATOR_STATUSES else default


def _translator_error_type(exc: Any) -> str:
    """The dialect-specific ``error.type`` a translation failure asked for, or ``""``.

    Length-capped and character-restricted: this string is written into a JSON body sent to a
    client, and an unbounded value from a plug-in object does not belong there unexamined."""
    value = getattr(exc, "error_type", "")
    if not isinstance(value, str) or not value:
        return ""
    cleaned = value.strip()[:48]
    return cleaned if cleaned.replace("_", "").isalnum() else ""


def openai_error_type(status: int) -> str:
    """HTTP status -> OpenAI error ``type``, with a fallback for anything unlisted.

    The fallback splits on the status class rather than returning one constant: a 408 or a 499 is a
    client-side problem and calling it ``api_error`` would point the reader at the server."""
    known = OPENAI_ERROR_TYPES.get(int(status))
    if known:
        return known
    return "invalid_request_error" if 400 <= int(status) < 500 else "api_error"


def anthropic_error_type(status: int) -> str:
    """HTTP status -> Anthropic error ``type``, with the same class-based fallback."""
    known = ANTHROPIC_ERROR_TYPES.get(int(status))
    if known:
        return known
    return "invalid_request_error" if 400 <= int(status) < 500 else "api_error"


def error_envelope(style: str, *, status: int, message: str, code: str = "",
                   error_type: str = "") -> Dict[str, Any]:
    """The error body the SDK on the other end expects, in the dialect that route speaks.

    This exists because of a specific, common and miserable failure: a proxy returns its framework's
    default HTML error page, the SDK tries to read ``response.json()["error"]["message"]``, and the
    user sees ``JSONDecodeError`` — or worse, ``KeyError: 'error'`` — with no hint that their key was
    simply wrong. Both shapes below are the real ones the respective SDKs parse.

    OpenAI: ``{"error": {"message", "type", "param", "code"}}``.
    Anthropic: ``{"type": "error", "error": {"type", "message"}}``.

    ``code`` and ``error_type`` are overrides for a caller that knows more than the status does.
    The HTTP layer here always knows more — ``upstream_unavailable`` says something ``502`` cannot —
    so it passes one; :class:`forgeloop.fleet.gateway.anthropic.AnthropicTranslationError` carries
    an ``error_type`` for the same reason. Left empty, both are derived from the status.

    ``message`` is echoed to the client verbatim. Never pass a key, a token, an upstream URL or a
    filesystem path into it: an authentication failure in particular must say only that the
    credential was not accepted, and must read identically whether the key was unknown, revoked or
    expired — anything else is an oracle a caller can use to enumerate valid keys."""
    if style == STYLE_ANTHROPIC:
        return {
            "type": "error",
            "error": {
                "type": str(error_type) or anthropic_error_type(status),
                "message": str(message),
            },
        }
    return {
        "error": {
            "message": str(message),
            "type": str(error_type) or openai_error_type(status),
            "param": None,
            "code": str(code) or OPENAI_ERROR_CODES.get(int(status)),
        },
    }


# =============================================================================================
# Credentials: extraction, equalization, labelling
# =============================================================================================
#: A fixed digest to compare against when authentication is going to fail anyway. See
#: :func:`_equalize`.
_DECOY_DIGEST: bytes = hashlib.sha256(b"forgeloop-fleet-gateway/decoy").digest()


def scrub(text: str) -> str:
    """Strip query strings and mask key-shaped tokens out of anything about to be logged.

    A **backstop, not the mechanism.** The mechanism is that nothing in this module ever puts a
    credential into a string in the first place: the presented key is read into a local, handed to
    the keystore, and dropped. This function exists because ``http.server``'s default
    ``log_message`` writes the entire request line — query string included — to stderr, so a client
    that sends ``?api_key=fl-…`` would otherwise write the user's key into their terminal, their
    scrollback, and whatever ships that scrollback to a bug tracker. Overriding the logger fixes
    that; this catches the next place someone formats a request into a string.

    **The key masking is delegated, not implemented here.**
    :func:`forgeloop.fleet.keys.redact_keys` owns the pattern, because the module that decides what
    a ForgeLoop key looks like is the module that should decide how to find one in a line. This
    function used to carry its own ``_KEYISH`` regex and the two had already drifted — a different
    prefix set and a different length floor from :data:`forgeloop.fleet.keys.BARE_KEY_RE` — which
    is precisely how a log scrubber ends up not recognising the shape the minter emits."""
    out = str(text)
    if "?" in out:
        head, _, tail = out.partition("?")
        # Keep the fragment-free path and note that something was dropped, so a reader can tell the
        # difference between "no query string" and "a query string was removed".
        out = head + ("?<redacted>" if tail else "")
    return redact_keys(out)


def _equalize(presented: str) -> None:
    """Burn a constant-time comparison on a request that is going to be denied.

    The keystore owns real verification and uses ``hmac.compare_digest`` against stored hashes. But
    the gateway has failure paths that never reach the keystore at all — no header, an unparseable
    header, authentication disabled-but-required, a keystore that raised — and those paths would
    otherwise return in a few microseconds while a real lookup takes longer. That difference is a
    weak oracle for "was this even a well-formed key", so every denial pays for one SHA-256 and one
    ``compare_digest`` against a fixed decoy.

    Hashing first is what makes the comparison meaningful: ``compare_digest`` is only constant-time
    over equal-length inputs, and a raw key is whatever length the client sent.

    **This does not make the whole path constant-time**, and claiming otherwise would be worse than
    saying nothing. The keystore's own lookup dominates, remote timing over a network is dominated by
    jitter, and a determined local attacker has better options than timing a loopback socket. It
    removes the cheapest, most obvious signal, and that is the honest size of the claim."""
    digest = hashlib.sha256(str(presented or "").encode("utf-8", "replace")).digest()
    hmac.compare_digest(digest, _DECOY_DIGEST)


def credential_from_headers(headers: Mapping[str, str]) -> str:
    """The presented key, from ``Authorization: Bearer <key>`` or ``x-api-key``. ``""`` if neither.

    Both are supported because both are what real clients send: every OpenAI-compatible client uses
    the bearer header, and the Anthropic SDK sends ``x-api-key`` and nothing else. Refusing the
    latter would mean "works with the Anthropic SDK" was false in the one place it matters.

    The scheme is matched case-insensitively (``bearer``, ``Bearer``) because HTTP says it is
    case-insensitive and a client that lowercases it is not wrong. A bare ``Authorization: <key>``
    with no scheme is NOT accepted: it is ambiguous with Basic and Digest, and accepting it would
    mean parsing a credential out of a header whose format we are guessing at.

    Query strings are not consulted here at all — see :data:`QUERY_KEY_REFUSED_HINT`."""
    lowered: Dict[str, str] = {}
    for key in headers:
        lowered.setdefault(str(key).lower(), str(headers[key]))

    auth = lowered.get("authorization", "").strip()
    if auth:
        scheme, _, rest = auth.partition(" ")
        if scheme.lower() == "bearer" and rest.strip():
            return rest.strip()
    api_key = lowered.get("x-api-key", "").strip()
    if api_key:
        return api_key
    return ""


def query_key_present(query: str) -> bool:
    """Did the caller try to authenticate through the query string? Used only for the 401 hint.

    The value is never read, never compared and never logged — knowing that a key-shaped parameter
    was there is enough to tell the user why their client is failing, and reading it would put it in
    a local variable that some future traceback could render."""
    if not query:
        return False
    try:
        parsed = urllib.parse.parse_qs(query, keep_blank_values=True)
    except (ValueError, UnicodeDecodeError):  # pragma: no cover - parse_qs is very forgiving
        return False
    return any(name in parsed for name in QUERY_KEY_PARAMS)


def key_label(record: Any, presented: str) -> str:
    """A safe, public label for the key that authorized a request — never the key itself.

    Looks for ``key_id`` then ``id`` then ``identifier``, as an attribute or a mapping entry, and
    falls back to :data:`UNKNOWN_KEY_ID`. It never falls back to the presented credential, and it
    refuses a label that CONTAINS the presented credential: a keystore that returned the raw key as
    its own identifier would otherwise write it into every usage record and every access log line,
    which is precisely the leak this whole module is careful about. That check is defence against a
    sibling module's mistake, and the reason it is cheap enough to keep is that it runs once per
    request over two short strings."""
    candidate = ""
    for name in ("key_id", "id", "identifier"):
        value = getattr(record, name, None)
        if isinstance(value, str) and value.strip():
            candidate = value.strip()
            break
    if not candidate and isinstance(record, Mapping):
        for name in ("key_id", "id", "identifier"):
            value = record.get(name)
            if isinstance(value, str) and value.strip():
                candidate = value.strip()
                break
    if not candidate:
        return UNKNOWN_KEY_ID
    if presented and (presented in candidate or candidate in presented):
        return UNKNOWN_KEY_ID
    return scrub(candidate)[:64]


# =============================================================================================
# Usage accounting
# =============================================================================================
@dataclass
class UsageRecord:
    """What one key did, since this gateway process started.

    Counters, not a log: the gateway keeps sums per key rather than a request history, because a
    history is a privacy liability (it is a record of what the user asked their model) and a sum is
    not. Nothing here can contain a key — ``key_id`` is the keystore's own public identifier, run
    through :func:`key_label`.

    ``prompt_tokens`` / ``completion_tokens`` are ``None`` until the upstream volunteers a ``usage``
    block, and they stay ``None`` rather than becoming 0, because "the server did not tell us" and
    "zero tokens" are different facts and a dashboard that averages them must be able to tell them
    apart. Streaming responses usually carry no usage block at all, so for a streaming-heavy client
    these stay ``None`` forever; ``requests`` and ``stream_chunks`` are the honest counters there."""

    key_id: str = ""
    requests: int = 0
    errors: int = 0
    streams: int = 0
    stream_chunks: int = 0
    request_bytes: int = 0
    response_bytes: int = 0
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    by_route: Dict[str, int] = field(default_factory=dict)
    first_seen: Optional[float] = None
    last_seen: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """A JSON-safe copy, suitable for ``--json`` output. Contains no credential by construction."""
        from forgeloop.fleet.types import dc_to_dict

        return dc_to_dict(self)


@dataclass
class GatewayStats:
    """Live counters for the whole gateway, for a status line and for tests to assert on.

    ``upstream_open`` is a gauge and the others are monotonic totals. The gauge is the one that
    matters for correctness: it must return to zero after a client disconnects mid-stream, which is
    the observable form of "the upstream connection was not leaked"."""

    started_at: Optional[float] = None
    requests: int = 0
    in_flight: int = 0
    upstream_open: int = 0
    streams: int = 0
    streams_aborted: int = 0
    unauthorized: int = 0
    refused_over_capacity: int = 0

    def to_dict(self) -> Dict[str, Any]:
        from forgeloop.fleet.types import dc_to_dict

        return dc_to_dict(self)


# =============================================================================================
# Model identity
# =============================================================================================
def normalize_model_id(raw: str) -> str:
    """Turn what llama-server reports into a stable id a model picker can show.

    llama-server answers ``GET /v1/models`` with whatever it was given as ``-m``, which in the
    fleet's case is an absolute path to a GGUF file. Handing that to a client's model picker has two
    problems: it is unreadable (``C:\\Users\\jaabi\\.forgeloop\\fleet\\models\\...``), and it leaks
    the user's home directory — therefore their account name — to every client that asks. So the id
    is reduced to the file's stem: ``Qwen3-4B-Q4_K_M``.

    It is *stable* because it is derived from the file, so restarting the server, moving the cache or
    changing the port does not change it, and a client that pinned the name keeps working. It is
    *real* because it comes from the upstream rather than from a constant here — this function
    never invents an id, and an upstream that reports no models produces no models. A picker showing
    nothing is the truth; a picker showing a hardcoded ``fleet`` that does not correspond to
    anything loaded is a lie that costs somebody an afternoon.

    Shard suffixes (``-00001-of-00003``) are dropped so the four files of a split model do not
    appear as four different models."""
    text = str(raw or "").strip()
    if not text:
        return ""
    for sep in ("\\", "/"):
        if sep in text:
            text = text.rsplit(sep, 1)[-1]
    if text.lower().endswith(".gguf"):
        text = text[: -len(".gguf")]
    text = re.sub(r"-\d{5}-of-\d{5}$", "", text)
    return text.strip() or str(raw).strip()


# =============================================================================================
# SSE reassembly
# =============================================================================================
def iter_sse_chunks(up: UpstreamResponse, stopping: Optional[threading.Event] = None, *,
                    chunk_bytes: int = RELAY_CHUNK_BYTES) -> Iterator[Dict[str, Any]]:
    """Parse an upstream SSE body into chunk dicts, lazily, as the bytes arrive.

    A generator on purpose: it is handed to the translator, whose output is written to the client
    socket as it yields, so the whole ``/v1/messages`` streaming path is one lazy pipeline from the
    upstream socket to the client socket with no list in the middle.

    Malformed frames are skipped rather than fatal, matching
    :meth:`forgeloop.fleet.bench.HttpBenchClient.stream`: a truncated final frame is what a server
    killed mid-response produces, and ending the stream there is better than replacing a partial
    answer with a JSON error. The line buffer is bounded by :data:`MAX_SSE_LINE_BYTES` because an
    upstream that never sends a newline would otherwise be an unbounded allocation."""
    buf = b""
    while True:
        if stopping is not None and stopping.is_set():
            return
        data = up.read(chunk_bytes)
        if not data:
            break
        buf += data
        if len(buf) > MAX_SSE_LINE_BYTES:
            raise UpstreamUnavailable(
                f"upstream sent more than {MAX_SSE_LINE_BYTES} bytes without a newline"
            )
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            line = line.strip()
            if not line or not line.startswith(b"data:"):
                continue
            payload = line[len(b"data:"):].strip()
            if payload == b"[DONE]":
                return
            try:
                obj = json.loads(payload.decode("utf-8", "replace"))
            except ValueError:
                continue
            if isinstance(obj, dict):
                yield obj


def _parse_usage_block(sample: bytes) -> Optional[Mapping[str, Any]]:
    """The ``usage`` object out of a buffered JSON response, or ``None``. Never raises."""
    if not sample:
        return None
    try:
        data = json.loads(bytes(sample).decode("utf-8", "replace"))
    except (ValueError, UnicodeDecodeError):
        return None
    if isinstance(data, dict):
        usage = data.get("usage")
        if isinstance(usage, Mapping):
            return usage
    return None


def _header_case(name: str) -> str:
    """``content-type`` -> ``Content-Type``. Cosmetic; HTTP header names are case-insensitive."""
    return "-".join(part.capitalize() for part in str(name).split("-"))


#: The exceptions a socket raises when the peer has gone away. Named as a tuple because the set is
#: platform-dependent — Windows raises ``ConnectionAbortedError`` (WSAECONNABORTED) where Linux
#: raises ``BrokenPipeError``, and a proxy that handles only one of them prints tracebacks on the
#: other platform for the most ordinary event in its life: a user closing a chat window mid-answer.
_CLIENT_GONE: Tuple[type, ...] = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)

#: Plain-language messages for the statuses this gateway generates itself. Every one of them tells
#: the reader what to change; none of them echoes any part of the request back, because an echo is
#: how a query-string key ends up in a response body and then in a browser cache.
_STATUS_MESSAGES: Dict[int, str] = {
    400: "the request could not be understood; it must be a JSON object",
    404: ("unknown endpoint — this gateway serves POST /v1/chat/completions, POST /v1/completions, "
          "POST /v1/embeddings, POST /v1/messages, GET /v1/models and GET /health"),
    405: "that method is not allowed on this endpoint",
    411: ("a Content-Length is required; this gateway does not accept chunked request bodies"),
    413: "the request body is larger than this gateway accepts",
    414: "the request line is too long",
    415: "unsupported content type; send Content-Type: application/json",
    431: "the request headers are too large",
    500: "the gateway failed to handle this request",
    501: "that capability is not available on this gateway",
    503: "the gateway is at its connection limit; retry shortly",
}

#: OpenAI ``error.code`` values matching :data:`_STATUS_MESSAGES`.
_STATUS_CODES: Dict[int, str] = {
    400: "bad_request", 404: "unknown_endpoint", 405: "method_not_allowed",
    411: "length_required", 413: "request_too_large", 414: "request_too_large",
    415: "unsupported_media_type", 431: "request_too_large", 500: "gateway_error",
    501: "not_implemented", 503: "gateway_busy",
}


# =============================================================================================
# The request handler
# =============================================================================================
class _GatewayHandler(http.server.BaseHTTPRequestHandler):
    """One connection. Routes, authenticates, relays, and never says more than it should.

    Notable departures from ``BaseHTTPRequestHandler``'s defaults, each for a reason:

    * ``protocol_version = "HTTP/1.1"`` — keep-alive, which editor plugins rely on, and which makes
      chunked transfer available for streaming instead of close-delimited bodies.
    * ``wbufsize = 0`` and ``disable_nagle_algorithm = True`` — an SSE delta is a few bytes, and both
      Python-level buffering and Nagle's algorithm exist to hold small writes back until there are
      more of them. For a token stream that is exactly wrong.
    * :meth:`version_string` returns a fixed token instead of ``BaseHTTP/0.6 Python/3.11.9``.
      Announcing the interpreter version to anything that opens a socket is free reconnaissance.
    * :meth:`log_message` is overridden. The default writes the full request line to stderr —
      including the query string, so a client that sends ``?api_key=…`` would write the user's key
      into their terminal. Nothing is logged unless the gateway was given a log callable, and what is
      logged goes through :func:`scrub` first.
    * :meth:`send_error` is overridden so that a malformed request produces an SDK-shaped JSON
      envelope rather than an HTML page that echoes the request back — an echo being another way a
      query-string key ends up somewhere it should not be."""

    protocol_version = "HTTP/1.1"
    wbufsize = 0
    disable_nagle_algorithm = True
    server_version = SERVER_TOKEN
    sys_version = ""

    #: The status :meth:`_open_upstream` last answered with. Read by the route handlers so the
    #: access line records what the client was actually told — a log that says 502 while the client
    #: received 504 sends the next person debugging this to the wrong half of the problem.
    upstream_error_status = 502

    #: Whether this request's declared body was consumed. Set per request in :meth:`_dispatch`; the
    #: class-level default exists so a code path that answers before ``_dispatch`` runs (a malformed
    #: request line, a method with no ``do_*``) still finds an attribute rather than raising.
    _body_read: bool = False

    # -- infrastructure ------------------------------------------------------------------------
    @property
    def _gw(self) -> "Gateway":
        return self.server.gateway  # type: ignore[attr-defined]

    def version_string(self) -> str:
        return SERVER_TOKEN

    def setup(self) -> None:
        self.timeout = getattr(self.server, "client_timeout_s", DEFAULT_IDLE_TIMEOUT_S)
        super().setup()

    def handle(self) -> None:
        """Serve this connection, treating a vanished client as an ordinary end rather than a crash.

        A user closing a chat window mid-answer is the most common event in this module's life. The
        stdlib's ``handle`` lets the resulting ``BrokenPipeError`` escape into ``socketserver``,
        which prints a traceback per occurrence — noise that trains people to ignore the log."""
        try:
            super().handle()
        except _CLIENT_GONE:
            self.close_connection = True
        except (socket.timeout, TimeoutError):
            self.close_connection = True

    def log_message(self, fmt: str, *args: Any) -> None:
        gw = getattr(self.server, "gateway", None)
        log = getattr(gw, "log", None)
        if log is None:
            return
        try:
            log(scrub(fmt % args))
        except Exception:  # a logging callable must never take down a request
            pass

    def log_request(self, code: Union[int, str] = "-", size: Union[int, str] = "-") -> None:
        """Silenced: the access line is emitted once, with route and outcome, by :meth:`_dispatch`."""

    def log_error(self, fmt: str, *args: Any) -> None:
        self.log_message(fmt, *args)

    def send_error(self, code: int, message: Optional[str] = None,
                   explain: Optional[str] = None) -> None:
        """JSON envelope instead of an HTML page, and never an echo of the request.

        ``BaseHTTPRequestHandler`` calls this itself for a malformed request line, an over-long
        header block or an unsupported method, all before ``self.path`` exists — so this must work
        with almost nothing set up. It ignores ``message``/``explain`` entirely rather than
        formatting them into a body, because those strings are built from the client's own request
        and echoing a request back is how a query-string key ends up in a response body, a browser
        cache and a proxy log."""
        if getattr(self, "request_version", "HTTP/0.9") == "HTTP/0.9":
            # Without this the stdlib suppresses the status line and the client gets a bare body.
            self.request_version = "HTTP/1.1"
        self._send_envelope(int(code), message=_STATUS_MESSAGES.get(int(code), "request refused"),
                            code=_STATUS_CODES.get(int(code), "bad_request"), style=STYLE_OPENAI)

    # -- responses -----------------------------------------------------------------------------
    def _style_for(self, path: str) -> str:
        return STYLE_ANTHROPIC if path == "/v1/messages" else STYLE_OPENAI

    def _cors_headers(self) -> List[Tuple[str, str]]:
        """The CORS headers for this request, which by default is none at all.

        No wildcard, ever, and no header unless the caller's ``Origin`` is on an explicit allowlist.
        The default of sending nothing is what stops a random web page the user has open from
        driving their local model: without ``Access-Control-Allow-Origin`` the browser refuses to
        hand the response to the page, and because no preflight is answered (see :meth:`do_OPTIONS`)
        a cross-origin request with a JSON content type is never even sent."""
        gw = self._gw
        if not gw.allow_origins:
            return []
        origin = (self.headers.get("Origin") or "").strip()
        if origin and origin in gw.allow_origins:
            return [("Access-Control-Allow-Origin", origin), ("Vary", "Origin")]
        return []

    def _send_envelope(self, status: int, *, message: str, code: str, style: str,
                       error_type: str = "",
                       extra_headers: Sequence[Tuple[str, str]] = ()) -> None:
        """Write an SDK-shaped error and close the connection. Never raises.

        ``error_type`` is an override for a caller that knows more than the status does — today,
        only a translator that declared one on its exception. Left empty, the type is derived from
        the status by :func:`error_envelope`."""
        payload = json.dumps(error_envelope(style, status=status, message=message, code=code,
                                            error_type=error_type),
                             ensure_ascii=False).encode("utf-8")
        # Always close: an error path may not have consumed the request body, and leaving unread
        # bytes on a keep-alive connection makes the NEXT request parse them as a request line.
        self.close_connection = True
        try:
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            for name, value in tuple(extra_headers) + tuple(self._cors_headers()):
                self.send_header(name, value)
            self.end_headers()
            if getattr(self, "command", "") != "HEAD":
                self.wfile.write(payload)
            self.wfile.flush()
        except _CLIENT_GONE:
            pass
        except (socket.timeout, TimeoutError, OSError, ValueError):
            pass

    def _supports_chunked(self) -> bool:
        """May this client be sent a chunked body? Only HTTP/1.1 and later.

        ``Transfer-Encoding: chunked`` did not exist in HTTP/1.0, so an HTTP/1.0 client handed a
        chunked body renders the hex length prefixes as part of the content — a corruption that
        looks exactly like a model producing garbage. Such a client still gets its stream, delimited
        the HTTP/1.0 way: raw bytes followed by a connection close. No SDK speaks 1.0 today, but
        ``curl --http1.0`` does, and a debugging session that lies to the person debugging is worse
        than no debugging session."""
        return str(getattr(self, "request_version", "")) not in ("HTTP/1.0", "HTTP/0.9")

    def _send_close_header(self) -> None:
        """Advertise ``Connection: close`` when this response is the connection's last.

        ``close_connection`` is a *server-side* decision the stdlib acts on but never announces:
        :meth:`send_response` writes ``Server`` and ``Date`` and nothing else. A client with a
        connection pool — which is every SDK here — then keeps the socket, reuses it, and races the
        server's ``close()``. Announcing the intent turns a retryable-looking network error into an
        ordinary end of connection. Called from every response path that can be reached with
        ``close_connection`` already set; :meth:`_send_envelope` writes the header unconditionally
        because it always closes."""
        if self.close_connection:
            self.send_header("Connection", "close")

    def _send_json(self, status: int, payload: Mapping[str, Any]) -> int:
        """Write a JSON body with an exact ``Content-Length``. Returns bytes written."""
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self._send_close_header()
            for name, value in self._cors_headers():
                self.send_header(name, value)
            self.end_headers()
            if getattr(self, "command", "") != "HEAD":
                self.wfile.write(raw)
            self.wfile.flush()
        except _CLIENT_GONE:
            self.close_connection = True
            return 0
        return len(raw)

    # -- verbs ---------------------------------------------------------------------------------
    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_HEAD(self) -> None:
        self._dispatch("HEAD")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def do_PUT(self) -> None:
        self._dispatch("PUT")

    def do_PATCH(self) -> None:
        self._dispatch("PATCH")

    def do_DELETE(self) -> None:
        self._dispatch("DELETE")

    def do_OPTIONS(self) -> None:
        """Preflight, answered only for an allowlisted origin.

        With no ``allow_origins`` configured this is a 404, and that is a feature: a browser that
        cannot get a preflight answered will not send the real cross-origin request at all, which is
        what makes the default configuration uninteresting to a malicious web page."""
        headers = self._cors_headers()
        if not headers:
            self._send_envelope(404, message=_STATUS_MESSAGES[404], code="unknown_endpoint",
                                style=STYLE_OPENAI)
            return
        # A preflight has no body; one announced anyway is never read, so the connection cannot be
        # reused without the next read landing inside it. Same rule as _dispatch's `finally` —
        # spelled here because do_OPTIONS never reaches _dispatch.
        if self._declares_body():
            self.close_connection = True
        try:
            self.send_response(204)
            self._send_close_header()
            for name, value in headers:
                self.send_header(name, value)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "authorization, content-type, x-api-key")
            self.send_header("Access-Control-Max-Age", "600")
            self.send_header("Content-Length", "0")
            self.end_headers()
            self.wfile.flush()
        except _CLIENT_GONE:
            self.close_connection = True

    def do_CONNECT(self) -> None:
        """Refused by name. ``CONNECT`` is the verb that asks a proxy to tunnel somewhere arbitrary.

        Without this method the stdlib would answer 501, which is the right status for the wrong
        reason. Spelling it out means the refusal is a deliberate property of this gateway rather
        than an accident of which ``do_*`` methods happen to exist."""
        self._send_envelope(405, message="this is a gateway for one fixed local model server, "
                                         "not a forward proxy; CONNECT is not supported",
                            code="method_not_allowed", style=STYLE_OPENAI)

    # -- routing -------------------------------------------------------------------------------
    def _dispatch(self, method: str) -> None:
        """Route one request. Every path out of here writes exactly one response.

        Order is deliberate. The request target is validated **before** anything else, because an
        absolute-form target (``POST http://example.com/v1/chat/completions``) is a forward-proxy
        request and ``http.server`` puts it in ``self.path`` verbatim; treating it as a path would
        make routing depend on a URL the client chose. Then the origin check, which applies to every
        endpoint including ``/health``. Then ``/health``, which is the one route that skips
        authentication. Then authentication, then the route itself.

        Authentication happens INSIDE the counted region, so a 401 is a request that happened:
        ``stats().requests`` counts every call that got past routing, and ``unauthorized`` says how
        many of them were turned away. Counting only the successful ones would hide the number an
        operator watching for a brute-force attempt most wants to see."""
        gw = self._gw
        started = time.monotonic()
        target = self.path or ""
        # Cleared for every request, not once per connection: this handler object is reused for
        # every request on a keep-alive connection, so a stale True would let the SECOND request's
        # unread body survive into the third. See the `finally` below.
        self._body_read = False

        if not target.startswith("/"):
            # Absolute-form or authority-form: a forward-proxy request. It is not parsed, not
            # normalized and not followed — the destination of this gateway is not negotiable.
            self._send_envelope(404, message=_STATUS_MESSAGES[404], code="unknown_endpoint",
                                style=STYLE_OPENAI)
            return

        split = urllib.parse.urlsplit(target)
        path = split.path or "/"
        if len(path) > 1 and path.endswith("/"):
            path = path.rstrip("/") or "/"
        style = self._style_for(path)

        # Connection reuse is decided HERE, before any response is written, so that an answer which
        # will not read the request's body can advertise `Connection: close` in its own headers
        # rather than let the client discover it by finding the socket shut mid-pool. The `finally`
        # below is the net that catches anything this misses; this is the part a client can see.
        if self._declares_body() and not (method == "POST" and path in BODY_ROUTES):
            self.close_connection = True

        origin = (self.headers.get("Origin") or "").strip()
        if origin and origin not in gw.allow_origins:
            # A real SDK never sends Origin; a web page always does. Refusing an unrecognised one
            # keeps a page the user happens to have open from spending their GPU.
            self._send_envelope(403, message="cross-origin requests are not accepted by this "
                                             "gateway", code="forbidden_origin", style=style)
            return

        if path == "/health":
            self._handle_health(method)
            return

        gw._begin_request()
        status, note, key_id = 500, "", "-"
        try:
            authorized = self._authenticate(style, split.query)
            if authorized is None:
                status, note = 401, "denied"
            else:
                key_id = authorized
                status, note = self._route(method, path, key_id, style)
        except _CLIENT_GONE:
            self.close_connection = True
            status, note = 499, "client-gone"
        except Exception as exc:  # a bug here must be a 500 with an envelope, never a hung socket
            gw._log(f"gateway error on {path}: {type(exc).__name__}: {scrub(str(exc))}")
            self._send_envelope(500, message=_STATUS_MESSAGES[500], code="gateway_error",
                                style=style)
            status, note = 500, "error"
        finally:
            # A body that was announced and never consumed is still in the socket. On a keep-alive
            # connection the next thing read from it is the middle of that body, which HTTP parses
            # as a new request line — the smuggling primitive. Every error path here already closes
            # (see _send_envelope), so this covers the ones that answer 200 without reading:
            # GET /v1/models, and anything a future route adds.
            if not self._body_read and self._declares_body():
                self.close_connection = True
            gw._end_request()
            gw._log_access(self.client_address, method, path, status,
                           time.monotonic() - started, key_id, note)

    def _route(self, method: str, path: str, key_id: str, style: str) -> Tuple[int, str]:
        """The route table, reached only once a request has been authenticated.

        Each entry pins its method as well as its path: ``GET /v1/chat/completions`` is a 405 rather
        than a 404, because "wrong verb" and "no such endpoint" send a person to look in two very
        different places."""
        if path in ("/v1/chat/completions", "/v1/completions", "/v1/embeddings"):
            if method != "POST":
                self._send_envelope(405, message=_STATUS_MESSAGES[405], code="method_not_allowed",
                                    style=style)
                return 405, "method"
            return self._handle_openai_proxy(path, key_id, style)
        if path == "/v1/models":
            if method != "GET":
                self._send_envelope(405, message=_STATUS_MESSAGES[405], code="method_not_allowed",
                                    style=style)
                return 405, "method"
            return self._handle_models(key_id)
        if path == "/v1/messages":
            if method != "POST":
                self._send_envelope(405, message=_STATUS_MESSAGES[405], code="method_not_allowed",
                                    style=style)
                return 405, "method"
            return self._handle_messages(key_id)
        self._send_envelope(404, message=_STATUS_MESSAGES[404], code="unknown_endpoint", style=style)
        return 404, "no-route"

    def _handle_health(self, method: str) -> None:
        """``GET /health`` — unauthenticated, body-less, and answered without touching the upstream.

        **Why unauthenticated is safe here.** The tools that poll a health endpoint — a supervisor, a
        container probe, ``forgeloop fleet status``, a shell loop a user wrote — are exactly the
        tools that do not hold an API key, and a health check that needs a credential is a health
        check nobody wires up. What makes it safe to leave open is that it answers a question the
        caller already knows the answer to: *anyone who can reach this endpoint can already reach the
        port*, so a 200 tells them only that the TCP connection they just completed worked. It
        carries no body, so it reveals no model name, no key count, no upstream address and no
        version. It is a bare "yes".

        **Why it does not ask the upstream.** An unauthenticated endpoint that made an outbound
        request would be a free lever on the model server for anyone who could reach the port, and
        the point of the auth boundary is that unauthenticated callers get no work done on their
        behalf. The cost is stated plainly: this answers "the gateway is up", not "a model is
        loaded". ``GET /v1/models`` is the authenticated probe for the second question, and it is the
        one ``forgeloop fleet status`` should use.

        200 with a zero-length body rather than 204: some probes treat only 200 as healthy, and the
        set of tools that mishandle 204 is larger than the set that objects to an empty 200."""
        if method not in ("GET", "HEAD"):
            self._send_envelope(405, message=_STATUS_MESSAGES[405], code="method_not_allowed",
                                style=STYLE_OPENAI)
            return
        # `/health` is the one route reached before authentication, which makes it the one somebody
        # would pick to smuggle through: announce a body here, have it left unread, and the bytes
        # after it become the next request on a reused connection. It is never read, so the
        # connection is never reused. Same rule as _dispatch's `finally`.
        if self._declares_body():
            self.close_connection = True
        try:
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.send_header("Cache-Control", "no-store")
            self._send_close_header()
            for name, value in self._cors_headers():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.flush()
        except _CLIENT_GONE:
            self.close_connection = True

    def _authenticate(self, style: str, query: str) -> Optional[str]:
        """Return a usage label for an authorized request, or ``None`` having already sent a 401.

        Every denial produces the **same** body: :data:`AUTH_FAILED_MESSAGE`, with the same status
        and the same headers, whether the header was missing, malformed, unknown or revoked. A
        message that distinguishes "no such key" from "that key was revoked" is an oracle — it tells
        somebody working through a list of leaked strings which one used to be real."""
        gw = self._gw
        if not gw.require_auth:
            return ANONYMOUS_KEY_ID

        presented = credential_from_headers(self.headers)
        record: Any = None
        if presented:
            record = gw._verify(presented)
        if not record:
            _equalize(presented)
            gw._note_unauthorized()
            message = AUTH_FAILED_MESSAGE
            if query_key_present(query):
                message = f"{AUTH_FAILED_MESSAGE}. Note: {QUERY_KEY_REFUSED_HINT}."
            self._send_envelope(
                401, message=message, code="invalid_api_key", style=style,
                extra_headers=(("WWW-Authenticate", f'Bearer realm="{SERVER_TOKEN}"'),),
            )
            return None
        return key_label(record, presented)

    # -- request parsing -----------------------------------------------------------------------
    def _require_json(self, style: str) -> bool:
        """Insist on ``Content-Type: application/json``. Returns False having sent a 415.

        Every real client already does this, so the compatibility cost is zero and the message names
        the fix for the one caller that does not (a ``curl -d`` without ``-H``). The security value
        is specific: ``application/json`` is not a CORS *simple* content type, so a browser must
        preflight a cross-origin request that uses it — and this gateway answers no preflight unless
        an origin is explicitly allowlisted. Together those two facts mean a web page the user has
        open cannot POST to their local model at all, which matters because ``127.0.0.1`` is
        reachable from every page in the browser."""
        ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if ctype == "application/json":
            return True
        self._send_envelope(415, message=_STATUS_MESSAGES[415], code="unsupported_media_type",
                            style=style)
        return False

    def _declares_body(self) -> bool:
        """Does this request announce a body — by any framing, well-formed or not?

        Used for the one thing that matters after an early answer: a body that was announced and
        never consumed is still sitting in the socket, and on a keep-alive connection the next
        thing this handler reads is the middle of it. See :meth:`_dispatch`'s ``finally``.

        A malformed ``Content-Length`` counts as *declaring* a body, deliberately — this question is
        "might there be unread bytes?", and the honest answer to an unparseable framing header is
        yes."""
        if self.headers.get("Transfer-Encoding") is not None:
            return True
        for value in (self.headers.get_all("Content-Length") or ()):
            try:
                if int(str(value).strip()) > 0:
                    return True
            except ValueError:
                return True
        return False

    def _read_body(self, style: str) -> Optional[bytes]:
        """The request body, bounded. Returns ``None`` having already sent 4xx.

        **Framing is validated before a single byte is read, and a disagreement is refused.** Two
        cases, both of which are request-smuggling primitives rather than mere protocol pedantry:

        * ``Transfer-Encoding`` present at all. RFC 9112 §6.1 says a message carrying it is framed
          by it and any ``Content-Length`` is to be **ignored**; this gateway does not implement
          chunked request bodies. Reading ``Content-Length`` bytes from a
          ``Transfer-Encoding: chunked`` + ``Content-Length: 0`` request therefore consumes nothing
          and leaves the chunk-framed remainder in the socket, where this handler's next read parses
          it as a **second, separate request** on the same connection. Measured before this check:
          one such request produced two HTTP responses. Refused with the 411 whose message already
          said, wrongly, that chunked bodies were not accepted — now they are not.
        * Two ``Content-Length`` headers that disagree (RFC 9112 §6.3). ``self.headers.get`` returns
          the first, so a proxy or client that honours the last one frames the body differently from
          this gateway and the difference is smuggled.

        This gateway is the front door, so a desync here does not by itself bypass its own
        authentication — every request on a connection is authenticated independently. It matters
        because the deployment this batch invites (``--lan``, plain HTTP) is exactly the one someone
        eventually fronts with nginx or Caddy for TLS, and at that moment the two parsers have to
        agree. Refusing is one comparison and removes the question."""
        gw = self._gw
        if self.headers.get("Transfer-Encoding") is not None:
            self._send_envelope(411, message=_STATUS_MESSAGES[411], code="length_required",
                                style=style)
            return None
        declared = [str(v).strip() for v in (self.headers.get_all("Content-Length") or ())]
        if not declared:
            self._send_envelope(411, message=_STATUS_MESSAGES[411], code="length_required",
                                style=style)
            return None
        if len(set(declared)) > 1:
            self._send_envelope(400, message="this request carries two different Content-Length "
                                             "headers and its body cannot be framed unambiguously",
                                code="bad_request", style=style)
            return None
        raw_len = declared[0]
        try:
            length = int(str(raw_len).strip())
        except ValueError:
            self._send_envelope(400, message=_STATUS_MESSAGES[400], code="bad_request", style=style)
            return None
        if length < 0:
            self._send_envelope(400, message=_STATUS_MESSAGES[400], code="bad_request", style=style)
            return None
        if length > gw.max_body_bytes:
            self._send_envelope(
                413,
                message=f"{_STATUS_MESSAGES[413]} (limit {gw.max_body_bytes} bytes)",
                code="request_too_large", style=style,
            )
            return None
        if length == 0:
            self._body_read = True
            return b""
        try:
            body = self.rfile.read(length)
        except (socket.timeout, TimeoutError):
            self._send_envelope(400, message="the request body did not arrive in time",
                                code="bad_request", style=style)
            return None
        if len(body) != length:
            self._send_envelope(400, message="the request body ended before Content-Length bytes "
                                             "had arrived", code="bad_request", style=style)
            return None
        self._body_read = True
        return body

    # -- upstream ------------------------------------------------------------------------------
    def _open_upstream(self, method: str, path: str, body: Optional[bytes],
                       style: str) -> Optional[UpstreamResponse]:
        """Dial the fixed upstream, or send a 502/504 and return ``None``.

        The two failure modes get different statuses because they need different fixes. 502 means
        the local model server is not accepting connections — it crashed, or it was never started.
        504 means it accepted and then went quiet past the read budget — it is wedged, or it is
        loading. A client that sees either one sees a real error immediately, which is the whole
        point: the failure this gateway must never produce is a hang."""
        gw = self._gw
        headers = forwardable_request_headers(self.headers)
        headers.update(gw._upstream_auth_headers())
        try:
            up = gw.upstream.open(
                method, path, body=body, headers=headers,
                connect_timeout_s=gw.connect_timeout_s, read_timeout_s=gw.read_timeout_s,
            )
        except UpstreamTimeout as exc:
            gw._log(f"upstream timed out on {path}: {scrub(str(exc))}")
            self.upstream_error_status = 504
            self._send_envelope(504, message="the local model server did not respond in time",
                                code="upstream_timeout", style=style)
            return None
        except (UpstreamUnavailable, GatewayError, OSError) as exc:
            gw._log(f"upstream unavailable on {path}: {scrub(str(exc))}")
            self.upstream_error_status = 502
            self._send_envelope(502, message="the local model server is not reachable",
                                code="upstream_unavailable", style=style)
            return None
        gw._note_upstream_open()
        return up

    def _drain(self, up: UpstreamResponse, limit: int) -> bytes:
        """Read a whole (small) upstream body. Only for bodies this gateway must parse."""
        out = bytearray()
        while True:
            piece = up.read(RELAY_CHUNK_BYTES)
            if not piece:
                break
            out += piece
            if len(out) > limit:
                raise UpstreamUnavailable(f"upstream body exceeded {limit} bytes")
        return bytes(out)

    # -- the OpenAI passthrough ----------------------------------------------------------------
    def _handle_openai_proxy(self, route: str, key_id: str, style: str) -> Tuple[int, str]:
        """``/v1/chat/completions``, ``/v1/completions``, ``/v1/embeddings`` — bytes in, bytes out.

        **The request body is never parsed.** It is read as bounded bytes and forwarded unchanged.
        That is faster, it cannot corrupt a payload this gateway does not fully understand (llama.cpp
        accepts extensions the OpenAI schema has never heard of), and it is the structural reason a
        body key called ``base_url``, ``api_base`` or ``url`` cannot possibly redirect anything: the
        gateway does not look at the body, and the destination came from ``route``, which is a
        literal from :meth:`_dispatch` and a member of :data:`UPSTREAM_PATHS`.

        Whether the response streams is decided by the **upstream's own framing** rather than by
        reading ``stream: true`` out of the request. If the upstream declared a ``Content-Length``,
        the body has a known size and is copied with that length; if it did not — which is what
        llama.cpp does for SSE — the relay switches to chunked and forwards each piece as it
        arrives. Reading the answer off the response instead of predicting it from the request means
        the two can never disagree."""
        if not self._require_json(style):
            return 415, "content-type"
        body = self._read_body(style)
        if body is None:
            return 400, "body"
        up = self._open_upstream("POST", route, body, style)
        if up is None:
            return self.upstream_error_status, "upstream"
        return self._relay(up, style=style, key_id=key_id, route=route,
                           request_bytes=len(body))

    def _relay(self, up: UpstreamResponse, *, style: str, key_id: str, route: str,
               request_bytes: int) -> Tuple[int, str]:
        """Copy an upstream response to the client incrementally. The heart of the module.

        Three properties are load-bearing and each has a failure mode worth naming:

        1. **Incremental.** The body is pulled with :meth:`UpstreamResponse.read`, which is
           ``read1`` underneath and returns whatever has arrived. Every piece is written and flushed
           before the next read. Nothing accumulates. Replace that read with ``read(n)`` and every
           byte-for-byte test still passes while the user's tokens arrive in one lump at the end.
        2. **Framing is this hop's own.** ``Content-Length`` from the upstream is honoured when it
           exists; when it does not — SSE — the relay frames chunked itself rather than relaying the
           upstream's ``Transfer-Encoding``, because framing headers describe one connection and
           this is a different connection.
        3. **A broken stream stays broken.** If the client vanishes or the upstream dies after the
           headers have gone out, the status line has already been sent and cannot be taken back. So
           the chunked terminator is deliberately **not** written: the client sees a truncated body
           and its HTTP library raises, which is the honest signal. Writing ``0\\r\\n\\r\\n`` would
           tell the client the stream completed successfully, and a silently-truncated answer is the
           worst possible outcome — worse than an error, because nobody notices it."""
        gw = self._gw
        declared = up.content_length
        streaming = declared is None
        chunked = streaming and self._supports_chunked()
        is_sse = up.is_event_stream
        copied = 0
        chunks = 0
        aborted = False
        sample = bytearray()
        sampling = not is_sse

        try:
            try:
                self.send_response(up.status)
                sent_names = set()
                for name in RELAYED_RESPONSE_HEADERS:
                    value = up.header(name)
                    if value is None or "\r" in value or "\n" in value:
                        continue
                    self.send_header(_header_case(name), value)
                    sent_names.add(name)
                if "content-type" not in sent_names:
                    self.send_header("Content-Type", "application/json")
                if is_sse:
                    if "cache-control" not in sent_names:
                        self.send_header("Cache-Control", "no-store")
                    # Belt and braces for anyone who puts a reverse proxy in front of this: nginx
                    # buffers proxied responses by default, which would undo everything above.
                    self.send_header("X-Accel-Buffering", "no")
                for name, value in self._cors_headers():
                    self.send_header(name, value)
                if chunked:
                    self.send_header("Transfer-Encoding", "chunked")
                    self._send_close_header()
                elif streaming:
                    # HTTP/1.0 has no chunked encoding: the body is delimited by the close, which
                    # also ends keep-alive for this connection. The stream still streams.
                    self.send_header("Connection", "close")
                    self.close_connection = True
                else:
                    self.send_header("Content-Length", str(declared))
                    self._send_close_header()
                self.end_headers()
                self.wfile.flush()

                if streaming:
                    gw._note_stream()

                while True:
                    if gw._stopping.is_set():
                        aborted = True
                        break
                    piece = up.read(RELAY_CHUNK_BYTES)
                    if not piece:
                        break
                    chunks += 1
                    copied += len(piece)
                    if sampling:
                        if len(sample) + len(piece) <= USAGE_PARSE_LIMIT_BYTES:
                            sample += piece
                        else:
                            sampling = False
                            sample = bytearray()
                    if chunked:
                        self.wfile.write(b"%x\r\n" % len(piece) + piece + b"\r\n")
                    else:
                        self.wfile.write(piece)
                    self.wfile.flush()

                if not aborted and chunked:
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
            except _CLIENT_GONE:
                aborted = True
                self.close_connection = True
                gw._log(f"client disconnected during {route}")
            except (UpstreamTimeout, UpstreamUnavailable) as exc:
                aborted = True
                self.close_connection = True
                gw._log(f"upstream failed mid-response on {route}: {scrub(str(exc))}")
        finally:
            up.close()
            gw._note_upstream_closed()

        if aborted and streaming:
            # Gated on ``streaming`` so the stream counters stay comparable: a truncated
            # fixed-length response is a failure too, but folding it into ``streams_aborted`` would
            # make that number stop meaning "streams that did not finish".
            gw._note_stream_aborted()
        gw._record_usage(
            key_id, route=route, request_bytes=request_bytes, response_bytes=copied,
            streamed=streaming, chunks=chunks,
            error=aborted or up.status >= 400,
            usage=_parse_usage_block(bytes(sample)) if sample else None,
        )
        note = "aborted" if aborted else ("stream" if streaming else "")
        return int(up.status), note

    # -- models --------------------------------------------------------------------------------
    def _handle_models(self, key_id: str) -> Tuple[int, str]:
        """``GET /v1/models`` — what is ACTUALLY loaded, asked of the upstream, never invented.

        A model picker that lists a name nothing answers to is worse than an empty one, so this
        endpoint has exactly one source of truth: the upstream's own ``/v1/models``. The only
        transformation applied is :func:`normalize_model_id`, which turns llama-server's absolute
        GGUF path into the file's stem — stable across restarts, readable in a picker, and free of
        the user's home directory, which the raw path would otherwise disclose to every client that
        asks. If the upstream lists nothing, this lists nothing."""
        gw = self._gw
        up = self._open_upstream("GET", "/v1/models", None, STYLE_OPENAI)
        if up is None:
            return self.upstream_error_status, "upstream"
        try:
            try:
                raw = self._drain(up, USAGE_PARSE_LIMIT_BYTES)
            except (UpstreamTimeout, UpstreamUnavailable) as exc:
                gw._log(f"upstream failed on /v1/models: {scrub(str(exc))}")
                self._send_envelope(502, message="the local model server is not reachable",
                                    code="upstream_unavailable", style=STYLE_OPENAI)
                return 502, "upstream"
            status = int(up.status)
        finally:
            up.close()
            gw._note_upstream_closed()

        if status != 200:
            self._send_envelope(
                502,
                message=f"the local model server answered HTTP {status} when asked which models "
                        "are loaded",
                code="upstream_unavailable", style=STYLE_OPENAI,
            )
            gw._record_usage(key_id, route="/v1/models", request_bytes=0, response_bytes=0,
                             streamed=False, chunks=0, error=True, usage=None)
            return 502, "upstream-status"

        entries: List[Dict[str, Any]] = []
        seen: set = set()
        try:
            data = json.loads(raw.decode("utf-8", "replace"))
        except (ValueError, UnicodeDecodeError):
            data = None
        items = data.get("data") if isinstance(data, Mapping) else None
        if isinstance(items, Sequence) and not isinstance(items, (str, bytes)):
            for item in items:
                if not isinstance(item, Mapping):
                    continue
                model_id = normalize_model_id(str(item.get("id") or ""))
                if not model_id or model_id in seen:
                    continue
                seen.add(model_id)
                entry: Dict[str, Any] = {
                    "id": model_id,
                    "object": "model",
                    "owned_by": "forgeloop-fleet",
                }
                created = item.get("created")
                if isinstance(created, int):
                    entry["created"] = created
                entries.append(entry)

        size = self._send_json(200, {"object": "list", "data": entries})
        gw._record_usage(key_id, route="/v1/models", request_bytes=0, response_bytes=size,
                         streamed=False, chunks=1, error=False, usage=None)
        return 200, f"{len(entries)} model(s)"

    # -- the Anthropic endpoint ----------------------------------------------------------------
    def _handle_messages(self, key_id: str) -> Tuple[int, str]:
        """``POST /v1/messages`` — the Anthropic shape, plumbed here, translated next door.

        This method owns sockets, statuses, framing and failure. It hands the parsed body to the
        :class:`Translator` and writes whatever comes back. It does not know what a
        ``content_block_delta`` is, and the translator does not know what a socket is; that line is
        what lets one be tested against recorded payloads and the other against timing.

        Streaming is a lazy pipeline end to end: upstream socket -> :func:`iter_sse_chunks` ->
        translator generator -> client socket, one event at a time. If the translator collects its
        input before yielding, the pipeline still produces correct bytes and stops being a stream —
        see :class:`Translator` for why this module cannot detect that."""
        gw = self._gw
        style = STYLE_ANTHROPIC
        if gw.translator is None:
            self._send_envelope(
                501,
                message="this gateway was started without an Anthropic translator, so /v1/messages "
                        "is unavailable; the OpenAI-shaped endpoints under /v1 are unaffected",
                code="not_implemented", style=style,
            )
            return 501, "no-translator"
        if not self._require_json(style):
            return 415, "content-type"
        body = self._read_body(style)
        if body is None:
            return 400, "body"

        try:
            payload = json.loads(body.decode("utf-8", "replace"))
        except (ValueError, UnicodeDecodeError):
            self._send_envelope(400, message=_STATUS_MESSAGES[400], code="bad_request", style=style)
            return 400, "json"
        if not isinstance(payload, Mapping):
            self._send_envelope(400, message=_STATUS_MESSAGES[400], code="bad_request", style=style)
            return 400, "json"

        wants_stream = bool(payload.get("stream"))
        to_openai = _translator_method(gw.translator, _TO_OPENAI_NAMES)
        from_openai = _translator_method(gw.translator, _FROM_OPENAI_NAMES)
        to_events = _translator_method(gw.translator, _TO_EVENTS_NAMES)
        if to_openai is None or (from_openai is None and not wants_stream):
            self._send_envelope(501, message="the configured translator does not implement the "
                                             "request/response mapping this endpoint needs",
                                code="not_implemented", style=style)
            return 501, "translator"
        if wants_stream and to_events is None:
            self._send_envelope(501, message="the configured translator cannot stream; retry with "
                                             '"stream": false', code="not_implemented", style=style)
            return 501, "translator-stream"

        try:
            translated = dict(to_openai(payload))
        except Exception as exc:
            # The translator's OWN status, when it declared one. A translation failure is not always
            # a 400: a body carrying more images than can be expressed is a 413, and an
            # unimplementable feature is a 501. AnthropicTranslationError exists to carry that
            # decision here ("so the gateway never has to re-derive them from the message text") and
            # this line is what finally reads it — before Batch 14 every translation failure was
            # flattened to 400 no matter what the translator said, and the SDK on the other end
            # branches on the status.
            sent = _translator_status(exc, default=400)
            self._send_envelope(sent, message=f"the request could not be translated to the local "
                                              f"model's format: {scrub(str(exc))[:200]}",
                                code="bad_request", style=style,
                                error_type=_translator_error_type(exc))
            return sent, "translate"
        # The client's framing decision wins. A translator that flipped this would leave the client
        # parsing SSE out of a JSON body or vice versa.
        translated["stream"] = wants_stream
        try:
            out = json.dumps(translated).encode("utf-8")
        except (TypeError, ValueError) as exc:
            self._send_envelope(500, message=f"the translated request was not JSON-serializable: "
                                             f"{scrub(str(exc))[:200]}",
                                code="gateway_error", style=style)
            return 500, "translate"

        up = self._open_upstream("POST", "/v1/chat/completions", out, style)
        if up is None:
            return self.upstream_error_status, "upstream"
        if wants_stream:
            return self._stream_messages(up, to_events, key_id, len(out))
        return self._complete_messages(up, from_openai, key_id, len(out))

    def _complete_messages(self, up: UpstreamResponse, from_openai: Callable[..., Any],
                           key_id: str, request_bytes: int) -> Tuple[int, str]:
        """Non-streaming ``/v1/messages``: one upstream completion in, one Anthropic Message out."""
        gw = self._gw
        try:
            try:
                raw = self._drain(up, USAGE_PARSE_LIMIT_BYTES)
            except (UpstreamTimeout, UpstreamUnavailable) as exc:
                gw._log(f"upstream failed on /v1/messages: {scrub(str(exc))}")
                sent = 504 if isinstance(exc, UpstreamTimeout) else 502
                self._send_envelope(sent,
                                    message="the local model server did not complete the request",
                                    code="upstream_timeout" if sent == 504 else
                                    "upstream_unavailable", style=STYLE_ANTHROPIC)
                return sent, "upstream"
            status = int(up.status)
        finally:
            up.close()
            gw._note_upstream_closed()

        try:
            data = json.loads(raw.decode("utf-8", "replace"))
        except (ValueError, UnicodeDecodeError):
            data = None
        if status != 200 or not isinstance(data, Mapping):
            # A 4xx from the model server is the CLIENT'S request being refused, not the server
            # being unwell, and telling the user "temporary, try again in a moment" about a request
            # that will fail identically forever is worse than saying nothing. Observed with Claude
            # Code: llama.cpp answered 400 on every request because its ~15 tool schemas overran the
            # GBNF grammar builder, and the gateway advised retrying, so the real cause stayed
            # invisible until someone read the server log. So: pass a 4xx through as a 4xx, and carry
            # the upstream's own message, which is the only place the actual reason is written.
            detail = ""
            if isinstance(data, Mapping):
                err = data.get("error")
                if isinstance(err, Mapping):
                    detail = str(err.get("message") or "")
                elif isinstance(err, str):
                    detail = err
            if 400 <= status < 500:
                out_status = status
                msg = (f"the local model server refused this request (HTTP {status})"
                       + (f": {detail}" if detail else "")
                       + ". This is about the request, not a passing fault — retrying it unchanged "
                         "will fail the same way.")
                code = "invalid_request_error"
            else:
                out_status = 502
                msg = f"the local model server answered HTTP {status}" + (f": {detail}" if detail else "")
                code = "upstream_unavailable"
            self._send_envelope(out_status, message=msg, code=code, style=STYLE_ANTHROPIC)
            gw._record_usage(key_id, route="/v1/messages", request_bytes=request_bytes,
                             response_bytes=0, streamed=False, chunks=0, error=True, usage=None)
            return out_status, "upstream-status"

        try:
            message = from_openai(data)
        except Exception as exc:
            gw._log(f"translator failed on a /v1/messages response: {type(exc).__name__}")
            sent = _translator_status(exc, default=502)
            self._send_envelope(sent, message=f"the local model's answer could not be translated: "
                                              f"{scrub(str(exc))[:200]}",
                                code="upstream_unavailable", style=STYLE_ANTHROPIC,
                                error_type=_translator_error_type(exc))
            gw._record_usage(key_id, route="/v1/messages", request_bytes=request_bytes,
                             response_bytes=0, streamed=False, chunks=0, error=True, usage=None)
            return sent, "translate"

        size = self._send_json(200, dict(message))
        gw._record_usage(key_id, route="/v1/messages", request_bytes=request_bytes,
                         response_bytes=size, streamed=False, chunks=1, error=False,
                         usage=_parse_usage_block(raw))
        return 200, ""

    def _stream_messages(self, up: UpstreamResponse, to_events: Callable[..., Any], key_id: str,
                         request_bytes: int) -> Tuple[int, str]:
        """Streaming ``/v1/messages``: named SSE events, written and flushed one at a time.

        The Anthropic wire format is ``event: <name>`` followed by ``data: <json>`` and a blank
        line, which is why the translator yields pairs rather than raw text — building the frame is
        this module's job and inventing the event names is the translator's.

        On a mid-stream failure the terminator is withheld for the same reason as in :meth:`_relay`:
        an SSE ``error`` event tells a human what happened, and a truncated chunked body tells the
        HTTP library. Only sending the first would let a client that ignores unknown events believe
        the answer finished."""
        gw = self._gw
        copied = 0
        events = 0
        aborted = False
        chunked = self._supports_chunked()
        try:
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Accel-Buffering", "no")
                for name, value in self._cors_headers():
                    self.send_header(name, value)
                if chunked:
                    self.send_header("Transfer-Encoding", "chunked")
                    self._send_close_header()
                else:
                    self.send_header("Connection", "close")
                    self.close_connection = True
                self.end_headers()
                self.wfile.flush()
                gw._note_stream()

                chunks = iter_sse_chunks(up, gw._stopping)
                for item in to_events(chunks):
                    if gw._stopping.is_set():
                        aborted = True
                        break
                    try:
                        name, data = item
                    except (TypeError, ValueError):
                        name, data = "message", item
                    frame = (f"event: {name}\n"
                             f"data: {json.dumps(data, ensure_ascii=False)}\n\n").encode("utf-8")
                    self._write_frame(frame, chunked)
                    events += 1
                    copied += len(frame)
                if not aborted and chunked:
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
            except _CLIENT_GONE:
                aborted = True
                self.close_connection = True
                gw._log("client disconnected during /v1/messages")
            except (UpstreamTimeout, UpstreamUnavailable) as exc:
                aborted = True
                self.close_connection = True
                gw._log(f"upstream failed mid-stream on /v1/messages: {scrub(str(exc))}")
                self._write_stream_error(str(exc))
            except Exception as exc:
                aborted = True
                self.close_connection = True
                gw._log(f"translator failed mid-stream: {type(exc).__name__}: {scrub(str(exc))}")
                self._write_stream_error(f"{type(exc).__name__}: {exc}")
        finally:
            up.close()
            gw._note_upstream_closed()

        if aborted:
            gw._note_stream_aborted()
        gw._record_usage(key_id, route="/v1/messages", request_bytes=request_bytes,
                         response_bytes=copied, streamed=True, chunks=events, error=aborted,
                         usage=None)
        return 200, "aborted" if aborted else "stream"

    def _write_frame(self, frame: bytes, chunked: bool) -> None:
        """One SSE frame, chunk-framed for HTTP/1.1 and raw for HTTP/1.0, flushed either way."""
        if chunked:
            self.wfile.write(b"%x\r\n" % len(frame) + frame + b"\r\n")
        else:
            self.wfile.write(frame)
        self.wfile.flush()

    def _write_stream_error(self, detail: str) -> None:
        """Best-effort ``event: error`` frame on a stream that has already sent its status line."""
        payload = error_envelope(STYLE_ANTHROPIC, status=502,
                                 message=f"the stream ended early: {scrub(detail)[:200]}",
                                 code="upstream_unavailable")
        frame = f"event: error\ndata: {json.dumps(payload)}\n\n".encode("utf-8")
        try:
            self._write_frame(frame, self._supports_chunked())
        except Exception:
            pass


# =============================================================================================
# The listener
# =============================================================================================
class _GatewayHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    """Threaded, with a real bound on how many threads.

    ``ThreadingHTTPServer`` spawns one unbounded thread per connection, which is fine until
    something opens connections faster than they finish and the process dies of thread exhaustion
    while holding a GPU. This subclass takes a semaphore slot before spawning and, **when the slots
    are gone, answers 503 with ``Retry-After: 1`` immediately rather than queueing.** That choice is
    the point of the bound: a queued request behind a sixty-second generation is indistinguishable
    from a hang, and this gateway's contract with its clients is that they always get an answer.
    :data:`DEFAULT_OVERFLOW_WAIT_S` of grace absorbs a burst that clears in milliseconds so the 503
    is reserved for genuine saturation.

    Threads are daemons and ``block_on_close`` is off, because :meth:`Gateway.stop` does its own
    bounded wait — a server that refuses to shut down until a client finishes reading a long answer
    is a server that hangs ``Ctrl-C``.

    ``allow_reuse_address`` is left ON on POSIX (where it only skips ``TIME_WAIT``) and forced OFF on
    Windows, where ``SO_REUSEADDR`` means something else entirely: it lets a second process bind an
    address that is already **actively listening** and start stealing connections. On an
    authentication boundary that is not a convenience, it is a hijack primitive."""

    daemon_threads = True
    block_on_close = False
    allow_reuse_address = os.name != "nt"

    def __init__(self, address: Tuple[str, int], handler: type, *, gateway: "Gateway",
                 max_workers: int, overflow_wait_s: float, client_timeout_s: float) -> None:
        host = str(address[0])
        self.address_family = socket.AF_INET6 if ":" in host else socket.AF_INET
        self.gateway = gateway
        self.client_timeout_s = float(client_timeout_s)
        self._slots = threading.BoundedSemaphore(max(1, int(max_workers)))
        self._overflow_wait_s = max(0.0, float(overflow_wait_s))
        super().__init__(address, handler)

    def server_bind(self) -> None:
        """Bind without ``socket.getfqdn``.

        ``HTTPServer.server_bind`` resolves the bound address to a fully-qualified name purely to
        fill in ``self.server_name``, which nothing here reads. On a machine with a slow or absent
        resolver that lookup can take seconds, and it makes starting a loopback listener depend on
        DNS — a dependency worth removing from a component whose whole point is to work locally."""
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = str(host)
        self.server_port = int(port)

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._slots.acquire(timeout=self._overflow_wait_s):
            self.gateway._note_over_capacity()
            self._refuse(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._slots.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()

    def _refuse(self, request: Any) -> None:
        """Write a 503 straight to the socket. No handler, no thread — that is the whole point."""
        payload = json.dumps(error_envelope(STYLE_OPENAI, status=503,
                                            message=_STATUS_MESSAGES[503],
                                            code="gateway_busy")).encode("utf-8")
        head = (
            "HTTP/1.1 503 Service Unavailable\r\n"
            f"Server: {SERVER_TOKEN}\r\n"
            "Content-Type: application/json\r\n"
            f"Content-Length: {len(payload)}\r\n"
            "Retry-After: 1\r\n"
            "Connection: close\r\n\r\n"
        ).encode("ascii")
        try:
            request.sendall(head + payload)
        except OSError:
            pass
        finally:
            self.shutdown_request(request)

    def handle_error(self, request: Any, client_address: Any) -> None:
        """One log line, not a traceback on stderr.

        ``socketserver``'s default prints a full traceback for every connection error, which for a
        streaming proxy means a wall of text every time a user closes a chat window. The information
        that matters — that something failed and what kind of thing it was — is kept; the noise that
        trains people to ignore their logs is not."""
        import sys

        exc = sys.exc_info()[1]
        if isinstance(exc, _CLIENT_GONE) or isinstance(exc, (socket.timeout, TimeoutError)):
            return
        self.gateway._log(f"connection error: {type(exc).__name__}: {scrub(str(exc))}")


# =============================================================================================
# Gateway
# =============================================================================================
class Gateway:
    """An authenticated HTTP front door for one fixed, loopback model server.

    ::

        with Gateway("http://127.0.0.1:11455", store) as gw:
            print(gw.openai_base_url)      # http://127.0.0.1:53411/v1

    **The upstream is fixed at construction and is validated to be loopback.** It is the only
    destination this object will ever dial. Nothing taken from a request — not a JSON body key, not
    a header, not a query parameter, not the request target — is used to build the outbound call.
    The outbound path is a literal chosen by the router from :data:`UPSTREAM_PATHS`, and
    :class:`HttpUpstream` re-checks membership before it opens a socket, so the "is this an open
    forward proxy" question is answered by a frozenset rather than by an audit of the routing code.
    A request that arrives in absolute form (``POST http://elsewhere/v1/chat/completions``) is a
    404, and ``CONNECT`` is refused by name.

    Arguments:

    ``upstream_base_url``
        The llama-server root (``http://127.0.0.1:11455``) or its OpenAI base (``.../v1``); both are
        accepted and normalized, because both spellings exist in this codebase and getting it wrong
        produces a 404 that looks exactly like a dead server.
    ``store``
        The keystore, or ``None``. Anything with ``verify(presented) -> record | None``, or a bare
        callable with that signature. See :class:`KeyStoreLike`. ``None`` is only legal with
        ``require_auth=False``.
    ``host`` / ``port``
        Default ``127.0.0.1`` and ``0``. Port 0 asks the OS for an ephemeral port, which is read
        back from the socket after binding and is what :attr:`port` and :attr:`base_url` report — so
        a caller always knows where the gateway actually landed. A non-loopback ``host`` additionally
        requires ``allow_remote=True``, ``require_auth=True`` and a keystore that confirms it holds
        at least one key; see :meth:`exposure_notice`.
    ``require_auth``
        Default ``True``. ``False`` means every request is served under
        :data:`ANONYMOUS_KEY_ID` and is only permitted on a loopback bind.
    ``translator``
        The Anthropic shape mapping for ``/v1/messages``; see :class:`Translator`. Without one that
        route answers 501 and the OpenAI routes are unaffected.
    ``transport``
        An alternative :class:`Upstream`. Present so a test can record exactly what was dialed —
        which is how "no URL from a request reaches the outbound call" becomes an assertion instead
        of a claim. ``upstream_base_url`` is still validated when one is supplied, so the invariant
        cannot be sidestepped by injecting a transport.
    ``upstream_api_key``
        Sent to the upstream as ``Authorization: Bearer``, for defence in depth when llama-server
        was launched with ``--api-key-file``. It is the **fleet's** key, never the client's: the
        client's credential is consumed by this gateway and is not forwarded, so a compromised
        upstream learns nothing about who is calling.
    ``persist_usage``
        Mirror each request's three counters to ``store.record_usage`` when the keystore has one, so
        accounting survives a restart. On by default; it costs a keystore write per request, which
        is why it can be turned off for a benchmark loop.
    ``allow_origins``
        Exact origins allowed to make browser requests. Empty by default, which means no
        ``Access-Control-Allow-Origin`` header is ever sent and no preflight is answered. ``"*"`` is
        refused outright rather than supported as an opt-in: a wildcard on a localhost model server
        makes every page in the user's browser a client.

    **Honest limitations.** Usage counters are in-process and die with it. ``/health`` does not probe
    the upstream. There is no TLS. Bodies are buffered up to ``max_body_bytes``. All four are
    explained in the module docstring."""

    def __init__(
        self,
        upstream_base_url: str,
        store: Any,
        *,
        host: str = DEFAULT_HOST,
        port: int = 0,
        require_auth: bool = True,
        translator: Optional[Any] = None,
        transport: Optional[Any] = None,
        upstream_api_key: Optional[str] = None,
        allow_remote: bool = False,
        allow_origins: Sequence[str] = (),
        connect_timeout_s: float = DEFAULT_CONNECT_TIMEOUT_S,
        read_timeout_s: float = DEFAULT_READ_TIMEOUT_S,
        client_timeout_s: float = DEFAULT_IDLE_TIMEOUT_S,
        max_workers: int = DEFAULT_MAX_WORKERS,
        overflow_wait_s: float = DEFAULT_OVERFLOW_WAIT_S,
        max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
        persist_usage: bool = True,
        log: Optional[Callable[[str], None]] = None,
    ) -> None:
        scheme, up_host, up_port = normalize_upstream(upstream_base_url)
        #: The normalized upstream origin. The only destination this gateway will ever dial.
        self.upstream_base_url: str = f"{scheme}://{_format_authority(up_host, up_port)}"
        self.upstream: Any = transport if transport is not None else HttpUpstream(
            self.upstream_base_url)

        self.store = store
        self.require_auth = bool(require_auth)
        self._verifier = self._resolve_verifier(store)
        if self.require_auth and self._verifier is None:
            raise GatewayError(
                "require_auth=True needs a keystore: pass one with a verify(key) method (or a "
                "callable with that signature), or pass require_auth=False for an unauthenticated "
                "loopback gateway"
            )

        self.host = str(host or DEFAULT_HOST)
        self._requested_port = int(port)
        self.allow_remote = bool(allow_remote)
        if not is_loopback_host(self.host):
            if not self.allow_remote:
                raise GatewayError(
                    f"refusing to bind {self.host!r}: that address is reachable from other machines. "
                    "Pass allow_remote=True to do it on purpose, and read Gateway.exposure_notice() "
                    "first — it says in plain words what you would be publishing"
                )
            if not self.require_auth:
                raise GatewayError(
                    f"refusing to bind {self.host!r} without authentication: that would put an "
                    "unauthenticated model server on the network, where anyone who can route to "
                    "this machine can spend its GPU and read whatever it is asked. Issue a key first"
                )

        origins = tuple(str(o).strip() for o in (allow_origins or ()) if str(o).strip())
        if any(o == "*" for o in origins):
            raise GatewayError(
                "a CORS wildcard is not supported: '*' would let every page in the user's browser "
                "call their local model. List the exact origins you mean"
            )
        self.allow_origins: frozenset = frozenset(origins)

        self.translator = translator
        self.upstream_api_key = upstream_api_key or None
        self.connect_timeout_s = float(connect_timeout_s)
        self.read_timeout_s = float(read_timeout_s)
        self.client_timeout_s = float(client_timeout_s)
        self.max_workers = max(1, int(max_workers))
        self.overflow_wait_s = float(overflow_wait_s)
        self.max_body_bytes = max(0, int(max_body_bytes))
        self.persist_usage = bool(persist_usage)
        self.log = log

        self._httpd: Optional[_GatewayHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._bound_port: int = 0
        self._stopping = threading.Event()
        self._lock = threading.Lock()
        self._stats = GatewayStats()
        self._usage: Dict[str, UsageRecord] = {}

    def __repr__(self) -> str:
        where = f":{self._bound_port}" if self._bound_port else " (not started)"
        return f"Gateway({self.upstream_base_url} <- {self.host}{where})"

    # -- seams ---------------------------------------------------------------------------------
    @staticmethod
    def _resolve_verifier(store: Any) -> Optional[Callable[[str], Any]]:
        """``store.verify``, or ``store`` itself when it is a bare callable, or ``None``."""
        if store is None:
            return None
        verify = getattr(store, "verify", None)
        if callable(verify):
            return verify
        if callable(store):
            return store
        raise GatewayError(
            "the keystore must expose verify(presented_key) -> record | None, or be a callable "
            f"with that signature; got {type(store).__name__}"
        )

    def _verify(self, presented: str) -> Any:
        """Ask the keystore. A keystore that raises denies the request rather than 500-ing it.

        Live, per request, with no caching — that is the first of the three reasons this module
        exists. A cache here, however small, would reintroduce exactly the delay that makes
        llama-server's start-up-only key list unusable: revocation has to mean the *next* request,
        not the next thirty seconds' worth."""
        fn = self._verifier
        if fn is None:
            return None
        try:
            return fn(presented)
        except Exception as exc:
            # Deny, and say what kind of failure it was without quoting anything that was near a key.
            self._log(f"keystore raised {type(exc).__name__} while verifying a key; denying")
            return None

    def _upstream_auth_headers(self) -> Dict[str, str]:
        """The gateway's own credential for the upstream, if it has one. Never the client's.

        Defence in depth: llama-server can be launched with ``--api-key-file`` (a 0600 file, never
        ``--api-key K`` on a command line, which every other process on the machine can read), so
        that a process which finds the loopback port still cannot use the model without this key.
        The client's credential is consumed here and stops here."""
        if not self.upstream_api_key:
            return {}
        return {"authorization": f"Bearer {self.upstream_api_key}"}

    # -- counters ------------------------------------------------------------------------------
    def _log(self, message: str) -> None:
        if self.log is None:
            return
        try:
            self.log(scrub(str(message)))
        except Exception:
            pass

    def _log_access(self, client: Any, method: str, path: str, status: int, elapsed_s: float,
                    key_id: str, note: str) -> None:
        """One access line per request, with no query string, no headers and no body.

        ``key_id`` is the keystore's public identifier, not the key — :func:`key_label` refuses to
        return anything that looks like the presented credential, so even a keystore that made the
        mistake of using the key as its own id cannot leak one through here."""
        if self.log is None:
            return
        peer = ""
        try:
            peer = str(client[0])
        except Exception:
            peer = "?"
        detail = f" {note}" if note else ""
        self._log(f"{peer} {method} {path} -> {status} {elapsed_s * 1000:.0f}ms "
                  f"key={key_id or '-'}{detail}")

    def _begin_request(self) -> None:
        with self._lock:
            self._stats.requests += 1
            self._stats.in_flight += 1

    def _end_request(self) -> None:
        with self._lock:
            self._stats.in_flight = max(0, self._stats.in_flight - 1)

    def _note_unauthorized(self) -> None:
        with self._lock:
            self._stats.unauthorized += 1

    def _note_over_capacity(self) -> None:
        with self._lock:
            self._stats.refused_over_capacity += 1

    def _note_upstream_open(self) -> None:
        with self._lock:
            self._stats.upstream_open += 1

    def _note_upstream_closed(self) -> None:
        with self._lock:
            self._stats.upstream_open = max(0, self._stats.upstream_open - 1)

    def _note_stream(self) -> None:
        with self._lock:
            self._stats.streams += 1

    def _note_stream_aborted(self) -> None:
        with self._lock:
            self._stats.streams_aborted += 1

    def _record_usage(self, key_id: str, *, route: str, request_bytes: int, response_bytes: int,
                      streamed: bool, chunks: int, error: bool,
                      usage: Optional[Mapping[str, Any]]) -> None:
        """Fold one request into that key's counters. Never stores a key or a payload.

        Two destinations, and the split is deliberate. The in-process record is the fast one and is
        always updated. If the keystore offers a ``record_usage`` hook — which
        :class:`forgeloop.fleet.keys.KeyStore` does — the same three integers are mirrored there so
        the counters survive a restart, which is the difference between usage accounting and a
        number that resets every time the user closes their laptop.

        The mirror is **best effort and outside the lock**: it writes a file, and holding the
        gateway's lock across a disk write would serialize every request in the process behind it.
        A hook that raises is logged once by type and otherwise ignored — a keystore that cannot
        write its counters must not turn a successful completion into a 500. It is also skipped for
        the anonymous and unknown buckets, which name no key to attribute anything to."""
        label = key_id or UNKNOWN_KEY_ID
        now = time.time()
        prompt_delta = completion_delta = 0
        if usage:
            for name, target in (("prompt_tokens", "prompt"), ("completion_tokens", "completion")):
                value = usage.get(name)
                if isinstance(value, int) and value >= 0:
                    if target == "prompt":
                        prompt_delta = value
                    else:
                        completion_delta = value
        with self._lock:
            record = self._usage.get(label)
            if record is None:
                record = UsageRecord(key_id=label, first_seen=now)
                self._usage[label] = record
            record.requests += 1
            record.last_seen = now
            record.by_route[route] = record.by_route.get(route, 0) + 1
            record.request_bytes += max(0, int(request_bytes))
            record.response_bytes += max(0, int(response_bytes))
            if streamed:
                record.streams += 1
                record.stream_chunks += max(0, int(chunks))
            if error:
                record.errors += 1
            if usage:
                for field_name, delta in (("prompt_tokens", prompt_delta),
                                          ("completion_tokens", completion_delta)):
                    current = getattr(record, field_name)
                    setattr(record, field_name, delta if current is None else current + delta)

        self._mirror_usage(label, prompt_delta, completion_delta)

    def _mirror_usage(self, label: str, prompt_tokens: int, completion_tokens: int) -> None:
        """Forward one request's counters to the keystore, if it keeps any. Never raises."""
        if not self.persist_usage or label in (ANONYMOUS_KEY_ID, UNKNOWN_KEY_ID):
            return
        hook = getattr(self.store, "record_usage", None)
        if not callable(hook):
            return
        try:
            hook(label, requests=1, prompt_tokens=prompt_tokens,
                 completion_tokens=completion_tokens)
        except Exception as exc:
            self._log(f"keystore refused a usage update: {type(exc).__name__}")

    def usage(self) -> Dict[str, UsageRecord]:
        """A snapshot of per-key counters, keyed by the keystore's public id. Safe to print."""
        from dataclasses import replace as _replace

        with self._lock:
            return {k: _replace(v, by_route=dict(v.by_route)) for k, v in self._usage.items()}

    def stats(self) -> GatewayStats:
        """A snapshot of the gateway-wide counters."""
        from dataclasses import replace as _replace

        with self._lock:
            return _replace(self._stats)

    # -- exposure ------------------------------------------------------------------------------
    @staticmethod
    def _count_usable(records: Iterable[Any]) -> int:
        """Count the records that are actually usable right now — revoked and expired do not count.

        A key that exists is not a key that works. :class:`forgeloop.fleet.keys.ApiKey` answers this
        itself with ``is_usable()``; a record that does not is checked for a truthy ``revoked_at``
        and otherwise counted. The direction of the fallback matters: for the gate this feeds, the
        dangerous error is counting a dead key as alive, so anything that says it is revoked is
        excluded even when nothing can confirm the rest."""
        count = 0
        for record in records:
            checker = getattr(record, "is_usable", None)
            if callable(checker):
                try:
                    if not checker():
                        continue
                except Exception:
                    continue
            elif getattr(record, "revoked_at", None):
                continue
            count += 1
        return count

    def keystore_key_count(self) -> Optional[int]:
        """How many usable keys the keystore says it holds, or ``None`` if it will not say.

        Asked exactly once, at :meth:`start`, and only when binding to a routable address — this is
        the one question the gateway needs the keystore to answer that is not verification.

        Two documented ways to answer, tried in order: ``active_count()``, or a lister
        (``list``/``list_keys``/``active``) whose records are filtered by :meth:`_count_usable`.
        The lister is called with ``include_revoked=False`` when it accepts that keyword — which
        :class:`forgeloop.fleet.keys.KeyStore` does, and which matters, because its ``list()``
        defaults to *including* revoked keys and a naive ``len()`` of that would let a gateway whose
        only key was revoked this morning publish itself to the LAN.

        There is deliberately no ``len(store)`` fallback. A bare length cannot distinguish a live
        key from a revoked one, and for this gate over-counting is the unsafe direction.

        ``None`` means "I could not tell", and :meth:`start` treats that as a refusal to bind
        remotely. That is the only safe reading: the alternative is opening a port to the network on
        the strength of an assumption."""
        store = self.store
        if store is None:
            return 0
        counter = getattr(store, "active_count", None)
        if callable(counter):
            try:
                return int(counter())
            except Exception:
                return None
        for name in ("list", "list_keys", "active"):
            lister = getattr(store, name, None)
            if not callable(lister):
                continue
            try:
                records = lister(include_revoked=False)
            except TypeError:
                try:
                    records = lister()
                except Exception:
                    continue
            except Exception:
                continue
            try:
                return self._count_usable(records)
            except Exception:
                continue
        return None

    def exposure_notice(self) -> str:
        """Plain words describing exactly what starting this gateway publishes, and to whom.

        Printed by the CLI before a routable bind, and worth reading before one. The rule this
        enforces is short: **loopback needs no explanation, anything else does.** A model server on
        a LAN is a machine that will answer strangers' questions using the user's GPU and whatever
        the user has pointed it at, and the credential protecting it travels in plaintext over that
        LAN because there is no TLS here."""
        if is_loopback_host(self.host):
            return (
                f"listening on {self.host} only — reachable from this machine and nothing else. "
                f"Requests {'need' if self.require_auth else 'do NOT need'} an API key."
            )
        auth = "with an API key" if self.require_auth else "WITH NO API KEY"
        return (
            f"listening on {self.host}, which is reachable from other machines on your network. "
            f"Anyone who can route to this address can use your model {auth}. The connection is "
            "plain HTTP, so the key travels unencrypted and anyone able to observe the network can "
            "read it and reuse it. Only do this on a network you control, and revoke the key "
            "(forgeloop fleet key revoke) when you are done."
        )

    # -- lifecycle -----------------------------------------------------------------------------
    @property
    def is_running(self) -> bool:
        return self._httpd is not None

    @property
    def port(self) -> int:
        """The port actually bound once started, otherwise the port that was requested.

        With ``port=0`` the OS picks an ephemeral port, and it is read back off the socket after
        binding rather than guessed — a caller that asked for "anywhere free" still needs to be able
        to print a URL somebody can paste."""
        if self._bound_port:
            return self._bound_port
        return self._requested_port

    @property
    def base_url(self) -> str:
        """``http://host:port``. Raises before :meth:`start` when the port was left to the OS.

        Refusing rather than returning ``http://127.0.0.1:0`` on purpose: a URL nothing can dial,
        handed to a caller that is about to put it in a config file, is worse than an exception that
        says the gateway has not started yet.

        With a non-loopback bind this reports the **bind** address, which for ``0.0.0.0`` is not a
        dialable host — a LAN client must use the machine's real address."""
        p = self.port
        if p <= 0:
            raise GatewayError("the gateway has not been started yet, so it has no port: call "
                               "start() (or use it as a context manager) first")
        return f"http://{_format_authority(self.host, p)}"

    @property
    def openai_base_url(self) -> str:
        """What an OpenAI-compatible client wants: the base ending in ``/v1``.

        The same rule :mod:`forgeloop.fleet.session` states about the runtime's own URL, for the same
        reason — :mod:`forgeloop.providers.openai_compatible` appends ``/chat/completions`` to
        whatever it is handed, and a base without the ``/v1`` produces a 404 that reads like a dead
        server."""
        return f"{self.base_url}/v1"

    @property
    def anthropic_base_url(self) -> str:
        """What an Anthropic-SDK client wants. The SDK appends ``/v1/messages`` itself, so this is
        the root — the asymmetry with :attr:`openai_base_url` is the SDKs', not ours."""
        return self.base_url

    def start(self) -> "Gateway":
        """Bind, read the real port back, and serve in a background thread. Returns ``self``.

        The remote-bind gate is enforced here rather than at construction because the keystore's
        contents can change between the two: a gateway configured to publish on a LAN and then
        started after its last key was revoked must refuse to open the port."""
        if self._httpd is not None:
            return self

        if not is_loopback_host(self.host):
            count = self.keystore_key_count()
            if count is None:
                raise GatewayError(
                    f"refusing to bind {self.host!r}: the keystore could not confirm that it holds "
                    "any keys, and publishing a model server to the network on an assumption is not "
                    "something this will do. Expose active_count() on the keystore, or bind loopback"
                )
            if count < 1:
                raise GatewayError(
                    f"refusing to bind {self.host!r} with no API keys issued: that would put an "
                    "unauthenticated model on the network. Issue one first "
                    "(forgeloop fleet key create), then start the gateway"
                )
            self._log(f"EXPOSURE: {self.exposure_notice()}")

        self._stopping.clear()
        try:
            httpd = _GatewayHTTPServer(
                (self.host, self._requested_port), _GatewayHandler, gateway=self,
                max_workers=self.max_workers, overflow_wait_s=self.overflow_wait_s,
                client_timeout_s=self.client_timeout_s,
            )
        except OSError as exc:
            raise GatewayError(
                f"could not bind {_format_authority(self.host, self._requested_port)}: {exc}"
            ) from exc

        self._httpd = httpd
        self._bound_port = int(httpd.server_address[1])
        with self._lock:
            self._stats.started_at = time.time()
        thread = threading.Thread(
            target=httpd.serve_forever, kwargs={"poll_interval": POLL_INTERVAL_S},
            name="forgeloop-fleet-gateway", daemon=True,
        )
        self._thread = thread
        thread.start()
        self._log(f"gateway listening on {self.base_url} -> {self.upstream_base_url} "
                  f"({'authenticated' if self.require_auth else 'UNAUTHENTICATED'})")
        return self

    def stop(self, *, grace_s: float = 5.0) -> None:
        """Stop accepting, end in-flight streams, close the socket. Idempotent, never raises.

        ``_stopping`` is set **first** so relay loops break out at their next chunk boundary rather
        than after the model finishes generating; then the accept loop is shut down; then in-flight
        requests are given ``grace_s`` to finish. After the grace period this returns anyway, with
        whatever is left running on daemon threads that die with the process. A gateway that refused
        to stop until a client finished reading a long answer would be a gateway that hangs
        ``Ctrl-C``, and that trade is not worth a clean thread count."""
        self._stopping.set()
        httpd, thread = self._httpd, self._thread
        self._httpd = None
        self._thread = None
        if httpd is None:
            return
        try:
            httpd.shutdown()
        except Exception:
            pass
        if thread is not None:
            try:
                thread.join(timeout=max(0.5, float(grace_s)))
            except Exception:
                pass
        deadline = time.monotonic() + max(0.0, float(grace_s))
        while time.monotonic() < deadline:
            with self._lock:
                if self._stats.in_flight <= 0:
                    break
            time.sleep(POLL_INTERVAL_S)
        try:
            httpd.server_close()
        except Exception:
            pass
        self._log("gateway stopped")

    def __enter__(self) -> "Gateway":
        return self.start()

    def __exit__(self, *exc_info: Any) -> None:
        self.stop()

    def describe(self) -> str:
        """A short block for ``forgeloop fleet serve`` to print. Contains no credential."""
        try:
            where = self.base_url
        except GatewayError:
            where = "(not started)"
        lines = [
            f"  endpoint     {where}/v1  (OpenAI)   {where}  (Anthropic)",
            f"  upstream     {self.upstream_base_url}",
            f"  auth         {'API key required' if self.require_auth else 'NONE — loopback only'}",
            f"  concurrency  up to {self.max_workers} connections, then 503",
            f"  exposure     {self.exposure_notice()}",
        ]
        if self.translator is None:
            lines.append("  note         /v1/messages is unavailable (no translator configured)")
        return "\n".join(lines)


__all__ = [
    "ANTHROPIC_ERROR_TYPES", "OPENAI_ERROR_CODES", "OPENAI_ERROR_TYPES",
    "anthropic_error_type", "openai_error_type",
    "ANONYMOUS_KEY_ID", "AUTH_FAILED_MESSAGE", "BODY_ROUTES", "DEFAULT_CONNECT_TIMEOUT_S",
    "DEFAULT_HOST",
    "DEFAULT_IDLE_TIMEOUT_S", "DEFAULT_MAX_BODY_BYTES", "DEFAULT_MAX_WORKERS",
    "DEFAULT_OVERFLOW_WAIT_S", "DEFAULT_READ_TIMEOUT_S", "FORWARDED_REQUEST_HEADERS",
    "HOP_BY_HOP_HEADERS", "MAX_SSE_LINE_BYTES", "QUERY_KEY_PARAMS", "QUERY_KEY_REFUSED_HINT",
    "RELAYED_RESPONSE_HEADERS", "RELAY_CHUNK_BYTES", "SERVER_TOKEN", "STYLE_ANTHROPIC",
    "STYLE_OPENAI", "UNKNOWN_KEY_ID", "UPSTREAM_PATHS", "USAGE_PARSE_LIMIT_BYTES",
    "Gateway", "GatewayError", "GatewayStats", "HttpUpstream", "KeyStoreLike", "Translator",
    "Upstream", "UpstreamResponse", "UpstreamTimeout", "UpstreamUnavailable", "UsageRecord",
    "credential_from_headers", "error_envelope", "forwardable_request_headers", "is_loopback_host",
    "iter_sse_chunks", "key_label", "normalize_model_id", "normalize_upstream",
    "query_key_present", "scrub",
]
