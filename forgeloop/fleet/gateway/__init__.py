"""The fleet gateway — ForgeLoop's authenticated front door to a locally-running model.

A launched model is reachable at ``http://127.0.0.1:PORT/v1`` and nothing else on the machine can
safely be pointed at it: there is no authentication, and every tool a user already owns — OpenCode,
an editor plugin, an agent framework, a RAG indexer — is built to take a **base URL and an API
key**. This package is what turns the second half of that sentence into something that exists.

It is three pieces with one seam each, and the split is deliberate:

* :mod:`forgeloop.fleet.gateway.server` (this module's main export) owns **HTTP**. Sockets,
  routing, authentication, streaming, timeouts, status codes, error envelopes. It knows nothing
  about how keys are stored or what an Anthropic ``content_block_delta`` is.
* :mod:`forgeloop.fleet.keys` owns **identity** — issuing, hashing, listing and revoking keys. It
  sits beside the fleet rather than inside this package because keys outlive any one gateway: they
  are issued by ``forgeloop fleet keys create`` whether or not anything is serving. The gateway asks
  it one question per request (``verify(presented)``) and never sees a stored secret.
* :mod:`forgeloop.fleet.gateway.anthropic` owns **shape** — the pure mapping between the Anthropic
  ``/v1/messages`` body and the OpenAI ``/v1/chat/completions`` body, in both directions and for
  both streaming and not. Its :class:`~forgeloop.fleet.gateway.anthropic.GatewayTranslator` is the
  object :class:`Gateway` takes as ``translator``.

Keeping those apart is what makes each of them testable: shape mapping can be checked exhaustively
against recorded payloads with no sockets, and streaming behaviour can be checked with a translator
that does nothing interesting.

Typical use::

    from forgeloop.fleet.gateway import Gateway
    from forgeloop.fleet.gateway.anthropic import GatewayTranslator
    from forgeloop.fleet.keys import KeyStore

    store = KeyStore()
    with Gateway(session.base_url, store,
                 translator=GatewayTranslator(model="Qwen3-4B-Q4_K_M")) as gw:
        print(gw.openai_base_url)      # point OpenCode here
        print(gw.anthropic_base_url)   # point an Anthropic-SDK tool here

Importing this package is cheap and side-effect free — no socket is created, no directory is made,
no key is read. The first thing that touches the world is :meth:`Gateway.start`.

**The translator is re-exported lazily.** ``from forgeloop.fleet.gateway import GatewayTranslator``
resolves through :func:`__getattr__` into the sibling module rather than through an import at the
top of this file. That is not tidiness: a hard import would mean a broken or missing translator
takes the whole package down, and with it every OpenAI route, which do not depend on it at all.
Without the translator, ``/v1/messages`` answers 501 with an honest explanation and everything else
keeps serving.

PURE STDLIB.
"""
from __future__ import annotations

from typing import Any, List

from forgeloop.fleet.gateway.server import (
    ANONYMOUS_KEY_ID,
    AUTH_FAILED_MESSAGE,
    DEFAULT_HOST,
    DEFAULT_MAX_WORKERS,
    QUERY_KEY_REFUSED_HINT,
    STYLE_ANTHROPIC,
    STYLE_OPENAI,
    UPSTREAM_PATHS,
    Gateway,
    GatewayError,
    GatewayStats,
    HttpUpstream,
    KeyStoreLike,
    Translator,
    Upstream,
    UpstreamResponse,
    UpstreamTimeout,
    UpstreamUnavailable,
    UsageRecord,
    credential_from_headers,
    error_envelope,
    is_loopback_host,
    iter_sse_chunks,
    normalize_model_id,
    normalize_upstream,
    scrub,
)

#: Submodules searched, in order, when an attribute is not defined here. ``anthropic`` is written
#: against :class:`~forgeloop.fleet.gateway.server.Translator` and is imported on demand rather than
#: at package import, so that this package keeps working — and keeps serving every OpenAI route — if
#: it is missing or fails to load. The keystore is deliberately absent from this list: it lives at
#: :mod:`forgeloop.fleet.keys`, one level up, and importing it from here would suggest the gateway
#: owns it.
_OPTIONAL_SUBMODULES = ("anthropic",)

__all__ = [
    "ANONYMOUS_KEY_ID", "AUTH_FAILED_MESSAGE", "DEFAULT_HOST", "DEFAULT_MAX_WORKERS",
    "QUERY_KEY_REFUSED_HINT", "STYLE_ANTHROPIC", "STYLE_OPENAI", "UPSTREAM_PATHS",
    "Gateway", "GatewayError", "GatewayStats", "HttpUpstream", "KeyStoreLike", "Translator",
    "Upstream", "UpstreamResponse", "UpstreamTimeout", "UpstreamUnavailable", "UsageRecord",
    "credential_from_headers", "error_envelope", "is_loopback_host", "iter_sse_chunks",
    "normalize_model_id", "normalize_upstream", "scrub",
]


def __getattr__(name: str) -> Any:
    """Forward an unknown attribute to a sibling submodule, if one of them defines it (PEP 562).

    ``from forgeloop.fleet.gateway import GatewayTranslator`` works without this file having to name
    every symbol the sibling exports — and, more importantly, without a hard import that would make
    the *whole package* fail if that module were missing or broken. The gateway's OpenAI surface
    does not depend on the translator, so it must not be taken down by it.

    Failure is a plain :class:`AttributeError` naming what was looked for and where, because a
    lazy lookup that raises ``ImportError`` from inside an attribute access is a confusing way to
    learn about a typo.

    Only the *absence* of a sibling is swallowed. A sibling that exists and fails to import — a
    typo in one of its own imports, a syntax error — raises, because a blanket ``except
    ImportError`` here would turn a broken module into a mysterious ``AttributeError`` and send
    somebody looking for a missing symbol instead of a broken file."""
    if not name.startswith("_"):
        import importlib

        for mod_name in _OPTIONAL_SUBMODULES:
            full = f"{__name__}.{mod_name}"
            try:
                module = importlib.import_module(full)
            except ModuleNotFoundError as exc:
                if exc.name == full:
                    continue
                raise
            value = getattr(module, name, None)
            if value is not None:
                return value
    raise AttributeError(
        f"module {__name__!r} has no attribute {name!r} "
        f"(searched {', '.join(_OPTIONAL_SUBMODULES)})"
    )


def __dir__() -> List[str]:
    return sorted(__all__)
