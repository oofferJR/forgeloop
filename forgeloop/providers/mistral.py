"""Mistral provider — a thin subclass of the OpenAI-compatible transport, plus key hygiene.

Mistral's ``la Plateforme`` API speaks the OpenAI chat-completions dialect at
``https://api.mistral.ai/v1``: same ``POST /chat/completions``, same ``messages`` array, same
``tools``/``tool_calls`` shape, same ``choices[0].message`` envelope. So there is nothing to
re-implement. :class:`MistralProvider` subclasses
:class:`~forgeloop.providers.openai_compatible.OpenAICompatibleProvider`, sets the base URL, and
adds exactly two things that the generic transport must not have:

1. **The key comes from the environment and from nowhere else.** There is no ``api_key`` parameter
   on the constructor, no config field, no dotfile read, no keyring lookup. The only source is
   ``MISTRAL_API_KEY``. That is a deliberate narrowing of the parent class (which accepts a literal
   and falls back to ``OPENAI_API_KEY``), because the moment a credential can be written into a
   config file, somebody commits one. ``configs/models.yaml`` can be checked into a public repo with
   a ``provider: mistral`` entry in it and still carry no secret.

2. **The key never appears in anything ForgeLoop emits.** :meth:`__repr__` prints a redaction
   marker, and every network call is wrapped so that an exception whose message happens to contain
   the key is re-raised with the key replaced. See :func:`redact` for the mechanism and the honest
   statement of what it cannot cover.

**Why this exists at all.** ForgeLoop's setup assistant (:mod:`forgeloop.fleet.assistant`) needs a
model to drive a conversation, and the whole point of the fleet is to serve users who do not yet
have a local model working. Mistral publishes a free tier on la Plateforme, so a user who has done
nothing but create an account and export one environment variable gets a competent assistant at no
cost. It is the second rung of the assistant's ladder — above a paid API, below a local model that
is already on the disk — and it is optional: the ladder's bottom rung needs no key and no network.

**How a user gets a key**, stated here because the assistant's own text is not allowed to invent it:
create an account at ``console.mistral.ai``, create an API key there, and set it as the environment
variable ``MISTRAL_API_KEY`` in your shell profile or your OS environment settings. ForgeLoop never
asks for a key interactively and never writes one to disk; it reads that variable at call time and
sends it to ``api.mistral.ai`` as a bearer token, which is the only place it goes.

**Honest limitations.**

* *Which models are free is Mistral's decision, not ForgeLoop's.* :data:`FREE_TIER_MODELS` is a
  RECORDED LIST — the model names Mistral documented as available on la Plateforme when this file
  was written — and it is a PRIOR, not a verified capability matrix. Mistral retires names, renames
  ``-latest`` aliases and changes tier eligibility on their own schedule. Nothing here calls
  ``/v1/models`` to check, because doing so at import or construction time would put a network call
  on a path that must stay cheap. The constructor therefore accepts ANY model string: the list is a
  menu, not a whitelist, and the API is the judge. If a name in this list stops working, the API
  says so and that error is the truth.
* *``tool_calls`` per entry is likewise a prior.* It records what the model family was documented to
  support. A model that reports it cannot use tools will fail at call time with Mistral's own error.
* *Cost accounting is off by default.* ``price_in``/``price_out`` default to ``0.0``, so
  :attr:`~forgeloop.providers.base.LLMResponse.cost_usd` comes back ``0.0``. That zero means "not
  priced", NOT "this call was free" — on the free tier it is also literally free, and on a paid
  account it is wrong until you put real numbers in the model config. The distinction matters
  enough to say out loud: ForgeLoop does not know what your Mistral account is billed.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

from forgeloop.providers.base import LLMResponse
from forgeloop.providers.openai_compatible import OpenAICompatibleProvider

__all__ = [
    "API_KEY_ENV",
    "DEFAULT_MODEL",
    "FREE_TIER_MODELS",
    "MISTRAL_BASE_URL",
    "REDACTION",
    "SIGNUP_URL",
    "MistralModel",
    "MistralProvider",
    "assistant_default_model",
    "how_to_get_a_key",
    "known_model_names",
    "model_by_name",
    "redact",
]

#: The OpenAI-compatible root of Mistral's hosted API. The parent class appends
#: ``/chat/completions``.
MISTRAL_BASE_URL: str = "https://api.mistral.ai/v1"

#: The ONE environment variable this provider reads. Not configurable — see the module docstring.
API_KEY_ENV: str = "MISTRAL_API_KEY"

#: Where a human goes to create a key. Quoted verbatim by the setup assistant so that a language
#: model is never in the position of having to remember a URL.
SIGNUP_URL: str = "console.mistral.ai"

#: What a redacted secret prints as. A fixed marker rather than a length-preserving mask, because a
#: mask that preserves length leaks the length.
REDACTION: str = "***redacted***"


@dataclass(frozen=True)
class MistralModel:
    """One model name Mistral documents on la Plateforme, with plain-language guidance.

    ``good_for`` is written for someone choosing from a menu, not for a benchmark table.
    ``tool_calls`` and ``free_tier`` are PRIORS recorded from Mistral's documentation at the time of
    writing (see the module docstring); neither is verified by ForgeLoop and neither is enforced."""

    name: str
    good_for: str
    tool_calls: bool = False
    free_tier: bool = True
    notes: str = ""


#: Model names Mistral documented on la Plateforme, ordered so that the first entry with
#: ``tool_calls`` is the sensible default for an agentic conversation. A MENU, NOT A WHITELIST:
#: :class:`MistralProvider` accepts any string, because a list baked into a Python file cannot stay
#: current with a hosted catalogue and refusing an unlisted-but-working name would be the worse bug.
FREE_TIER_MODELS: Tuple[MistralModel, ...] = (
    MistralModel(
        name="mistral-small-latest",
        good_for="general instruction following; the balanced default for the setup assistant",
        tool_calls=True,
        notes="An alias that Mistral repoints at the current small model, so the exact weights "
              "behind this name change over time.",
    ),
    MistralModel(
        name="open-mistral-nemo",
        good_for="faster and cheaper than the small model, still follows a tool protocol",
        tool_calls=True,
    ),
    MistralModel(
        name="ministral-8b-latest",
        good_for="a compact model for short, structured exchanges",
        tool_calls=True,
    ),
    MistralModel(
        name="ministral-3b-latest",
        good_for="the smallest of the hosted family; expect blunter answers",
        tool_calls=True,
        notes="At this size the SHORT system prompt is the right one — see "
              "forgeloop.fleet.assistant.prompts.",
    ),
    MistralModel(
        name="codestral-latest",
        good_for="writing and explaining code",
        tool_calls=True,
    ),
    MistralModel(
        name="devstral-small-latest",
        good_for="multi-step coding work where the model drives tools",
        tool_calls=True,
    ),
    MistralModel(
        name="magistral-small-latest",
        good_for="problems that need visible step-by-step reasoning",
        tool_calls=True,
    ),
    MistralModel(
        name="pixtral-12b-2409",
        good_for="text plus images",
        tool_calls=False,
        notes="Listed for completeness. ForgeLoop's setup assistant never sends an image, and this "
              "entry's tool-call flag is left False because it was not verified.",
    ),
    MistralModel(
        name="open-mistral-7b",
        good_for="an older open-weight model, kept because some accounts still have it",
        tool_calls=False,
        notes="Legacy name. Mistral retires these; if it 404s, that is why.",
    ),
    MistralModel(
        name="open-mixtral-8x7b",
        good_for="an older open-weight mixture-of-experts model",
        tool_calls=False,
        notes="Legacy name. Mistral retires these; if it 404s, that is why.",
    ),
)

#: The default when a caller names no model. Chosen as the first entry that is documented to support
#: tool calls, because everything ForgeLoop asks a hosted model to do is tool-driven.
DEFAULT_MODEL: str = FREE_TIER_MODELS[0].name


def known_model_names(*, tool_calls_only: bool = False) -> Tuple[str, ...]:
    """The recorded model names, in menu order. ``tool_calls_only`` filters to the agentic ones.

    "Known" means "written down in :data:`FREE_TIER_MODELS`", not "checked against the API today"."""
    return tuple(m.name for m in FREE_TIER_MODELS if (m.tool_calls or not tool_calls_only))


def model_by_name(name: str) -> Optional[MistralModel]:
    """The recorded entry for ``name``, or ``None`` if it is not in the list.

    ``None`` is NOT an error and callers must not treat it as one: an unlisted name is very often a
    model Mistral shipped after this file was written."""
    key = str(name or "").strip().lower()
    for m in FREE_TIER_MODELS:
        if m.name.lower() == key:
            return m
    return None


def assistant_default_model() -> str:
    """The model the setup assistant uses on the Mistral rung unless told otherwise."""
    return DEFAULT_MODEL


def how_to_get_a_key() -> str:
    """The instructions ForgeLoop shows a user who has no key, as one block of plain text.

    Deliberately phrased as an ENVIRONMENT VARIABLE task, never as "paste your key here". ForgeLoop
    has no prompt that accepts a credential and this string must never imply that it does: a tool
    that asks for a secret on stdin teaches a habit that phishing exploits, and a key typed into a
    terminal lands in shell history."""
    return (
        f"ForgeLoop can use Mistral's hosted models. It needs an API key, which you create "
        f"yourself:\n"
        f"  1. Make an account at {SIGNUP_URL} and create an API key there.\n"
        f"  2. Set it as the environment variable {API_KEY_ENV} in your shell profile or your\n"
        f"     operating system's environment settings, then open a new terminal.\n"
        f"ForgeLoop reads that variable when it makes a call. It does not ask you to type a key\n"
        f"in, it does not write one to disk, and it sends it to nowhere except Mistral's API.\n"
        f"You do not need a key at all: ForgeLoop's setup assistant also runs with no key and no\n"
        f"network."
    )


def redact(text: Any, secret: Optional[str]) -> str:
    """``str(text)`` with every occurrence of ``secret`` replaced by :data:`REDACTION`.

    The mechanism is a plain substring replacement, which is the right one here: an API key is an
    opaque high-entropy token, so it either appears verbatim in a message or it does not appear at
    all. There is no encoding to defeat, because nothing in this path base64s or URL-escapes the
    header value.

    **What this cannot cover, stated honestly.** It scrubs the *message of the exception ForgeLoop
    raises*. It does not scrub: a traceback rendering that prints frame locals (a debugger, or
    ``traceback.format_exc(chain=True)`` on an exception we did not construct); the memory of the
    process; or anything a third-party library logs on its own before raising. The structural
    defence against those is that the key is only ever passed as an ``Authorization`` header value
    into the parent class's transport and is never interpolated into a URL, a log line or a
    payload — this function is the second line, not the first."""
    body = str(text)
    if not secret:
        return body
    return body.replace(secret, REDACTION)


class MistralProvider(OpenAICompatibleProvider):
    """Mistral's hosted API, as an :class:`~forgeloop.providers.base.LLMProvider`.

    A subclass of the OpenAI-compatible provider with the base URL fixed and the credential path
    narrowed to one environment variable. Everything about the wire — the ``requests``-or-``urllib``
    transport, the retry policy, the defensive response parsing, the usage accounting — is the
    parent's and is not duplicated here.

    Construction reads the environment and raises :class:`RuntimeError` when the key is absent. That
    is on purpose: a provider that constructs successfully and then fails on the first call pushes
    the error past the point where the caller can still choose a different backend, and the setup
    assistant's whole design is a ladder that steps down to a rung it can actually use.

    ``env`` exists for tests and for a caller that keeps its own environment mapping. It does not
    widen the contract: the value is still read from the key named by :data:`API_KEY_ENV` inside
    whatever mapping is given, and there is still no way to pass a literal key."""

    name = "mistral"

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        max_tokens: int = 4096,
        temperature: float = 0.0,
        price_in: float = 0.0,
        price_out: float = 0.0,
        timeout: int = 120,
        base_url: str = MISTRAL_BASE_URL,
        env: Optional[Mapping[str, str]] = None,
    ):
        source: Mapping[str, str] = os.environ if env is None else env
        key = str(source.get(API_KEY_ENV, "") or "").strip()
        if not key:
            # No key material exists to leak here, and none is invented. The message names the
            # variable and the console, and points at the rung below.
            raise RuntimeError(
                f"{API_KEY_ENV} is not set in the environment, so ForgeLoop cannot use Mistral's "
                f"API. Create a key at {SIGNUP_URL} and set {API_KEY_ENV} in your environment "
                f"(ForgeLoop never asks you to type a key in). You do not have to: ForgeLoop's "
                f"setup assistant also works with no key at all."
            )
        super().__init__(
            model=str(model or DEFAULT_MODEL),
            base_url=base_url,
            api_key=key,
            max_tokens=max_tokens,
            temperature=temperature,
            price_in=price_in,
            price_out=price_out,
            timeout=timeout,
        )

    # -- key hygiene ---------------------------------------------------------------------------
    def __repr__(self) -> str:  # pragma: no cover - trivial, but see test_mistral_provider
        """Redacted by construction.

        The default ``object.__repr__`` would already have been safe (it prints a memory address),
        but a subclass or a future edit that adds a dataclass-style repr would not be, and a repr is
        exactly what ends up in a log line, a pytest assertion diff and an f-string somebody adds in
        a hurry. Making it explicitly safe removes the possibility rather than relying on it."""
        return (
            f"{type(self).__name__}(model={self.model!r}, base_url={self.base_url!r}, "
            f"api_key={REDACTION!r})"
        )

    __str__ = __repr__

    def _scrubbed(self, exc: Exception) -> Exception:
        """``exc`` if its message is clean, otherwise a same-typed copy with the key redacted.

        Returning the ORIGINAL object when nothing needs changing matters: re-wrapping every
        exception would destroy the type information that :func:`forgeloop.providers.retry.is_transient`
        and every ``except requests.HTTPError`` at a call site depend on. Only a message that
        actually contains the key is replaced, and the replacement keeps the type when the type can
        be constructed from a single string — falling back to :class:`RuntimeError` when it cannot,
        because losing the class is strictly better than leaking the credential."""
        try:
            text = str(exc)
        except Exception:  # noqa: BLE001 - a __str__ that raises must not defeat the scrub
            return RuntimeError(f"{type(exc).__name__} (message unavailable)")
        if not self.api_key or self.api_key not in text:
            return exc
        clean = redact(text, self.api_key)
        try:
            return type(exc)(clean)
        except Exception:  # noqa: BLE001 - exotic constructors (HTTPError wants 5 args) land here
            return RuntimeError(clean)

    def _guard(self, fn: Any) -> Any:
        """Call ``fn()``, re-raising any exception with the key scrubbed out of its message.

        ``raise ... from None`` on the scrubbed path is deliberate. Chaining would attach the
        ORIGINAL, unscrubbed exception as ``__context__``, and the default traceback printer walks
        the chain — which would put the key straight back on the screen we just cleaned."""
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - re-raised either way
            scrubbed = self._scrubbed(exc)
            if scrubbed is exc:
                raise
            raise scrubbed from None

    # -- calls ---------------------------------------------------------------------------------
    def complete(self, system: str, user: str) -> LLMResponse:
        """The single-turn contract from :class:`~forgeloop.providers.base.LLMProvider`.

        Straight delegation to the parent, wrapped in :meth:`_guard`. Retries, parsing and cost
        accounting are the parent's."""
        return self._guard(lambda: super(MistralProvider, self).complete(system, user))

    def post_chat(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """POST a full chat-completions payload and return the parsed JSON, key-scrubbed on error.

        The public seam for callers that need more than ``system + user`` — specifically the setup
        assistant, which sends a multi-turn ``messages`` array with a ``tools`` schema and reads
        ``tool_calls`` back. :meth:`complete` cannot express that: it flattens a conversation into
        two strings and returns only text.

        ``model``, ``max_tokens`` and ``temperature`` are filled in from this provider when the
        payload does not set them, so a caller can send just ``messages`` and ``tools``. Retries are
        the parent's :func:`~forgeloop.providers.retry.with_retries` policy — transient transport
        failures only.

        This deliberately does NOT parse the reply. Normalizing ``choices[0].message`` into
        ForgeLoop's own shape belongs in exactly one place
        (:func:`forgeloop.fleet.assistant.backends.normalize_openai`) so that the Mistral wire and a
        local llama.cpp server's identical wire cannot drift apart."""
        from forgeloop.providers.retry import with_retries

        body = dict(payload or {})
        body.setdefault("model", self.model)
        body.setdefault("max_tokens", self.max_tokens)
        body.setdefault("temperature", self.temperature)
        return self._guard(lambda: with_retries(lambda: self._post(body)))
