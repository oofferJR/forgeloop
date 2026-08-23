"""Batch-13: the Mistral provider (forgeloop/providers/mistral.py) and its registry branch.

Hermetic: no network, no key, no ``requests``. Every test that needs a transport injects one by
replacing the provider's ``_post``, which is the one seam the parent class exposes — so these tests
exercise the real payload assembly, the real retry wrapper and the real error path without opening a
socket.

Two things are under test and only one of them is ordinary. The ordinary one is that a thin subclass
of :class:`~forgeloop.providers.openai_compatible.OpenAICompatibleProvider` points at Mistral, reads
its key from one environment variable, and supports the documented model names.

The other one is a security property, and it is the reason this file exists as its own suite: **a
credential must never appear in anything ForgeLoop emits**. That is not something you can assert by
reading the code once, because the failure arrives later — somebody adds an f-string to an error
message, or wraps a call in ``except Exception as exc: raise RuntimeError(f"...{exc}")``, and a key
lands in a bug report. So the property is asserted directly, against a key that is planted in the
environment and then hunted for in reprs, in exception messages, and in the string form of an
exception raised from inside the transport."""
from __future__ import annotations

import json

import pytest

from forgeloop.providers import mistral as mp
from forgeloop.providers.mistral import (
    API_KEY_ENV,
    DEFAULT_MODEL,
    FREE_TIER_MODELS,
    MISTRAL_BASE_URL,
    REDACTION,
    SIGNUP_URL,
    MistralProvider,
)

#: A key-shaped string that appears nowhere else in the repo, so a grep for it in a failure message
#: is unambiguous. It is not a real credential and never leaves this process.
FAKE_KEY = "mistral-test-key-DO-NOT-LOG-8f3a91c4e7b2"


@pytest.fixture
def env() -> dict:
    """An environment mapping carrying the fake key. Injected, never set on the real process."""
    return {API_KEY_ENV: FAKE_KEY}


def _reply(content: str = "hello", *, tool_calls=None) -> dict:
    """A minimal OpenAI-dialect chat-completions body."""
    message = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {
        "model": DEFAULT_MODEL,
        "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 3},
    }


# ---------------------------------------------------------------------------------------------
# The key comes from the environment and from nowhere else
# ---------------------------------------------------------------------------------------------
def test_the_key_is_read_from_the_environment_variable(env):
    provider = MistralProvider(env=env)
    assert provider.api_key == FAKE_KEY
    assert provider.base_url == MISTRAL_BASE_URL


def test_there_is_no_way_to_pass_a_key_as_a_literal(env):
    """The constructor must not accept ``api_key``.

    This is the structural half of the guarantee: a provider that CAN take a literal will eventually
    be given one from a YAML file, and that YAML file will eventually be committed. Narrowing the
    parent class's signature is what makes ``configs/models.yaml`` safe to publish."""
    with pytest.raises(TypeError):
        MistralProvider(api_key=FAKE_KEY)  # type: ignore[call-arg]


def test_a_missing_key_fails_at_construction_with_actionable_instructions():
    """Fail while the caller can still choose another backend, not on the first call.

    The setup assistant's ladder steps down when a rung will not build. That only works if "will not
    build" happens at construction; a provider that constructs and then fails mid-conversation has
    already taken the choice away."""
    with pytest.raises(RuntimeError) as excinfo:
        MistralProvider(env={})
    message = str(excinfo.value)
    assert API_KEY_ENV in message
    assert SIGNUP_URL in message
    # It must point at the rung that needs nothing at all, so a user without a key is not stuck.
    assert "no key" in message.lower()


def test_a_blank_or_whitespace_key_counts_as_missing():
    """A variable set to the empty string is a common shell accident and is not a credential."""
    for value in ("", "   ", "\t"):
        with pytest.raises(RuntimeError):
            MistralProvider(env={API_KEY_ENV: value})


def test_the_provider_does_not_fall_back_to_the_openai_key():
    """The parent class defaults to ``OPENAI_API_KEY``; this subclass must not inherit that.

    Sending somebody's OpenAI key to ``api.mistral.ai`` would be a real credential leak, silently,
    on a machine where both variables happen to be set."""
    with pytest.raises(RuntimeError):
        MistralProvider(env={"OPENAI_API_KEY": "sk-not-a-mistral-key"})


# ---------------------------------------------------------------------------------------------
# The key never appears in anything we emit
# ---------------------------------------------------------------------------------------------
def test_the_repr_does_not_contain_the_key(env):
    provider = MistralProvider(env=env)
    for rendered in (repr(provider), str(provider), f"{provider}"):
        assert FAKE_KEY not in rendered
        assert REDACTION in rendered
    # The useful parts survive redaction; a repr that hides everything is not a repr.
    assert DEFAULT_MODEL in repr(provider)


def test_a_raised_error_does_not_contain_the_key(env):
    """The headline security assertion.

    A transport that echoes the request headers into its exception message is not hypothetical —
    several HTTP libraries do exactly that on a 401. The provider scrubs its own key out of any
    exception it re-raises, and this test proves it by making the transport raise the worst possible
    message."""
    provider = MistralProvider(env=env)

    def leaky_post(_payload):
        raise ValueError(f"401 Unauthorized: Authorization: Bearer {FAKE_KEY} was rejected")

    provider._post = leaky_post  # type: ignore[assignment]

    with pytest.raises(ValueError) as excinfo:
        provider.complete("system", "user")

    rendered = str(excinfo.value)
    assert FAKE_KEY not in rendered
    assert REDACTION in rendered
    # The non-secret part of the diagnosis must survive, or the scrub has destroyed the error.
    assert "401" in rendered


def test_the_scrubbed_error_does_not_smuggle_the_key_back_through_the_exception_chain(env):
    """``raise ... from None`` is load-bearing: the default traceback printer walks ``__context__``.

    Without the suppression, the scrubbed exception would carry the original, unscrubbed one as its
    context and a printed traceback would show the key two frames below the clean message."""
    provider = MistralProvider(env=env)

    def leaky_post(_payload):
        raise RuntimeError(f"boom {FAKE_KEY}")

    provider._post = leaky_post  # type: ignore[assignment]

    with pytest.raises(RuntimeError) as excinfo:
        provider.post_chat({"messages": [{"role": "user", "content": "hi"}]})

    exc = excinfo.value
    assert FAKE_KEY not in str(exc)
    assert exc.__suppress_context__ is True
    chain = []
    seen = set()
    cursor = exc
    while cursor is not None and id(cursor) not in seen:
        seen.add(id(cursor))
        chain.append(str(cursor))
        cursor = cursor.__cause__
    assert not any(FAKE_KEY in text for text in chain)


def test_a_clean_error_is_re_raised_unchanged(env):
    """Only messages that actually contain the key are rewritten.

    Re-wrapping every exception would destroy the type information that the retry policy and every
    ``except`` at a call site depend on, which would be a far more expensive bug than the one being
    prevented."""
    provider = MistralProvider(env=env)
    sentinel = KeyError("choices")

    def clean_post(_payload):
        raise sentinel

    provider._post = clean_post  # type: ignore[assignment]

    with pytest.raises(KeyError) as excinfo:
        provider.post_chat({"messages": []})
    assert excinfo.value is sentinel


def test_redact_replaces_every_occurrence_and_tolerates_no_secret():
    assert mp.redact(f"{FAKE_KEY} and {FAKE_KEY}", FAKE_KEY) == f"{REDACTION} and {REDACTION}"
    assert mp.redact("nothing to hide", FAKE_KEY) == "nothing to hide"
    # No secret means nothing to do, not a crash — this runs on the construction-failure path.
    assert mp.redact("plain", None) == "plain"
    assert mp.redact("plain", "") == "plain"


# ---------------------------------------------------------------------------------------------
# It really is the OpenAI transport, reused
# ---------------------------------------------------------------------------------------------
def test_it_posts_to_mistrals_chat_completions_url(env):
    provider = MistralProvider(env=env)
    assert provider._url == "https://api.mistral.ai/v1/chat/completions"


def test_the_authorization_header_carries_the_key(env):
    """The one place the key is allowed to be. Asserted so a refactor cannot quietly drop auth."""
    provider = MistralProvider(env=env)
    headers = provider._headers()
    assert headers["Authorization"] == f"Bearer {FAKE_KEY}"
    assert headers["Content-Type"] == "application/json"


def test_complete_uses_the_parents_parsing_and_usage_accounting(env):
    provider = MistralProvider(env=env)
    seen = {}

    def fake_post(payload):
        seen.update(payload)
        return _reply("the answer")

    provider._post = fake_post  # type: ignore[assignment]

    resp = provider.complete("be brief", "hello")
    assert resp.text == "the answer"
    assert resp.input_tokens == 7 and resp.output_tokens == 3
    assert seen["model"] == DEFAULT_MODEL
    assert seen["messages"] == [{"role": "system", "content": "be brief"},
                                {"role": "user", "content": "hello"}]


def test_post_chat_fills_in_the_providers_defaults_but_lets_the_caller_win(env):
    """The seam the setup assistant uses: a full ``messages`` array plus a ``tools`` schema.

    ``complete()`` cannot express that — it flattens a conversation into two strings — which is why
    this method exists rather than a second HTTP client inside the fleet."""
    provider = MistralProvider(model="ministral-3b-latest", max_tokens=99, env=env)
    seen = {}

    def fake_post(payload):
        seen.update(payload)
        return _reply()

    provider._post = fake_post  # type: ignore[assignment]

    provider.post_chat({"messages": [{"role": "user", "content": "hi"}],
                        "tools": [{"type": "function", "function": {"name": "scan_machine"}}]})
    assert seen["model"] == "ministral-3b-latest"
    assert seen["max_tokens"] == 99
    assert seen["temperature"] == 0.0
    assert seen["tools"][0]["function"]["name"] == "scan_machine"

    seen.clear()
    provider.post_chat({"messages": [], "max_tokens": 5, "model": "override"})
    assert seen["max_tokens"] == 5 and seen["model"] == "override"


def test_post_chat_returns_the_raw_body_without_interpreting_it(env):
    """Normalization lives in exactly one place, and it is not here.

    The Mistral wire and a local llama.cpp server's wire are the same wire; a parser in the provider
    would be a second implementation of
    :func:`forgeloop.fleet.assistant.backends.normalize_openai` and the two would drift."""
    provider = MistralProvider(env=env)
    body = _reply("x", tool_calls=[{"id": "c1", "type": "function",
                                    "function": {"name": "t", "arguments": "{}"}}])
    provider._post = lambda payload: body  # type: ignore[assignment]
    assert provider.post_chat({"messages": []}) is body


# ---------------------------------------------------------------------------------------------
# The model menu
# ---------------------------------------------------------------------------------------------
def test_more_than_one_model_is_supported_by_name():
    """The requirement is a menu, not a hardcoded single id."""
    names = mp.known_model_names()
    assert len(names) >= 5
    assert len(set(names)) == len(names), "duplicate model names in the recorded list"
    assert DEFAULT_MODEL in names


def test_the_default_model_is_one_that_can_use_tools():
    """Everything ForgeLoop asks a hosted model to do is tool-driven, so the default must support it."""
    entry = mp.model_by_name(DEFAULT_MODEL)
    assert entry is not None and entry.tool_calls is True
    assert DEFAULT_MODEL in mp.known_model_names(tool_calls_only=True)
    assert mp.assistant_default_model() == DEFAULT_MODEL


def test_every_recorded_model_has_plain_language_guidance():
    """The list is shown to a beginner choosing from a menu, so every row needs a human sentence."""
    for entry in FREE_TIER_MODELS:
        assert entry.name.strip()
        assert len(entry.good_for.split()) >= 3, entry.name


def test_an_unlisted_model_name_is_accepted_rather_than_refused(env):
    """The list is a menu, not a whitelist.

    Mistral ships models after this file was written. Refusing a name that works, because a Python
    tuple has not been updated, would be the worse bug — the API is the judge."""
    assert mp.model_by_name("a-model-shipped-next-year") is None
    provider = MistralProvider(model="a-model-shipped-next-year", env=env)
    assert provider.model == "a-model-shipped-next-year"


def test_the_recorded_list_does_not_claim_to_be_verified():
    """The repo's discipline applied to a hand-maintained table: it must say it is a prior."""
    doc = (mp.__doc__ or "") + (mp.MistralModel.__doc__ or "")
    lowered = doc.lower()
    assert "prior" in lowered
    assert "not verified" in lowered or "does not verify" in lowered or "not a whitelist" in lowered


# ---------------------------------------------------------------------------------------------
# How a user is told to get a key
# ---------------------------------------------------------------------------------------------
def test_the_instructions_name_the_console_and_the_environment_variable():
    text = mp.how_to_get_a_key()
    assert SIGNUP_URL in text
    assert API_KEY_ENV in text


def test_the_instructions_never_ask_anyone_to_type_a_key_into_a_prompt():
    """A tool that asks for a secret on stdin teaches a habit that phishing exploits, and a key typed
    into a terminal lands in shell history. The instructions must be an environment-variable task."""
    text = mp.how_to_get_a_key().lower()
    for phrase in ("paste", "type it here", "type your key", "enter your key", "enter it here"):
        assert phrase not in text, f"the key instructions must not say {phrase!r}"
    assert "environment variable" in text


def test_the_instructions_say_a_key_is_optional():
    """Nobody is gated behind a credential; the instructions must say so where they are read."""
    assert "no key" in mp.how_to_get_a_key().lower()


# ---------------------------------------------------------------------------------------------
# The registry branch
# ---------------------------------------------------------------------------------------------
def test_the_registry_builds_a_mistral_provider(monkeypatch):
    from forgeloop.providers.registry import _instantiate

    monkeypatch.setenv(API_KEY_ENV, FAKE_KEY)
    provider = _instantiate("assistant", {"provider": "mistral", "model": "ministral-8b-latest",
                                          "max_tokens": 256, "timeout": 30})
    assert isinstance(provider, MistralProvider)
    assert provider.model == "ministral-8b-latest"
    assert provider.max_tokens == 256 and provider.timeout == 30


def test_the_registry_falls_back_to_the_providers_default_model_not_the_key(monkeypatch):
    """A spec with no ``model:`` must not send the ForgeLoop role name to Mistral.

    ``_instantiate`` defaults ``model`` to the model KEY, which is a name like ``coder`` — a fine
    default for a local server that ignores it and a guaranteed 404 at a hosted API."""
    from forgeloop.providers.registry import _instantiate

    monkeypatch.setenv(API_KEY_ENV, FAKE_KEY)
    provider = _instantiate("assistant", {"provider": "mistral"})
    assert provider.model == DEFAULT_MODEL


def test_the_registry_spec_cannot_carry_a_credential(monkeypatch):
    """A key written into models.yaml must be ignored, not honoured.

    Honouring it would make the file a place people put secrets, and then commit them."""
    from forgeloop.providers.registry import _instantiate

    monkeypatch.delenv(API_KEY_ENV, raising=False)
    with pytest.raises(RuntimeError):
        _instantiate("assistant", {"provider": "mistral", "api_key": FAKE_KEY,
                                   "api_key_env": "SOMETHING_ELSE"})


def test_the_unsupported_provider_message_lists_mistral():
    """The error that tells a user what they may write is not allowed to be out of date."""
    from forgeloop.providers.registry import _instantiate

    with pytest.raises(NotImplementedError) as excinfo:
        _instantiate("k", {"provider": "not-a-provider"})
    assert "mistral" in str(excinfo.value)


def test_a_models_yaml_naming_mistral_round_trips(tmp_path, monkeypatch):
    """End to end through the real config loader, because that is how a user reaches this branch."""
    import yaml

    from forgeloop.providers.registry import resolve_provider

    monkeypatch.setenv(API_KEY_ENV, FAKE_KEY)
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump(
        {"models": {"assistant": {"provider": "mistral", "model": DEFAULT_MODEL}}}),
        encoding="utf-8")
    provider = resolve_provider("assistant", path)
    assert isinstance(provider, MistralProvider)
    assert FAKE_KEY not in json.dumps(yaml.safe_load(path.read_text(encoding="utf-8")))
