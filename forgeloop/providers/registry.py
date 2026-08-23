"""Resolve agent roles -> provider instances.

If the task carries a `mock:` script, every role is backed by one MockProvider (the offline
path). Otherwise roles are resolved through configs/models.yaml, which maps a model *key*
(referenced by the task's AgentMap) to a concrete provider + model id.

`provider: fleet` is the local-fleet entry point (see configs/models.fleet.yaml): ForgeLoop plans
a model onto THIS machine, launches a local server for it, and returns an OpenAICompatibleProvider
pointed at that server. Sessions are cached process-wide — see _fleet_session — because a role is
resolved once per role and launching one server per role would try to hold four copies of the same
weights in memory at once.
"""
from __future__ import annotations

import atexit
import os
from pathlib import Path
from typing import Any, Optional

import yaml

from forgeloop.config import MODELS_CFG
from forgeloop.providers.base import LLMProvider
from forgeloop.providers.mock import MockProvider
from forgeloop.schemas.task import Task

# --------------------------------------------------------------------------------------------
# Local fleet sessions, cached for the life of the process.
#
# WHY THIS CACHE EXISTS: a fleet session is a running llama.cpp server holding the whole model in
# memory. build_providers() already de-duplicates by (provider, model), but resolve_provider() —
# which the router calls per attempt — does not, and neither does a config that gives two roles
# separate keys for the same model. Without a cache here, a four-role task would launch four
# servers and the second one would fail to allocate on any single graphics card. So the cache is
# keyed on everything that changes the SERVER (the model reference, the optimization profile and
# the context length) and nothing that does not.
#
# Corollary worth stating: two roles that differ in `model`, `profile` OR `context` legitimately
# get two servers. That is usually a mistake on a single-GPU box, which is why the shipped
# configs/models.fleet.yaml keeps all four roles identical.
# --------------------------------------------------------------------------------------------
_FLEET_SESSIONS: dict[tuple[str, str, int], Any] = {}
_FLEET_ATEXIT_REGISTERED = False


def reset_fleet_sessions() -> None:
    """Stop every cached fleet session and forget it. Idempotent; never raises.

    Registered with atexit the first time a session is started, so a `forgeloop run` that launched
    a local server does not leave it running after the process ends. Also the way a test (or a
    long-lived host process) gets a clean slate.
    """
    for session in list(_FLEET_SESSIONS.values()):
        try:
            session.stop()
        except Exception:  # noqa: BLE001 - shutdown must not raise, ever
            pass
    _FLEET_SESSIONS.clear()


def _fleet_session(model: str, profile: str, context: int) -> Any:
    """The running local session for this (model, profile, context), starting one if needed.

    Reuse is decided by liveness where the session can answer that question, and defaults to
    "reuse" when it cannot: a session object that does not implement `healthy()` is not evidence
    that the server is gone, and launching a second one on a hunch is the expensive mistake.
    """
    global _FLEET_ATEXIT_REGISTERED

    key = (str(model), str(profile), int(context or 0))
    existing = _FLEET_SESSIONS.get(key)
    if existing is not None and _fleet_alive(existing):
        return existing

    # Lazy import, exactly like every other provider branch: nothing about forgeloop.fleet is
    # loaded for a config that never mentions it.
    from forgeloop.fleet import session as fleet_session
    from forgeloop.fleet.types import Profile, UserPreference

    try:
        wanted = Profile(str(profile or "balanced"))
    except ValueError:
        wanted = Profile.BALANCED
    pref = UserPreference(profile=wanted, context_target=int(context) if context else None)

    started = fleet_session.start(str(model), pref=pref)
    _FLEET_SESSIONS[key] = started
    if not _FLEET_ATEXIT_REGISTERED:
        atexit.register(reset_fleet_sessions)
        _FLEET_ATEXIT_REGISTERED = True
    return started


def _fleet_alive(session: Any) -> bool:
    """Is this cached session still usable? Unknown counts as yes (see _fleet_session)."""
    probe = getattr(session, "healthy", None)
    if not callable(probe):
        return True
    try:
        return bool(probe())
    except Exception:  # noqa: BLE001
        return True


def _load_models_cfg(path: Optional[Path]) -> dict:
    path = Path(path) if path else MODELS_CFG
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return data.get("models", data)


def _instantiate(key: str, spec: dict) -> LLMProvider:
    provider = (spec or {}).get("provider", "mock")
    model = (spec or {}).get("model", key)
    if provider == "mock":
        return MockProvider(spec.get("responses", []), model=model)
    if provider == "anthropic":
        from forgeloop.providers.anthropic_provider import AnthropicProvider

        return AnthropicProvider(
            model=model,
            max_tokens=spec.get("max_tokens", 4096),
            price_in=spec.get("price_in"),
            price_out=spec.get("price_out"),
        )
    if provider == "mistral":
        from forgeloop.providers.mistral import DEFAULT_MODEL, MistralProvider

        # No api_key/api_key_env here, and that is the point: MistralProvider reads MISTRAL_API_KEY
        # itself and accepts no literal, so a models.yaml naming this provider can be committed to a
        # public repo without carrying a credential. A spec that omits `model` falls back to the
        # provider's own default rather than to the model KEY, which is a ForgeLoop role name and
        # would 404 at Mistral.
        return MistralProvider(
            model=spec.get("model") or DEFAULT_MODEL,
            max_tokens=spec.get("max_tokens", 4096),
            temperature=spec.get("temperature", 0.0),
            price_in=spec.get("price_in", 0.0),
            price_out=spec.get("price_out", 0.0),
            timeout=spec.get("timeout", 120),
        )
    if provider in ("openai", "local", "vllm", "ollama"):
        from forgeloop.providers.openai_compatible import OpenAICompatibleProvider

        # api_key_env names the env var holding the bearer token. Default OPENAI_API_KEY for
        # backward compat; set `api_key_env: null` (or false) to truly disable auth so a stray
        # OPENAI_API_KEY isn't leaked to a no-auth local server.
        api_key_env = spec.get("api_key_env", "OPENAI_API_KEY")
        api_key = os.environ.get(api_key_env) if api_key_env else None
        return OpenAICompatibleProvider(
            model=model,
            base_url=spec.get("base_url", "http://localhost:8000/v1"),
            api_key=api_key,
            max_tokens=spec.get("max_tokens", 4096),
            temperature=spec.get("temperature", 0.0),
            price_in=spec.get("price_in", 0.0),
            price_out=spec.get("price_out", 0.0),
            timeout=spec.get("timeout", 120),
        )
    if provider == "fleet":
        from forgeloop.providers.openai_compatible import OpenAICompatibleProvider

        # `base_url` short-circuits everything: the user already has a server (their own, or one
        # started by `forgeloop fleet serve` in another terminal). NOTHING is planned, downloaded
        # or launched on this path — it is a plain connect, and that is the documented escape
        # hatch for anyone who wants to own the server's lifecycle themselves.
        base_url = (spec.get("base_url") or "").strip()
        session = None
        if not base_url:
            if not spec.get("autostart", True):
                raise ValueError(
                    f"model key '{key}': provider 'fleet' with autostart: false needs a base_url "
                    "(start the server yourself with `forgeloop fleet serve <model>` and paste the "
                    "/v1 URL it prints)."
                )
            session = _fleet_session(model, spec.get("profile", "balanced"),
                                     spec.get("context") or 0)
            base_url = session.openai_base_url

        served = spec.get("served_model")
        if not served:
            # llama.cpp keys its /v1 surface on an alias; anything is accepted, but sending the
            # server's own alias is the least surprising thing to see in its logs.
            alias = ""
            if session is not None:
                alias = str(getattr(session.config, "extra", {}).get("alias") or "")
                if not alias:
                    alias = Path(str(session.config.model_path)).stem
            served = alias or "fleet"

        prov = OpenAICompatibleProvider(
            model=served,
            base_url=base_url,
            # A local server has no bearer token, and forwarding a stray OPENAI_API_KEY to
            # 127.0.0.1 would be a small credential leak for no benefit. Opt in explicitly.
            api_key=(os.environ.get(spec["api_key_env"]) if spec.get("api_key_env") else None),
            max_tokens=spec.get("max_tokens", 4096),
            temperature=spec.get("temperature", 0.0),
            price_in=spec.get("price_in", 0.0),
            price_out=spec.get("price_out", 0.0),
            # Local generation on a modest box is slower than a hosted API, and a 120 s default
            # turns a working-but-slow endpoint into a mysterious timeout.
            timeout=spec.get("timeout", 300),
        )
        # Keep the session reachable from the provider so it is not garbage-collected while the
        # provider is still in use. _FLEET_SESSIONS holds the authoritative reference; this one
        # exists so a caller holding only the provider can inspect (or stop) the server behind it.
        prov._fleet_session = session  # type: ignore[attr-defined]
        return prov
    if provider in ("hf", "hf_local"):
        from forgeloop.providers.hf_local import HFLocalProvider

        return HFLocalProvider(
            model=model,
            adapter=spec.get("adapter"),
            max_new_tokens=spec.get("max_new_tokens", 512),
            temperature=spec.get("temperature", 0.0),
            device=spec.get("device"),
        )
    raise NotImplementedError(
        f"provider '{provider}' for model key '{key}' is not implemented yet. "
        "Supported: mock, anthropic, mistral, openai/local/vllm/ollama, fleet, hf/hf_local."
    )


def build_providers(task: Task, models_cfg_path: Optional[Path] = None) -> dict[str, LLMProvider]:
    roles = {
        "planner": task.agents.planner,
        "coder": task.agents.coder,
        "debugger": task.agents.debugger,
        "reviewer": task.agents.reviewer,
    }

    # Offline path: one scripted mock shared across roles (the coder is the only consumer
    # in the MVP, so the scripted sequence is consumed in order across its attempts).
    if task.mock is not None:
        mock = MockProvider(task.mock.responses)
        return {role: mock for role in roles}

    cfg = _load_models_cfg(models_cfg_path)
    cache: dict[tuple, LLMProvider] = {}
    providers: dict[str, LLMProvider] = {}
    for role, key in roles.items():
        spec = cfg.get(key)
        if spec is None:
            known = sorted(cfg)
            sample = ", ".join(known[:5]) + ("..." if len(known) > 5 else "")
            raise ValueError(
                f"model key '{key}' (role '{role}') not found in models.yaml. "
                f"Known keys ({len(known)}): {sample}"
            )
        ck = (spec.get("provider"), spec.get("model", key))
        if spec.get("provider") == "fleet":
            # A fleet entry's identity is the SERVER it would start, and (provider, model) alone
            # does not say which server that is. Without these three, two roles naming the same
            # model at different context lengths would collapse onto whichever spec was resolved
            # first and the other role's `context:` would be silently ignored. Extending the key
            # only for `fleet` keeps every existing config's behaviour byte-identical, and makes
            # this path agree with _fleet_session's cache, which is keyed the same way.
            ck = ck + (spec.get("profile", "balanced"), spec.get("context") or 0,
                       (spec.get("base_url") or "").strip())
        if ck not in cache:
            cache[ck] = _instantiate(key, spec)
        providers[role] = cache[ck]
    return providers


def resolve_provider(key: str, models_cfg_path: Optional[Path] = None) -> LLMProvider:
    """Build a single provider by model key — used by the router for per-attempt selection."""
    cfg = _load_models_cfg(models_cfg_path)
    spec = cfg.get(key)
    if spec is None:
        raise ValueError(f"model key '{key}' not found in models config")
    return _instantiate(key, spec)


def available_model_keys(models_cfg_path: Optional[Path] = None) -> set:
    """Set of model keys defined in the models config (lets the router restrict its choices)."""
    return set(_load_models_cfg(models_cfg_path))
