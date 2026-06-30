"""Resolve agent roles -> provider instances.

If the task carries a `mock:` script, every role is backed by one MockProvider (the offline
path). Otherwise roles are resolved through configs/models.yaml, which maps a model *key*
(referenced by the task's AgentMap) to a concrete provider + model id.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import yaml

from forgeloop.config import MODELS_CFG
from forgeloop.providers.base import LLMProvider
from forgeloop.providers.mock import MockProvider
from forgeloop.schemas.task import Task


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
        "Supported: mock, anthropic, openai/local/vllm/ollama, hf/hf_local."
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
