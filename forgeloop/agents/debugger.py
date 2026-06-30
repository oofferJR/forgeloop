"""DebuggerAgent — reads a failed attempt's verifier output and proposes a concrete repair.

LLM-backed; if the provider errors, falls back to a heuristic note built from the classified
failure so the next coder attempt still gets guidance."""
from __future__ import annotations

import json

from forgeloop.agents.prompts import DEBUGGER_SYSTEM, build_debugger_user
from forgeloop.providers.base import LLMProvider


class DebuggerAgent:
    role = "debugger"

    def __init__(self, provider: LLMProvider):
        self.provider = provider

    def diagnose(self, task, attempt) -> str:
        try:
            resp = self.provider.complete(DEBUGGER_SYSTEM, build_debugger_user(task, attempt))
            note = _unwrap(resp.text or "").strip()
            if note:
                return note
        except Exception:  # noqa: BLE001 — fall through to the heuristic note
            pass
        return f"Previous attempt failed [{attempt.failure_type}]. {attempt.failure_summary}".strip()


def _unwrap(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                return str(obj.get("note") or obj.get("notes") or text)
        except json.JSONDecodeError:
            pass
    return text
