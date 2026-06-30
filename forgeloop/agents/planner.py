"""PlannerAgent — turns a task into a short plan the coder can follow.

LLM-backed but cheap. If the provider errors, planning degrades to an empty plan and the loop
behaves exactly as the simple path would."""
from __future__ import annotations

import json

from forgeloop.agents.prompts import PLANNER_SYSTEM, build_planner_user
from forgeloop.providers.base import LLMProvider


class PlannerAgent:
    role = "planner"

    def __init__(self, provider: LLMProvider):
        self.provider = provider

    def plan(self, task, context) -> str:
        try:
            resp = self.provider.complete(PLANNER_SYSTEM, build_planner_user(task, context))
            return _unwrap(resp.text or "").strip()
        except Exception:  # noqa: BLE001 — planning is best-effort, never fatal
            return ""


def _unwrap(text: str) -> str:
    """If a (mock) provider returns a JSON object, surface its 'plan'/'notes' for readability."""
    stripped = text.strip()
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                return str(obj.get("plan") or obj.get("notes") or text)
        except json.JSONDecodeError:
            pass
    return text
