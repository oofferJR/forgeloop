"""Deterministic, offline provider. Emits scripted responses in order so we can demo the full
fail->pass loop with zero dependencies. The last response repeats once the script is exhausted."""
from __future__ import annotations

import json
from typing import Any

from forgeloop.providers.base import LLMProvider, LLMResponse


class MockProvider(LLMProvider):
    name = "mock"

    def __init__(self, responses: list[dict[str, Any]], model: str = "mock-coder"):
        self.model = model
        self._responses = responses or [{"files": {}, "notes": "no-op mock response"}]
        self._i = 0

    def complete(self, system: str, user: str) -> LLMResponse:
        idx = min(self._i, len(self._responses) - 1)
        payload = self._responses[idx]
        self._i += 1
        # The provider contract is text; agents parse the JSON object out of it.
        return LLMResponse(text=json.dumps(payload), model=self.model, cost_usd=0.0)
