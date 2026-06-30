"""LLM provider interface. One method: `complete(system, user) -> LLMResponse`.

Everything that produces tokens (boss model, small workers, mock) implements this, so the agents
and router never care where the model lives (Anthropic, local vLLM/Ollama, or a scripted mock)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class LLMResponse:
    text: str
    model: str = ""
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0


class LLMProvider:
    name: str = "base"
    model: str = "base"

    def complete(self, system: str, user: str) -> LLMResponse:
        raise NotImplementedError
