"""Real Anthropic provider. Wired but optional — `pip install anthropic` and set
ANTHROPIC_API_KEY to use it. Not exercised by the offline demo.

Model ids (current as of this build): claude-opus-4-8, claude-sonnet-4-6, claude-haiku-4-5-20251001.
"""
from __future__ import annotations

import os

from forgeloop.providers.base import LLMProvider, LLMResponse

# Rough $/million-token estimates for cost tracking. Override per-model in models.yaml if needed.
_PRICES = {
    "claude-opus-4-8": (5.0, 25.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-4-5-20251001": (1.0, 5.0),
}


class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(self, model: str = "claude-sonnet-4-6", max_tokens: int = 4096,
                 price_in: float | None = None, price_out: float | None = None):
        try:
            import anthropic  # noqa: F401
        except ImportError as exc:  # pragma: no cover - exercised only when used
            raise RuntimeError(
                "AnthropicProvider needs the SDK: pip install 'forgeloop[anthropic]' "
                "(or pip install anthropic)."
            ) from exc
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set in the environment.")

        from anthropic import Anthropic

        self.model = model
        self.max_tokens = max_tokens
        self._client = Anthropic()
        pin, pout = _PRICES.get(model, (0.0, 0.0))
        self._price_in = price_in if price_in is not None else pin
        self._price_out = price_out if price_out is not None else pout

    def complete(self, system: str, user: str) -> LLMResponse:
        from forgeloop.providers.retry import with_retries

        resp = with_retries(
            lambda: self._client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
        )
        text = "".join(block.text for block in resp.content if block.type == "text")
        if not text:
            raise ValueError("Anthropic response contains no text blocks")
        in_tok = resp.usage.input_tokens
        out_tok = resp.usage.output_tokens
        cost = (in_tok * self._price_in + out_tok * self._price_out) / 1_000_000
        return LLMResponse(
            text=text,
            model=self.model,
            cost_usd=round(cost, 6),
            input_tokens=in_tok,
            output_tokens=out_tok,
        )
