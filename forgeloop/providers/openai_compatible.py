"""OpenAI-compatible chat provider — the local worker-fleet provider.

Talks to any server exposing POST {base_url}/chat/completions in the OpenAI shape: vLLM,
Ollama (with the OpenAI-compat endpoint), llama.cpp's server, LM Studio, or OpenAI itself.

Transport: uses `requests` if importable, else falls back to stdlib urllib.request so NO new
dependency is required. Network calls are wrapped in with_retries (transient errors only)."""
from __future__ import annotations

import json
import os

from forgeloop.providers.base import LLMProvider, LLMResponse
from forgeloop.providers.retry import with_retries


class OpenAICompatibleProvider(LLMProvider):
    name = "openai_compatible"

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.0,
        price_in: float = 0.0,
        price_out: float = 0.0,
        timeout: int = 120,
    ):
        self.model = model
        # Normalize so we can join cleanly regardless of trailing slash.
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.price_in = price_in
        self.price_out = price_out
        self.timeout = timeout

    @property
    def _url(self) -> str:
        return f"{self.base_url}/chat/completions"

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _post(self, payload: dict) -> dict:
        """POST the payload and return the parsed JSON dict. Prefers requests, else urllib.

        Transient transport failures (connection/timeout/HTTP 429/5xx) bubble up to
        with_retries. A 200 OK with a malformed or non-UTF-8 body is *non*-transient and is
        surfaced as a clear ValueError via _loads() rather than a bare JSONDecodeError/
        UnicodeDecodeError (which would confuse callers and waste no retries either way)."""
        body = json.dumps(payload).encode("utf-8")
        headers = self._headers()
        try:
            import requests  # type: ignore
        except ImportError:
            pass  # `requests` absent -> fall through to the stdlib urllib path below.
        else:
            # Only the import is guarded. ConnectionError/Timeout/HTTP 429/5xx (via
            # raise_for_status) bubble to with_retries rather than falling back to urllib.
            resp = requests.post(
                self._url, data=body, headers=headers, timeout=self.timeout
            )
            resp.raise_for_status()
            try:
                return resp.json()
            except ValueError as exc:  # requests' JSONDecodeError subclasses ValueError
                raise ValueError(
                    f"OpenAI-compatible server returned a non-JSON body "
                    f"(HTTP {getattr(resp, 'status_code', '?')})"
                ) from exc

        import urllib.request

        req = urllib.request.Request(
            self._url, data=body, headers=headers, method="POST"
        )
        # urlopen raises HTTPError/URLError on transient failures BEFORE the body is read,
        # so those still reach with_retries; only the body parse (below) is wrapped.
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            raw = r.read()
        return self._loads(raw)

    @staticmethod
    def _loads(raw: "bytes | str") -> dict:
        """Decode + JSON-parse a response body, surfacing failures as clear ValueErrors."""
        if isinstance(raw, (bytes, bytearray)):
            try:
                raw = raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(
                    "OpenAI-compatible response body is not valid UTF-8"
                ) from exc
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"OpenAI-compatible response body is not valid JSON; body starts: {raw[:200]!r}"
            ) from exc

    def complete(self, system: str, user: str) -> LLMResponse:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        data = with_retries(lambda: self._post(payload))

        # Defensive parsing: a 200 OK with a malformed/empty body would otherwise raise a bare
        # IndexError/KeyError that with_retries treats as non-transient. Surface a clear error.
        choices = data.get("choices") if isinstance(data, dict) else None
        if not choices:
            raise ValueError(
                f"OpenAI-compatible response has no 'choices'; got keys: "
                f"{sorted(data) if isinstance(data, dict) else type(data).__name__}"
            )
        message = choices[0].get("message") or {}
        text = message.get("content")
        if text is None:
            raise ValueError(
                "OpenAI-compatible response choice has no message.content"
            )

        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens", 0) or 0)
        out_tok = int(usage.get("completion_tokens", 0) or 0)
        cost = (in_tok * self.price_in + out_tok * self.price_out) / 1_000_000

        return LLMResponse(
            text=text,
            model=self.model,
            cost_usd=round(cost, 6),
            input_tokens=in_tok,
            output_tokens=out_tok,
        )
