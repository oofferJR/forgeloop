"""Fleet microbenchmark — measure the candidates instead of arguing about them.

Every stage before this one in ``forgeloop/fleet`` produces ESTIMATES. The memory model computes
bytes-per-token from a formula; the performance model divides bytes by a bandwidth figure that is
itself often a spec-sheet number. Those estimates are systematically optimistic and, worse,
optimistic by *different amounts for different configurations* — analytic models ignore sampler
overhead, kernel launch latency, PCIe round-trips on hybrid splits, and thermal behaviour, and
those terms are exactly what separates a 24-layer offload from a 28-layer one. Ranking candidates
on predictions therefore ranks the model's blind spots, not the machine.

So the fleet benchmarks. This module takes a server that is already running (a
:class:`~forgeloop.fleet.runtimes.base.RuntimeHandle`), sends it a **fixed, named, deterministic**
prompt set over the OpenAI-compatible endpoint it already exposes, and returns a
:class:`~forgeloop.fleet.types.BenchmarkResult` whose ``basis`` is reality.

**Where the numbers come from, in order of preference.** llama.cpp returns a ``timings`` block on
every completion — ``prompt_n`` / ``prompt_ms`` / ``prompt_per_second`` and ``predicted_n`` /
``predicted_ms`` / ``predicted_per_second`` — measured by the server around its own decode loop.
That is strictly better than anything a client can time, because it excludes HTTP, JSON encoding
and the network stack, and because it counts real tokens rather than our estimate of them. When the
block is absent (a non-llama.cpp OpenAI-compatible server, or an old build) we fall back to
wall-clock timing of a *streamed* completion, which gives an honest time-to-first-token and a
decode rate measured after it. Which path produced a number is recorded, and the fallback's known
bias is stated rather than hidden: without streaming support the client cannot separate prefill
from decode, so the decode rate it reports is a LOWER bound.

**Reasoning models, and why they used to be reported as broken.** A reasoning model does not put its
whole output in ``choices[0].message.content``. llama-server's chat endpoint parses the thinking span
out and returns it separately as ``message.reasoning_content`` (streamed as ``delta.reasoning_content``);
on a build or a template that does not do that parsing, the same text arrives INSIDE ``content``
wrapped in ``<think>...</think>`` — and, for the templates that pre-fill the opening tag, with only
the closing ``</think>`` present. A harness that reads ``content`` and nothing else sees ``""`` from a
model that is generating perfectly well, calls it degenerate, and throws away a valid measurement.
Observed on this repo's own reference machine: Qwen3-4B on llama.cpp b10588 answered every request
with ``content=""`` and 32 tokens of ``reasoning_content``, and the benchmark reported
``sane=False, "produced 0 distinct characters"`` for a server that was working.

So this module splits every response in two (:func:`split_generated`) and uses the halves for
different jobs, which is the only way both jobs stay correct:

* **Timing and degeneracy use ALL generated text.** The server spent decode time on the thinking
  tokens and the user waited for them, so a decode rate that excluded them would understate the cost
  of the configuration. ``predicted_n`` counts them too, which is the number the rates come from.
* **The sanity checks use only the VISIBLE answer.** This is not cosmetic. The chain of thought for
  "what is 17 + 25" contains "42" several times over, so a sanity check that searched the reasoning
  span would pass on a model whose actual answer was empty or wrong — a check that can only pass is
  not a check.

The second half of the same problem is budget. A reasoning model needs hundreds of tokens before it
emits a single visible character: on the reference machine the three tasks below needed 345, 126 and
172 tokens respectively, against a :data:`SANITY_MAX_TOKENS` cap of 32. Every reasoning model
therefore failed all three checks, every result was ``sane=False``, and every measurement was
discarded — which is strictly worse than having no sanity check at all, because the timings were
real and the verdict silently threw them away. So the sanity phase is adaptive: a task whose answer
is empty while a reasoning span was produced is re-asked once with
:data:`SANITY_REASONING_MAX_TOKENS`, and :func:`run_benchmark` skips the wasted small attempt
entirely when the decode phase already showed that this server reasons.

**The sanity tasks, and their honest scope.** Three tiny fixed tasks with exact/regex answers run
after the timing phases. They exist for one specific failure: a configuration that *succeeds* — it
loads, it serves, it emits tokens at a wonderful rate — and produces garbage, because the quant is
broken, the KV cache type destroyed the attention, or the chat template is corrupted so the model
never sees the prompt. Such a config would otherwise WIN the ranking on speed. ``sane=False`` keeps
it out.

**These three tasks catch catastrophic breakage only. They are NOT a quality evaluation.** A
configuration that passes all three can still be materially worse than another that passes all
three — a Q3 quant that answers "17 + 25" correctly may still write worse code than a Q5 one, and
nothing here can see that. Measuring quality means running ForgeLoop's actual task suite against
the model, which costs minutes to hours; this costs seconds. Do not read a passing sanity check as
a quality signal, and never let it substitute for the loop's own execution-grounded evaluation.

**Speed is a requirement, not an aspiration.** The user is waiting while several candidates are
benchmarked in sequence; a benchmark that takes minutes turns provisioning into an overnight job
and the feature goes unused. So the default budget is :data:`DEFAULT_TOTAL_BUDGET_S` seconds of
wall clock for the whole run, enforced between phases and as a per-request timeout. When the budget
runs out, the phases that did complete are reported and the ones that did not are named in
``error`` — a partial measurement labelled partial, never a fabricated completion.

**Determinism.** ``temperature=0``, a fixed :data:`BENCH_SEED`, fixed prompts, fixed token counts.
Two runs of the same config on an idle machine differ only by real machine noise. There is no
randomness anywhere in this module.

**Honest limitations.**

* Peak memory is sampled at phase boundaries, not continuously. A transient spike between samples
  is missed, so ``ram_peak_bytes`` / ``vram_peak_bytes`` are LOWER bounds on the true peak.
* VRAM attribution is tried twice and never guessed. First ``nvidia-smi``'s per-process query;
  when that reports ``[N/A]`` — which is what it does on every Windows/WDDM machine, because the
  display driver owns the allocation and NVML cannot attribute it — the Windows per-process GPU
  performance counter is read instead (:func:`sample_vram_windows`), which is the same number Task
  Manager shows and is vendor-neutral. If neither answers, the peak is left UNMEASURED and
  ``error`` says so in words. The machine-wide "GPU memory used" figure is deliberately never
  substituted: it includes every other process on the card and would be a plausible-looking lie.
  Note the one collapse this module cannot fix from here:
  :class:`~forgeloop.fleet.types.BenchmarkResult` types the peaks as ``int``, so an unmeasured peak
  is stored as ``0``. That is why the "not sampled" sentence is written into ``error`` per pool
  rather than left to be inferred from a zero — a zero that nothing explains reads as a
  measurement, and it is not one.
* Prefill prompt sizes are approximate: we build them from whitespace-separated words and the
  model's tokenizer will disagree by a few percent. That affects which size bucket was asked for,
  not the measured rate — the rate is computed from the server's own ``prompt_n``.
* One sample per phase by default. On a machine with other load, a single sample is noisy; that is
  what ``BenchmarkResult.samples`` is for, and :func:`compare` uses it as a tiebreak.

PURE STDLIB, with ``psutil`` used only behind a guarded import and a working fallback.
"""
from __future__ import annotations

import json
import math
import platform
import re
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from forgeloop.fleet.runtimes.base import RuntimeHandle
from forgeloop.fleet.types import BenchmarkResult, FleetError
from forgeloop.fleet.util import fmt_bytes, fmt_tps, human_duration, probe_spawn_kwargs

# =============================================================================================
# The standard prompt set — FIXED, NAMED CONSTANTS.
#
# These are constants and not parameters on purpose. A benchmark whose prompts vary between runs
# cannot be compared between runs, and "candidate A is faster than candidate B" is only meaningful
# if both answered the same question. Changing anything in this section invalidates every cached
# benchmark result taken with the old values, which is why they are named, versioned by
# BENCH_PROMPT_VERSION, and never derived from user input.
# =============================================================================================
#: Bumped whenever a prompt or token count below changes. Callers that cache results should include
#: it in the cache key so an upgraded ForgeLoop does not compare new numbers against old ones.
#:
#: ``"2"``: the sanity phase became adaptive for reasoning models (see
#: :data:`SANITY_REASONING_MAX_TOKENS`). No prompt changed, but the token budget did, and a run that
#: gave a model 32 tokens to answer is not comparable with one that gave it 512.
BENCH_PROMPT_VERSION: str = "2"

#: Fixed sampling seed. llama.cpp honours ``seed`` per request; servers that ignore it are no worse
#: off, because ``temperature=0`` already pins the sampler to greedy decoding.
BENCH_SEED: int = 20260821

#: Greedy decoding. Any temperature above zero would make the sanity checks flaky and would make
#: two runs of the same configuration produce different token counts.
BENCH_TEMPERATURE: float = 0.0

#: The decode prompt: short input, long output. Short so that the prefill it triggers is a
#: negligible fraction of the measured wall time — which is what makes the wall-clock fallback
#: (which cannot separate prefill from decode without streaming) a usable approximation rather than
#: a badly biased one. The instruction asks for a long, mechanical continuation so the model does
#: not stop early: a run that stops at 12 tokens measures startup overhead, not decode rate.
DECODE_PROMPT: str = (
    "Count upward in words, one number per line, starting from one. "
    "Do not stop, do not comment, do not summarise. Begin now."
)

#: Filler used to build synthetic prefill prompts. Common short English words, most of which are a
#: single token for every mainstream BPE vocabulary, so word count is a usable proxy for token
#: count. Fixed order — no shuffling, no randomness.
_PREFILL_WORDS: Tuple[str, ...] = (
    "the", "system", "reads", "each", "file", "and", "writes", "a", "report", "for", "every",
    "run", "so", "that", "later", "work", "can", "check", "what", "changed", "in", "the", "code",
    "before", "it", "makes", "a", "new", "plan", "from", "the", "same", "data", "again",
)

#: Preamble on every prefill prompt: instructs a single-token answer so the response is dominated by
#: prefill and the decode phase does not pollute the measurement.
_PREFILL_PREFIX: str = "Read the following text and reply with the single word OK.\n\n"

#: Tokens requested from a prefill probe. 1, not 0: a server asked for zero tokens may short-circuit
#: without running the prompt at all, which would measure nothing.
PREFILL_MAX_TOKENS: int = 1

#: Cap on a sanity answer from a model that answers DIRECTLY. Small enough to be fast; large enough
#: that a chatty model's preamble does not push the real answer past the cutoff.
SANITY_MAX_TOKENS: int = 32

#: Cap on a sanity answer from a model that THINKS FIRST. A reasoning model spends its whole budget
#: in the reasoning span before it emits a single visible character, so 32 tokens is not a strict
#: check on such a model — it is a check that cannot pass, and one that cannot pass discards a real
#: measurement while looking like a safety feature.
#:
#: 512 is a measurement, not a round number: on this repo's reference machine (Qwen3-4B-Q4_K_M,
#: llama.cpp b10588, greedy) the three tasks below reached their visible answer after 345, 126 and
#: 172 generated tokens. 512 clears the worst of them with roughly 50% headroom and still bounds the
#: phase — three tasks at 512 tokens is under a minute on anything ForgeLoop would select. A model
#: that cannot reach "42" in 512 tokens is not one this repo's workers can use, so the cap keeps
#: working as a check rather than becoming a formality.
SANITY_REASONING_MAX_TOKENS: int = 512

#: Per-request HTTP timeout. A configuration that cannot produce 128 tokens in a minute is not one
#: ForgeLoop would ever select, so the timeout doubles as a usability floor.
DEFAULT_REQUEST_TIMEOUT_S: float = 60.0

#: Wall-clock budget for a whole :func:`run_benchmark` call. "A benchmark is seconds, not minutes."
#: Checked between phases and used to shorten per-request timeouts near the end, so the function
#: cannot run away even if the server answers slowly forever.
#:
#: It is a CEILING, not a target: a fast configuration finishes in well under it and the extra
#: headroom costs nothing. It was raised from 90 s when the sanity phase became reasoning-aware,
#: because a reasoning model now spends most of the run there (measured: ~29 s of sanity against
#: ~7 s of timing on the reference machine at 30 tok/s) and a slower machine would otherwise have
#: every result truncated into ``sane=False`` — the exact failure this batch exists to remove.
DEFAULT_TOTAL_BUDGET_S: float = 120.0

#: Timeout for the external memory-sampling helpers (``nvidia-smi``). Short: memory sampling is a
#: nice-to-have and must never extend the benchmark.
MEMORY_PROBE_TIMEOUT_S: float = 4.0


@dataclass
class SanityTask:
    """One tiny deterministic check with a machine-verifiable answer.

    ``pattern`` is a regex searched (not matched) against the response, case-insensitively, so a
    model that wraps the right answer in politeness still passes — we are detecting catastrophic
    breakage, not grading formatting. ``why`` names the specific failure this task detects, which is
    what makes the set auditable: every task must be here for a reason someone can state."""

    name: str
    prompt: str
    pattern: str
    why: str
    max_tokens: int = SANITY_MAX_TOKENS

    def check(self, text: str) -> bool:
        """Does ``text`` contain the expected answer?

        Callers must pass the VISIBLE answer (:attr:`Sample.visible_text`), never the reasoning
        span. A reasoning model states and re-states the right answer while thinking — the chain of
        thought for "17 + 25" contains "42" four times on the reference machine — so searching the
        thinking text would make every one of these tasks pass unconditionally, including on a model
        whose actual answer was empty."""
        return bool(re.search(self.pattern, text or "", flags=re.IGNORECASE | re.DOTALL))


#: The three tasks. Each targets a different catastrophic failure, and there are three rather than
#: thirty because the cost of this whole module is measured in seconds.
SANITY_TASKS: Tuple[SanityTask, ...] = (
    SanityTask(
        name="arithmetic",
        prompt="What is 17 + 25? Reply with only the number.",
        pattern=r"\b42\b",
        why="a broken quantization degrades arithmetic before it degrades fluent prose, so a "
            "wrong answer here is the cheapest available signal that the weights are damaged",
    ),
    SanityTask(
        name="echo",
        prompt="Repeat the following text exactly and output nothing else: forgeloop-fleet-ok",
        pattern=r"forgeloop-fleet-ok",
        why="if the chat template is corrupted the model never sees the instruction, and the one "
            "thing a model cannot do by accident is echo an arbitrary token string it was not shown",
    ),
    SanityTask(
        name="code",
        prompt="In Python, what does len(\"hello\") return? Reply with only the number.",
        pattern=r"\b5\b",
        why="ForgeLoop's workers write code; a model that cannot answer the most elementary "
            "question about the language is unusable for the role regardless of its token rate",
    ),
)


def prefill_prompt(target_tokens: int) -> str:
    """A deterministic synthetic prompt of approximately ``target_tokens`` tokens.

    Built by cycling :data:`_PREFILL_WORDS` — same input, same string, always. "Approximately" is
    load-bearing and honest: we count whitespace-separated words and the model's BPE tokenizer will
    produce a somewhat different count (typically within a few percent for common English words,
    much further off for a tokenizer with an unusual vocabulary). This affects which *size bucket*
    was actually exercised, not the correctness of the measurement, because the reported prefill
    rate is computed from the server's own ``prompt_n`` whenever the server reports one.

    ``target_tokens`` below 8 is clamped up: a prompt too short to fill one batch measures request
    overhead rather than prefill throughput."""
    n = max(8, int(target_tokens))
    prefix_words = len(_PREFILL_PREFIX.split())
    body_words = max(1, n - prefix_words)
    words = [_PREFILL_WORDS[i % len(_PREFILL_WORDS)] for i in range(body_words)]
    return _PREFILL_PREFIX + " ".join(words)


# =============================================================================================
# Client
# =============================================================================================
class BenchClient:
    """Duck-typed protocol for whatever talks to the server. Injected so tests never open a socket.

    Two methods, one required:

    * ``complete(prompt, *, max_tokens, timeout_s) -> Mapping`` — REQUIRED. Returns the parsed
      OpenAI-shaped response body, including llama.cpp's ``timings`` block if the server sent one.
      Raises ``TimeoutError`` on timeout and ``OSError`` on transport failure.
    * ``stream(prompt, *, max_tokens, timeout_s) -> Iterator[Mapping]`` — OPTIONAL. Yields parsed
      SSE chunk payloads. When present it is used for the timing phases, because it is the only way
      a client can measure time-to-first-token; when absent the wall-clock fallback degrades in the
      documented direction (a decode rate that includes prefill, i.e. an underestimate).

    This class is the documentation of that contract and the base for :class:`HttpBenchClient`;
    nothing checks isinstance, so a test fake need only provide the methods."""

    def complete(self, prompt: str, *, max_tokens: int, timeout_s: float) -> Mapping[str, Any]:
        raise NotImplementedError


class HttpBenchClient(BenchClient):
    """The real client: POSTs to ``{base_url}/chat/completions`` with stdlib urllib.

    Uses the chat endpoint rather than llama.cpp's native ``/completion`` deliberately: it is the
    endpoint ForgeLoop's agents will actually use, so it exercises the chat template — which is the
    component the ``echo`` sanity task is designed to catch when broken. A benchmark that bypassed
    the template could certify a server whose real traffic would be garbage.

    No ``requests`` dependency and no retry loop: a benchmark request that needs retrying has
    already told us something about the configuration, and silently retrying would corrupt the
    timing."""

    def __init__(self, base_url: str, model: str = "fleet", *, api_key: Optional[str] = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model or "fleet"
        self.api_key = api_key

    @property
    def url(self) -> str:
        return f"{self.base_url}/chat/completions"

    def _payload(self, prompt: str, max_tokens: int, stream: bool) -> Dict[str, Any]:
        return {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": int(max_tokens),
            "temperature": BENCH_TEMPERATURE,
            "seed": BENCH_SEED,
            "stream": bool(stream),
            "cache_prompt": False,  # llama.cpp-specific: a cached prefix would fake the prefill rate
        }

    def _request(self, payload: Dict[str, Any], timeout_s: float) -> Any:
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
        try:
            return urllib.request.urlopen(req, timeout=timeout_s)  # noqa: S310 - loopback http
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read(2048).decode("utf-8", errors="replace")
            except Exception:
                pass
            raise FleetError(f"benchmark request failed (HTTP {exc.code}): {detail[:400]}") from exc
        except urllib.error.URLError as exc:
            reason = getattr(exc, "reason", exc)
            if isinstance(reason, (TimeoutError, socket_timeout_types())):
                raise TimeoutError(f"benchmark request timed out after {timeout_s:g}s") from exc
            raise OSError(f"benchmark request failed: {reason}") from exc

    def complete(self, prompt: str, *, max_tokens: int, timeout_s: float) -> Mapping[str, Any]:
        resp = self._request(self._payload(prompt, max_tokens, stream=False), timeout_s)
        with resp:
            raw = resp.read()
        try:
            data = json.loads(raw.decode("utf-8", errors="replace"))
        except ValueError as exc:
            raise FleetError(f"benchmark response was not JSON: {raw[:200]!r}") from exc
        if not isinstance(data, dict):
            raise FleetError(f"benchmark response was not a JSON object: {type(data).__name__}")
        return data

    def stream(self, prompt: str, *, max_tokens: int, timeout_s: float) -> Iterator[Mapping[str, Any]]:
        """Yield parsed SSE chunk payloads as they arrive. ``data: [DONE]`` ends the stream.

        Malformed chunks are skipped rather than fatal: a truncated final chunk (which happens when
        a server is killed mid-response) should end the measurement, not replace the whole
        benchmark with a JSON error."""
        resp = self._request(self._payload(prompt, max_tokens, stream=True), timeout_s)
        with resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                payload = line[len("data:"):].strip()
                if payload == "[DONE]":
                    return
                try:
                    chunk = json.loads(payload)
                except ValueError:
                    continue
                if isinstance(chunk, dict):
                    yield chunk


def socket_timeout_types() -> tuple:
    """The exception types urllib uses for a socket timeout, as a tuple for ``isinstance``.

    A function rather than a module constant so ``socket`` is imported lazily — this module is
    imported by the CLI on every ``forgeloop fleet`` invocation and pays for nothing it does not
    use."""
    import socket

    return (socket.timeout,)


# =============================================================================================
# Timing
# =============================================================================================
@dataclass
class Sample:
    """One timed generation, normalized across the timings path and the wall-clock path.

    ``basis`` is the provenance field, matching the discipline in
    :class:`~forgeloop.fleet.types.PerfPrediction`: ``"timings"`` means the SERVER measured its own
    decode loop, ``"wallclock"`` means the CLIENT timed the round trip and the number therefore
    includes HTTP, JSON and (without streaming) prefill. ``None`` fields are unknown, never zero.

    The text arrives in three fields and they are not interchangeable. ``text`` is everything the
    model generated and is what the timing and degeneracy logic reads. ``visible_text`` is the
    answer a user would see and is the ONLY one a sanity check may judge. ``reasoning_text`` is the
    chain of thought, kept because "the model thought for 400 characters and never answered" is a
    completely different diagnosis from "the model said nothing"."""

    text: str = ""
    visible_text: str = ""
    reasoning_text: str = ""
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    prefill_tps: Optional[float] = None
    decode_tps: Optional[float] = None
    ttft_s: Optional[float] = None
    wall_s: float = 0.0
    basis: str = "wallclock"
    notes: List[str] = field(default_factory=list)


def _num(value: Any) -> Optional[float]:
    """Coerce to a finite float, or ``None``. Guards every number read out of a server response —
    a server that reports ``NaN`` for ``predicted_per_second`` must not poison a ranking."""
    if value is None or isinstance(value, bool):
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


# ---------------------------------------------------------------------------------------------
# Reasoning-aware text extraction
# ---------------------------------------------------------------------------------------------
#: Message fields that carry a reasoning model's chain of thought, in preference order.
#: ``reasoning_content`` is what llama-server emits (both on ``message`` and on a streamed
#: ``delta``); ``reasoning`` is the spelling several OpenAI-compatible proxies chose. Anything not
#: on this list stays in ``content`` and is handled by the ``<think>`` path below.
REASONING_FIELDS: Tuple[str, ...] = ("reasoning_content", "reasoning")

#: The in-band markers a build that does NOT parse reasoning leaves in ``content``.
THINK_OPEN: str = "<think>"
THINK_CLOSE: str = "</think>"


@dataclass
class Generated:
    """One response, split into what a user would SEE and what the model was THINKING.

    The split exists because the two halves answer different questions and mixing them breaks both
    (see the module docstring). ``visible`` is the answer; ``reasoning`` is the chain of thought,
    whether the server handed it over in its own field or left it wrapped in ``<think>`` inside the
    content. Both are ``""`` when absent — an empty visible answer is a fact the caller acts on, not
    an error."""

    visible: str = ""
    reasoning: str = ""

    @property
    def text(self) -> str:
        """Everything the model generated, in the order it generated it.

        This is the string for TIMING and for :func:`is_degenerate`: the server spent decode time on
        the reasoning tokens, ``predicted_n`` counted them, and the user waited for them."""
        return self.reasoning + self.visible

    @property
    def thought_without_answering(self) -> bool:
        """Did the model produce a chain of thought and never reach a visible answer?

        The signature of "the token budget ran out mid-thought", which is a BUDGET problem and not a
        model problem — and telling the two apart is the whole reason this property exists."""
        return bool(self.reasoning.strip()) and not self.visible.strip()


def split_think(text: str) -> Tuple[str, str]:
    """Split in-band ``<think>...</think>`` markers out of one string -> ``(visible, reasoning)``.

    Three real shapes, all produced by llama.cpp depending on build, template and whether
    ``--jinja`` is on:

    * ``"<think>why</think>42"`` — the ordinary case.
    * ``"why</think>42"`` — the chat template pre-filled the opening tag, so the model only ever
      emits the closer. Detected by a closing tag whose preceding text contains no opener.
    * ``"<think>why"`` — the token budget ran out mid-thought. Everything after the opener is
      reasoning and the visible answer is empty, which is exactly what the caller needs to know.

    Text with no markers comes back as ``(text, "")``, so this is a no-op for every non-reasoning
    model and costs one ``str.find`` on the happy path. Multiple spans are all stripped; the
    remaining fragments are concatenated in order."""
    if not text:
        return "", ""
    visible: List[str] = []
    reasoning: List[str] = []
    rest = text
    close_at = rest.find(THINK_CLOSE)
    if close_at >= 0 and THINK_OPEN not in rest[:close_at]:
        reasoning.append(rest[:close_at])
        rest = rest[close_at + len(THINK_CLOSE):]
    while True:
        open_at = rest.find(THINK_OPEN)
        if open_at < 0:
            visible.append(rest)
            break
        visible.append(rest[:open_at])
        after = rest[open_at + len(THINK_OPEN):]
        close_at = after.find(THINK_CLOSE)
        if close_at < 0:
            reasoning.append(after)  # unterminated: the budget ran out inside the thought
            break
        reasoning.append(after[:close_at])
        rest = after[close_at + len(THINK_CLOSE):]
    return "".join(visible), "".join(reasoning)


def raw_parts(payload: Mapping[str, Any]) -> Tuple[str, str]:
    """``(content, reasoning)`` exactly as the server spelled them — NO ``<think>`` parsing.

    Separate from :func:`split_generated` because of streaming. An SSE stream cuts the text at
    arbitrary token boundaries, so a ``<think>`` marker can arrive split across two chunks and a
    per-chunk parser would miss it. :func:`measure` therefore accumulates these raw halves over the
    whole stream and parses the markers ONCE at the end.

    Handles every shape this endpoint family produces: chat responses (``message``), streaming
    deltas (``delta``) and legacy completions (``text``). Returns empty strings rather than raising
    on an unexpected shape — an empty response is itself a signal the sanity checks act on, whereas
    an exception here would report a client bug as a model failure."""
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return "", ""
    content: List[str] = []
    reasoning: List[str] = []
    for choice in choices:
        if not isinstance(choice, Mapping):
            continue
        found = False
        for holder in ("message", "delta"):
            part = choice.get(holder)
            if not isinstance(part, Mapping):
                continue
            body = part.get("content")
            if isinstance(body, str):
                content.append(body)
                found = True
            for key in REASONING_FIELDS:
                thought = part.get(key)
                if isinstance(thought, str) and thought:
                    reasoning.append(thought)
                    found = True
                    break
            if found:
                break
        if found:
            continue
        if isinstance(choice.get("text"), str):
            content.append(choice["text"])
    return "".join(content), "".join(reasoning)


def split_generated(payload: Mapping[str, Any]) -> Generated:
    """One response -> :class:`Generated`, handling both ways a server reports reasoning.

    Reads the dedicated field (``reasoning_content`` / ``reasoning``) AND strips any in-band
    ``<think>`` span left in ``content``, because a single deployment can produce either — the same
    llama.cpp binary parses the span out with ``--jinja`` and leaves it in without."""
    content, reasoning = raw_parts(payload)
    visible, inline = split_think(content)
    return Generated(visible=visible, reasoning=reasoning + inline)


def extract_text(payload: Mapping[str, Any]) -> str:
    """ALL text the model generated — reasoning included, ``<think>`` markers removed.

    This is the timing/degeneracy string. For the string a user would actually see, and the one the
    sanity checks are allowed to judge, use :func:`extract_visible_text`. For a model that does no
    reasoning the two are identical, which is why this keeps its original name and meaning for every
    caller that predates reasoning models."""
    return split_generated(payload).text


def extract_visible_text(payload: Mapping[str, Any]) -> str:
    """Only the answer a user would see: reasoning span removed, ``<think>`` span removed."""
    return split_generated(payload).visible


def sample_from_payload(payload: Mapping[str, Any], wall_s: float,
                        ttft_s: Optional[float] = None) -> Sample:
    """Normalize one response body into a :class:`Sample`, preferring the server's own ``timings``.

    Preference order, and why:

    1. ``timings.predicted_per_second`` / ``prompt_per_second`` — llama.cpp measured its own decode
       loop. Excludes HTTP, JSON and our clock. Best available truth.
    2. ``timings.predicted_n / predicted_ms`` — same source, computed here when the server reported
       counts but not rates (older builds).
    3. Wall clock over ``usage.completion_tokens``. Marked ``basis="wallclock"``, and when no
       time-to-first-token was measured the note says so explicitly, because in that case the rate
       includes prefill and is a LOWER bound on true decode speed.

    A response with neither timings nor a usage block yields a Sample with ``None`` rates — unknown,
    not zero."""
    generated = split_generated(payload)
    usage = payload.get("usage") if isinstance(payload.get("usage"), Mapping) else {}
    timings = payload.get("timings") if isinstance(payload.get("timings"), Mapping) else {}

    prompt_tokens = _num(timings.get("prompt_n")) or _num(usage.get("prompt_tokens"))
    completion_tokens = _num(timings.get("predicted_n")) or _num(usage.get("completion_tokens"))

    sample = Sample(
        text=generated.text,
        visible_text=generated.visible,
        reasoning_text=generated.reasoning,
        prompt_tokens=int(prompt_tokens) if prompt_tokens is not None else None,
        completion_tokens=int(completion_tokens) if completion_tokens is not None else None,
        wall_s=float(wall_s),
        ttft_s=ttft_s,
    )

    if timings:
        sample.basis = "timings"
        sample.prefill_tps = _num(timings.get("prompt_per_second"))
        sample.decode_tps = _num(timings.get("predicted_per_second"))
        prompt_ms = _num(timings.get("prompt_ms"))
        predicted_ms = _num(timings.get("predicted_ms"))
        if sample.prefill_tps is None and prompt_ms and prompt_tokens:
            sample.prefill_tps = float(prompt_tokens) / (prompt_ms / 1000.0)
        if sample.decode_tps is None and predicted_ms and completion_tokens:
            sample.decode_tps = float(completion_tokens) / (predicted_ms / 1000.0)
        if sample.ttft_s is None and prompt_ms is not None:
            # The server's prefill time is the best available proxy for time-to-first-token when we
            # did not stream: it is the part of the wait the user actually experiences before the
            # first token, minus the request round trip we cannot see from here.
            sample.ttft_s = prompt_ms / 1000.0
        if sample.decode_tps is not None:
            return sample

    # -- fallback ------------------------------------------------------------------------------
    sample.basis = "wallclock"
    if completion_tokens and wall_s > 0:
        if ttft_s is not None and wall_s > ttft_s and completion_tokens > 1:
            # Streamed: the decode window starts at the first token, so prefill is excluded and the
            # first token itself is not counted as decoded within that window.
            sample.decode_tps = (float(completion_tokens) - 1.0) / (wall_s - ttft_s)
            sample.notes.append("decode rate timed by the client after the first streamed token")
        else:
            sample.decode_tps = float(completion_tokens) / wall_s
            sample.notes.append(
                "no server timings and no streamed first-token time: this decode rate includes "
                "prompt processing and HTTP overhead, so it UNDERSTATES the true decode speed"
            )
    if prompt_tokens and ttft_s and ttft_s > 0:
        sample.prefill_tps = float(prompt_tokens) / ttft_s
        sample.notes.append("prefill rate derived from client-measured time-to-first-token")
    return sample


def measure(client: Any, prompt: str, *, max_tokens: int, timeout_s: float,
            clock: Callable[[], float], allow_stream: bool = True) -> Sample:
    """Run one generation and time it. Uses the client's ``stream`` when it has one.

    Streaming is preferred because it is the only way to observe time-to-first-token from outside
    the server, and TTFT is what a user of an agent actually feels. When the client has no
    ``stream`` (or ``allow_stream`` is False, as for the 1-token prefill probes where streaming adds
    only overhead) the request is a plain completion and the resulting Sample says so.

    A reasoning model's first tokens arrive as ``delta.reasoning_content`` and its ``delta.content``
    is ``null`` for the whole thinking span, so "the first chunk that carried text" must count
    reasoning too. It does — otherwise time-to-first-token would be measured from the first VISIBLE
    token, which on Qwen3 is several hundred tokens and ten seconds after the server actually
    started answering, and the resulting TTFT would be a decode measurement wearing a latency
    label. The two halves are accumulated separately and the ``<think>`` markers are parsed once at
    the end, because a stream can split a marker across chunks.

    Exceptions from the client propagate. That is deliberate: a benchmark that swallowed a timeout
    and reported a number would be worse than no benchmark."""
    stream_fn = getattr(client, "stream", None) if allow_stream else None
    if not callable(stream_fn):
        t0 = clock()
        payload = client.complete(prompt, max_tokens=max_tokens, timeout_s=timeout_s)
        wall = max(0.0, clock() - t0)
        return sample_from_payload(payload or {}, wall)

    t0 = clock()
    ttft: Optional[float] = None
    content_pieces: List[str] = []
    reasoning_pieces: List[str] = []
    n_pieces = 0
    last: Dict[str, Any] = {}
    for chunk in stream_fn(prompt, max_tokens=max_tokens, timeout_s=timeout_s):
        if not isinstance(chunk, Mapping):
            continue
        body, thought = raw_parts(chunk)
        if body or thought:
            if ttft is None:
                ttft = max(0.0, clock() - t0)
            n_pieces += 1
        if body:
            content_pieces.append(body)
        if thought:
            reasoning_pieces.append(thought)
        if chunk.get("timings") or chunk.get("usage"):
            last = dict(chunk)
    wall = max(0.0, clock() - t0)
    merged: Dict[str, Any] = dict(last)
    joined_content = "".join(content_pieces)
    joined_reasoning = "".join(reasoning_pieces)
    if joined_content or joined_reasoning or "choices" not in merged:
        # Rebuild one non-streamed-shaped message so `sample_from_payload` sees the whole response
        # instead of the final (empty) delta. The reasoning half is carried in the field the server
        # used, so the split survives the reassembly.
        merged["choices"] = [{"message": {"content": joined_content,
                                          "reasoning_content": joined_reasoning}}]
    sample = sample_from_payload(merged, wall, ttft_s=ttft)
    if sample.completion_tokens is None and n_pieces:
        # No usage block: chunk count is the only token count available. Named as an approximation
        # because one SSE chunk is USUALLY one token and is not guaranteed to be.
        sample.completion_tokens = n_pieces
        sample.notes.append("token count approximated by streamed chunk count (no usage block)")
        if sample.decode_tps is None and ttft is not None and wall > ttft and n_pieces > 1:
            sample.decode_tps = (n_pieces - 1.0) / (wall - ttft)
    return sample


# =============================================================================================
# Memory sampling
# =============================================================================================
@dataclass
class MemorySample:
    """A point-in-time memory reading. ``None`` means UNMEASURED, and never stands in for zero.

    ``source`` names the mechanism that produced each number (``psutil``, ``proc``, ``nvidia-smi``)
    so a reader can judge how much to trust it and a bug report can say where it came from."""

    ram_bytes: Optional[int] = None
    vram_bytes: Optional[int] = None
    source: str = ""

    def merged_max(self, other: "MemorySample") -> "MemorySample":
        """Element-wise max, treating ``None`` as "no reading" rather than as zero.

        This is how peak tracking stays honest across phases: if VRAM was readable during decode but
        not during prefill, the peak keeps the reading it has instead of being reset by an unknown."""
        return MemorySample(
            ram_bytes=_max_opt(self.ram_bytes, other.ram_bytes),
            vram_bytes=_max_opt(self.vram_bytes, other.vram_bytes),
            source=other.source or self.source,
        )


def _max_opt(a: Optional[int], b: Optional[int]) -> Optional[int]:
    if a is None:
        return b
    if b is None:
        return a
    return max(a, b)


#: argv + timeout -> stdout text, or ``None`` if the command could not be run. Injected in tests.
MemoryRunner = Callable[[Sequence[str], float], Optional[str]]


def _default_memory_runner(argv: Sequence[str], timeout_s: float) -> Optional[str]:
    """Run a short query command and return stdout, or ``None`` on any failure. Never raises.

    Spawned through :func:`forgeloop.fleet.util.probe_spawn_kwargs`, the one place the fleet's
    probe policy lives. This function used to spell its own ``subprocess.run`` and omitted the
    Windows ``CREATE_NO_WINDOW`` flag — and it is the probe that runs most often, once per VRAM
    sample for the whole benchmark, so it strobed a console window across the user's screen for
    the duration of the run.

    Unlike :func:`forgeloop.fleet.hardware.default_runner` a non-zero exit yields ``None`` rather
    than stdout: the queries here either answer or do not, and there is no equivalent of
    ``rocm-smi`` printing usable data alongside a failure code."""
    try:
        proc = subprocess.run(  # noqa: S603
            [str(a) for a in argv], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            timeout=timeout_s, check=False, **probe_spawn_kwargs(),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return (proc.stdout or b"").decode("utf-8", errors="replace")


def sample_ram(pid: Optional[int]) -> Tuple[Optional[int], str]:
    """Resident set size of ``pid`` in bytes, and the source that produced it.

    Three tiers, most accurate first: ``psutil`` if the user happens to have it (guarded import — it
    is NOT a ForgeLoop dependency), then ``/proc/<pid>/status`` on Linux, then nothing. Windows
    without psutil returns ``None``: there is no stdlib way to read another process's working set,
    and shelling out to ``tasklist`` for a number we would then have to parse out of a localized
    table is exactly the kind of fragile guess this package refuses to make."""
    if not pid or int(pid) <= 0:
        return None, ""
    try:
        import psutil  # type: ignore
    except ImportError:
        pass
    else:
        try:
            return int(psutil.Process(int(pid)).memory_info().rss), "psutil"
        except Exception:
            return None, ""
    status = Path(f"/proc/{int(pid)}/status")
    try:
        if status.exists():
            for line in status.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        return int(parts[1]) * 1024, "proc"
    except OSError:
        pass
    return None, ""


#: pid -> attributed GPU memory in bytes, or ``None`` when this machine cannot attribute any.
#: Injected in tests so the suite never touches a real performance counter.
VramProbe = Callable[[int], Optional[int]]

#: Windows performance-counter path template for ONE process's on-card GPU memory. The instance
#: name embeds the pid, the adapter LUID and the physical-adapter index, so a single process talking
#: to a single card still produces one instance per adapter it has touched — hence the wildcard and
#: the sum. ``Dedicated Usage`` is the on-card allocation (what the model weights occupy); the
#: sibling ``Shared Usage`` counter is host memory the GPU can reach and is deliberately NOT added,
#: because adding it would report system RAM as VRAM.
_GPU_COUNTER_PATH: str = "\\GPU Process Memory(pid_{pid}_*)\\Dedicated Usage"

#: PDH status codes we care about. ``PDH_MORE_DATA`` is the documented way the expansion call asks
#: to be called again with a buffer, and is therefore a SUCCESS on the first (sizing) call.
_PDH_MORE_DATA: int = 0x800007D2
#: ``PDH_FMT_LARGE`` — format the counter as a 64-bit integer, which is what a byte count is.
_PDH_FMT_LARGE: int = 0x00000400

#: Expanded counter paths per pid. Cached because the first PDH call in a process pays ~1.8 s to
#: initialise the performance-counter machinery (measured on the reference machine) while every
#: later call is ~1 ms — and this probe runs once per benchmark phase. The pid is the whole key: a
#: process's adapter instances do not change while it lives, and a recycled pid would at worst
#: read a stale instance that PDH then reports as unavailable.
_gpu_counter_paths: Dict[int, Tuple[str, ...]] = {}

#: Latched once PDH has proved unusable (not Windows, no ``pdh.dll``, counters disabled) so a
#: machine without the counter pays for the failure once instead of once per sample.
_gpu_counter_unavailable: bool = False


def sample_vram_windows(pid: int) -> Optional[int]:
    r"""On-card GPU memory attributed to ``pid`` by Windows itself, in bytes, or ``None``.

    **Why this exists.** ``nvidia-smi --query-compute-apps=...,used_memory`` answers ``[N/A]`` on
    every Windows/WDDM machine: the display driver owns the allocation, so NVML has nothing to
    attribute. On the reference machine that made :func:`sample_vram` return ``None`` for a
    llama-server holding 3.0 GiB of a 6 GiB card, and — because
    :class:`~forgeloop.fleet.types.BenchmarkResult` types the peak as ``int`` — the result reported
    ``vram_peak_bytes=0`` on a fully-offloaded CUDA run. Zero is a measurement, and that one was
    false.

    **The mechanism.** Windows keeps the per-process figure that Task Manager's "Dedicated GPU
    memory" column shows, in the ``GPU Process Memory`` performance-counter object. This reads it
    through PDH (``pdh.dll``) with ctypes: expand ``\GPU Process Memory(pid_<pid>_*)\Dedicated
    Usage`` into one counter path per adapter instance, open a query, collect once, sum the values.
    It is a RAW counter, so a single collection is a complete reading — no two-sample rate
    arithmetic, no sleep.

    **Why PDH rather than ``typeperf``.** ``typeperf`` shells out (2.8 s per sample, measured) and
    returns a localized CSV whose decimal separator follows the user's locale, so parsing it would
    be a number-format guess on somebody else's machine. PDH returns a 64-bit integer in a struct.

    **Honest limits.** Windows only — ``None`` everywhere else, which is the correct answer because
    the caller's ``nvidia-smi`` path already covers Linux. It reports DEDICATED memory only, so on
    an integrated GPU with no dedicated pool the honest answer is a very small number or ``None``,
    not the shared allocation. It is a point-in-time reading like every other sampler here, so it is
    a lower bound on the true peak. And it is vendor-neutral by construction: the counter exists for
    AMD and Intel adapters too, which is a side benefit of not going through NVML."""
    global _gpu_counter_unavailable

    if _gpu_counter_unavailable or not pid or int(pid) <= 0:
        return None
    if platform.system().strip().lower() != "windows":
        _gpu_counter_unavailable = True
        return None
    try:
        import ctypes
        import ctypes.wintypes as wintypes

        pdh = ctypes.WinDLL("pdh.dll")
    except Exception:  # noqa: BLE001 - no pdh.dll is a fact about the machine, not an error
        _gpu_counter_unavailable = True
        return None

    class _CounterValue(ctypes.Structure):
        # PDH_FMT_COUNTERVALUE: a DWORD status followed by a union whose widest member is a 64-bit
        # integer. ctypes inserts the same natural padding the Windows headers do, so the layout is
        # written without an explicit filler field rather than with a hand-computed one that would
        # be wrong on a 32-bit interpreter.
        _fields_ = [("CStatus", ctypes.c_ulong), ("largeValue", ctypes.c_longlong)]

    key = int(pid)
    paths = _gpu_counter_paths.get(key)
    if paths is None:
        wanted = _GPU_COUNTER_PATH.format(pid=key)
        size = wintypes.DWORD(0)
        rc = pdh.PdhExpandWildCardPathW(None, ctypes.c_wchar_p(wanted), None,
                                        ctypes.byref(size), wintypes.DWORD(0)) & 0xFFFFFFFF
        if rc != _PDH_MORE_DATA or size.value <= 0:
            # No instance for this pid: the process is not using the GPU, or this Windows build
            # does not publish the object. Either way it is unmeasured, never zero.
            return None
        buf = ctypes.create_unicode_buffer(size.value)
        rc = pdh.PdhExpandWildCardPathW(None, ctypes.c_wchar_p(wanted), buf,
                                        ctypes.byref(size), wintypes.DWORD(0)) & 0xFFFFFFFF
        if rc != 0:
            return None
        paths = tuple(p for p in buf[:size.value].split("\0") if p)
        if not paths:
            return None
        _gpu_counter_paths[key] = paths

    query = wintypes.HANDLE()
    if (pdh.PdhOpenQueryW(None, None, ctypes.byref(query)) & 0xFFFFFFFF) != 0:
        _gpu_counter_unavailable = True
        return None
    try:
        handles = []
        for path in paths:
            counter = wintypes.HANDLE()
            if (pdh.PdhAddCounterW(query, ctypes.c_wchar_p(path), None,
                                   ctypes.byref(counter)) & 0xFFFFFFFF) == 0:
                handles.append(counter)
        if not handles:
            return None
        if (pdh.PdhCollectQueryData(query) & 0xFFFFFFFF) != 0:
            return None
        total: Optional[int] = None
        for counter in handles:
            value = _CounterValue()
            rc = pdh.PdhGetFormattedCounterValue(counter, wintypes.DWORD(_PDH_FMT_LARGE), None,
                                                 ctypes.byref(value)) & 0xFFFFFFFF
            if rc == 0:
                total = (total or 0) + int(value.largeValue)
        return total
    finally:
        try:
            pdh.PdhCloseQuery(query)
        except Exception:  # noqa: BLE001 - closing a query must never replace the reading
            pass


def _default_gpu_probe(pid: int) -> Optional[int]:
    """The platform's own per-process GPU accounting, or ``None``. Never raises.

    One indirection so :func:`sample_vram` has a single injectable seam and the test suite can
    guarantee that no performance counter is ever touched — which matters on a Windows CI box, where
    a hard-coded fake pid would otherwise reach real PDH."""
    try:
        return sample_vram_windows(int(pid))
    except Exception:  # noqa: BLE001 - a memory probe must never sink a benchmark
        return None


def sample_vram(pid: Optional[int], *, runner: Optional[MemoryRunner] = None,
                gpu_probe: Optional[VramProbe] = None) -> Tuple[Optional[int], str]:
    """VRAM attributed to ``pid`` in bytes, and the source that produced it, or ``(None, "")``.

    Two mechanisms, tried in order, and the order is the point:

    1. ``nvidia-smi --query-compute-apps=pid,used_memory``, keeping only OUR pid and summing across
       GPUs (correct for a tensor split — the total is what the plan budgeted). This is the right
       first choice because it is what the vendor's own tooling reports and it works on Linux, where
       the counter in step 2 does not exist.
    2. :func:`sample_vram_windows`, the Windows per-process GPU performance counter. Reached exactly
       when step 1 declined to attribute anything, which on Windows/WDDM is ALWAYS: the driver owns
       the allocation and nvidia-smi prints ``[N/A]``. Before this fallback existed, every Windows
       benchmark of a fully-offloaded model reported no VRAM at all.

    The machine-wide ``--query-gpu=memory.used`` is deliberately not a third rung: it sums every
    process on the card, so reporting it as this configuration's peak would be a plausible-looking
    lie, and the fleet's whole discipline is that a number which did not come from reality must say
    so. ``(None, "")`` is the honest answer on hardware neither mechanism can see."""
    if not pid or int(pid) <= 0:
        return None, ""
    run = runner or _default_memory_runner
    out = run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        MEMORY_PROBE_TIMEOUT_S,
    )
    total: Optional[int] = None
    for line in (out or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2 or not parts[0].isdigit():
            continue
        if int(parts[0]) != int(pid):
            continue
        try:
            mib = float(parts[1])
        except ValueError:
            continue  # "N/A" / "Insufficient Permissions" -> unmeasured, not zero
        total = (total or 0) + int(mib * 1024 * 1024)
    if total:
        return total, "nvidia-smi"

    probe = gpu_probe if gpu_probe is not None else _default_gpu_probe
    try:
        attributed = probe(int(pid))
    except Exception:  # noqa: BLE001
        attributed = None
    if attributed and int(attributed) > 0:
        return int(attributed), "windows-gpu-counter"
    return None, ""


def sample_memory(pid: Optional[int], *, runner: Optional[MemoryRunner] = None,
                  gpu_probe: Optional[VramProbe] = None) -> MemorySample:
    """One combined RAM+VRAM reading for ``pid``. Never raises; unknowns stay ``None``."""
    ram, ram_src = sample_ram(pid)
    vram, vram_src = sample_vram(pid, runner=runner, gpu_probe=gpu_probe)
    return MemorySample(ram_bytes=ram, vram_bytes=vram,
                        source="+".join(s for s in (ram_src, vram_src) if s))


# =============================================================================================
# Sanity
# =============================================================================================
@dataclass
class SanityOutcome:
    """Result of one :class:`SanityTask`: did it pass, and what did the model actually say?

    ``answer`` is kept (truncated) because "the model failed the arithmetic check" is not
    actionable, while "the model answered '!!!!!!!!' " immediately tells the user the quant is
    broken rather than the prompt being unlucky. It holds the VISIBLE answer only — a reasoning
    model's chain of thought is summarised by ``reasoning_chars`` instead, because pasting four
    hundred characters of deliberation into an error string helps nobody.

    ``still_thinking`` is the field that separates a broken model from a small budget: it means the
    model produced a reasoning span and never reached a visible answer, i.e. it ran out of tokens
    rather than out of competence. ``requests`` is how many generations this outcome cost, so
    :attr:`~forgeloop.fleet.types.BenchmarkResult.samples` stays a truthful count when a task was
    re-asked with a larger budget."""

    name: str
    passed: bool
    answer: str = ""
    error: Optional[str] = None
    reasoning_chars: int = 0
    still_thinking: bool = False
    max_tokens: int = SANITY_MAX_TOKENS
    requests: int = 1

    @property
    def summary(self) -> str:
        if self.error:
            return f"{self.name}: error ({self.error})"
        if self.passed:
            return f"{self.name}: pass"
        if self.still_thinking:
            return (f"{self.name}: FAIL (still reasoning after {self.max_tokens} tokens — "
                    f"{self.reasoning_chars} characters of thinking, no visible answer)")
        shown = self.answer.strip().replace("\n", " ")[:60]
        return f"{self.name}: FAIL (said {shown!r})"


def _run_one_sanity(client: Any, task: SanityTask, max_tokens: int, timeout_s: float,
                    clock_fn: Callable[[], float]) -> SanityOutcome:
    """One sanity generation, judged on the VISIBLE answer. Never raises.

    ``allow_stream=False``: these are tiny fixed generations where a stream buys nothing but
    per-chunk parsing, and the whole point of the phase is the final text rather than its arrival
    time."""
    try:
        sample = measure(client, task.prompt, max_tokens=int(max_tokens), timeout_s=timeout_s,
                         clock=clock_fn, allow_stream=False)
    except Exception as exc:  # noqa: BLE001 - a transport failure is an outcome, not a crash
        return SanityOutcome(name=task.name, passed=False, error=f"{type(exc).__name__}: {exc}",
                             max_tokens=int(max_tokens))
    return SanityOutcome(
        name=task.name,
        passed=task.check(sample.visible_text),
        answer=sample.visible_text,
        reasoning_chars=len(sample.reasoning_text),
        still_thinking=bool(sample.reasoning_text.strip()) and not sample.visible_text.strip(),
        max_tokens=int(max_tokens),
    )


def run_sanity(client: Any, *, timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
               tasks: Sequence[SanityTask] = SANITY_TASKS,
               clock: Optional[Callable[[], float]] = None,
               max_tokens: Optional[int] = None,
               reasoning_max_tokens: int = SANITY_REASONING_MAX_TOKENS) -> List[SanityOutcome]:
    """Run the fixed sanity tasks against ``client`` and report each outcome.

    Public and separate from :func:`run_benchmark` so the CLI can run just these — "is my server
    producing sense?" is a question worth asking on its own, and it costs a couple of seconds.

    **The verdict is taken on the VISIBLE answer**, never on the reasoning span. See
    :meth:`SanityTask.check` for why that is a correctness requirement and not a preference.

    **The adaptive budget.** A task is first asked with ``max_tokens`` (default: the task's own
    :data:`SANITY_MAX_TOKENS`). If it produced a reasoning span and no visible answer, it is asked
    ONCE more with ``reasoning_max_tokens``. That retry is what stops this function failing every
    reasoning model on earth — and it is bounded at one retry, and only fires when the evidence for
    "it ran out of tokens" is positive (thinking happened, answering did not), so a genuinely broken
    model that emits nothing at all is not re-asked and the phase stays cheap. Callers that already
    know the server reasons should pass ``max_tokens`` directly and skip the wasted first attempt;
    :func:`run_benchmark` does exactly that using what the decode phase already showed.

    A task whose request RAISES is reported with ``passed=False`` and the error text rather than
    aborting the set: one refused connection should not hide two other results, and the caller
    needs to see that the failure was transport, not the model. A raised task is never retried —
    a refused connection will be refused again, and the budget is the user's."""
    clock_fn = clock or time.monotonic
    ceiling = max(1, int(reasoning_max_tokens))
    out: List[SanityOutcome] = []
    for task in tasks:
        first = max(1, int(max_tokens) if max_tokens else int(task.max_tokens))
        outcome = _run_one_sanity(client, task, first, timeout_s, clock_fn)
        if outcome.error is None and not outcome.passed and outcome.still_thinking and first < ceiling:
            retry = _run_one_sanity(client, task, ceiling, timeout_s, clock_fn)
            retry.requests = outcome.requests + retry.requests
            outcome = retry
        out.append(outcome)
    return out


#: A response is degenerate when it is empty or made of almost no distinct characters — the
#: signature of a broken quant ("!!!!!!!!!!", "\n\n\n\n\n\n") or a destroyed KV cache. Eight
#: characters is the threshold below which low diversity is normal ("42", "OK").
_DEGENERATE_MIN_LEN: int = 8
_DEGENERATE_MAX_DISTINCT: int = 2


def is_degenerate(text: str) -> bool:
    """Is this output obviously broken rather than merely wrong?

    Catches the failure the timing phases cannot: a configuration that emits tokens beautifully
    fast, all of them the same character. Deliberately crude — it must never flag a short correct
    answer, so it only fires on empty output or on eight-plus characters drawn from at most two
    distinct ones. It cannot detect subtler degradation (repetitive but varied text, wrong
    language, truncated reasoning); that is what the sanity tasks are for, and neither of them is a
    quality evaluation."""
    stripped = (text or "").strip()
    if not stripped:
        return True
    return len(stripped) >= _DEGENERATE_MIN_LEN and len(set(stripped)) <= _DEGENERATE_MAX_DISTINCT


# =============================================================================================
# The benchmark
# =============================================================================================
def run_benchmark(
    handle: RuntimeHandle,
    *,
    decode_tokens: int = 128,
    prefill_sizes: Sequence[int] = (512, 2048),
    sanity: bool = True,
    client: Optional[Any] = None,
    request_timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
    budget_s: float = DEFAULT_TOTAL_BUDGET_S,
    clock: Optional[Callable[[], float]] = None,
    memory_runner: Optional[MemoryRunner] = None,
    gpu_probe: Optional[VramProbe] = None,
    sample_memory_fn: Optional[Callable[[Optional[int]], MemorySample]] = None,
) -> BenchmarkResult:
    """Measure one running configuration. Returns a :class:`BenchmarkResult`; does not raise for a
    failing server — a server that will not answer IS a result, and the ranker needs it.

    Phases, in order, each skipped (and named in ``error``) if the wall-clock budget is gone:

    1. **Decode** — :data:`DECODE_PROMPT`, ``decode_tokens`` tokens. Produces ``decode_tps`` and
       ``ttft_s``. If this phase fails the run is over: nothing measured afterwards would mean
       anything, and continuing would spend the user's budget confirming a known failure.
    2. **Prefill** — one probe per entry in ``prefill_sizes``, each asking for a single token so the
       response is dominated by prompt processing. Reports the BEST rate observed, because prefill
       throughput rises with prompt length until the batch is saturated and the maximum is the
       property of the configuration we actually want to compare.
    3. **Sanity** — the three fixed tasks. Sets ``sane``. The token budget for this phase is chosen
       from what phase 1 observed: when the decode sample carried a reasoning span, the tasks are
       asked with :data:`SANITY_REASONING_MAX_TOKENS` straight away rather than being asked with 32
       tokens, failing for lack of room, and being re-asked. That saves three wasted generations per
       benchmark on every reasoning model, using evidence this function already paid for.

    ``ok`` means the decode phase completed. ``sane`` means ``ok`` AND the output was not degenerate
    AND every sanity task passed. The split matters: a configuration with ``ok=True, sane=False`` is
    fast and useless, and must never win a ranking.

    ``error`` carries the reason a result is not fully trustworthy — fatal or not. Several reasons
    are joined with ``"; "``. It is ``None`` only for a clean, complete, sane run. Two of those
    reasons exist to stop a ZERO being read as a measurement: an unmeasured RAM peak and an
    unmeasured VRAM peak are each named in words, because
    :class:`~forgeloop.fleet.types.BenchmarkResult` stores them as ``int`` and cannot say "unknown"
    on its own.

    ``client`` is injectable and is the only thing standing between this function and a socket; the
    test suite passes a fake and never opens one. ``clock``, ``memory_runner``, ``gpu_probe`` and
    ``sample_memory_fn`` are injectable for the same reason."""
    clock_fn = clock or time.monotonic
    mem_fn = sample_memory_fn or (
        lambda pid: sample_memory(pid, runner=memory_runner, gpu_probe=gpu_probe)
    )
    started = clock_fn()

    if client is None:
        alias = str(handle.config.extra.get("alias") or "") or Path(str(handle.config.model_path)).stem
        client = HttpBenchClient(handle.openai_base_url, model=alias or "fleet")

    result = BenchmarkResult(config_key=handle.config.key())
    load_s = handle.load_time_s
    if load_s is not None:
        result.load_time_s = float(load_s)

    problems: List[str] = []
    peak = mem_fn(handle.pid)
    samples = 0

    def remaining() -> float:
        return float(budget_s) - (clock_fn() - started)

    def timeout_for() -> float:
        """Per-request timeout, clamped by whatever is left of the total budget."""
        return max(0.0, min(float(request_timeout_s), remaining()))

    # -- phase 1: decode -----------------------------------------------------------------------
    if remaining() <= 0:
        result.error = f"benchmark budget of {budget_s:g}s was already spent before the first request"
        return result
    try:
        decode = measure(client, DECODE_PROMPT, max_tokens=int(decode_tokens),
                         timeout_s=timeout_for(), clock=clock_fn)
    except Exception as exc:
        result.error = f"decode phase failed: {type(exc).__name__}: {exc}"
        return result

    result.ok = True
    samples += 1
    if decode.decode_tps is not None:
        result.decode_tps = float(decode.decode_tps)
    else:
        problems.append("the server reported no usable decode rate")
    if decode.ttft_s is not None:
        result.ttft_s = float(decode.ttft_s)
    if decode.basis != "timings":
        problems.append(
            "no server-side timings block; rates were timed by the client and are approximate"
        )
    problems.extend(decode.notes)
    peak = peak.merged_max(mem_fn(handle.pid))

    # `decode.text` is ALL generated text, reasoning included. Judging degeneracy on the visible
    # answer alone would call every reasoning model broken: at 128 tokens Qwen3 has not finished
    # thinking, so its visible answer is legitimately empty while the server is decoding perfectly.
    degenerate = is_degenerate(decode.text)
    if degenerate:
        problems.append(
            f"decode output was degenerate (produced {len(set((decode.text or '').strip()))} distinct "
            f"characters) — this configuration is fast and useless"
        )

    # Detected once, from a generation already paid for, and used to size phase 3.
    reasoning_chars = len(decode.reasoning_text.strip())
    if reasoning_chars:
        problems.append(
            f"this server returns a separate reasoning span ({reasoning_chars} characters of it in "
            f"the decode phase): the rates above count every generated token including the thinking, "
            f"and the sanity checks judge only the visible answer with a "
            f"{SANITY_REASONING_MAX_TOKENS}-token budget to reach one"
        )

    # -- phase 2: prefill ----------------------------------------------------------------------
    best_prefill: Optional[float] = None
    for size in prefill_sizes:
        if remaining() <= 0:
            problems.append(f"prefill probe at {size} tokens skipped: benchmark budget exhausted")
            continue
        try:
            probe = measure(client, prefill_prompt(int(size)), max_tokens=PREFILL_MAX_TOKENS,
                            timeout_s=timeout_for(), clock=clock_fn, allow_stream=False)
        except Exception as exc:
            problems.append(f"prefill probe at {size} tokens failed: {type(exc).__name__}: {exc}")
            continue
        samples += 1
        if probe.prefill_tps is not None:
            best_prefill = probe.prefill_tps if best_prefill is None else max(best_prefill, probe.prefill_tps)
        peak = peak.merged_max(mem_fn(handle.pid))
    if best_prefill is not None:
        result.prefill_tps = float(best_prefill)
    elif prefill_sizes:
        problems.append("no usable prefill rate was measured")

    # -- phase 3: sanity -----------------------------------------------------------------------
    sane = result.ok and not degenerate and result.decode_tps > 0.0
    if sanity:
        if remaining() <= 0:
            problems.append("sanity checks skipped: benchmark budget exhausted, so this result is "
                            "NOT certified sane")
            sane = False
        else:
            outcomes = run_sanity(client, timeout_s=timeout_for(), clock=clock_fn,
                                  max_tokens=SANITY_REASONING_MAX_TOKENS if reasoning_chars else None)
            samples += sum(max(1, o.requests) for o in outcomes)
            failed = [o for o in outcomes if not o.passed]
            if failed:
                sane = False
                problems.append("sanity checks failed -> " + "; ".join(o.summary for o in failed))
            peak = peak.merged_max(mem_fn(handle.pid))
    else:
        problems.append("sanity checks were disabled by the caller; `sane` reflects only the "
                        "degeneracy check")

    result.sane = bool(sane)
    result.samples = samples
    if peak.ram_bytes is not None:
        result.ram_peak_bytes = int(peak.ram_bytes)
    if peak.vram_bytes is not None:
        result.vram_peak_bytes = int(peak.vram_bytes)
    # Named per POOL, not once for both. The old single note only fired when neither pool was
    # readable, so the common Windows case — psutil supplies RAM, nothing supplies VRAM — reported
    # `vram_peak_bytes=0` for a model sitting on a graphics card with nothing anywhere saying the
    # number was never taken. The contract stores these as ``int`` and cannot hold ``None``, so the
    # word "unmeasured" has to live here or nowhere.
    unmeasured = [name for name, value in (("RAM", peak.ram_bytes), ("VRAM", peak.vram_bytes))
                  if value is None]
    if unmeasured:
        problems.append(
            f"peak {' and '.join(unmeasured)} could not be attributed to the server process on this "
            f"machine, so {'that figure is' if len(unmeasured) == 1 else 'those figures are'} "
            f"reported as 0 meaning UNMEASURED, not as a measurement of zero"
        )
    if remaining() <= 0:
        problems.append(f"the {budget_s:g}s benchmark budget was exhausted")

    result.error = "; ".join(problems) if problems else None
    return result


# =============================================================================================
# Comparison and display
# =============================================================================================
#: Two decode rates within this relative distance are treated as a TIE rather than as an ordering.
#: 3% is below the run-to-run variation a single-sample benchmark on a machine with a browser open
#: will show, so ordering candidates inside that band would be ordering noise — and, worse, would
#: do it non-reproducibly.
TIE_TOLERANCE: float = 0.03


def compare(results: Sequence[BenchmarkResult]) -> BenchmarkResult:
    """Pick the winner. Deterministic, with a fully documented tiebreak ladder.

    Eligibility first: only results with ``ok`` AND ``sane`` can win. A fast, broken configuration
    is not a candidate at any speed — that is the entire reason ``sane`` is a separate field.

    Then, in order:

    1. **Decode rate**, highest. This is what an agent waiting on a token stream feels most.
    2. **Prefill rate**, highest — but only among candidates whose decode rates are within
       :data:`TIE_TOLERANCE` of the best. Prefill matters for long-context coding work, and it is
       the right way to break a decode tie rather than to override a decode difference.
    3. **Time to first token**, lowest, among those still tied on both rates. An unmeasured TTFT
       (stored as 0) sorts LAST here rather than first — "we did not measure it" must not win a
       tiebreak against a candidate that did.
    4. **Sample count**, highest. Between two results that measured the same, prefer the one that
       measured it more times — its number is less likely to be a fluke.
    5. **Peak VRAM then peak RAM**, lowest. Equal speed for less memory leaves room for the rest of
       the machine (and for a bigger context later). Note that an UNMEASURED peak is stored as 0 and
       therefore sorts as "cheapest"; this is the one place the zero-for-unknown collapse in
       :class:`~forgeloop.fleet.types.BenchmarkResult` bites, and it only ever decides a tie between
       results that are otherwise identical.
    6. **``config_key``**, lexicographically smallest. Never reached in practice, and present so
       that the function is total and deterministic — there is no randomness anywhere in the
       optimizer path, including here.

    Raises :class:`~forgeloop.fleet.types.FleetError` on an empty list, or when no result is both
    ``ok`` and ``sane`` — a caller must not be handed a "winner" from a set of failures, and the
    message names each rejection so the recovery ladder (and the user) can see why."""
    if not results:
        raise FleetError("compare: no benchmark results to compare")
    eligible = [r for r in results if r.ok and r.sane]
    if not eligible:
        reasons = "; ".join(
            f"{r.config_key or '?'}: {'not ok' if not r.ok else 'not sane'}"
            + (f" ({r.error})" if r.error else "")
            for r in results
        )
        raise FleetError(f"compare: no benchmarked configuration was both ok and sane -> {reasons}")

    best_decode = max(r.decode_tps for r in eligible)
    band = [r for r in eligible if _within(r.decode_tps, best_decode, TIE_TOLERANCE)]
    if len(band) == 1:
        return band[0]

    best_prefill = max(r.prefill_tps for r in band)
    band2 = [r for r in band if _within(r.prefill_tps, best_prefill, TIE_TOLERANCE)]
    if len(band2) == 1:
        return band2[0]

    return sorted(
        band2,
        key=lambda r: (
            r.ttft_s if r.ttft_s > 0 else float("inf"),
            -r.samples,
            r.vram_peak_bytes,
            r.ram_peak_bytes,
            r.config_key,
        ),
    )[0]


def _within(value: float, best: float, tolerance: float) -> bool:
    """Is ``value`` within ``tolerance`` (relative) of ``best``? Zero ``best`` compares exactly."""
    if best <= 0:
        return value >= best
    return value >= best * (1.0 - tolerance)


def format_table(results: Sequence[BenchmarkResult], *, winner: Optional[BenchmarkResult] = None) -> str:
    """Render results for the CLI, one line per candidate, winner marked with ``*``.

    Every number goes through :mod:`forgeloop.fleet.util`'s formatters, so an unmeasured value
    prints as ``?`` and never as ``0`` — a peak-VRAM column full of ``0.0 GB`` would read as "this
    configuration used no VRAM", which is a lie the fleet must not tell. The verdict column carries
    the ``error`` text for anything that is not clean, truncated to keep the table readable; the
    full text is on the result."""
    if not results:
        return "(no benchmark results)"
    if winner is None:
        try:
            winner = compare(results)
        except FleetError:
            winner = None

    header = ("   ", "Candidate", "decode", "prefill", "TTFT", "peak VRAM", "peak RAM", "n", "verdict")
    rows: List[Tuple[str, ...]] = []
    for i, r in enumerate(results, start=1):
        mark = "*" if winner is not None and r is winner else " "
        rows.append((
            mark,
            f"Candidate {i} ({r.config_key or '?'})",
            fmt_tps(r.decode_tps if r.decode_tps > 0 else None),
            fmt_tps(r.prefill_tps if r.prefill_tps > 0 else None),
            human_duration(r.ttft_s if r.ttft_s > 0 else None),
            fmt_bytes(r.vram_peak_bytes if r.vram_peak_bytes > 0 else None),
            fmt_bytes(r.ram_peak_bytes if r.ram_peak_bytes > 0 else None),
            str(r.samples),
            _verdict(r),
        ))

    widths = [max(len(header[c]), max(len(row[c]) for row in rows)) for c in range(len(header))]
    def line(cells: Sequence[str]) -> str:
        return "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(cells)).rstrip()

    out = [line(header), line(["-" * w for w in widths])]
    out += [line(row) for row in rows]
    if winner is not None:
        out.append("")
        out.append(f"* winner: {winner.config_key} at {fmt_tps(winner.decode_tps)} decode")
    return "\n".join(out)


def _verdict(r: BenchmarkResult, limit: int = 72) -> str:
    """The status column: ``ok``, or the first reason this result is not trustworthy."""
    if not r.ok:
        label = "FAILED"
    elif not r.sane:
        label = "UNSANE"
    elif r.error:
        label = "ok*"
    else:
        return "ok"
    detail = (r.error or "").replace("\n", " ")
    if len(detail) > limit:
        detail = detail[: limit - 3] + "..."
    return f"{label}: {detail}" if detail else label


__all__ = [
    "BENCH_PROMPT_VERSION", "BENCH_SEED", "BENCH_TEMPERATURE", "DECODE_PROMPT",
    "DEFAULT_REQUEST_TIMEOUT_S", "DEFAULT_TOTAL_BUDGET_S", "PREFILL_MAX_TOKENS",
    "REASONING_FIELDS", "SANITY_MAX_TOKENS", "SANITY_REASONING_MAX_TOKENS", "SANITY_TASKS",
    "THINK_CLOSE", "THINK_OPEN", "TIE_TOLERANCE",
    "BenchClient", "Generated", "HttpBenchClient", "MemorySample", "Sample", "SanityOutcome",
    "SanityTask", "VramProbe",
    "compare", "extract_text", "extract_visible_text", "format_table", "is_degenerate", "measure",
    "prefill_prompt", "raw_parts", "run_benchmark", "run_sanity", "sample_from_payload",
    "sample_memory", "sample_ram", "sample_vram", "sample_vram_windows", "split_generated",
    "split_think",
]
