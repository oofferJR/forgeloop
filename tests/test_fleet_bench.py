"""Batch-12: the fleet microbenchmark (forgeloop/fleet/bench.py).

HERMETIC AND FAST. Every test drives :func:`run_benchmark` through an injected fake client, an
injected clock and an injected memory sampler, so the suite never opens a socket, never spawns
``nvidia-smi``, and never waits on a real generation. The fakes return canned llama.cpp response
bodies — with a ``timings`` block, without one, with a broken answer, and by raising — which is
exactly the set of situations the module claims to handle.

The behavioural claims under test, in the order the module makes them:

* a server-reported ``timings`` block is preferred over client wall-clock timing;
* when it is absent the wall-clock fallback still produces a number AND says it is approximate;
* a configuration that generates fast garbage is ``ok=True, sane=False`` and can never win;
* the wall-clock budget is enforced, and a truncated run says which phases it skipped;
* :func:`compare` is deterministic, refuses to crown an insane winner, and breaks ties in the
  documented order;
* **a reasoning model is measured, not condemned.** llama-server returns an empty ``content`` and a
  populated ``reasoning_content`` for every request a reasoning model has not finished thinking
  about, and older builds leave the same text inside ``content`` wrapped in ``<think>``. All three
  payload shapes are canned below (:class:`ReasoningClient`, :class:`ThinkTagClient`) and asserted
  to produce a timed, sane result — because the bug this file now guards against reported a working
  Qwen3 server as "degenerate, produced 0 distinct characters".

The memory-sampling tests inject ``gpu_probe`` as well as ``runner``. That is not decoration: the
real probe reads a Windows performance counter, so a hard-coded fake pid would otherwise reach live
PDH on a Windows machine and make this file's hermeticity a matter of which OS ran it.
"""
from __future__ import annotations

import re

import pytest

from forgeloop.fleet import bench as fb
from forgeloop.fleet.runtimes.base import RuntimeHandle
from forgeloop.fleet.types import BenchmarkResult, FleetError, InferenceConfig


# =============================================================================================
# Fakes
# =============================================================================================
def seq_clock(values):
    """Deterministic monotonic clock: yields ``values``, then repeats the last one forever."""
    state = {"i": 0}
    seq = list(values)

    def clock():
        i = min(state["i"], len(seq) - 1)
        state["i"] += 1
        return seq[i]

    return clock


def steady_clock(step: float = 0.01):
    """A clock that advances by a fixed step on every read. Enough for tests that only need the
    budget never to expire."""
    state = {"t": 0.0}

    def clock():
        state["t"] += step
        return state["t"]

    return clock


DECODE_TEXT = "one\ntwo\nthree\nfour\nfive\nsix\nseven\neight\n"

TIMINGS_DECODE = {
    "prompt_n": 24, "prompt_ms": 40.0, "prompt_per_second": 600.0,
    "predicted_n": 128, "predicted_ms": 9500.0, "predicted_per_second": 13.47,
}
TIMINGS_PREFILL = {
    "prompt_n": 512, "prompt_ms": 120.0, "prompt_per_second": 4266.6,
    "predicted_n": 1, "predicted_ms": 80.0, "predicted_per_second": 12.5,
}

SANITY_ANSWERS = {
    "17 + 25": "42",
    "Repeat the following": "forgeloop-fleet-ok",
    "len(": "5",
}


def _sanity_answer(prompt: str, override=None) -> str:
    for needle, answer in SANITY_ANSWERS.items():
        if needle in prompt:
            return (override or {}).get(needle, answer)
    return "?"


class FakeClient:
    """A llama.cpp-shaped server in ~20 lines. ``timings=False`` reproduces a server that does not
    report its own numbers, which is the wall-clock fallback path."""

    def __init__(self, *, timings=True, decode_text=DECODE_TEXT, sanity_override=None,
                 raise_on=None, usage=True):
        self.timings = timings
        self.decode_text = decode_text
        self.sanity_override = sanity_override or {}
        self.raise_on = raise_on or {}
        self.usage = usage
        self.prompts = []

    def complete(self, prompt, *, max_tokens, timeout_s):
        self.prompts.append((prompt, max_tokens, timeout_s))
        for needle, exc in self.raise_on.items():
            if needle in prompt:
                raise exc
        if max_tokens == fb.PREFILL_MAX_TOKENS:
            return self._body("OK", TIMINGS_PREFILL, 512, 1)
        if max_tokens == fb.SANITY_MAX_TOKENS:
            return self._body(_sanity_answer(prompt, self.sanity_override), TIMINGS_PREFILL, 20, 3)
        return self._body(self.decode_text, TIMINGS_DECODE, 24, 128)

    def _body(self, text, timings, prompt_n, predicted_n):
        body = {"choices": [{"message": {"role": "assistant", "content": text}}]}
        if self.usage:
            body["usage"] = {"prompt_tokens": prompt_n, "completion_tokens": predicted_n,
                             "total_tokens": prompt_n + predicted_n}
        if self.timings:
            body["timings"] = dict(timings)
        return body


#: The chain of thought llama-server hands back for the arithmetic task. Long enough that the
#: degeneracy check would fire on an empty visible answer, and it CONTAINS "42" — which is exactly
#: why the sanity checks must not be allowed to read it.
REASONING_TEXT = ("Okay, let's see. The user is asking for the sum of 17 and 25. Adding the tens "
                  "gives 30 and the ones give 12, so the answer is 42.")


class ReasoningClient:
    """llama-server's REAL reasoning shape: ``content=""`` plus a separate ``reasoning_content``.

    Copied from a live capture (llama.cpp b10588, Qwen3-4B-Q4_K_M, ``/v1/chat/completions``): the
    thinking span never appears in ``content``, and ``content`` only becomes non-empty once the
    model has had enough tokens to finish thinking. ``answer_at`` reproduces that threshold, which is
    what makes the adaptive sanity budget testable without a GPU."""

    def __init__(self, *, answer_at: int = 64, timings=True):
        self.answer_at = answer_at
        self.timings = timings
        self.prompts = []

    def complete(self, prompt, *, max_tokens, timeout_s):
        self.prompts.append((prompt, max_tokens, timeout_s))
        answered = int(max_tokens) >= self.answer_at
        if max_tokens == fb.PREFILL_MAX_TOKENS:
            body = {"choices": [{"message": {"role": "assistant", "content": "",
                                             "reasoning_content": "Okay"}}]}
            body["timings"] = dict(TIMINGS_PREFILL)
            return body
        visible = _sanity_answer(prompt) if answered else ""
        if fb.DECODE_PROMPT[:20] in prompt:
            visible = "one\ntwo\nthree\n" if answered else ""
        message = {"role": "assistant", "content": visible, "reasoning_content": REASONING_TEXT}
        body = {"choices": [{"message": message}],
                "usage": {"prompt_tokens": 24, "completion_tokens": int(max_tokens)}}
        if self.timings:
            body["timings"] = dict(TIMINGS_DECODE)
        return body


class ThinkTagClient(ReasoningClient):
    """The same model on a build that does NOT parse reasoning out: the span stays in ``content``.

    Two variants in one fake, because llama.cpp produces both depending on the chat template:
    ``<think>...</think>answer`` when the model emits the opening tag, and ``...</think>answer``
    when the template pre-filled it."""

    def __init__(self, *, answer_at: int = 64, prefilled_open: bool = False):
        super().__init__(answer_at=answer_at)
        self.prefilled_open = prefilled_open

    def complete(self, prompt, *, max_tokens, timeout_s):
        body = super().complete(prompt, max_tokens=max_tokens, timeout_s=timeout_s)
        message = body["choices"][0]["message"]
        thought = message.pop("reasoning_content", "")
        opener = "" if self.prefilled_open else fb.THINK_OPEN
        if message["content"]:
            message["content"] = f"{opener}{thought}{fb.THINK_CLOSE}{message['content']}"
        elif self.prefilled_open:
            # Thinking finished, answer not started. The pre-filled-opener variant has no
            # unterminated shape a client can recognise (see `test_a_prefilled_opener_with_no_
            # closer_is_indistinguishable_from_an_answer`), so the fake does not produce one.
            message["content"] = f"{thought}{fb.THINK_CLOSE}"
        else:
            message["content"] = f"{opener}{thought}"
        return body


def _handle(**over) -> RuntimeHandle:
    cfg = InferenceConfig(model_path="/models/tiny-q4_k_m.gguf", context=4096, port=11455)
    data = dict(pid=0, base_url="http://127.0.0.1:11455", config=cfg,
                started_at=1000.0, ready_at=1003.5)
    data.update(over)
    return RuntimeHandle(**data)


NO_MEMORY = lambda pid: fb.MemorySample()  # noqa: E731 - a one-line injected sampler


# =============================================================================================
# The fixed prompt set
# =============================================================================================
class TestPromptSet:
    def test_prefill_prompts_are_deterministic(self):
        assert fb.prefill_prompt(512) == fb.prefill_prompt(512)
        assert fb.prefill_prompt(512) != fb.prefill_prompt(2048)

    def test_prefill_length_tracks_the_request(self):
        short, long = fb.prefill_prompt(64), fb.prefill_prompt(1024)
        assert len(short.split()) == pytest.approx(64, abs=2)
        assert len(long.split()) == pytest.approx(1024, abs=2)

    def test_absurdly_small_requests_are_clamped_up(self):
        assert len(fb.prefill_prompt(1).split()) >= 8

    def test_there_are_exactly_three_sanity_tasks_each_with_a_stated_reason(self):
        assert len(fb.SANITY_TASKS) == 3
        assert len({t.name for t in fb.SANITY_TASKS}) == 3
        for task in fb.SANITY_TASKS:
            assert task.why.strip(), f"{task.name} must document what it detects"
            assert re.compile(task.pattern)

    def test_each_task_accepts_its_answer_and_rejects_garbage(self):
        expected = {"arithmetic": "42", "echo": "forgeloop-fleet-ok", "code": "5"}
        for task in fb.SANITY_TASKS:
            assert task.check(expected[task.name])
            assert task.check(f"The answer is {expected[task.name]}.")
            assert not task.check("!!!!!!!!!!!!")

    def test_decoding_is_greedy_and_seeded(self):
        assert fb.BENCH_TEMPERATURE == 0.0
        assert isinstance(fb.BENCH_SEED, int)


# =============================================================================================
# Sample extraction
# =============================================================================================
class TestSampleExtraction:
    def test_prefers_server_timings(self):
        body = {"choices": [{"message": {"content": "hi"}}], "timings": dict(TIMINGS_DECODE),
                "usage": {"prompt_tokens": 24, "completion_tokens": 128}}
        s = fb.sample_from_payload(body, wall_s=99.0)
        assert s.basis == "timings"
        assert s.decode_tps == pytest.approx(13.47)
        assert s.prefill_tps == pytest.approx(600.0)
        assert s.ttft_s == pytest.approx(0.040)

    def test_computes_rates_from_counts_when_the_server_reports_no_rates(self):
        body = {"choices": [{"message": {"content": "hi"}}],
                "timings": {"prompt_n": 100, "prompt_ms": 50.0,
                            "predicted_n": 20, "predicted_ms": 1000.0}}
        s = fb.sample_from_payload(body, wall_s=5.0)
        assert s.basis == "timings"
        assert s.decode_tps == pytest.approx(20.0)
        assert s.prefill_tps == pytest.approx(2000.0)

    def test_wall_clock_fallback_says_it_understates(self):
        body = {"choices": [{"message": {"content": "hi"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 100}}
        s = fb.sample_from_payload(body, wall_s=4.0)
        assert s.basis == "wallclock"
        assert s.decode_tps == pytest.approx(25.0)
        assert any("UNDERSTATES" in n for n in s.notes)

    def test_streamed_fallback_excludes_prefill_from_the_decode_window(self):
        body = {"choices": [{"message": {"content": "hi"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 101}}
        s = fb.sample_from_payload(body, wall_s=11.0, ttft_s=1.0)
        assert s.decode_tps == pytest.approx(10.0)
        assert s.prefill_tps == pytest.approx(10.0)

    def test_nonsense_numbers_never_become_rates(self):
        body = {"choices": [{"message": {"content": "hi"}}],
                "timings": {"predicted_per_second": float("nan"), "prompt_per_second": float("inf")}}
        s = fb.sample_from_payload(body, wall_s=1.0)
        assert s.decode_tps is None and s.prefill_tps is None

    def test_extract_text_handles_chat_delta_and_legacy_shapes(self):
        assert fb.extract_text({"choices": [{"message": {"content": "a"}}]}) == "a"
        assert fb.extract_text({"choices": [{"delta": {"content": "b"}}]}) == "b"
        assert fb.extract_text({"choices": [{"text": "c"}]}) == "c"
        assert fb.extract_text({}) == ""
        assert fb.extract_text({"choices": []}) == ""


# =============================================================================================
# Reasoning models
#
# Every payload in this class was copied from a live llama-server capture, not invented. The bug
# these tests exist for reported a healthy Qwen3-4B as producing "0 distinct characters".
# =============================================================================================
class TestReasoningExtraction:
    #: The exact body llama.cpp b10588 returns for a 32-token request to a reasoning model.
    LIVE_EMPTY_CONTENT = {
        "choices": [{
            "finish_reason": "length", "index": 0,
            "message": {"role": "assistant", "content": "",
                        "reasoning_content": "Okay, the user wants me to count upward in words,"},
        }],
        "usage": {"completion_tokens": 32, "prompt_tokens": 38},
        "timings": {"prompt_n": 38, "prompt_ms": 323.019, "prompt_per_second": 117.64,
                    "predicted_n": 32, "predicted_ms": 1021.544, "predicted_per_second": 30.35},
    }

    def test_an_empty_content_with_reasoning_is_not_an_empty_response(self):
        got = fb.split_generated(self.LIVE_EMPTY_CONTENT)
        assert got.visible == ""
        assert got.reasoning.startswith("Okay, the user wants")
        assert got.text == got.reasoning, "all generated text is what timing must count"
        assert got.thought_without_answering is True

    def test_the_degeneracy_check_no_longer_fires_on_a_thinking_model(self):
        sample = fb.sample_from_payload(self.LIVE_EMPTY_CONTENT, wall_s=1.1)
        assert fb.is_degenerate(sample.text) is False
        assert sample.decode_tps == pytest.approx(30.35)
        assert sample.visible_text == ""
        assert sample.reasoning_text

    def test_the_alternative_reasoning_field_spelling_is_read_too(self):
        body = {"choices": [{"message": {"content": "", "reasoning": "thinking"}}]}
        assert fb.split_generated(body) == fb.Generated(visible="", reasoning="thinking")

    def test_an_in_band_think_span_is_split_out_of_content(self):
        body = {"choices": [{"message": {"content": "<think>why 42 though</think>42"}}]}
        got = fb.split_generated(body)
        assert got.visible == "42"
        assert got.reasoning == "why 42 though"

    def test_a_template_that_prefilled_the_opening_tag_still_splits(self):
        body = {"choices": [{"message": {"content": "why 42 though</think>42"}}]}
        assert fb.split_generated(body) == fb.Generated(visible="42", reasoning="why 42 though")

    def test_an_unterminated_think_span_is_all_reasoning_and_no_answer(self):
        body = {"choices": [{"message": {"content": "<think>still working on it"}}]}
        got = fb.split_generated(body)
        assert got.visible == ""
        assert got.thought_without_answering is True

    def test_a_prefilled_opener_with_no_closer_is_indistinguishable_from_an_answer(self):
        """An honest statement of the one shape this cannot recover.

        With the opening tag pre-filled by the template AND the closing tag not yet emitted, the
        bytes on the wire are just text. Nothing in the payload marks it as reasoning, so it is
        read as the answer. Documented rather than papered over: guessing "content with no marker
        might be a thought" would break every non-reasoning model."""
        assert fb.split_think("still working on it") == ("still working on it", "")

    def test_a_plain_model_is_completely_unaffected(self):
        body = {"choices": [{"message": {"content": "42"}}]}
        assert fb.split_generated(body) == fb.Generated(visible="42", reasoning="")
        assert fb.extract_text(body) == fb.extract_visible_text(body) == "42"

    def test_streamed_reasoning_deltas_produce_a_real_first_token_time(self):
        """The live stream: a role-only first chunk, then ``delta.reasoning_content``, then usage.

        ``delta.content`` is ``null`` for the whole thinking span, so a client that only watched
        ``content`` would never see a first token and would report the entire generation as
        time-to-first-token."""

        class LiveStream:
            def stream(self, prompt, *, max_tokens, timeout_s):
                yield {"choices": [{"delta": {"role": "assistant", "content": None}}]}
                for word in ("Okay", ", the", " user"):
                    yield {"choices": [{"delta": {"reasoning_content": word}}]}
                yield {"choices": [{"delta": {}}],
                       "usage": {"prompt_tokens": 38, "completion_tokens": 3}}

        s = fb.measure(LiveStream(), "hi", max_tokens=8, timeout_s=5.0,
                       clock=seq_clock([0.0, 1.0, 5.0]))
        assert s.ttft_s == pytest.approx(1.0), "the first REASONING token is the first token"
        assert s.reasoning_text == "Okay, the user"
        assert s.visible_text == ""
        assert s.decode_tps == pytest.approx(0.5)

    def test_a_think_marker_split_across_two_chunks_still_parses(self):
        """The reason chunks are accumulated raw and parsed once at the end."""

        class SplitMarker:
            def stream(self, prompt, *, max_tokens, timeout_s):
                for piece in ("<thi", "nk>why</thi", "nk>42"):
                    yield {"choices": [{"delta": {"content": piece}}]}

        s = fb.measure(SplitMarker(), "hi", max_tokens=8, timeout_s=5.0, clock=steady_clock())
        assert s.visible_text == "42"
        assert s.reasoning_text == "why"


class TestMeasureStreaming:
    def test_streaming_client_yields_a_real_time_to_first_token(self):
        class StreamingClient:
            def complete(self, prompt, *, max_tokens, timeout_s):  # pragma: no cover - unused
                raise AssertionError("stream() should have been preferred")

            def stream(self, prompt, *, max_tokens, timeout_s):
                for word in ("al", "pha", " be", "ta"):
                    yield {"choices": [{"delta": {"content": word}}]}
                yield {"choices": [{"delta": {}}], "usage": {"prompt_tokens": 3,
                                                             "completion_tokens": 4}}

        # t0=0, first chunk at 1.0, end at 5.0 -> decode window 4.0s for 3 further tokens.
        s = fb.measure(StreamingClient(), "hi", max_tokens=8, timeout_s=5.0,
                       clock=seq_clock([0.0, 1.0, 5.0]))
        assert s.text == "alpha beta"
        assert s.ttft_s == pytest.approx(1.0)
        assert s.decode_tps == pytest.approx(0.75)

    def test_stream_is_skipped_when_the_caller_forbids_it(self):
        class Both:
            def __init__(self):
                self.used = None

            def complete(self, prompt, *, max_tokens, timeout_s):
                self.used = "complete"
                return {"choices": [{"message": {"content": "OK"}}]}

            def stream(self, prompt, *, max_tokens, timeout_s):  # pragma: no cover - not used
                self.used = "stream"
                yield {}

        client = Both()
        fb.measure(client, "hi", max_tokens=1, timeout_s=1.0, clock=steady_clock(),
                   allow_stream=False)
        assert client.used == "complete"


# =============================================================================================
# run_benchmark
# =============================================================================================
class TestRunBenchmark:
    def test_timings_path_produces_measured_rates_and_a_sane_verdict(self):
        client = FakeClient()
        r = fb.run_benchmark(_handle(), client=client, clock=steady_clock(),
                             sample_memory_fn=NO_MEMORY)
        assert r.ok is True and r.sane is True
        assert r.decode_tps == pytest.approx(13.47)
        assert r.prefill_tps == pytest.approx(4266.6)
        assert r.ttft_s == pytest.approx(0.040)
        assert r.load_time_s == pytest.approx(3.5), "load time comes from the handle, measured"
        assert r.config_key == _handle().config.key()
        assert r.samples == 1 + 2 + 3

    def test_the_standard_prompts_are_the_ones_actually_sent(self):
        client = FakeClient()
        fb.run_benchmark(_handle(), client=client, clock=steady_clock(),
                         sample_memory_fn=NO_MEMORY)
        sent = [p for p, _, _ in client.prompts]
        assert sent[0] == fb.DECODE_PROMPT
        assert fb.prefill_prompt(512) in sent and fb.prefill_prompt(2048) in sent
        for task in fb.SANITY_TASKS:
            assert task.prompt in sent

    def test_no_timings_falls_back_to_wall_clock_and_admits_it(self):
        r = fb.run_benchmark(_handle(), client=FakeClient(timings=False), clock=steady_clock(),
                             sample_memory_fn=NO_MEMORY)
        assert r.ok is True
        assert r.decode_tps > 0.0
        assert r.error and "timings" in r.error
        assert "approximate" in r.error

    def test_a_sanity_failure_makes_the_result_insane_but_still_ok(self):
        client = FakeClient(sanity_override={"17 + 25": "1"})
        r = fb.run_benchmark(_handle(), client=client, clock=steady_clock(),
                             sample_memory_fn=NO_MEMORY)
        assert r.ok is True
        assert r.sane is False
        assert "arithmetic" in (r.error or "")
        assert r.decode_tps > 0, "the timing numbers are still real; only the verdict changed"

    def test_fast_garbage_is_caught_by_the_degeneracy_check(self):
        r = fb.run_benchmark(_handle(), client=FakeClient(decode_text="!!!!!!!!!!!!!!!!"),
                             clock=steady_clock(), sample_memory_fn=NO_MEMORY)
        assert r.ok is True and r.sane is False
        assert "degenerate" in (r.error or "")

    def test_a_timeout_on_the_decode_phase_is_a_failed_result_not_an_exception(self):
        client = FakeClient(raise_on={fb.DECODE_PROMPT[:20]: TimeoutError("read timed out")})
        r = fb.run_benchmark(_handle(), client=client, clock=steady_clock(),
                             sample_memory_fn=NO_MEMORY)
        assert r.ok is False and r.sane is False
        assert "TimeoutError" in (r.error or "")
        assert r.decode_tps == 0.0

    def test_a_prefill_timeout_does_not_sink_the_whole_run(self):
        client = FakeClient(raise_on={"Read the following text": TimeoutError("slow")})
        r = fb.run_benchmark(_handle(), client=client, clock=steady_clock(),
                             sample_memory_fn=NO_MEMORY)
        assert r.ok is True
        assert r.prefill_tps == 0.0
        assert "prefill probe" in (r.error or "")

    def test_the_budget_is_enforced_and_truncation_is_reported(self):
        # The clock jumps past the budget right after the decode phase.
        clock = seq_clock([0.0, 0.0, 0.0, 0.0, 1000.0])
        r = fb.run_benchmark(_handle(), client=FakeClient(), clock=clock, budget_s=90.0,
                             sample_memory_fn=NO_MEMORY)
        assert r.ok is True
        assert r.sane is False, "a run whose sanity checks were skipped is not certified sane"
        assert "budget exhausted" in (r.error or "")

    def test_a_budget_already_spent_returns_immediately_without_a_request(self):
        client = FakeClient()
        r = fb.run_benchmark(_handle(), client=client, clock=seq_clock([0.0, 1000.0]),
                             budget_s=1.0, sample_memory_fn=NO_MEMORY)
        assert r.ok is False
        assert client.prompts == []
        assert "budget" in (r.error or "")

    def test_request_timeouts_are_clamped_by_the_remaining_budget(self):
        client = FakeClient()
        fb.run_benchmark(_handle(), client=client, clock=steady_clock(step=1.0),
                         budget_s=10.0, request_timeout_s=60.0, sample_memory_fn=NO_MEMORY)
        assert all(t <= 10.0 for _, _, t in client.prompts)

    def test_disabling_sanity_says_so_rather_than_claiming_sanity_silently(self):
        r = fb.run_benchmark(_handle(), client=FakeClient(), sanity=False, clock=steady_clock(),
                             sample_memory_fn=NO_MEMORY)
        assert r.ok is True
        assert "disabled by the caller" in (r.error or "")

    def test_unmeasured_memory_stays_zero_and_is_labelled(self):
        r = fb.run_benchmark(_handle(), client=FakeClient(), clock=steady_clock(),
                             sample_memory_fn=NO_MEMORY)
        assert r.ram_peak_bytes == 0 and r.vram_peak_bytes == 0
        assert "UNMEASURED" in (r.error or "")
        assert "not as a measurement of zero" in (r.error or "")

    def test_an_unmeasured_vram_peak_is_named_even_when_ram_was_measured(self):
        """The exact shape that used to pass silently: a Windows box with psutil and no VRAM
        attribution reported ``vram_peak_bytes=0`` for a model on a graphics card, and nothing
        anywhere said the number had never been taken."""
        ram_only = lambda pid: fb.MemorySample(ram_bytes=3 << 30, source="psutil")  # noqa: E731
        r = fb.run_benchmark(_handle(), client=FakeClient(), clock=steady_clock(),
                             sample_memory_fn=ram_only)
        assert r.ram_peak_bytes == 3 << 30
        assert r.vram_peak_bytes == 0
        assert "peak VRAM could not be attributed" in (r.error or "")
        assert "peak RAM" not in (r.error or ""), "a pool that WAS measured must not be disclaimed"

    def test_peak_memory_keeps_the_maximum_across_phases(self):
        readings = iter([
            fb.MemorySample(ram_bytes=10, vram_bytes=100, source="fake"),
            fb.MemorySample(ram_bytes=50, vram_bytes=None, source="fake"),
            fb.MemorySample(ram_bytes=20, vram_bytes=300, source="fake"),
        ])
        last = fb.MemorySample(ram_bytes=5, vram_bytes=5, source="fake")

        def sampler(pid):
            nonlocal last
            last = next(readings, last)
            return last

        r = fb.run_benchmark(_handle(), client=FakeClient(), clock=steady_clock(),
                             sample_memory_fn=sampler)
        assert r.ram_peak_bytes == 50
        assert r.vram_peak_bytes == 300, "an unreadable sample must not erase a known peak"

    def test_no_exception_escapes_for_a_totally_dead_server(self):
        class Dead:
            def complete(self, prompt, *, max_tokens, timeout_s):
                raise OSError("connection refused")

        r = fb.run_benchmark(_handle(), client=Dead(), clock=steady_clock(),
                             sample_memory_fn=NO_MEMORY)
        assert r.ok is False and r.sane is False and r.error


class TestReasoningBenchmark:
    """End to end: a reasoning model must come out MEASURED and SANE, not condemned."""

    def test_a_reasoning_model_is_timed_and_certified_rather_than_called_degenerate(self):
        client = ReasoningClient(answer_at=fb.SANITY_REASONING_MAX_TOKENS)
        r = fb.run_benchmark(_handle(), client=client, clock=steady_clock(),
                             sample_memory_fn=NO_MEMORY)
        assert r.ok is True
        assert r.sane is True, r.error
        assert r.decode_tps == pytest.approx(13.47)
        assert "degenerate" not in (r.error or "")

    def test_the_reasoning_span_is_disclosed_rather_than_silently_absorbed(self):
        r = fb.run_benchmark(_handle(), client=ReasoningClient(answer_at=1), clock=steady_clock(),
                             sample_memory_fn=NO_MEMORY)
        assert r.sane is True
        assert "separate reasoning span" in (r.error or "")
        assert "count every generated token" in (r.error or "")

    def test_the_sanity_phase_skips_the_doomed_small_attempt_once_reasoning_is_known(self):
        """The decode phase already proved this server reasons, so the 32-token ask is not made."""
        client = ReasoningClient(answer_at=fb.SANITY_REASONING_MAX_TOKENS)
        fb.run_benchmark(_handle(), client=client, clock=steady_clock(),
                         sample_memory_fn=NO_MEMORY)
        sanity_budgets = [n for prompt, n, _ in client.prompts
                          if any(t.prompt == prompt for t in fb.SANITY_TASKS)]
        assert sanity_budgets == [fb.SANITY_REASONING_MAX_TOKENS] * 3
        assert fb.SANITY_MAX_TOKENS not in sanity_budgets

    def test_an_in_band_think_span_reaches_the_same_verdict(self):
        for prefilled in (False, True):
            client = ThinkTagClient(answer_at=fb.SANITY_REASONING_MAX_TOKENS,
                                    prefilled_open=prefilled)
            r = fb.run_benchmark(_handle(), client=client, clock=steady_clock(),
                                 sample_memory_fn=NO_MEMORY)
            assert r.sane is True, (prefilled, r.error)

    def test_a_reasoning_model_that_answers_wrongly_is_still_caught(self):
        """The budget got bigger; the check did not get weaker."""

        class WrongAnswer(ReasoningClient):
            def complete(self, prompt, *, max_tokens, timeout_s):
                body = super().complete(prompt, max_tokens=max_tokens, timeout_s=timeout_s)
                message = body["choices"][0]["message"]
                if "17 + 25" in prompt and message["content"]:
                    message["content"] = "41"
                return body

        r = fb.run_benchmark(_handle(), client=WrongAnswer(answer_at=1), clock=steady_clock(),
                             sample_memory_fn=NO_MEMORY)
        assert r.ok is True and r.sane is False
        assert "arithmetic" in (r.error or "")

    def test_the_right_answer_hiding_in_the_reasoning_never_counts_as_a_pass(self):
        """``REASONING_TEXT`` contains "42". If the checks read it, they would pass on silence."""

        class NeverAnswers(ReasoningClient):
            def complete(self, prompt, *, max_tokens, timeout_s):
                body = super().complete(prompt, max_tokens=max_tokens, timeout_s=timeout_s)
                body["choices"][0]["message"]["content"] = ""
                return body

        assert "42" in REASONING_TEXT
        r = fb.run_benchmark(_handle(), client=NeverAnswers(), clock=steady_clock(),
                             sample_memory_fn=NO_MEMORY)
        assert r.ok is True, "the timings are real and must survive"
        assert r.decode_tps > 0
        assert r.sane is False
        assert "still reasoning" in (r.error or "")


class TestSanityHelpers:
    def test_run_sanity_retries_once_with_a_bigger_budget_for_a_thinking_model(self):
        client = ReasoningClient(answer_at=fb.SANITY_REASONING_MAX_TOKENS)
        outcomes = fb.run_sanity(client, clock=steady_clock())
        assert all(o.passed for o in outcomes), [o.summary for o in outcomes]
        assert all(o.requests == 2 for o in outcomes), "one small ask, then one big one"
        budgets = [n for _, n, _ in client.prompts]
        assert budgets == [fb.SANITY_MAX_TOKENS, fb.SANITY_REASONING_MAX_TOKENS] * 3

    def test_a_model_that_emits_nothing_at_all_is_not_retried(self):
        """Retrying costs the user's budget, so it fires only on positive evidence of thinking."""

        class Silent:
            def __init__(self):
                self.calls = 0

            def complete(self, prompt, *, max_tokens, timeout_s):
                self.calls += 1
                return {"choices": [{"message": {"content": ""}}]}

        client = Silent()
        outcomes = fb.run_sanity(client, clock=steady_clock())
        assert client.calls == 3
        assert all(o.requests == 1 and not o.passed and not o.still_thinking for o in outcomes)

    def test_a_transport_failure_is_never_retried(self):
        class Dead:
            def __init__(self):
                self.calls = 0

            def complete(self, prompt, *, max_tokens, timeout_s):
                self.calls += 1
                raise OSError("refused")

        client = Dead()
        fb.run_sanity(client, clock=steady_clock())
        assert client.calls == 3

    def test_the_summary_distinguishes_a_wrong_answer_from_an_unfinished_one(self):
        thinking = fb.SanityOutcome(name="arithmetic", passed=False, answer="",
                                    reasoning_chars=140, still_thinking=True, max_tokens=32)
        wrong = fb.SanityOutcome(name="arithmetic", passed=False, answer="41")
        assert "still reasoning after 32 tokens" in thinking.summary
        assert "no visible answer" in thinking.summary
        assert "said '41'" in wrong.summary

    def test_run_sanity_reports_each_task_individually(self):
        outcomes = fb.run_sanity(FakeClient(sanity_override={"len(": "7"}), clock=steady_clock())
        by_name = {o.name: o for o in outcomes}
        assert by_name["arithmetic"].passed and by_name["echo"].passed
        assert by_name["code"].passed is False
        assert "7" in by_name["code"].summary

    def test_a_transport_failure_is_reported_not_raised(self):
        class Dead:
            def complete(self, prompt, *, max_tokens, timeout_s):
                raise OSError("refused")

        outcomes = fb.run_sanity(Dead(), clock=steady_clock())
        assert len(outcomes) == 3
        assert all(o.passed is False and o.error for o in outcomes)

    def test_degeneracy_detector_is_crude_on_purpose(self):
        assert fb.is_degenerate("") is True
        assert fb.is_degenerate("   \n  ") is True
        assert fb.is_degenerate("!!!!!!!!!!!!") is True
        assert fb.is_degenerate("\n\n\n\n\n\n\n\n\n") is True
        # Short correct answers must never be flagged.
        assert fb.is_degenerate("42") is False
        assert fb.is_degenerate("5") is False
        assert fb.is_degenerate("forgeloop-fleet-ok") is False


# =============================================================================================
# Memory sampling honesty
# =============================================================================================
#: Injected everywhere ``sample_vram`` is exercised. The real default probe reads a live Windows
#: performance counter, and a test that reached it would be measuring the machine it ran on.
NO_GPU_COUNTER = lambda pid: None  # noqa: E731


class TestMemorySampling:
    def test_vram_is_attributed_to_our_pid_only(self):
        out = "1234, 4096\n5678, 8192\n"
        vram, source = fb.sample_vram(1234, runner=lambda argv, t: out, gpu_probe=NO_GPU_COUNTER)
        assert vram == 4096 * 1024 * 1024
        assert source == "nvidia-smi"

    def test_vram_sums_across_gpus_for_one_process(self):
        vram, _ = fb.sample_vram(77, runner=lambda argv, t: "77, 1024\n77, 2048\n",
                                 gpu_probe=NO_GPU_COUNTER)
        assert vram == 3072 * 1024 * 1024

    def test_unreadable_vram_is_none_never_the_machine_wide_total(self):
        for out in (None, "", "1234, [N/A]\n", "9999, 4096\n", "Insufficient Permissions\n"):
            vram, source = fb.sample_vram(1234, runner=lambda argv, t: out,
                                          gpu_probe=NO_GPU_COUNTER)
            assert vram is None, out
            assert source == ""

    def test_the_platform_counter_is_the_fallback_when_nvidia_smi_declines(self):
        """The live Windows/WDDM shape: ``nvidia-smi`` prints ``[N/A]`` for a process holding 3 GB.

        Before the fallback existed this returned ``None`` and the benchmark stored 0, which read
        as "this configuration used no VRAM" for a fully-offloaded model."""
        vram, source = fb.sample_vram(1234, runner=lambda argv, t: "1234, [N/A]\n",
                                      gpu_probe=lambda pid: 3_222_147_072)
        assert vram == 3_222_147_072
        assert source == "windows-gpu-counter"

    def test_nvidia_smi_wins_when_it_actually_answers(self):
        called = []
        vram, source = fb.sample_vram(1234, runner=lambda argv, t: "1234, 2048\n",
                                      gpu_probe=lambda pid: called.append(pid) or 999)
        assert source == "nvidia-smi" and vram == 2048 * 1024 * 1024
        assert called == [], "the fallback must not be paid for when the first source answered"

    def test_a_counter_that_reports_nothing_is_still_unmeasured_not_zero(self):
        for value in (None, 0):
            assert fb.sample_vram(1234, runner=lambda argv, t: None,
                                  gpu_probe=lambda pid: value) == (None, "")

    def test_a_raising_counter_never_sinks_the_sample(self):
        def boom(pid):
            raise OSError("pdh.dll is not here")

        assert fb.sample_vram(1234, runner=lambda argv, t: None, gpu_probe=boom) == (None, "")

    def test_no_pid_means_no_reading(self):
        assert fb.sample_vram(0, runner=lambda argv, t: "0, 1\n",
                              gpu_probe=NO_GPU_COUNTER) == (None, "")
        assert fb.sample_ram(None) == (None, "")
        assert fb.sample_vram_windows(0) is None

    def test_merged_max_treats_none_as_unknown_not_zero(self):
        a = fb.MemorySample(ram_bytes=100, vram_bytes=None)
        b = fb.MemorySample(ram_bytes=None, vram_bytes=200)
        merged = a.merged_max(b)
        assert merged.ram_bytes == 100 and merged.vram_bytes == 200


# =============================================================================================
# compare() and format_table()
# =============================================================================================
def _result(key, decode, *, prefill=100.0, ttft=1.0, sane=True, ok=True, samples=1,
            vram=0, ram=0, error=None) -> BenchmarkResult:
    return BenchmarkResult(config_key=key, decode_tps=decode, prefill_tps=prefill, ttft_s=ttft,
                           ok=ok, sane=sane, samples=samples, vram_peak_bytes=vram,
                           ram_peak_bytes=ram, error=error)


class TestCompare:
    def test_fastest_sane_candidate_wins(self):
        winner = fb.compare([_result("a", 10.0), _result("b", 20.0), _result("c", 15.0)])
        assert winner.config_key == "b"

    def test_a_fast_insane_candidate_can_never_win(self):
        winner = fb.compare([_result("fast-garbage", 300.0, sane=False), _result("slow", 9.0)])
        assert winner.config_key == "slow"

    def test_prefill_breaks_a_decode_tie_within_tolerance(self):
        # 20.0 vs 19.8 is inside the 3% tie band, so prefill decides.
        winner = fb.compare([_result("a", 20.0, prefill=100.0), _result("b", 19.8, prefill=900.0)])
        assert winner.config_key == "b"

    def test_a_decode_difference_outside_the_band_is_not_overridden_by_prefill(self):
        winner = fb.compare([_result("a", 20.0, prefill=1.0), _result("b", 10.0, prefill=9000.0)])
        assert winner.config_key == "a"

    def test_ttft_then_samples_then_memory_break_deeper_ties(self):
        assert fb.compare([_result("a", 10.0, ttft=2.0),
                           _result("b", 10.0, ttft=0.5)]).config_key == "b"
        assert fb.compare([_result("a", 10.0, samples=1),
                           _result("b", 10.0, samples=9)]).config_key == "b"
        assert fb.compare([_result("a", 10.0, vram=8_000_000_000),
                           _result("b", 10.0, vram=4_000_000_000)]).config_key == "b"

    def test_config_key_is_the_final_deterministic_tiebreak(self):
        rs = [_result("zzz", 10.0), _result("aaa", 10.0)]
        assert fb.compare(rs).config_key == "aaa"
        assert fb.compare(list(reversed(rs))).config_key == "aaa"

    def test_unmeasured_ttft_sorts_last(self):
        assert fb.compare([_result("a", 10.0, ttft=0.0),
                           _result("b", 10.0, ttft=3.0)]).config_key == "b"

    def test_empty_and_all_failed_raise_with_reasons(self):
        with pytest.raises(FleetError):
            fb.compare([])
        with pytest.raises(FleetError) as exc:
            fb.compare([_result("a", 0.0, ok=False, error="oom"),
                        _result("b", 99.0, sane=False, error="garbage")])
        assert "oom" in str(exc.value) and "garbage" in str(exc.value)

    def test_comparison_is_pure_and_repeatable(self):
        rs = [_result("a", 10.0), _result("b", 12.0), _result("c", 11.0)]
        assert fb.compare(rs) is fb.compare(rs)


class TestFormatTable:
    def test_renders_one_row_per_candidate_and_marks_the_winner(self):
        text = fb.format_table([_result("aaa1", 13.4), _result("bbb2", 22.5)])
        assert "Candidate 1 (aaa1)" in text
        assert "Candidate 2 (bbb2)" in text
        assert "13.4 tok/s" in text and "22.5 tok/s" in text
        assert "* winner: bbb2" in text
        winner_line = [ln for ln in text.splitlines() if "bbb2" in ln][0]
        assert winner_line.startswith("*")

    def test_unmeasured_values_print_as_question_marks_not_zeros(self):
        text = fb.format_table([_result("aaa1", 13.4, vram=0, ram=0, ttft=0.0)])
        assert "?" in text
        assert "0.0 GB" not in text

    def test_failures_are_shown_with_their_reason(self):
        text = fb.format_table([_result("bad", 0.0, ok=False, error="decode phase failed: OSError")])
        assert "FAILED" in text and "OSError" in text

    def test_an_all_failed_table_still_renders(self):
        text = fb.format_table([_result("bad", 0.0, ok=False, error="dead")])
        assert "Candidate 1" in text
        assert "winner" not in text

    def test_empty_input_is_not_a_crash(self):
        assert "no benchmark results" in fb.format_table([])
