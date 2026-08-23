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
  documented order.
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
        assert "not sampled" in (r.error or "")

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


class TestSanityHelpers:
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
class TestMemorySampling:
    def test_vram_is_attributed_to_our_pid_only(self):
        out = "1234, 4096\n5678, 8192\n"
        vram, source = fb.sample_vram(1234, runner=lambda argv, t: out)
        assert vram == 4096 * 1024 * 1024
        assert source == "nvidia-smi"

    def test_vram_sums_across_gpus_for_one_process(self):
        vram, _ = fb.sample_vram(77, runner=lambda argv, t: "77, 1024\n77, 2048\n")
        assert vram == 3072 * 1024 * 1024

    def test_unreadable_vram_is_none_never_the_machine_wide_total(self):
        for out in (None, "", "1234, [N/A]\n", "9999, 4096\n", "Insufficient Permissions\n"):
            vram, source = fb.sample_vram(1234, runner=lambda argv, t: out)
            assert vram is None, out
            assert source == ""

    def test_no_pid_means_no_reading(self):
        assert fb.sample_vram(0, runner=lambda argv, t: "0, 1\n") == (None, "")
        assert fb.sample_ram(None) == (None, "")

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
