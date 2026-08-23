"""Batch-12: the autotuner (forgeloop/fleet/autotune.py).

**No process is launched and no second passes on the clock.** The two things autotuning is made of
— a launcher and a benchmarker — are constructor arguments, so this suite substitutes a fake
handle factory and a fake benchmarker whose response surface is a closed-form function with a
KNOWN optimum. That makes the interesting question testable: given a search space whose best point
we chose in advance, does the search find it, and does it stop?

Wall clock is modelled rather than spent. The fake benchmarker advances a counter that the injected
``clock`` reads, so "this benchmark took 20 seconds" is a fact the budget logic sees and the test
run does not. A suite that tested a time budget by waiting would take minutes and still be flaky.

The properties asserted, in the order they matter:

* it FINDS the optimum when the optimum is reachable through the neighbourhood;
* it TERMINATES — on budget, on the evaluation cap, on the round cap, and on convergence;
* a difference smaller than the documented noise threshold does not move the search;
* it is DETERMINISTIC: the same plan and the same surface produce the same evaluations in the same
  order and the same winner;
* a launch that fails is a datum, not a crash, and an autotune that measured nothing hands back the
  planned configuration rather than nothing at all;
* every result reaches the bench store and the winner reaches the config store.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from forgeloop.fleet import autotune as A
from forgeloop.fleet import candidates as C
from forgeloop.fleet.cache import BenchStore, ConfigStore
from forgeloop.fleet.plan import Plan
from forgeloop.fleet.types import (
    BenchmarkResult,
    Candidate,
    ExecutionMode,
    Feasibility,
    FleetError,
    HardwareProfile,
    InferenceConfig,
    ModelProfile,
    PerfPrediction,
    RuntimeProfile,
)

HW_DIR = Path(__file__).parent / "fixtures" / "hardware"
RTX4090 = "rtx4090-24gb-64gb"


@pytest.fixture(autouse=True)
def isolated_home(monkeypatch, tmp_path):
    """Every store in this file writes under a throwaway FORGELOOP_HOME."""
    monkeypatch.setenv("FORGELOOP_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("FORGELOOP_OFFLINE", raising=False)


# ---------------------------------------------------------------------------------------------
# A plan, built by hand
# ---------------------------------------------------------------------------------------------
def hardware() -> HardwareProfile:
    return HardwareProfile.from_json((HW_DIR / f"{RTX4090}.json").read_text(encoding="utf-8"))


MODEL = ModelProfile(
    repo_id="org/Qwen3-8B-GGUF", architecture="qwen3", kind="dense",
    params_total=8_190_000_000, params_active=8_190_000_000, n_layers=36, n_embd=4096,
    n_heads=32, n_kv_heads=8, head_dim=128, context_native=32768, vocab_size=151936,
    quant="q4_k_m", weights_bytes=5_027_782_400, source="gguf", name="Qwen3-8B",
)

RUNTIME = RuntimeProfile(name="llama.cpp", version="b4500", available=True,
                         backends=["cuda", "cpu"],
                         features={"flash_attn", "kv_quant", "gpu_offload"})


def config(**overrides) -> InferenceConfig:
    base = InferenceConfig(
        runtime="llama.cpp", model_path="/models/Qwen3-8B-Q4_K_M.gguf", context=16384,
        gpu_layers=36, layers_total=36, cache_type_k="q8_0", cache_type_v="q8_0",
        batch=512, ubatch=128, threads=16, flash_attn=True, mode=ExecutionMode.FULL_GPU,
        port=11455,
    )
    return replace(base, **overrides) if overrides else base


def candidate(cfg: InferenceConfig, score: float = 0.9) -> Candidate:
    return Candidate(config=cfg, model=MODEL, feasibility=Feasibility(True, "fits", 10 * 2 ** 30),
                     prediction=PerfPrediction(decode_tps=80.0, basis="analytic"), score=score)


def make_plan(alternatives=()) -> Plan:
    """A plan good enough for the tuner: a chosen candidate, some runners-up, model and machine."""
    return Plan(
        reference="org/Qwen3-8B-GGUF",
        hardware=hardware(),
        model=MODEL,
        runtime=RUNTIME,
        chosen=candidate(config(), 0.91),
        alternatives=[candidate(c, 0.90 - 0.01 * i) for i, c in enumerate(alternatives)],
        stage="done",
    )


# ---------------------------------------------------------------------------------------------
# A response surface with a known optimum, and a wall clock that only moves when we measure
# ---------------------------------------------------------------------------------------------
#: The micro-batch size at which the fake server is fastest. Chosen because it IS in the
#: neighbourhood ``candidates.expand_around`` proposes from the seed (which uses ubatch=128), so a
#: search that works must reach it in one round, and a search that does not is genuinely broken
#: rather than merely unlucky about the shape of the space.
OPTIMUM_UBATCH = 256


class Wall:
    """A clock that advances only when a benchmark runs. Modelled time, not spent time."""

    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def tick(self, seconds: float) -> None:
        self.t += seconds


class Handle:
    """The minimum a handle factory must return: something carrying the config it launched."""

    def __init__(self, cfg: InferenceConfig) -> None:
        self.config = cfg
        self.stopped = 0

    def stop(self) -> None:
        self.stopped += 1


class Surface:
    """A benchmarker whose decode rate is a closed-form function of the configuration.

    ``rate(ubatch) = PEAK - SLOPE * |ubatch - OPTIMUM_UBATCH|`` — a single peak, no plateau, no
    randomness. Prefill and TTFT are derived from the same number so the tiebreak ladder in
    :func:`forgeloop.fleet.bench.compare` has consistent inputs rather than zeros."""

    PEAK = 100.0
    SLOPE = 0.05

    def __init__(self, wall: Wall, seconds: float = 20.0, sane: bool = True) -> None:
        self.wall = wall
        self.seconds = seconds
        self.sane = sane
        self.seen = []

    def rate(self, cfg: InferenceConfig) -> float:
        return self.PEAK - self.SLOPE * abs(int(cfg.ubatch) - OPTIMUM_UBATCH)

    def __call__(self, handle) -> BenchmarkResult:
        cfg = handle.config
        self.seen.append(cfg)
        self.wall.tick(self.seconds)
        rate = self.rate(cfg)
        return BenchmarkResult(
            config_key=cfg.key(), load_time_s=4.0, ttft_s=1.0 / rate, prefill_tps=rate * 10.0,
            decode_tps=rate, ram_peak_bytes=2 * 2 ** 30, vram_peak_bytes=7 * 2 ** 30,
            ok=True, sane=self.sane, samples=3,
        )


def factory(record=None):
    def make(cfg: InferenceConfig) -> Handle:
        handle = Handle(cfg)
        if record is not None:
            record.append(handle)
        return handle

    return make


# ---------------------------------------------------------------------------------------------
# The neighbourhood really does contain the optimum (a fixture sanity check)
# ---------------------------------------------------------------------------------------------
def test_the_search_space_contains_the_planted_optimum():
    """If this fails, every "it finds the optimum" assertion below is vacuous."""
    neighbours = C.expand_around(config(), MODEL, hardware())
    assert any(n.ubatch == OPTIMUM_UBATCH for n in neighbours), [n.ubatch for n in neighbours]


# ---------------------------------------------------------------------------------------------
# It finds the optimum, and it stops
# ---------------------------------------------------------------------------------------------
def test_it_finds_the_known_optimum_and_terminates():
    wall = Wall()
    surface = Surface(wall)
    report = A.TuningReport()
    winner, results = A.autotune(factory(), make_plan(), budget_s=600.0, benchmarker=surface,
                                 clock=wall, report=report)

    assert winner.ubatch == OPTIMUM_UBATCH, f"settled on ubatch={winner.ubatch}"
    assert surface.rate(winner) == pytest.approx(Surface.PEAK)
    assert report.winner_result is not None and report.winner_result.decode_tps == pytest.approx(100.0)
    # It stopped for a reason it can name, and it did not exhaust its bounds to get there.
    assert report.stopped_because
    assert report.rounds <= A.DEFAULT_MAX_ROUNDS
    assert len(results) <= A.DEFAULT_MAX_EVALUATIONS


def test_the_improvement_over_the_planned_configuration_is_measured_at_both_ends():
    wall = Wall()
    report = A.TuningReport()
    A.autotune(factory(), make_plan(), budget_s=600.0, benchmarker=Surface(wall), clock=wall,
               report=report)
    gain = report.improvement
    assert gain is not None
    # seed ubatch=128 -> 93.6 tok/s; optimum 100.0 tok/s.
    assert gain == pytest.approx((100.0 - 93.6) / 93.6, rel=1e-6)
    assert "faster than" in A.format_report(report)


def test_a_flat_surface_stops_after_one_round_without_moving():
    """Nothing to find means one round of probing and an honest "nothing improved"."""
    wall = Wall()

    class Flat(Surface):
        def rate(self, cfg):
            return 50.0

    report = A.TuningReport()
    winner, results = A.autotune(factory(), make_plan(), budget_s=600.0, benchmarker=Flat(wall),
                                 clock=wall, report=report)
    assert report.rounds == 1
    assert "improved" in report.stopped_because
    assert winner.key() == make_plan().config.key() or winner in [t.config for t in report.trials]


def test_a_gain_below_the_noise_threshold_does_not_move_the_search():
    """The documented reason :data:`MIN_RELATIVE_GAIN` exists: a 1% delta is not a discovery.

    Note the deliberate coherence with :data:`forgeloop.fleet.bench.TIE_TOLERANCE` (also 3%): the
    neighbour is not merely ignored by the search, it lands inside ``compare``'s tie band, so the
    final winner is decided by prefill/TTFT/config-key rather than by a decode difference smaller
    than the measurement's own spread."""
    wall = Wall()

    class Whisper(Surface):
        def rate(self, cfg):
            return 50.5 if cfg.ubatch == OPTIMUM_UBATCH else 50.0

    report = A.TuningReport()
    A.autotune(factory(), make_plan(), budget_s=600.0, benchmarker=Whisper(wall), clock=wall,
               report=report)
    assert report.rounds == 1, "a 1% delta must not start a second round"
    assert "improved" in report.stopped_because


def test_the_time_budget_bounds_the_number_of_evaluations():
    """Three 20-second benchmarks fill a 60-second budget; the fourth is never started."""
    wall = Wall()
    surface = Surface(wall, seconds=20.0)
    report = A.TuningReport()
    _, results = A.autotune(factory(), make_plan(), budget_s=60.0, benchmarker=surface, clock=wall,
                            report=report)
    assert len(results) == 3
    assert "time budget" in report.stopped_because
    assert wall.t == pytest.approx(60.0)


def test_a_zero_budget_still_returns_a_configuration():
    """The degenerate case must return the plan's own answer, not raise and not return None."""
    wall = Wall()
    report = A.TuningReport()
    winner, results = A.autotune(factory(), make_plan(), budget_s=0.0, benchmarker=Surface(wall),
                                 clock=wall, report=report)
    assert results == []
    assert winner.key() == make_plan().config.key()
    assert report.winner_result is None
    text = A.format_report(report)
    assert "kept the planned configuration" in text
    assert "never benchmarked" in text, "the reason must name the actual cause"


def test_the_evaluation_cap_bounds_a_fast_machine():
    """A benchmark that costs nothing must still not run forever."""
    wall = Wall()
    report = A.TuningReport()
    _, results = A.autotune(factory(), make_plan(), budget_s=10_000.0,
                            benchmarker=Surface(wall, seconds=0.0), clock=wall,
                            max_evaluations=4, report=report)
    assert len(results) == 4
    assert "evaluation cap" in report.stopped_because


def test_the_round_cap_bounds_an_endlessly_improving_surface():
    """A surface that always rewards one more step is exactly what a round cap is for."""
    wall = Wall()

    class Endless(Surface):
        def rate(self, cfg):
            # Every reduction in offload "improves" things by 20%. Physically nonsense, which is
            # the point: the tuner must not follow a surface off a cliff.
            return 50.0 * (1.2 ** (36 - int(cfg.gpu_layers)))

    report = A.TuningReport()
    A.autotune(factory(), make_plan(), budget_s=10_000.0, benchmarker=Endless(wall), clock=wall,
               max_evaluations=100, max_rounds=2, report=report)
    assert report.rounds == 2
    assert "round cap" in report.stopped_because


# ---------------------------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------------------------
def test_two_identical_runs_evaluate_the_same_points_in_the_same_order():
    def run():
        wall = Wall()
        surface = Surface(wall)
        report = A.TuningReport()
        winner, _ = A.autotune(factory(), make_plan(), budget_s=600.0, benchmarker=surface,
                               clock=wall, report=report)
        return winner.key(), [t.config.key() for t in report.trials]

    first, second = run(), run()
    assert first == second


def test_a_configuration_is_never_benchmarked_twice():
    """The dedup key excludes host and port, so a re-proposal on another port is still a dup."""
    wall = Wall()
    surface = Surface(wall)

    def repeating(centre, trials, model, hw):
        return [replace(centre, port=centre.port + 1), replace(centre, port=centre.port + 2)]

    report = A.TuningReport()
    A.autotune(factory(), make_plan(), budget_s=600.0, benchmarker=surface, clock=wall,
               proposer=repeating, report=report)
    keys = [t.config.key() for t in report.trials]
    assert len(keys) == len(set(keys))
    assert "no neighbour" in report.stopped_because


def test_the_seed_order_is_the_plans_ranked_order():
    """A budget that affords one evaluation must spend it on the plan's own first choice."""
    alts = [config(ubatch=OPTIMUM_UBATCH, batch=1024), config(ubatch=512, batch=2048)]
    wall = Wall()
    surface = Surface(wall, seconds=20.0)
    A.autotune(factory(), make_plan(alts), budget_s=20.0, benchmarker=surface, clock=wall)
    assert len(surface.seen) == 1
    assert surface.seen[0].key() == make_plan().config.key()


def test_top_k_bounds_the_seeding_phase():
    alts = [config(ubatch=64), config(ubatch=512), config(ubatch=1024)]
    wall = Wall()
    surface = Surface(wall, seconds=0.0)
    report = A.TuningReport()
    A.autotune(factory(), make_plan(alts), budget_s=600.0, benchmarker=surface, clock=wall,
               top_k=2, max_evaluations=2, report=report)
    assert [t.source for t in report.trials] == ["seed", "seed"]


# ---------------------------------------------------------------------------------------------
# Failure is a datum
# ---------------------------------------------------------------------------------------------
def test_a_launch_failure_is_recorded_and_the_search_continues():
    wall = Wall()
    surface = Surface(wall)
    seed_key = make_plan().config.key()

    def flaky(cfg):
        if cfg.key() == seed_key:
            raise RuntimeError("CUDA driver version is insufficient")
        return Handle(cfg)

    report = A.TuningReport()
    winner, results = A.autotune(flaky, make_plan([config(ubatch=OPTIMUM_UBATCH)]), budget_s=600.0,
                                 benchmarker=surface, clock=wall, report=report)
    first = results[0]
    assert first.ok is False and "launch failed" in (first.error or "")
    assert first.config_key == seed_key
    assert len(results) > 1, "one bad launch must not end the search"
    assert winner.key() != seed_key


def test_a_benchmarker_that_raises_is_recorded_and_the_handle_is_still_stopped():
    wall = Wall()
    handles = []

    def exploding(handle):
        raise OSError("connection reset by peer")

    _, results = A.autotune(factory(handles), make_plan(), budget_s=600.0, benchmarker=exploding,
                            clock=wall)
    assert results and all(not r.ok for r in results)
    assert "benchmark failed" in (results[0].error or "")
    assert all(h.stopped == 1 for h in handles), "every handle must be stopped exactly once"


def test_when_nothing_can_be_measured_the_planned_configuration_is_returned():
    wall = Wall()

    def always_fails(cfg):
        raise RuntimeError("no binary")

    report = A.TuningReport()
    winner, results = A.autotune(always_fails, make_plan(), budget_s=600.0,
                                 benchmarker=Surface(wall), clock=wall, report=report)
    assert winner.key() == make_plan().config.key()
    assert report.winner_result is None
    assert report.improvement is None
    assert "no seeded configuration produced a usable measurement" in report.stopped_because
    assert results and all(r.ok is False for r in results)


def test_a_fast_but_insane_result_never_wins():
    """``ok`` without ``sane`` is the "fast and useless" case the contract splits out."""
    wall = Wall()
    report = A.TuningReport()
    winner, results = A.autotune(factory(), make_plan(), budget_s=600.0,
                                 benchmarker=Surface(wall, sane=False), clock=wall, report=report)
    assert all(r.ok and not r.sane for r in results)
    assert report.winner_result is None
    assert winner.key() == make_plan().config.key()


# ---------------------------------------------------------------------------------------------
# "Timed but not believed" is not "never ran"
#
# Both collapse `improvement` and `winner_result` to None, and downstream that made a run in which
# every stopwatch succeeded indistinguishable from a run in which no process ever started. The
# POLICY is unchanged — an insane result still steers nothing and wins nothing — but the REPORT now
# says which of the two happened.
# ---------------------------------------------------------------------------------------------
def test_a_timed_but_insane_trial_is_labelled_as_timed_not_as_unmeasured():
    wall = Wall()
    report = A.TuningReport()
    A.autotune(factory(), make_plan(), budget_s=600.0, benchmarker=Surface(wall, sane=False),
               clock=wall, report=report)
    assert report.trials
    assert all(t.verdict == "unsane" for t in report.trials)
    assert all(t.timed and not t.usable for t in report.trials)
    measured, insane, untimed = report.counts()
    assert (measured, untimed) == (0, 0) and insane == len(report.trials)


def test_the_reason_for_a_missing_speed_up_names_the_sanity_check_not_the_stopwatch():
    """The exact false sentence this batch removes: "could not time the starting point"."""
    wall = Wall()
    report = A.TuningReport()
    A.autotune(factory(), make_plan(), budget_s=600.0, benchmarker=Surface(wall, sane=False),
               clock=wall, report=report)
    reason = report.improvement_reason
    assert report.improvement is None
    assert "failed its sanity check" in reason
    assert "was timed at" in reason
    assert "could not time" not in reason


def test_the_reason_names_a_launch_failure_when_that_is_what_happened():
    def always_fails(cfg):
        raise RuntimeError("no binary")

    report = A.TuningReport()
    A.autotune(always_fails, make_plan(), budget_s=600.0, benchmarker=Surface(Wall()),
               clock=Wall(), report=report)
    assert "did not run" in report.improvement_reason
    assert all(t.verdict == "failed" for t in report.trials)


def test_the_report_prints_the_rate_of_a_trial_it_refuses_to_crown():
    wall = Wall()
    report = A.TuningReport()
    A.autotune(factory(), make_plan(), budget_s=600.0, benchmarker=Surface(wall, sane=False),
               clock=wall, report=report)
    text = A.format_report(report)
    assert "NOT eligible" in text
    assert "tok/s" in text, "a real measurement must not be erased by an unfavourable verdict"
    assert "failed the sanity check" in text


# ---------------------------------------------------------------------------------------------
# "Saved" is a receipt, not an assumption
# ---------------------------------------------------------------------------------------------
def test_a_successful_run_reports_the_entry_it_wrote(tmp_path):
    wall = Wall()
    stores = A.TuningStores(config=ConfigStore(root=tmp_path / "cache"))
    report = A.TuningReport()
    A.autotune(factory(), make_plan(), budget_s=600.0, benchmarker=Surface(wall), clock=wall,
               store=stores, report=report)
    assert report.saved_entry is not None
    assert report.not_saved_because == ""
    assert stores.config.entries()[0].key == report.saved_entry.key
    assert "Saved to the config cache" in A.format_report(report)


def test_an_all_insane_run_says_nothing_was_saved_and_saves_nothing(tmp_path):
    """The half of the lie that lived in the CLI: "Saved" printed over an untouched store."""
    wall = Wall()
    stores = A.TuningStores(config=ConfigStore(root=tmp_path / "cache"))
    report = A.TuningReport()
    A.autotune(factory(), make_plan(), budget_s=600.0, benchmarker=Surface(wall, sane=False),
               clock=wall, store=stores, report=report)
    assert report.saved_entry is None
    assert "failed the sanity check" in report.not_saved_because
    assert stores.config.entries() == []
    assert "NOT saved" in A.format_report(report)


def test_a_run_that_launched_nothing_says_so_rather_than_blaming_sanity(tmp_path):
    stores = A.TuningStores(config=ConfigStore(root=tmp_path / "cache"))
    report = A.TuningReport()

    def always_fails(cfg):
        raise RuntimeError("no binary")

    A.autotune(always_fails, make_plan(), budget_s=600.0, benchmarker=Surface(Wall()),
               clock=Wall(), store=stores, report=report)
    assert report.saved_entry is None
    assert "nothing to save" in report.not_saved_because
    assert "sanity" not in report.not_saved_because


def test_no_config_store_means_nothing_was_promised_and_nothing_is_owed():
    wall = Wall()
    report = A.TuningReport()
    A.autotune(factory(), make_plan(), budget_s=600.0, benchmarker=Surface(wall), clock=wall,
               report=report)
    assert report.saved_entry is None
    assert report.not_saved_because == ""


def test_an_unwritable_store_is_reported_rather_than_swallowed(tmp_path):
    class Broken:
        def put(self, *args, **kwargs):
            raise OSError("read-only file system")

    wall = Wall()
    report = A.TuningReport()
    A.autotune(factory(), make_plan(), budget_s=600.0, benchmarker=Surface(wall), clock=wall,
               store=A.TuningStores(config=Broken()), report=report)
    assert report.winner_result is not None, "the measurement itself must survive a broken cache"
    assert report.saved_entry is None
    assert "read-only file system" in report.not_saved_because


# ---------------------------------------------------------------------------------------------
# resolve_config: the config that RAN is the config that is SAVED
# ---------------------------------------------------------------------------------------------
def test_the_resolver_rewrites_every_config_before_it_is_evaluated_or_stored(tmp_path):
    """The bug: the plan carries a bare filename, only the launcher knew the real path, and the
    ConfigStore therefore recorded a winner that could not be started."""
    wall = Wall()
    stores = A.TuningStores(config=ConfigStore(root=tmp_path / "cache"))
    report = A.TuningReport()
    real = "/var/models/real/Qwen3-8B-Q4_K_M.gguf"
    launched = []

    def resolver(cfg):
        return replace(cfg, model_path=real)

    def watching_factory(cfg):
        launched.append(cfg.model_path)
        return Handle(cfg)

    A.autotune(watching_factory, make_plan(), budget_s=600.0, benchmarker=Surface(wall),
               clock=wall, store=stores, resolve_config=resolver, report=report)

    assert launched and set(launched) == {real}
    assert all(t.config.model_path == real for t in report.trials)
    assert report.saved_entry.config.model_path == real, "the saved winner must be launchable"


def test_the_saved_entry_is_still_found_under_the_plans_own_model_identity(tmp_path):
    """The lookup key and the write key must agree, or the store answers every read with nothing.

    ``fleet bench`` looks a winner up with ``plan.config.model_path``. Keying the write on the
    resolved absolute path instead would be a permanent, silent cache miss."""
    wall = Wall()
    stores = A.TuningStores(config=ConfigStore(root=tmp_path / "cache"))
    A.autotune(factory(), make_plan(), budget_s=600.0, benchmarker=Surface(wall), clock=wall,
               store=stores,
               resolve_config=lambda cfg: replace(cfg, model_path="/elsewhere/on/disk.gguf"))
    found = stores.config.get(hardware(), make_plan().config.model_path, "llama.cpp", "b4500")
    assert found is not None, "the write must be keyed on the identity the reader will use"
    assert found.config.model_path == "/elsewhere/on/disk.gguf"


def test_the_baseline_is_still_recognised_through_the_resolver():
    """An improvement figure that vanished because the keys stopped matching would be the same
    class of bug, one layer up."""
    wall = Wall()
    report = A.TuningReport()
    A.autotune(factory(), make_plan(), budget_s=600.0, benchmarker=Surface(wall), clock=wall,
               resolve_config=lambda cfg: replace(cfg, model_path="/elsewhere/on/disk.gguf"),
               report=report)
    assert report.baseline_result is not None
    assert report.improvement is not None


def test_a_plan_with_no_configuration_is_refused_loudly():
    """The one thing autotune DOES raise for: being asked to tune nothing."""
    empty = Plan(reference="x", error="nothing fits", next_step="pick a smaller model")
    with pytest.raises(FleetError, match="nothing fits"):
        A.autotune(factory(), empty, budget_s=10.0, benchmarker=Surface(Wall()))


# ---------------------------------------------------------------------------------------------
# Handles are always stopped
# ---------------------------------------------------------------------------------------------
def test_every_handle_is_stopped_exactly_once():
    wall = Wall()
    handles = []
    A.autotune(factory(handles), make_plan(), budget_s=600.0, benchmarker=Surface(wall), clock=wall)
    assert handles
    assert all(h.stopped == 1 for h in handles)


def test_an_injected_stopper_replaces_the_default():
    wall = Wall()
    stopped = []
    A.autotune(factory(), make_plan(), budget_s=600.0, benchmarker=Surface(wall), clock=wall,
               stopper=stopped.append)
    assert len(stopped) >= 1


# ---------------------------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------------------------
def test_every_result_reaches_the_bench_store_and_the_winner_reaches_the_config_store(tmp_path):
    wall = Wall()
    stores = A.TuningStores(bench=BenchStore(root=tmp_path / "cache"),
                            config=ConfigStore(root=tmp_path / "cache"))
    winner, results = A.autotune(factory(), make_plan(), budget_s=600.0, benchmarker=Surface(wall),
                                 clock=wall, store=stores)

    records = stores.bench.records()
    assert len(records) == len(results)
    assert {r.result.config_key for r in records} == {r.config_key for r in results}

    entry = stores.config.get(hardware(), winner.model_path, "llama.cpp", "b4500")
    assert entry is not None
    assert entry.config.key() == winner.key()
    assert entry.benchmark.decode_tps == pytest.approx(Surface.PEAK)


def test_a_bare_bench_store_is_accepted_on_its_own(tmp_path):
    wall = Wall()
    store = BenchStore(root=tmp_path / "cache")
    _, results = A.autotune(factory(), make_plan(), budget_s=600.0, benchmarker=Surface(wall),
                            clock=wall, store=store)
    assert len(store.records()) == len(results)


def test_a_nonsense_store_is_refused_rather_than_silently_ignored():
    with pytest.raises(FleetError, match="store must be"):
        A.autotune(factory(), make_plan(), budget_s=1.0, benchmarker=Surface(Wall()),
                   store="~/somewhere")


def test_an_unwritable_store_does_not_kill_the_run():
    """A bookkeeping problem must not cost the user the measurements they already paid for."""

    class Broken:
        def append(self, *a, **k):
            raise OSError("read-only file system")

        def put(self, *a, **k):
            raise OSError("read-only file system")

    wall = Wall()
    broken = Broken()
    stores = A.TuningStores(bench=broken, config=broken)
    winner, results = A.autotune(factory(), make_plan(), budget_s=600.0, benchmarker=Surface(wall),
                                 clock=wall, store=stores)
    assert results and winner.ubatch == OPTIMUM_UBATCH


# ---------------------------------------------------------------------------------------------
# The optimizer seam
# ---------------------------------------------------------------------------------------------
def test_the_default_proposer_is_coordinate_descent():
    neighbours = A.coordinate_descent(config(), (), MODEL, hardware())
    assert neighbours == C.expand_around(config(), MODEL, hardware())


def test_a_custom_proposer_is_used_and_sees_the_whole_trial_history():
    """The seam a Bayesian optimizer would occupy: centre, history, model, machine."""
    wall = Wall()
    seen_history = []

    def proposer(centre, trials, model, hw):
        seen_history.append(len(trials))
        assert model is MODEL and isinstance(hw, HardwareProfile)
        assert all(isinstance(t, A.Trial) for t in trials)
        return [replace(centre, ubatch=OPTIMUM_UBATCH, batch=1024)] if not seen_history[:-1] else []

    winner, _ = A.autotune(factory(), make_plan(), budget_s=600.0, benchmarker=Surface(wall),
                           clock=wall, proposer=proposer)
    assert seen_history and seen_history[0] >= 1
    assert winner.ubatch == OPTIMUM_UBATCH


# ---------------------------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------------------------
def test_the_report_marks_the_winner_and_names_the_stop_reason():
    wall = Wall()
    report = A.TuningReport()
    A.autotune(factory(), make_plan(), budget_s=600.0, benchmarker=Surface(wall), clock=wall,
               report=report)
    text = A.format_report(report)
    assert "Autotune:" in text
    assert "Stopped because:" in text
    assert text.count("*") >= 1, "the winning row must be marked"
    assert str(len(report.trials)) in text


def test_the_report_never_calls_an_estimate_a_measurement():
    wall = Wall()
    report = A.TuningReport()
    A.autotune(factory(), make_plan(), budget_s=600.0, benchmarker=Surface(wall), clock=wall,
               report=report)
    assert "both measured" in A.format_report(report)
