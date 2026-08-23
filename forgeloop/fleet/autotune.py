"""Autotuning — spend a fixed wall-clock budget turning ESTIMATES into MEASUREMENTS.

:mod:`forgeloop.fleet.plan` ranks configurations with arithmetic. The arithmetic is careful and it
is still arithmetic: bandwidth efficiency is a prior, the compute buffer is a prior, and no model of
llama.cpp knows that this particular build regressed prefill on this particular architecture. This
module is where the fleet stops predicting and starts running the thing — and the whole design
question is how to spend a budget measured in minutes on a search space with tens of thousands of
points.

**The mechanism: seed, then coordinate descent.**

1. **Seed.** Benchmark the top :data:`DEFAULT_TOP_K` candidates from the plan, in ranked order. The
   ranker's ordering is information — it is the analytic model's honest best guess — so the first
   configuration measured is the one most likely to win, and a budget that runs out after one
   evaluation still leaves the user with a measured configuration rather than a predicted one.
2. **Local search.** Take the measured winner and evaluate its neighbourhood from
   :func:`forgeloop.fleet.candidates.expand_around` — one axis moved at a time (offload, threads,
   batch), in that fixed order. If a neighbour beats the centre by more than
   :data:`MIN_RELATIVE_GAIN`, it becomes the new centre and the neighbourhood is re-expanded.
   Otherwise the search stops.
3. **Winner.** :func:`forgeloop.fleet.bench.compare` picks it, using the documented tiebreak ladder
   (decode, then prefill within tolerance, then TTFT, then sample count, then peak memory, then
   config key). Nothing here re-implements that ordering.

**Why an improvement THRESHOLD and not "any improvement".** Two runs of the identical configuration
do not produce the identical number — page cache state, thermal headroom and whatever else the
machine is doing move a decode rate by a percent or two. A search that moves on any positive delta
therefore walks forever on noise, spending the user's budget re-measuring the same point under
different names and reporting a "winner" whose margin is smaller than its error bar.
:data:`MIN_RELATIVE_GAIN` is the guard, and it is **a prior, not a measurement**: 3% is chosen to
sit above typical run-to-run variance without discarding the real 10-40% wins that the offload axis
produces. It is a knob (``min_gain=``) precisely because the right value is a property of the
machine, and ForgeLoop has not measured that property on yours.

**Termination is structural, not hopeful.** Three independent bounds, any one of which stops the
search: the wall-clock ``budget_s`` (checked BEFORE each evaluation, never during, so the budget is
"we will not start something new after this point" rather than a broken promise about when the
process ends), ``max_evaluations``, and ``max_rounds`` of local search. On top of that, every
configuration is evaluated at most once — the deduplication key is
:meth:`~forgeloop.fleet.types.InferenceConfig.key`, which deliberately excludes host and port, so
re-proposing a config on a different port cannot smuggle a duplicate benchmark past the budget.

**Determinism.** No randomness anywhere: the seed order is the ranker's order, the neighbourhood
order is ``expand_around``'s documented order, ties break on ``config_key``. Given the same plan and
the same benchmarker, the same configurations are evaluated in the same order and the same winner
comes out. That is what makes an autotune reproducible and a regression bisectable.

**Honest limitations.**

* Coordinate descent finds a LOCAL optimum. The axes it walks were chosen because they barely
  interact (thread count does not change what fits in VRAM; batch size moves prefill, not decode),
  which makes single-axis probing a good approximation — but a genuine interaction between, say,
  offload and KV cache type is invisible to it. See the optimizer seam below.
* Every number here comes from :mod:`forgeloop.fleet.bench`, which measures wall-clock throughput
  against a running server. It is a real measurement of a real process, and it is a SMALL sample:
  a benchmark that ran once is one sample, and :class:`~forgeloop.fleet.types.BenchmarkResult`
  records how many there were so nobody has to guess.
* A configuration that fails to launch is not a measurement of anything. ``handle_factory`` may
  raise; the failure is recorded as a not-``ok`` result and the search continues with the rest. It
  is :mod:`forgeloop.fleet.session` that owns the recovery ladder, not this module.

PURE STDLIB. Importing this module launches nothing and measures nothing.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Sequence, Tuple, Union

from forgeloop.fleet import bench as bench_mod
from forgeloop.fleet import candidates as candidates_mod
from forgeloop.fleet.cache import BenchStore, ConfigStore
from forgeloop.fleet.plan import Plan
from forgeloop.fleet.types import (
    BenchmarkResult,
    FleetError,
    HardwareProfile,
    InferenceConfig,
    ModelProfile,
)
from forgeloop.fleet.util import fmt_tps, pct

__all__ = [
    "DEFAULT_MAX_EVALUATIONS",
    "DEFAULT_MAX_ROUNDS",
    "DEFAULT_TOP_K",
    "MIN_RELATIVE_GAIN",
    "Proposer",
    "Trial",
    "TuningStores",
    "TuningReport",
    "autotune",
    "coordinate_descent",
    "format_report",
]

#: How many ranked candidates are measured before local search begins. Three is the smallest number
#: that can disagree with the ranker in an interesting way: the analytic model's first and second
#: choices usually differ on ONE axis (a format, a context), so measuring three covers the case
#: where the prior was wrong about which axis mattered without spending half the budget on seeding.
DEFAULT_TOP_K: int = 3

#: Hard cap on benchmark runs, independent of the clock. A budget expressed only in seconds is a
#: bad bound when each evaluation is fast (a tiny model on a fast card): the search would grind
#: through the whole neighbourhood graph for a fraction of a percent. This is the "enough is
#: enough" bound.
DEFAULT_MAX_EVALUATIONS: int = 12

#: Cap on local-search rounds. Each round re-expands around a new centre, so this bounds how far
#: the search can walk from the plan's choice — which matters because every step away is a step
#: the analytic model disagreed with, and a long walk is more likely to be chasing noise than
#: finding a genuinely better region.
DEFAULT_MAX_ROUNDS: int = 3

#: **A PRIOR, NOT A MEASUREMENT.** The relative decode-rate gain a neighbour must show before the
#: search moves its centre. Repeat benchmarks of one configuration typically land within one or two
#: percent of each other, so 3% is "outside the noise" without being so strict that the real wins
#: (moving layers onto the GPU is routinely tens of percent) are ignored. ForgeLoop has not measured
#: run-to-run variance on YOUR machine; if your numbers are noisier, raise it via ``min_gain=``.
MIN_RELATIVE_GAIN: float = 0.03


# =============================================================================================
# Records
# =============================================================================================
@dataclass
class Trial:
    """One configuration, benchmarked. The unit of evidence the search reasons over."""

    config: InferenceConfig = field(default_factory=InferenceConfig)
    result: BenchmarkResult = field(default_factory=BenchmarkResult)
    #: ``"seed"`` (from the plan's ranking) or ``"neighbour"`` (from the proposer).
    source: str = "seed"
    #: 0 for the seeding phase, 1..N for local-search rounds.
    round: int = 0
    #: Seconds this evaluation took, measured on the injected clock.
    elapsed_s: float = 0.0

    @property
    def usable(self) -> bool:
        """Did this trial produce a number a search may act on?

        ``ok`` alone is not enough: a server that streams degenerate whitespace at 300 tok/s is
        ``ok=True, sane=False``, and it is exactly the sample that would win a naive search."""
        return bool(self.result.ok and self.result.sane and self.result.decode_tps > 0)


@dataclass
class TuningStores:
    """Where results are persisted. Either half may be ``None`` — persistence is optional.

    Two stores rather than one because they answer different questions and have different
    lifetimes: :class:`~forgeloop.fleet.cache.BenchStore` is an append-only log of everything ever
    measured on this machine (the corpus a future learned predictor would fit), while
    :class:`~forgeloop.fleet.cache.ConfigStore` holds exactly one winner per
    (machine, model, runtime) triple and is what makes the second ``forgeloop fleet serve`` of the
    same model instant."""

    bench: Optional[BenchStore] = None
    config: Optional[ConfigStore] = None

    @classmethod
    def open(cls, root: Optional[Any] = None) -> "TuningStores":
        """Both stores under the fleet cache root (or ``root``). Creates the layout on demand."""
        return cls(bench=BenchStore(root=root), config=ConfigStore(root=root))


@dataclass
class TuningReport:
    """What the search did, for the CLI and for the record. Returned via :func:`autotune`'s log."""

    trials: List[Trial] = field(default_factory=list)
    winner: InferenceConfig = field(default_factory=InferenceConfig)
    winner_result: Optional[BenchmarkResult] = None
    baseline_result: Optional[BenchmarkResult] = None
    rounds: int = 0
    stopped_because: str = ""
    elapsed_s: float = 0.0

    @property
    def improvement(self) -> Optional[float]:
        """Relative decode gain of the winner over the plan's first choice, or ``None``.

        ``None`` when either end is unmeasured — an autotune that could not measure the baseline
        has no grounds to claim an improvement over it, and reporting 0% would be a claim."""
        base, win = self.baseline_result, self.winner_result
        if base is None or win is None:
            return None
        if not (base.ok and base.sane and base.decode_tps > 0):
            return None
        if not (win.ok and win.sane and win.decode_tps > 0):
            return None
        return (win.decode_tps - base.decode_tps) / base.decode_tps


# =============================================================================================
# The optimizer seam
# =============================================================================================
#: A proposer takes the current centre plus every trial so far and returns the configurations to
#: evaluate next, best-guess first. It must be PURE and DETERMINISTIC — same inputs, same list.
Proposer = Callable[[InferenceConfig, Sequence[Trial], ModelProfile, HardwareProfile], List[InferenceConfig]]


def coordinate_descent(
    centre: InferenceConfig,
    trials: Sequence[Trial],
    model: ModelProfile,
    hardware: HardwareProfile,
) -> List[InferenceConfig]:
    """The default proposer: :func:`forgeloop.fleet.candidates.expand_around`, ignoring history.

    Single-axis perturbations of the centre, feasibility-screened, in ``expand_around``'s fixed
    order (offload deltas first, because that axis can move decode by an order of magnitude; then
    threads; then batch). ``trials`` is accepted and unused — the signature is the seam, below.

    ================================ SEAM: a smarter optimizer ==================================
    Everything a model-based optimizer needs is already in this signature. A Bayesian / TPE
    proposer would fit a surrogate over ``trials`` (each carries a full ``InferenceConfig`` and a
    measured ``BenchmarkResult``; :func:`forgeloop.fleet.predict.feature_vector` already turns a
    config into a numeric feature vector, and :func:`forgeloop.fleet.cache.BenchStore.records`
    supplies the same shape from previous sessions on this machine) and return the points with the
    highest expected improvement instead of the fixed neighbourhood.

    It is deliberately NOT implemented here, and the reason is the budget rather than the maths:
    a surrogate needs on the order of a dozen observations before its proposals beat "move the axis
    that matters most first", and a dozen observations is the entire budget of a typical autotune
    run. The seam exists so that a future session-persistent corpus — the same machine, the same
    model, measured across many runs — can be fitted offline and consulted here. Until then, the
    honest thing is coordinate descent, which needs no prior at all.

    A replacement must keep two properties or the whole module's guarantees fail: it must be
    deterministic (no randomness anywhere on the optimizer path), and it must return configurations
    that are FEASIBLE by :func:`forgeloop.fleet.candidates.screen_footprint`, because a proposal
    that cannot fit spends a whole launch to learn what arithmetic already knew.
    ============================================================================================"""
    return candidates_mod.expand_around(centre, model, hardware)


# =============================================================================================
# The search
# =============================================================================================
HandleFactory = Callable[[InferenceConfig], Any]
Benchmarker = Callable[[Any], BenchmarkResult]
Stopper = Callable[[Any], None]
StoreLike = Union[TuningStores, BenchStore, ConfigStore, None]


def autotune(
    handle_factory: HandleFactory,
    plan: Plan,
    *,
    budget_s: float,
    benchmarker: Benchmarker,
    store: StoreLike = None,
    stopper: Optional[Stopper] = None,
    top_k: int = DEFAULT_TOP_K,
    max_evaluations: int = DEFAULT_MAX_EVALUATIONS,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    min_gain: float = MIN_RELATIVE_GAIN,
    proposer: Optional[Proposer] = None,
    clock: Callable[[], float] = time.monotonic,
    report: Optional[TuningReport] = None,
) -> Tuple[InferenceConfig, List[BenchmarkResult]]:
    """Measure the plan's top candidates, search locally around the winner, return the best.

    ``handle_factory(config)`` launches ``config`` and returns something ``benchmarker`` can
    measure — in production a :class:`~forgeloop.fleet.runtimes.base.RuntimeHandle` from an
    adapter's ``launch``; in the test suite, a fake. Both are injected because this function's
    entire contract is "spend wall clock on real processes", and a test that did that would be
    neither hermetic nor fast.

    ``budget_s`` is checked BEFORE each evaluation and never interrupts one in flight: an
    autotune with a 60 s budget will not START a benchmark after 60 s, but a benchmark begun at
    59 s runs to completion. Interrupting mid-measurement would produce a partial number, and a
    partial number in a ranking is worse than one fewer sample.

    ``store`` accepts a :class:`TuningStores` pair, or a bare
    :class:`~forgeloop.fleet.cache.BenchStore` / :class:`~forgeloop.fleet.cache.ConfigStore` when
    the caller only wants one of the two. Every result is appended to the bench store as it is
    measured — so a run killed halfway still contributes its measurements — and the winner is
    written to the config store at the end, once there is something worth calling a winner.

    ``stopper(handle)`` is called after every benchmark, in a ``finally``, including when the
    benchmarker raises. Without one, the default calls ``handle.stop()`` if the object has it and
    otherwise does nothing: leaving a dozen servers running would exhaust the machine long before
    the budget did.

    Pass ``report=TuningReport()`` to receive the full trial log, the stop reason and the
    measured improvement over the plan's first choice; the return tuple stays the two values the
    caller usually wants.

    Returns ``(winning_config, results_in_evaluation_order)``. When nothing could be measured the
    winner is the plan's own first choice and the results list says why — an autotune that
    measured nothing must hand back the analytic answer, not a failure."""
    rep = report if report is not None else TuningReport()
    stores = _coerce_stores(store)
    propose = proposer if proposer is not None else coordinate_descent
    stop_handle = stopper if stopper is not None else _default_stopper

    if plan.chosen is None or plan.config is None:
        raise FleetError(
            "autotune: the plan has no configuration to tune — "
            f"{plan.error or 'planning produced no candidate'}"
        )

    model = plan.chosen.model
    hardware = plan.hardware
    started = clock()
    deadline = started + max(0.0, float(budget_s))

    seen: set = set()
    trials: List[Trial] = []
    results: List[BenchmarkResult] = []
    stopped = ""

    def budget_left() -> float:
        return deadline - clock()

    def evaluate(config: InferenceConfig, source: str, round_no: int) -> Optional[Trial]:
        """Launch, measure, stop, persist. Returns ``None`` when a bound forbids the evaluation."""
        nonlocal stopped
        key = config.key()
        if key in seen:
            return None
        if len(trials) >= max_evaluations:
            stopped = stopped or f"evaluation cap reached ({max_evaluations})"
            return None
        if budget_left() <= 0:
            stopped = stopped or f"time budget spent ({budget_s:g} s)"
            return None
        seen.add(key)
        t0 = clock()
        result = _measure(handle_factory, benchmarker, stop_handle, config)
        trial = Trial(config=config, result=result, source=source, round=round_no,
                      elapsed_s=max(0.0, clock() - t0))
        trials.append(trial)
        results.append(result)
        _persist_result(stores, hardware, config, result, plan)
        return trial

    # -- phase 1: seed with the ranker's order ------------------------------------------------
    for config in _seed_configs(plan, top_k):
        if evaluate(config, "seed", 0) is None and stopped:
            break

    rep.baseline_result = next((t.result for t in trials if t.config.key() == plan.config.key()),
                               None)

    # -- phase 2: coordinate descent around the measured winner -------------------------------
    centre_trial = _best_trial(trials)
    if centre_trial is None and not stopped:
        # Nothing usable came out of seeding, so there is no centre to search around. Say so
        # rather than letting the loop fall through to "converged", which would claim a search
        # that never started found nothing worth changing.
        stopped = "no seeded configuration produced a usable measurement"
    rounds = 0
    while centre_trial is not None and rounds < max_rounds and not stopped:
        rounds += 1
        neighbours = propose(centre_trial.config, tuple(trials), model, hardware)
        round_trials: List[Trial] = []
        for config in neighbours:
            t = evaluate(config, "neighbour", rounds)
            if t is None:
                if stopped:
                    break
                continue
            round_trials.append(t)
        best_neighbour = _best_trial(round_trials)
        if best_neighbour is None:
            stopped = stopped or "no neighbour produced a usable measurement"
            break
        gain = _relative_gain(best_neighbour, centre_trial)
        if gain is None or gain < min_gain:
            stopped = stopped or (
                f"no neighbour improved on the centre by more than {pct(min_gain)}"
            )
            break
        centre_trial = best_neighbour
    else:
        if not stopped and rounds >= max_rounds:
            stopped = f"round cap reached ({max_rounds})"

    # -- winner --------------------------------------------------------------------------------
    winner_config, winner_result = _pick_winner(trials, plan.config)
    if winner_result is not None:
        _persist_winner(stores, hardware, winner_config, winner_result, plan)

    rep.trials = trials
    rep.winner = winner_config
    rep.winner_result = winner_result
    rep.rounds = rounds
    rep.elapsed_s = max(0.0, clock() - started)
    rep.stopped_because = stopped or "the search converged"
    return winner_config, results


# =============================================================================================
# Evaluation
# =============================================================================================
def _measure(
    handle_factory: HandleFactory,
    benchmarker: Benchmarker,
    stop_handle: Stopper,
    config: InferenceConfig,
) -> BenchmarkResult:
    """One launch-measure-stop cycle. Never raises: a failure IS a result the ranker can use.

    A configuration that will not start is evidence about that configuration, and the search must
    be able to record it and move on. Swallowing the exception here rather than at the call site
    keeps the invariant that ``len(trials) == len(results)`` — every evaluation produces exactly
    one row, successful or not."""
    handle = None
    try:
        handle = handle_factory(config)
    except Exception as exc:  # noqa: BLE001 - a launch failure is a datum, not a crash
        return BenchmarkResult(config_key=config.key(), ok=False, sane=False,
                               error=f"launch failed: {exc}")
    try:
        result = benchmarker(handle)
    except Exception as exc:  # noqa: BLE001
        result = BenchmarkResult(config_key=config.key(), ok=False, sane=False,
                                 error=f"benchmark failed: {exc}")
    finally:
        try:
            stop_handle(handle)
        except Exception:  # noqa: BLE001 - stop() must never replace the real outcome
            pass
    if not result.config_key:
        result.config_key = config.key()
    return result


def _default_stopper(handle: Any) -> None:
    """Stop a handle if it knows how. Silent on anything that does not — a fake need not."""
    if handle is None:
        return
    stop = getattr(handle, "stop", None)
    if callable(stop):
        stop()


def _seed_configs(plan: Plan, top_k: int) -> List[InferenceConfig]:
    """The plan's top ``top_k`` configurations, deduplicated, in ranked order.

    The plan's first choice is always first, so a budget that affords exactly one evaluation
    measures the configuration the analytic model chose — which is the one the user was going to
    get anyway. Everything after it is the search disagreeing with the prior."""
    out: List[InferenceConfig] = []
    seen: set = set()
    for cand in ([plan.chosen] if plan.chosen else []) + list(plan.alternatives):
        if cand is None:
            continue
        key = cand.config.key()
        if key in seen:
            continue
        seen.add(key)
        out.append(cand.config)
        if len(out) >= max(1, int(top_k)):
            break
    return out


def _best_trial(trials: Sequence[Trial]) -> Optional[Trial]:
    """The best usable trial in ``trials`` by :func:`forgeloop.fleet.bench.compare`, or ``None``.

    Delegating to ``compare`` rather than sorting on ``decode_tps`` here is deliberate: the
    tiebreak ladder (prefill within tolerance, then TTFT, then samples, then peak memory, then
    config key) is documented and tested in one place, and a second ordering in this module would
    be a second thing to keep in step."""
    usable = [t for t in trials if t.usable]
    if not usable:
        return None
    try:
        best = bench_mod.compare([t.result for t in usable])
    except FleetError:  # unreachable given `usable`, but compare owns that rule, not us
        return None
    for t in usable:
        if t.result is best:
            return t
    return usable[0]


def _relative_gain(candidate: Trial, centre: Trial) -> Optional[float]:
    """``(candidate - centre) / centre`` on decode rate, or ``None`` when it cannot be computed."""
    if not (candidate.usable and centre.usable):
        return None
    base = float(centre.result.decode_tps)
    if base <= 0:
        return None
    return (float(candidate.result.decode_tps) - base) / base


def _pick_winner(
    trials: Sequence[Trial], fallback: InferenceConfig
) -> Tuple[InferenceConfig, Optional[BenchmarkResult]]:
    """The overall winner across every trial, or the plan's choice when nothing was measured.

    The fallback is the important half. An autotune whose every launch failed must not return
    "no configuration": the caller asked for something to run, the analytic plan is still the best
    available answer, and the empty results list already tells the caller that nothing was
    measured. Returning ``(fallback, None)`` says exactly that — a config, and no evidence."""
    best = _best_trial(trials)
    if best is None:
        return fallback, None
    return best.config, best.result


# =============================================================================================
# Persistence
# =============================================================================================
def _coerce_stores(store: StoreLike) -> TuningStores:
    """Accept a pair, either half on its own, or nothing."""
    if store is None:
        return TuningStores()
    if isinstance(store, TuningStores):
        return store
    if isinstance(store, BenchStore):
        return TuningStores(bench=store)
    if isinstance(store, ConfigStore):
        return TuningStores(config=store)
    raise FleetError(
        f"autotune: store must be a TuningStores, BenchStore or ConfigStore (got "
        f"{type(store).__name__})"
    )


def _persist_result(
    stores: TuningStores,
    hardware: HardwareProfile,
    config: InferenceConfig,
    result: BenchmarkResult,
    plan: Plan,
) -> None:
    """Append one measurement to the bench store. Failures are swallowed, loudly in the note.

    A tuner that dies because the cache directory is read-only would be trading the user's whole
    run for a bookkeeping problem. The measurement is already in ``results``; the store is a
    convenience, and a broken one must not be fatal."""
    if stores.bench is None:
        return
    try:
        stores.bench.append(
            hardware,
            config.model_path or plan.reference,
            result,
            runtime_name=config.runtime or plan.runtime.name,
            runtime_version=plan.runtime.version,
            config=config,
        )
    except Exception:  # noqa: BLE001 - persistence is best-effort by design
        pass


def _persist_winner(
    stores: TuningStores,
    hardware: HardwareProfile,
    config: InferenceConfig,
    result: BenchmarkResult,
    plan: Plan,
) -> None:
    """Record the winner as this machine's answer for (hardware, model, runtime)."""
    if stores.config is None:
        return
    try:
        stores.config.put(
            hardware,
            config.model_path or plan.reference,
            config,
            result,
            runtime_name=config.runtime or plan.runtime.name,
            runtime_version=plan.runtime.version,
        )
    except Exception:  # noqa: BLE001
        pass


# =============================================================================================
# Rendering
# =============================================================================================
def format_report(report: TuningReport) -> str:
    """The autotune, for the CLI. Every number here is MEASURED — that is the point of the run.

    The contrast with :meth:`forgeloop.fleet.plan.Plan.summary` is deliberate and worth stating in
    the output: the plan's figures are labelled "estimated", and these are not, because a
    stopwatch produced them."""
    lines = [
        f"Autotune: {len(report.trials)} configuration(s) measured in "
        f"{report.elapsed_s:.1f} s over {report.rounds} search round(s).",
        f"Stopped because: {report.stopped_because}.",
        "",
    ]
    for i, t in enumerate(report.trials, start=1):
        mark = "*" if t.config.key() == report.winner.key() else " "
        verdict = fmt_tps(t.result.decode_tps) if t.usable else (t.result.error or "no measurement")
        lines.append(
            f" {mark} {i:>2}. [{t.source}/r{t.round}] ctx={t.config.context} "
            f"ngl={t.config.gpu_layers} b={t.config.batch}/{t.config.ubatch} "
            f"threads={t.config.threads or 'auto'} -> {verdict}"
        )
    gain = report.improvement
    if gain is not None:
        direction = "faster than" if gain >= 0 else "slower than"
        lines += ["", f"Winner is {pct(abs(gain))} {direction} the planned configuration "
                      f"(both measured)."]
    elif report.winner_result is None:
        lines += ["", "Nothing could be measured; ForgeLoop kept the planned configuration, whose "
                      "numbers remain estimates."]
    return "\n".join(lines)
