"""Fleet recommendation engine — "find me a model for X" on THIS machine.

The catalog knows which models are good at what. The estimator knows what physically fits. Neither
answers the question a user actually asks, because the answer depends on both at once: the best
model you can run is almost never the best model, and it is almost never the fastest one either.
This module is where that trade-off is made, and the design rule is that it must be made EXPLICITLY
— as a named function with a documented shape — rather than emerging from a pile of heuristics
nobody can argue with.

**The objective.**

    Utility = Capability(model, needs) x Performance(model, machine) x Fit x Reliability

Four factors, each in ``[0, 1]``, each a small function with its own docstring:

* :func:`capability_factor` — the catalog's hand-set capability prior under the user's use-case
  weights, multiplied by the chosen quantization's quality prior. Both are PRIORS and say so.
* :func:`performance_factor` — the usability curve over PREDICTED decode tokens/second. This is the
  factor that makes the module worth writing; see below.
* :func:`fit_factor` — how much was given up to make it fit: a shortened context, a tight memory
  margin, a huge download, a mode that only works if the page cache cooperates. It prices
  COMPROMISE and RISK, never speed (that would double-count the performance factor).
* :func:`reliability_factor` — how much the *prediction* deserves to be trusted: was it measured,
  learned or arithmetic, and did we know this machine's memory bandwidth or have to assume it.

They multiply rather than sum because they are conjunctive. A model that is brilliant but runs at
0.2 tok/s is not "80% as good"; it is unusable, and a sum would let a high capability score paper
over that. A product lets any single factor veto.

**The usability curve, which is the whole point.** :func:`usability` maps predicted decode tok/s to
a number in ``[0, 1]``:

* below ~2 tok/s it is near zero — slower than reading speed, and a coding agent spends minutes per
  turn;
* it rises steeply through 5-15 tok/s, which is exactly where "technically works" becomes "actually
  usable";
* it saturates past ~30 tok/s, because faster than you can read is faster than you can use, and
  buying more speed there should not outbid a better model.

Concretely: a strong model predicted at 0.2 tok/s scores ~0.0003 on this factor and a slightly
weaker one at 15 tok/s scores ~0.80. The weaker model wins by three orders of magnitude, and it wins
*because of a curve with a name*, not because some weight happened to be tuned that way.
``tests/test_fleet_recommend.py`` asserts that exact scenario.

**Quantization: walk the ladder DOWNWARD.** For each catalog entry the engine takes the largest
quantization that fits and stops (``Q8_0 -> Q6_K -> Q5_K_M -> ... -> Q2_K``). Three things qualify
that sentence, and :func:`_pick_config` documents each of them in full:

* *fits* means "fits in ONE memory pool" first. A 32B at IQ4_XS entirely on a 24 GB card is a
  recommendation; the same 32B at Q6_K with a quarter of itself in system RAM is a 1 tok/s
  disappointment that also "fits". Splitting is a fallback, not a tier.
* the walk starts at the ceiling the user's :class:`~forgeloop.fleet.types.Profile` sets, not at the
  top of the ladder. F16 is never chosen: by our own priors Q8_0 keeps 99.5% of it for half the
  bytes per token, and on a bandwidth-bound machine bytes per token *are* speed.
* the context is shortened before the weights are damaged. Nothing below
  :data:`~forgeloop.fleet.catalog.QUALITY_FLOOR_PRIOR` (Q3_K_M) is selected until every context and
  every placement has been tried above it — a short window is a limitation the user can see and
  route around, whereas a 2-bit model is quietly wrong.

**Injection, and why.** The estimator and the performance predictor are separate phases of
``forgeloop/fleet`` with their own module import graphs. This module calls into them through two
injected callables — ``planner`` and ``hub`` — that default LAZILY (:func:`default_planner`,
:func:`default_hub`) by probing for a documented hook name. If the hook is absent, the built-in
:func:`analytic_plan` is used. Consequences: importing this module can never fail because another
phase is missing or half-written, the whole engine is testable with two tiny fakes and no I/O, and
nothing here ever touches the network, the disk or a GPU.

**What is estimated versus measured — stated plainly.** Everything in the default path is estimated.
:func:`analytic_plan` derives footprint from parameter counts and bits-per-weight (arithmetic) times
a GGUF overhead prior, KV size from a power law calibrated to exactly two published architectures,
and decode rate from bytes-per-token over a bandwidth figure that is itself part measured and
part spec-derived prior. It is
systematically OPTIMISTIC — it ignores sampler overhead, kernel launch latency, thermal throttling
and prompt processing — so treat every tok/s figure it produces as an upper bound. Every
:class:`~forgeloop.fleet.types.PerfPrediction` it emits carries ``basis="analytic"``, a confidence
below 0.6, and notes naming each assumption it had to make. When a real benchmark exists, inject a
planner that returns ``basis="measured"`` and :func:`reliability_factor` will prefer it.
"""
from __future__ import annotations

import importlib
import inspect
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from forgeloop.fleet.catalog import (
    DEFAULT_QUANT_HINT,
    QUALITY_FLOOR_PRIOR,
    QUANT_LADDER,
    Catalog,
    CatalogEntry,
    MemoryBudget,
    capability_score,
    load as load_catalog,
    quant_by_name,
    usable_memory_bytes,
)
from forgeloop.fleet.types import (
    ExecutionMode,
    Feasibility,
    GpuInfo,
    HardwareProfile,
    InferenceConfig,
    MemoryEstimate,
    MemoryInfo,
    ModelProfile,
    PerfPrediction,
    Profile,
    QuantProfile,
    Recommendation,
    UserPreference,
)
from forgeloop.fleet.util import GIB, KIB, MIB, clamp, fmt_bytes, fmt_tps, join_nonempty

__all__ = [
    "PlanRequest", "Plan", "HubFacts", "RankedCandidate",
    "recommend", "rank", "explain_choice",
    "usability", "capability_factor", "performance_factor", "fit_factor", "reliability_factor",
    "analytic_plan", "default_planner", "default_hub",
    "kv_bytes_per_token", "context_ladder", "dram_achieved_gbps", "gpu_achieved_gbps",
    "bandwidth_is_prior",
    "USABILITY_MIDPOINT_TPS", "USABILITY_STEEPNESS", "DEFAULT_CONTEXT_TARGET",
    "KV_PRIOR_SAFETY_FACTOR", "PRIOR_BANDWIDTH_NOTE", "MEASURED_BANDWIDTH_NOTE",
    "LADDER_CEILING_BY_PROFILE",
]


# =============================================================================================
# Injection contracts
# =============================================================================================
@dataclass(frozen=True)
class PlanRequest:
    """What the recommender is asking the planner to evaluate: one model at one quant and context.

    Deliberately small. The planner is told what to try, not how to try it — layer splits, KV dtype
    and thread counts are the planner's business, and a request that pre-decided them would make the
    real estimator's job impossible to do better than the built-in one."""

    context: int = 4096
    quant: QuantProfile = field(default_factory=lambda: quant_by_name(DEFAULT_QUANT_HINT))
    allow_extreme: bool = False
    cache_bytes_per_element: float = 2.0  # f16 KV; a quantized cache would lower this


@dataclass
class Plan:
    """What a planner returns: a launchable config plus what it is predicted to cost and achieve.

    ``notes`` is free-form provenance for the humans reading the recommendation — each entry should
    name an assumption that was made, not a conclusion that was reached."""

    config: InferenceConfig = field(default_factory=InferenceConfig)
    estimate: MemoryEstimate = field(default_factory=MemoryEstimate)
    prediction: PerfPrediction = field(default_factory=PerfPrediction)
    feasibility: Feasibility = field(default_factory=Feasibility)
    notes: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class HubFacts:
    """What the hub stage knows about one concrete file, when it knows anything.

    ``exact`` distinguishes a real listing (the hub read the repo's file table) from a computed
    guess. It changes the user-facing wording from "needs a ~19 GB download" to "needs a 19.4 GB
    download", which is a difference the reader is entitled to."""

    size_bytes: int = 0
    local: bool = False
    repo: str = ""
    filename: str = ""
    exact: bool = True


#: ``planner(hardware, model, request) -> Plan``. See :func:`analytic_plan` for the reference
#: implementation and the semantics every implementation must preserve.
PlannerFn = Callable[[HardwareProfile, ModelProfile, PlanRequest], Plan]

#: ``hub(model_id, quant_name) -> HubFacts | None``. ``None`` means "unknown" — never "missing".
#: Implementations must honour ``FORGELOOP_OFFLINE``; this module performs no I/O of its own.
HubFn = Callable[[str, str], Optional[HubFacts]]

# Hook discovery. A sibling phase opts in by defining a module-level callable with this name and the
# documented signature; anything else (module absent, name absent, wrong arity) falls back to the
# built-ins. Probing by NAME rather than importing eagerly is what keeps this module importable no
# matter which other fleet phases exist yet.
_PLANNER_HOOK_MODULES: Tuple[str, ...] = ("forgeloop.fleet.planner", "forgeloop.fleet.estimate")
_PLANNER_HOOK_NAME = "fleet_plan"
_HUB_HOOK_MODULES: Tuple[str, ...] = ("forgeloop.fleet.hub",)
_HUB_HOOK_NAME = "fleet_file_facts"


def _hook(modules: Sequence[str], name: str, arity: int) -> Optional[Callable[..., Any]]:
    """Find ``name`` in the first importable module of ``modules`` that defines it with ``arity``
    accepted positional parameters. Returns ``None`` when nothing matches.

    The arity check is not paranoia: a hook with a different signature would raise ``TypeError``
    deep inside the ranking loop, where it would be reported as "no recommendations" rather than as
    "your planner hook is wrong"."""
    for modname in modules:
        try:
            mod = importlib.import_module(modname)
        except ImportError:
            continue
        fn = getattr(mod, name, None)
        if not callable(fn):
            continue
        try:
            params = [p for p in inspect.signature(fn).parameters.values()
                      if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        except (TypeError, ValueError):
            continue
        required = [p for p in params if p.default is p.empty]
        if len(required) <= arity <= len(params):
            return fn
    return None


def default_planner() -> PlannerFn:
    """The planner to use when the caller injects none: a sibling phase's hook, else
    :func:`analytic_plan`."""
    hook = _hook(_PLANNER_HOOK_MODULES, _PLANNER_HOOK_NAME, 3)
    return hook or analytic_plan  # type: ignore[return-value]


def default_hub() -> HubFn:
    """The hub to use when the caller injects none: a sibling phase's hook, else a null hub that
    reports "unknown" for every file (so sizes are estimated and every download caveat says so)."""
    return _hook(_HUB_HOOK_MODULES, _HUB_HOOK_NAME, 2) or _null_hub  # type: ignore[return-value]


def _null_hub(model_id: str, quant_name: str) -> Optional[HubFacts]:
    """The offline default: we know nothing about any file."""
    return None


# =============================================================================================
# The usability curve
# =============================================================================================
#: Decode rate at which the curve returns 0.5 — the "half usable" point. 8 tok/s is roughly
#: comfortable reading speed for streamed output, and roughly the rate at which a coding agent's
#: edit-run-read loop stops feeling like a batch job.
USABILITY_MIDPOINT_TPS: float = 8.0

#: How sharply usability rises around the midpoint (the Hill coefficient in log-rate space). 2.2 was
#: chosen to produce the shape the module docstring promises and nothing else: ~0.05 at 2 tok/s,
#: ~0.26 at 5, ~0.80 at 15, ~0.95 at 30. It is a POLICY constant — a statement about what humans
#: find usable — not a measured quantity, and it is the single knob that decides how much speed is
#: worth in this engine.
USABILITY_STEEPNESS: float = 2.2


def usability(decode_tps: float) -> float:
    """Map predicted decode tokens/second to usability in ``[0, 1]``.

    A Hill function in log-rate space::

        u(t) = t^k / (t^k + m^k)      m = USABILITY_MIDPOINT_TPS, k = USABILITY_STEEPNESS

    Why this shape rather than a linear or a capped-linear one:

    * **Near-zero below ~2 tok/s.** ``u(0.2) ~ 0.0003``, ``u(2) ~ 0.045``. Sub-2 tok/s is not "slow
      but fine"; a 500-token answer takes four minutes. A linear factor would score it at some
      polite fraction and let a big model's capability outvote reality — the exact failure this
      engine exists to prevent.
    * **Steep through 5-15.** ``u(5) ~ 0.26``, ``u(10) ~ 0.62``, ``u(15) ~ 0.80``. This is where
      real decisions live, so this is where the curve has its resolution.
    * **Saturating past ~30.** ``u(30) ~ 0.95``, ``u(60) ~ 0.99``. Beyond reading speed, extra
      tok/s should not be able to buy a worse model. Saturation is what lets a stronger model win
      once both candidates are comfortably interactive.

    Monotonic non-decreasing, ``u(0) = 0``, and no branch anywhere: the same input always gives the
    same output, which matters because this number decides rankings."""
    t = float(decode_tps)
    if not (t == t) or t <= 0.0:  # NaN or non-positive: not usable, and never a ranking winner
        return 0.0
    k = USABILITY_STEEPNESS
    num = t ** k
    den = num + USABILITY_MIDPOINT_TPS ** k
    return clamp(num / den, 0.0, 1.0)


# =============================================================================================
# Memory and speed model (the built-in planner)
# =============================================================================================
# KV cache size per token. The exact formula is
#     2 (K and V) x n_layers x n_kv_heads x head_dim x bytes_per_element
# and the catalog does not carry those four numbers — deliberately, because they are architecture
# facts that belong in the GGUF metadata the hub stage reads, not in a hand-written JSON row.
#
# So the built-in planner uses a POWER LAW over parameter count (scaled by a deliberate safety
# factor, see KV_PRIOR_SAFETY_FACTOR below), anchored on two published architecture shapes:
#     Llama-3.1-8B  : 2 x 32 x 8 x 128 x 2 = 131072 B/token  (128 KiB)
#     Llama-3.3-70B : 2 x 80 x 8 x 128 x 2 = 327680 B/token  (320 KiB)
# Fitting an exponent through those two points gives 0.42, which reproduces the 70B figure to within
# 1%. That agreement is NOT evidence the law generalizes — it is two points on one architecture
# family. Honest error bar: models with multi-head latent attention or aggressive MQA use a small
# fraction of this, and wide-shallow models use more. Expect within a factor of two, and note that
# an under-estimate here is the dangerous direction (it turns "won't fit" into "will fit"), which is
# why the caller keeps a memory reserve on top.
KV_ANCHOR_BYTES_PER_TOKEN: float = 128.0 * KIB
KV_ANCHOR_PARAMS_B: float = 8.0
KV_SCALE_EXPONENT: float = 0.42

#: Multiplier applied to the law above before anything is sized against it. A POLICY choice, not a
#: fitted coefficient, and it exists because of the asymmetry the block comment names: the law is a
#: CENTRE LINE through two Llama-family anchors with a stated factor-of-two spread, so sizing at the
#: centre leaves roughly half of all architectures under-sized — and an under-sized KV cache is
#: precisely what turns "won't fit" into "will fit". 1.5 moves the estimate off the centre toward the
#: top of the law's own stated band without pretending to BE the bound.
#:
#: It is not free and it is not cosmetic: on a 6 GB card it is the difference between promising a
#: 4B model an 8K window and promising it 4K. The 4K answer is the one the real planner
#: (:mod:`forgeloop.fleet.plan`, which reads the model's actual ``n_layers``/``n_kv_heads``/
#: ``head_dim`` out of the GGUF) reaches on the same machine — because that model's true cache is
#: 1152 MiB at 8K where the bare law says 767 MiB, a 1.50x miss in the dangerous direction. Two
#: engines that disagree about whether something fits is the defect; this closes most of that gap.
#:
#: The right long-term fix is not a bigger factor, it is real geometry: when the catalog rows carry
#: ``n_layers``/``n_kv_heads``/``head_dim`` (or the hub stage has already read the GGUF header), the
#: exact arithmetic in :func:`forgeloop.fleet.memory.kv_cache_bytes` should be used and this whole
#: law — factor included — should be deleted rather than tuned.
KV_PRIOR_SAFETY_FACTOR: float = 1.5

#: Fraction of the full KV window that is read per decoded token, AVERAGED over a generation: the
#: cache is read from position 0 to the current position, so a run that fills the window reads about
#: half of it per token on average. An average, not a bound — at the end of a long window the real
#: figure is the whole cache.
KV_READ_FRACTION: float = 0.5

#: Activation/scratch buffers. Scale with batch size and hidden dimension, neither of which the
#: catalog knows, so: a floor plus a small fraction of the weights. A PRIOR.
COMPUTE_FLOOR_BYTES: int = 192 * MIB
COMPUTE_WEIGHT_FRACTION: float = 0.04

#: The runtime process itself: allocator slack, the server, and (on a GPU) the driver context, which
#: alone is a few hundred MB before a single weight is loaded. PRIORS.
RUNTIME_CPU_BYTES: int = 300 * MIB
RUNTIME_GPU_BYTES: int = 600 * MIB

# --------------------------------------------------------------------------------------------
# Bandwidth: peak, achieved, measured, and which of those we are actually holding
#
# Decoding is memory-bandwidth bound, so the tok/s figure is only as good as the GB/s figure, and
# GB/s figures on a real machine come in three incompatible flavours:
#
#   * a SPEC PEAK (``GpuInfo.bandwidth_gbps``, or channels x DIMM rate x 8 bytes for DRAM) — an
#     upper bound no workload reaches;
#   * an ACHIEVED figure — what a streaming loop really sustains, typically 50-80% of peak;
#   * a MEASURED figure, which on this project is a LOWER BOUND rather than an achieved figure:
#     ``forgeloop.fleet.bandwidth`` measures RAM with a pure-Python (or numpy) copy loop and says
#     so in ``MemoryInfo.notes`` — its own note calls the result a floor "far below real
#     bandwidth", and the fixtures show read legs coming out BELOW their copy legs, which is
#     physically impossible and proves the probe is the bottleneck, not the bus.
#
# So the rule this planner uses, stated as an inequality rather than a preference:
#
#     achieved  >=  measured           (a weak probe can only under-report)
#     achieved  ~=  peak x efficiency  (a spec figure can only over-report)
#     estimate  =   max(measured, peak x efficiency)
#
# Taking the larger of the two is not optimism, it is the only combination consistent with what
# each number can be wrong about. Honest failure mode, in the dangerous direction: if the OS
# reports four memory channels and only one is populated, the spec term over-estimates and an
# unusable model can look usable. The efficiency priors below are deliberately conservative to
# blunt that, and every prediction that leans on the spec term says so in its notes and drops its
# confidence.
#
# All ``*_gbps`` values in the fleet are treated as binary GB/s (2^30 bytes), matching
# ``util.fmt_bytes`` and ``fleet.bandwidth``. Vendor spec sheets quote decimal GB/s, so a GPU peak
# read from a spec table is ~7% optimistic under this convention — immaterial next to the
# efficiency priors below, and noted here so nobody rediscovers it as a bug.
# --------------------------------------------------------------------------------------------
#: Fraction of PEAK VRAM bandwidth a real decode loop sustains. PRIOR.
GPU_BANDWIDTH_EFFICIENCY: float = 0.75

#: Fraction of PEAK DRAM bandwidth a real CPU decode loop sustains. Lower than the GPU figure
#: because a CPU decode loop lands below even a STREAM benchmark, which itself lands well below the
#: channels-times-rate peak. PRIOR.
DRAM_BANDWIDTH_EFFICIENCY: float = 0.50

#: A DDR channel moves 8 bytes per transfer. Arithmetic, not a prior.
DDR_BYTES_PER_TRANSFER: int = 8

#: ACHIEVED bandwidth assumed when a pool tells us nothing at all — no measurement and no spec.
#: These exist so the engine can still rank rather than refuse, and every prediction that uses one
#: says so in its notes and drops its confidence. PRIORS, chosen conservatively (a slow modern
#: machine), because over-estimating bandwidth makes an unusable model look usable.
UNKNOWN_DRAM_ACHIEVED_GBPS: float = 15.0
UNKNOWN_VRAM_ACHIEVED_GBPS: float = 200.0
UNKNOWN_SSD_ACHIEVED_GBPS: float = 1.0

#: Context the engine aims for when the user expressed no preference. 8K is enough for a real coding
#: turn (a couple of files plus a diff) and small enough that it rarely forces a quality sacrifice.
DEFAULT_CONTEXT_TARGET: int = 8192

#: Context rungs the engine will step down through, longest first. Powers of two because every
#: runtime and every cache-size table in the ecosystem is expressed in them.
CONTEXT_RUNGS: Tuple[int, ...] = (131072, 65536, 32768, 16384, 8192, 4096, 2048)

#: Below this, a context window is too small to be worth recommending at all.
MIN_CONTEXT: int = 2048

#: Placements that keep the whole model in ONE pool. The ladder walk insists on these before it will
#: consider a split, because a split is priced by the memory bus, not by the fit.
_SINGLE_POOL_MODES = (ExecutionMode.FULL_GPU, ExecutionMode.CPU_RAM)

#: The top of the quantization ladder the engine will CHOOSE, per user profile. The walk always
#: starts here and goes down; nothing above the ceiling is ever selected.
#:
#: F16 appears in no ceiling. It is in the ladder because it is the reference point the quality
#: priors are relative to, but choosing it locally is a mistake this engine should not make: by our
#: own prior Q8_0 retains 99.5% of it while reading half as many bytes per token, and local decoding
#: is bandwidth-bound, so F16 buys an invisible quality difference at up to half the speed.
#:
#: Q6_K is the BALANCED ceiling for the same reason one step down: the widely reported experience is
#: that Q6_K is where quality stops being the binding constraint. QUALITY goes one rung up to Q8_0;
#: SPEED, EFFICIENT and MAKE_IT_RUN start at Q4_K_M, the quality-per-byte knee, because all three
#: are asking for bytes back.
LADDER_CEILING_BY_PROFILE: Dict[Profile, str] = {
    Profile.QUALITY: "Q8_0",
    Profile.BALANCED: "Q6_K",
    Profile.SPEED: "Q4_K_M",
    Profile.EFFICIENT: "Q4_K_M",
    Profile.MAKE_IT_RUN: "Q4_K_M",
}


def _ladder_ceiling(profile: Profile) -> List[QuantProfile]:
    """The quantization ladder from this profile's ceiling downward, DOMINATED rungs removed.

    The ladder (see :data:`LADDER_CEILING_BY_PROFILE`) runs largest-first and the caller walks it
    until something fits, so every rung must be a genuine trade: fewer bytes for less quality. A
    rung that costs MORE bytes than one below it *and* has a lower quality prior is dominated — it
    can never be the right answer to "make it smaller", because the rung below is better on both
    axes and, being smaller, fits whenever it does.

    Q2_K is the real case (3.35 bpw at prior 0.74, against IQ3_XXS's 3.06 at 0.84 — the mixed
    "2-bit" format is bigger than the i-quant that replaced it). The catalog ladder used to hide
    this by carrying Q2_K's block-layout size of 2.63 bpw, which sorted it last and understated a
    download by 27%. With the true size in place the domination is visible, so it is handled here
    rather than papered over: Q2_K stays addressable by name for a user who already has such a file,
    and is never something the fleet recommends on its own."""
    top = quant_by_name(LADDER_CEILING_BY_PROFILE.get(profile, "Q6_K"))
    rungs = [q for q in QUANT_LADDER if q.bits_per_weight <= top.bits_per_weight]
    return [
        q for i, q in enumerate(rungs)
        if not any(lower.bits_per_weight < q.bits_per_weight
                   and lower.quality_prior >= q.quality_prior
                   for lower in rungs[i + 1:])
    ]


def kv_bytes_per_token(params_total: int, bytes_per_element: float = 2.0) -> float:
    """Estimated KV-cache bytes per token for a model of this size — a PRIOR, sized CONSERVATIVELY.

    The power law (see the block comment above for its anchors, its exponent and its honest error
    bar) times :data:`KV_PRIOR_SAFETY_FACTOR`. The factor is not decoration: without it this
    function is a centre line, and half the architectures on the other side of it get a cache that
    is too small to be true, which is the one direction of error that produces a recommendation the
    machine cannot honour.

    The returned number is therefore deliberately LARGER than the law's own estimate and is not a
    claim about any particular model's cache. When the real geometry is available, use
    :func:`forgeloop.fleet.memory.kv_cache_bytes` instead — it is exact arithmetic, not a prior."""
    params_b = max(float(params_total), 1.0) / 1e9
    scale = (params_b / KV_ANCHOR_PARAMS_B) ** KV_SCALE_EXPONENT
    law = KV_ANCHOR_BYTES_PER_TOKEN * scale * (float(bytes_per_element) / 2.0)
    return law * KV_PRIOR_SAFETY_FACTOR


def context_ladder(target: int, native: int) -> List[int]:
    """Context lengths to try, longest first, capped at ``min(target, native)``.

    The requested length always comes first even when it is not a power of two, because a user who
    asked for 12000 should be offered 12000 before being offered 8192. Never goes below
    :data:`MIN_CONTEXT`, and never exceeds the model's native window: extending beyond it needs
    RoPE scaling, which changes the model's behaviour in ways this engine cannot predict and must
    not silently assume."""
    ceiling = max(MIN_CONTEXT, min(int(target), int(native)))
    rungs = [ceiling] + [r for r in CONTEXT_RUNGS if MIN_CONTEXT <= r < ceiling]
    out: List[int] = []
    for r in rungs:
        if r not in out:
            out.append(r)
    return out


def analytic_plan(hardware: HardwareProfile, model: ModelProfile, request: PlanRequest) -> Plan:
    """The built-in planner: arithmetic footprint, arithmetic placement, bandwidth-bound decode rate.

    **Footprint.** ``weights + kv + compute + runtime``, where ``weights`` comes in on the
    :class:`~forgeloop.fleet.types.ModelProfile` (already sized at the requested quant), ``kv`` is
    :func:`kv_bytes_per_token` times the context, and the last two are the priors above.

    **Placement.** Everything into VRAM if it fits; otherwise as much as fits into VRAM and the rest
    into RAM (``HYBRID``, or ``MOE_STREAM`` for a mixture-of-experts, where the split is between
    resident and paged experts rather than between layers); otherwise all of it into RAM
    (``CPU_RAM``); otherwise infeasible, unless ``allow_extreme`` and there is disk space, which
    gives ``EXTREME_SSD``. Unified memory (Apple Silicon, iGPUs) is one pool, never two — see
    :func:`~forgeloop.fleet.catalog.usable_memory_bytes`.

    **Decode rate.** Local decoding is memory-bandwidth bound: each token reads the active weights
    plus a share of the KV cache, and everything else is noise by comparison. So::

        seconds_per_token = gpu_bytes / gpu_achieved + cpu_bytes / cpu_achieved
        tok/s             = 1 / seconds_per_token

    The two terms ADD rather than max because layers run in sequence: a token that touches host
    memory pays for the host memory it touches, no matter how fast the GPU half was. For a
    mixture-of-experts only ``params_active / params_total`` of the weights are read per token,
    which is the entire reason a 235B model can be interactive on a machine with no GPU — and it
    assumes the runtime keeps the hot experts resident, which is why MoE predictions carry a lower
    confidence.

    **Prompt processing is NOT estimated.** It is compute-bound, not bandwidth-bound, and predicting
    it would require this machine's achievable FLOPS, which nothing has measured. ``prefill_tps``
    and ``ttft_s`` are therefore left at 0.0 with a note saying so, rather than filled with a
    plausible number nobody can defend.

    Returns a :class:`Plan` whose ``feasibility.reason`` is user-facing text and whose
    ``prediction.basis`` is always ``"analytic"`` with confidence below 0.6. Never raises."""
    budget = usable_memory_bytes(hardware)
    notes: List[str] = []

    context = max(MIN_CONTEXT, int(request.context))
    weights = int(model.weights_bytes)
    kv = int(kv_bytes_per_token(model.params_total, request.cache_bytes_per_element) * context)
    compute = max(COMPUTE_FLOOR_BYTES, int(COMPUTE_WEIGHT_FRACTION * weights))
    has_gpu = bool(hardware.gpus) and (budget.vram_bytes > 0 or budget.unified)
    runtime = RUNTIME_GPU_BYTES if has_gpu else RUNTIME_CPU_BYTES
    resident = weights + kv + compute
    demand = resident + runtime

    capacity = budget.total_bytes

    # -- placement ----------------------------------------------------------------------------
    # ``binding`` is the pool that actually constrains this placement, and it is what headroom is
    # measured against. Reporting a 50 GB margin because the machine has plenty of system RAM, while
    # the model is 40 MB from filling the GPU it is pinned to, would be a lie of aggregation.
    mode = ExecutionMode.CPU_RAM
    vram_bytes = 0
    ram_bytes = demand
    disk_bytes = 0
    feasible = True
    reason = ""
    binding = capacity
    used = demand

    if budget.unified or budget.vram_bytes <= 0:
        binding = budget.ram_bytes
        if demand <= budget.ram_bytes:
            mode = ExecutionMode.FULL_GPU if budget.unified else ExecutionMode.CPU_RAM
            ram_bytes = demand
            if budget.unified:
                notes.append("Unified memory: the GPU and the CPU share one pool, so this is not "
                             "an offload split.")
        else:
            feasible = False
    else:
        if demand <= budget.vram_bytes:
            mode = ExecutionMode.FULL_GPU
            vram_bytes, ram_bytes = resident, runtime
            binding, used = budget.vram_bytes, demand
        elif demand <= capacity:
            mode = ExecutionMode.MOE_STREAM if model.is_moe else ExecutionMode.HYBRID
            vram_bytes = min(budget.vram_bytes, resident)
            ram_bytes = demand - vram_bytes
        else:
            feasible = False

    if not feasible and request.allow_extreme:
        storage = hardware.primary_storage
        free = int(storage.free_bytes) if storage else 0
        if free >= weights and budget.ram_bytes > 0:
            mode = ExecutionMode.EXTREME_SSD
            feasible = True
            vram_bytes = min(budget.vram_bytes, resident)
            ram_bytes = max(0, budget.ram_bytes)
            disk_bytes = weights
            binding, used = capacity, min(demand, capacity)
            notes.append("Weights are streamed from disk through the page cache; this is the "
                         "escape hatch, not a configuration anyone should want.")

    margin = binding - used
    if not feasible:
        margin = capacity - demand
        reason = (f"needs {fmt_bytes(demand)} but only {fmt_bytes(capacity)} is spendable here "
                  f"({fmt_bytes(budget.vram_bytes)} VRAM + {fmt_bytes(budget.ram_bytes)} RAM) — "
                  f"short by {fmt_bytes(demand - capacity)}")
    else:
        reason = f"fits with {fmt_bytes(margin)} to spare"

    estimate = MemoryEstimate(
        weights_bytes=weights, kv_bytes=kv, compute_bytes=compute, runtime_bytes=runtime,
        total_bytes=demand, vram_bytes=vram_bytes, ram_bytes=ram_bytes, disk_bytes=disk_bytes,
        breakdown={"weights": weights, "kv_cache": kv, "compute": compute, "runtime": runtime,
                   "budget_total": capacity, "budget_vram": budget.vram_bytes,
                   "budget_ram": budget.ram_bytes, "budget_binding": max(1, binding),
                   "margin": margin, "context": context},
    )

    # -- decode rate --------------------------------------------------------------------------
    prediction = _predict_decode(hardware, model, estimate, mode, budget, notes)

    # -- the config a launcher would use ------------------------------------------------------
    # Layer count is unknown here (the catalog does not carry it and no GGUF has been read), so the
    # offload fraction is expressed against llama.cpp's "all layers" sentinel of 99 and the launch
    # stage is expected to recompute it from the real metadata. layers_total stays 0 = unknown.
    if mode in (ExecutionMode.FULL_GPU, ExecutionMode.EXTREME_SSD) and has_gpu:
        gpu_layers = 99
    elif mode in (ExecutionMode.HYBRID, ExecutionMode.MOE_STREAM):
        gpu_layers = int(99 * clamp(vram_bytes / max(1, resident), 0.0, 1.0))
    else:
        gpu_layers = 0
    config = InferenceConfig(
        runtime="llama.cpp", model_path="", context=context, gpu_layers=gpu_layers,
        layers_total=0, threads=int(hardware.cpu.physical_cores) or 0, mode=mode,
        extra={"quant": model.quant} if model.quant else {},
    )

    return Plan(
        config=config, estimate=estimate, prediction=prediction,
        feasibility=Feasibility(feasible=feasible, reason=reason, margin_bytes=int(margin)),
        notes=notes,
    )


def dram_achieved_gbps(memory: MemoryInfo) -> Tuple[float, str, bool]:
    """Sustained system-memory bandwidth for this machine: ``(gbps, provenance note, is_prior)``.

    ``max(measured, spec_peak x DRAM_BANDWIDTH_EFFICIENCY)`` — see the block comment above for why
    the maximum is the correct combination of a lower bound and an upper bound rather than a
    hedge. ``is_prior`` is True whenever the spec term won or nothing was known, and the caller
    turns that into a confidence penalty and a user-visible note."""
    measured = memory.effective_bandwidth_gbps or 0.0
    channels, rate = int(memory.channels), int(memory.speed_mhz)
    spec_achieved = 0.0
    if channels > 0 and rate > 0:
        peak = channels * rate * 1e6 * DDR_BYTES_PER_TRANSFER / GIB
        spec_achieved = peak * DRAM_BANDWIDTH_EFFICIENCY

    if measured > 0.0 and measured >= spec_achieved:
        return measured, f"System memory bandwidth: using the measured {measured:.1f} GB/s.", False
    if spec_achieved > 0.0:
        kind = (memory.kind or "DRAM").upper()
        why = (f"System memory bandwidth was estimated from the reported {kind}-{rate} across "
               f"{channels} channel(s), derated to {DRAM_BANDWIDTH_EFFICIENCY:.0%} of peak — a "
               f"spec-derived PRIOR, not a measurement")
        if measured > 0.0:
            why += (f" (the measured {measured:.1f} GB/s is below what the spec implies, so it was "
                    "treated as a probe floor rather than as the bus)")
        return spec_achieved, why + ".", True
    return (UNKNOWN_DRAM_ACHIEVED_GBPS,
            "System memory bandwidth was neither measured nor described by the OS; assumed a "
            f"conservative {UNKNOWN_DRAM_ACHIEVED_GBPS:.0f} GB/s PRIOR.", True)


def gpu_achieved_gbps(gpu: Optional[GpuInfo]) -> Tuple[float, str, bool]:
    """Sustained device-memory bandwidth: ``(gbps, provenance note, is_prior)``.

    ``GpuInfo.bandwidth_gbps`` is a spec peak (nothing measures a GPU's memory bus during
    detection), so it is derated by :data:`GPU_BANDWIDTH_EFFICIENCY`. A GPU that reported no
    bandwidth at all falls back to a conservative prior."""
    peak = float(gpu.bandwidth_gbps) if (gpu and gpu.bandwidth_gbps) else 0.0
    if peak > 0.0:
        return (peak * GPU_BANDWIDTH_EFFICIENCY,
                f"GPU bandwidth derated from a {peak:.0f} GB/s spec peak to "
                f"{GPU_BANDWIDTH_EFFICIENCY:.0%} — a spec figure, never measured here.", True)
    return (UNKNOWN_VRAM_ACHIEVED_GBPS,
            f"GPU memory bandwidth was not detected; assumed a conservative "
            f"{UNKNOWN_VRAM_ACHIEVED_GBPS:.0f} GB/s PRIOR.", True)


#: The two possible provenances of a decode-rate estimate, as exact sentences.
#:
#: They exist as constants rather than as prose because :func:`_narrate` has to be able to tell the
#: two cases apart WITHOUT re-deriving them: it used to assert "computed from this machine's memory
#: bandwidth" unconditionally, which on any machine whose GPU reports no bandwidth (most of them —
#: nothing in detection measures a VRAM bus) was a claim of measurement over a number that came out
#: of a table. Sniffing the notes for the word "PRIOR" would not do either, since one of the prior
#: notes says "a spec figure, never measured here" instead. So the decision is made once, where the
#: bandwidths are chosen, and recorded verbatim.
PRIOR_BANDWIDTH_NOTE: str = (
    "The decode rate below is derived from a bandwidth PRIOR for hardware like this, NOT from a "
    "measurement taken on this machine."
)
MEASURED_BANDWIDTH_NOTE: str = (
    "The decode rate below is derived from this machine's own measured memory bandwidth."
)


def bandwidth_is_prior(mode: ExecutionMode, gpu_is_prior: bool, cpu_is_prior: bool,
                       disk_is_prior: bool) -> bool:
    """Did the bandwidth that SETS THE PACE for ``mode`` come from a prior rather than a measurement?

    Only the legs a mode actually traverses count. A CPU_RAM plan is not made less trustworthy by an
    unknown VRAM figure it never reads, and a FULL_GPU plan is not rescued by a measured DRAM
    bandwidth it never touches. Where two legs are in play (a split, or a disk stream through the
    page cache) either one being a prior makes the whole number one, because the harmonic
    combination is dominated by whichever leg is slower and we do not know which that is."""
    if mode is ExecutionMode.EXTREME_SSD:
        return bool(disk_is_prior or cpu_is_prior)
    if mode is ExecutionMode.FULL_GPU:
        return bool(gpu_is_prior)
    if mode in (ExecutionMode.HYBRID, ExecutionMode.MOE_STREAM):
        return bool(gpu_is_prior or cpu_is_prior)
    return bool(cpu_is_prior)


def _predict_decode(hardware: HardwareProfile, model: ModelProfile, estimate: MemoryEstimate,
                    mode: ExecutionMode, budget: MemoryBudget, notes: List[str]) -> PerfPrediction:
    """Bandwidth-bound decode-rate estimate for one placement. See :func:`analytic_plan`.

    The first note is always :data:`PRIOR_BANDWIDTH_NOTE` or :data:`MEASURED_BANDWIDTH_NOTE`, so
    every consumer of this prediction can say which it is holding without guessing."""
    pred_notes: List[str] = []
    confidence = 0.5

    active = 1.0
    if int(model.params_total) > 0 and int(model.params_active) > 0:
        active = clamp(float(model.params_active) / float(model.params_total), 0.0, 1.0)
    weight_bytes_per_token = float(estimate.weights_bytes) * active
    kv_bytes_read = float(estimate.kv_bytes) * KV_READ_FRACTION
    bytes_per_token = weight_bytes_per_token + kv_bytes_read
    if model.is_moe:
        confidence -= 0.05
        pred_notes.append(
            f"Mixture-of-experts: assumes ~{active * 100:.0f}% of the weights are read per token "
            "and that the runtime keeps the hot experts resident.")

    uses_gpu = mode in (ExecutionMode.FULL_GPU, ExecutionMode.HYBRID, ExecutionMode.MOE_STREAM)
    gpu_bw, gpu_note, gpu_is_prior = gpu_achieved_gbps(hardware.primary_gpu)
    cpu_bw, cpu_note, cpu_is_prior = dram_achieved_gbps(hardware.memory)
    primary = hardware.primary_gpu
    if budget.unified and not (primary and primary.bandwidth_gbps):
        # Unified memory with no published bandwidth is an integrated GPU sharing the DDR bus, not
        # a discrete card. Handing it the discrete-VRAM prior would over-state it by an order of
        # magnitude, in the direction that makes an unusable model look usable.
        gpu_bw, gpu_is_prior = cpu_bw, True
        gpu_note = ("Unified memory with no reported GPU bandwidth: used the system-memory figure, "
                    "because an integrated GPU shares the DDR bus. " + cpu_note)

    disk_is_prior = False
    if mode is ExecutionMode.EXTREME_SSD:
        storage = hardware.primary_storage
        disk_measured = float(storage.measured_seq_read_gbps) if (
            storage and storage.measured_seq_read_gbps) else 0.0
        disk_bw = disk_measured or UNKNOWN_SSD_ACHIEVED_GBPS
        if not disk_measured:
            disk_is_prior = True
            confidence -= 0.1
            pred_notes.append("Disk read speed was never measured; assumed a conservative "
                              f"{UNKNOWN_SSD_ACHIEVED_GBPS:.1f} GB/s PRIOR.")
        seconds = bytes_per_token / (disk_bw * GIB)
        pred_notes.append("Weights stream from disk every token; the page cache is the only thing "
                          "keeping this above zero.")
    elif mode is ExecutionMode.FULL_GPU:
        seconds = bytes_per_token / (gpu_bw * GIB)
    elif mode in (ExecutionMode.HYBRID, ExecutionMode.MOE_STREAM):
        resident = max(1, estimate.weights_bytes + estimate.kv_bytes + estimate.compute_bytes)
        on_gpu = clamp(float(estimate.vram_bytes) / float(resident), 0.0, 1.0)
        seconds = (bytes_per_token * on_gpu) / (gpu_bw * GIB) + \
                  (bytes_per_token * (1.0 - on_gpu)) / (cpu_bw * GIB)
        pred_notes.append(f"Split placement: ~{on_gpu * 100:.0f}% of the per-token bytes come from "
                          "VRAM and the rest from system RAM, which sets the pace.")
    else:  # CPU_RAM
        seconds = bytes_per_token / (cpu_bw * GIB)

    if uses_gpu:
        pred_notes.append(gpu_note)
        if gpu_is_prior:
            confidence -= 0.10
    if mode in (ExecutionMode.CPU_RAM, ExecutionMode.HYBRID, ExecutionMode.MOE_STREAM,
                ExecutionMode.EXTREME_SSD):
        pred_notes.append(cpu_note)
        if cpu_is_prior:
            confidence -= 0.15

    decode_tps = (1.0 / seconds) if seconds > 0 else 0.0
    pred_notes.insert(0, PRIOR_BANDWIDTH_NOTE if bandwidth_is_prior(
        mode, gpu_is_prior, cpu_is_prior, disk_is_prior) else MEASURED_BANDWIDTH_NOTE)
    pred_notes.append("Bandwidth-bound arithmetic, not a measurement: ignores sampler overhead, "
                      "kernel launch latency and thermal behaviour, so treat it as an upper bound.")
    pred_notes.append("Prompt processing is compute-bound and is NOT estimated here.")
    pred_notes.extend(notes)
    return PerfPrediction(
        decode_tps=decode_tps, prefill_tps=0.0, ttft_s=0.0, basis="analytic",
        confidence=clamp(confidence, 0.1, 0.6), notes=pred_notes,
    )


# =============================================================================================
# The four utility factors
# =============================================================================================
def capability_factor(entry: CatalogEntry, use_cases: Any, quant: QuantProfile) -> float:
    """How good this model is expected to be at what the user asked for, in ``[0, 1]``.

    ``capability_score(entry, use_cases) x quant.quality_prior``. The quantization belongs HERE
    rather than in :func:`fit_factor` because it is a statement about the model's competence, not
    about how comfortably it fits: a Q2_K model is a worse model, and pricing it anywhere else would
    let the ladder walk trade away quality without the objective noticing.

    Both terms are PRIORS. Neither came from an evaluation, and every recommendation built on this
    number says so in its caveats."""
    return clamp(capability_score(entry, use_cases) * float(quant.quality_prior), 0.0, 1.0)


def performance_factor(prediction: PerfPrediction) -> float:
    """How usable this will feel on this machine, in ``[0, 1]`` — :func:`usability` of the predicted
    decode rate.

    A thin wrapper on purpose: the shape of the trade-off lives in one named, documented,
    independently testable function, and every caller that wants "is this fast enough to matter?"
    goes through it."""
    return usability(prediction.decode_tps)


def fit_factor(plan: Plan, context: int, target_context: int,
               hub: Optional[HubFacts], estimated_size: int) -> float:
    """What had to be given up to make it fit, in ``(0, 1]``.

    Four multiplied terms, none of which is about speed (speed is :func:`performance_factor`'s job,
    and pricing it twice would make the engine twice as speed-greedy as its documented curve says):

    * **Context.** Getting half the requested window is a real loss but not a disqualification, so
      the term runs from 0.55 (a token of context) to 1.0 (everything asked for) linearly.
    * **Headroom.** A configuration that fits with 40 MB to spare will fall over the moment the user
      opens a browser. Full credit at 10% margin or better, tapering to 0.85 at zero.
    * **Download.** A large download is a genuine cost — an hour of wall clock and a permanent chunk
      of disk — but a ONE-TIME one, so it is shaded gently: full credit up to 20 GB, down to 0.85
      at 100 GB and never below.
    * **Mode.** ``EXTREME_SSD`` is halved: it is a configuration that only works while the page
      cache cooperates, and the user should have to really want it. ``MOE_STREAM`` takes a small
      0.95 for the same reason in miniature. Everything else is unpenalized.

    Already-local files skip the download term entirely, which is what makes a model the user
    already downloaded win ties against an equally good one they have not."""
    ctx_term = 0.55 + 0.45 * clamp(float(context) / float(max(1, target_context)), 0.0, 1.0)

    binding = max(1, int(plan.estimate.breakdown.get("budget_binding", 0)) or
                  int(plan.estimate.breakdown.get("budget_total", 0)) or
                  plan.estimate.total_bytes)
    margin_fraction = float(plan.feasibility.margin_bytes) / float(binding)
    headroom_term = 0.85 + 0.15 * clamp(margin_fraction / 0.10, 0.0, 1.0)

    size = int(hub.size_bytes) if (hub and hub.size_bytes > 0) else int(estimated_size)
    if hub is not None and hub.local:
        download_term = 1.0
    else:
        over = max(0.0, float(size) - 20.0 * GIB) / (80.0 * GIB)
        download_term = 1.0 - 0.15 * clamp(over, 0.0, 1.0)

    mode = plan.config.mode
    if mode is ExecutionMode.EXTREME_SSD:
        mode_term = 0.5
    elif mode is ExecutionMode.MOE_STREAM:
        mode_term = 0.95
    else:
        mode_term = 1.0

    return clamp(ctx_term * headroom_term * download_term * mode_term, 0.0, 1.0)


#: Trust in a prediction by where it came from. ``measured`` is reality; ``learned`` is a fit over
#: this machine's own past measurements; ``analytic`` is arithmetic that has never met the hardware.
#: The spread is deliberately modest — an analytic prediction is not worthless, it is just the thing
#: a measurement should be able to outrank when the two disagree.
BASIS_TRUST: Dict[str, float] = {"measured": 1.0, "learned": 0.90, "analytic": 0.78}

#: Floor on the confidence term, so an unconfident prediction is discounted, never annihilated.
RELIABILITY_FLOOR: float = 0.70


def reliability_factor(plan: Plan, hub: Optional[HubFacts]) -> float:
    """How much this PREDICTION deserves to be trusted, in ``(0, 1]``.

    ``BASIS_TRUST[basis] x (floor + (1 - floor) x prediction.confidence)``, times 0.95 when the hub
    could tell us nothing about the file (we are recommending a download we have not verified
    exists at that quantization).

    Note the division of labour: confidence about the MODEL — how well characterised its capability
    row is — lives in :func:`~forgeloop.fleet.catalog.capability_score` and is deliberately not
    re-applied here. This factor is confidence about the MACHINE prediction only. Counting either
    one twice would square a discount that was chosen as a linear one."""
    basis = BASIS_TRUST.get(str(plan.prediction.basis).lower(), BASIS_TRUST["analytic"])
    conf = clamp(float(plan.prediction.confidence), 0.0, 1.0)
    unknown_file = 0.95 if hub is None else 1.0
    return clamp(basis * (RELIABILITY_FLOOR + (1.0 - RELIABILITY_FLOOR) * conf) * unknown_file,
                 0.0, 1.0)


# =============================================================================================
# Candidates
# =============================================================================================
@dataclass
class RankedCandidate:
    """One model+quant+context option with every factor that produced its score kept separately.

    The factors are stored rather than folded away because the CLI has to be able to explain a
    ranking, and "capability 0.71, performance 0.04" is an explanation while "score 0.021" is an
    assertion."""

    entry: CatalogEntry
    quant: QuantProfile
    context: int
    plan: Plan
    hub: Optional[HubFacts] = None
    estimated_size_bytes: int = 0
    capability: float = 0.0
    performance: float = 0.0
    fit: float = 0.0
    reliability: float = 0.0
    utility: float = 0.0
    why: List[str] = field(default_factory=list)
    caveats: List[str] = field(default_factory=list)
    capability_by_use_case: Dict[str, float] = field(default_factory=dict)

    @property
    def download_bytes(self) -> int:
        """Bytes that would have to be fetched: 0 if the hub says the file is already here."""
        if self.hub is not None and self.hub.local:
            return 0
        if self.hub is not None and self.hub.size_bytes > 0:
            return int(self.hub.size_bytes)
        return int(self.estimated_size_bytes)


    def _reference(self) -> str:
        """The reference a user can hand to ``fleet plan`` — a hub repository, never a catalog id.

        Prefers the repo the hub stage actually resolved this file in (``HubFacts.repo``), because
        that is the one known to exist and to hold this quantization; falls back to the catalog
        row's first listed GGUF repo, and finally to nothing. Never falls back to ``entry.hf_repo``:
        a base (non-GGUF) repo is a reference the fleet positively cannot serve, and offering it
        would replace one dead command with another."""
        if self.hub is not None and str(self.hub.repo or "").strip():
            return str(self.hub.repo).strip()
        for repo in self.entry.gguf_repos:
            if str(repo or "").strip():
                return str(repo).strip()
        return ""

    def to_recommendation(self) -> Recommendation:
        """Project down to the shared :class:`~forgeloop.fleet.types.Recommendation` contract.

        ``capability`` carries one entry per requested use case plus the reserved key ``"overall"``
        (the blended score the ranking actually used), so a caller can compare two recommendations
        on capability alone without re-deriving the weights."""
        return Recommendation(
            model_id=self.entry.id,
            display_name=self.entry.display_name,
            reference=self._reference(),
            quant=self.quant.name,
            score=self.utility,
            capability=dict(self.capability_by_use_case),
            expected=self.plan.prediction,
            estimate=self.plan.estimate,
            why=list(self.why),
            caveats=list(self.caveats),
        )


# =============================================================================================
# The engine
# =============================================================================================
def rank(hardware: HardwareProfile, pref: Optional[UserPreference] = None, *,
         catalog: Optional[Catalog] = None,
         hub: Optional[HubFn] = None,
         planner: Optional[PlannerFn] = None,
         limit: Optional[int] = None) -> List[RankedCandidate]:
    """Score every catalog entry on this machine and return the feasible ones, best first.

    One candidate per model at most — the best quantization/context combination that fits (see
    :func:`_pick_config`) — because offering the same model three times at three quants is a menu,
    not a recommendation.

    Ordering is ``(-utility, entry.id)``: fully deterministic, so the same machine and the same
    preferences always produce the same answer in the same order. Infeasible models are dropped
    silently here; ``forgeloop fleet model <ref>`` is the place to ask why a specific one is
    missing — it reports a per-format fit verdict and the reason behind each."""
    pref = pref or UserPreference()
    cat = catalog if catalog is not None else load_catalog()
    plan_fn = planner or default_planner()
    hub_fn = hub or default_hub()

    use_cases = pref.normalized_use_cases()
    target_context = int(pref.context_target) if pref.context_target else DEFAULT_CONTEXT_TARGET

    out: List[RankedCandidate] = []
    for entry in cat.all():
        cand = _pick_config(entry, hardware, pref, use_cases, target_context, plan_fn, hub_fn)
        if cand is None:
            continue
        _narrate(cand, use_cases, target_context)
        out.append(cand)

    out.sort(key=lambda c: (-c.utility, c.entry.id))
    return out if limit is None else out[:max(0, int(limit))]


def recommend(hardware: HardwareProfile, pref: Optional[UserPreference] = None, *,
              catalog: Optional[Catalog] = None,
              hub: Optional[HubFn] = None,
              planner: Optional[PlannerFn] = None,
              top_k: int = 3) -> List[Recommendation]:
    """Answer "find me a model for X" on this machine: the ``top_k`` best options, best first.

    ``Utility = Capability x Performance x Fit x Reliability`` — see the module docstring. Every
    returned recommendation is FEASIBLE: it fits in the memory this machine can actually spend, at
    the context named in its own caveats, at a quantization named in ``quant``. An empty list is a
    legitimate answer and means exactly what it says — nothing in the catalog fits here; try
    ``allow_extreme``, or a smaller context target.

    ``catalog``, ``hub`` and ``planner`` are injection points (defaulted lazily, see
    :func:`default_planner` / :func:`default_hub`). Nothing in the default path performs I/O beyond
    reading the catalog JSON."""
    return [c.to_recommendation()
            for c in rank(hardware, pref, catalog=catalog, hub=hub, planner=planner,
                          limit=max(0, int(top_k)))]


def _pick_config(entry: CatalogEntry, hardware: HardwareProfile, pref: UserPreference,
                 use_cases: Dict[str, float], target_context: int,
                 plan_fn: PlannerFn, hub_fn: HubFn) -> Optional[RankedCandidate]:
    """Choose the best (quant, context, placement) for one model, or ``None`` if nothing fits.

    The walk, stated precisely — four nested preferences, outermost first, so the precedence is
    ``quality floor > placement > context > quantization``:

    0. **The quality floor.** Quantizations below
       :data:`~forgeloop.fleet.catalog.QUALITY_FLOOR_PRIOR` (Q3_K_M) are unlocked only after the
       entire walk below has failed with the floor in place. The fleet will split a model across two
       memory pools, and will shorten the window, before it will hand over damaged weights: both of
       those are limitations the user can see and route around, while a 2-bit model is quietly worse
       at everything.
    1. **Placement.** Pass 1 accepts only a SINGLE-POOL placement: everything in VRAM on a machine
       with a GPU (``FULL_GPU``), everything in RAM on one without (``CPU_RAM``). Only if no
       quantization at any context can do that does pass 2 accept a split (``HYBRID`` /
       ``MOE_STREAM``) or a disk stream. This is the difference between recommending a 32B at
       IQ4_XS entirely on a 24 GB card at ~37 tok/s and recommending the same model at Q6_K with a
       quarter of it in system RAM at ~1 tok/s. Both "fit"; only one is a recommendation. On a
       machine with no GPU the two passes are identical and the loop costs nothing.
    2. **Context.** Within a placement pass, contexts are tried from the requested length downward,
       so the window the user asked for is given up last.
    3. **Quantization.** Within a context, the ladder is walked DOWNWARD from the ceiling and the
       first format that fits wins — largest-that-fits, exactly as promised. The ceiling is set by
       the user's :class:`~forgeloop.fleet.types.Profile` (see :data:`LADDER_CEILING_BY_PROFILE`),
       not by the top of the ladder: F16 is never CHOSEN, because by our own priors Q8_0 is within
       half a percent of it and costs half the bytes per token, which on a bandwidth-bound machine
       is up to twice the speed for a difference nobody can see.

    ``allow_download=False`` skips any file the hub positively reports as absent; a file the hub
    knows nothing about is still offered, with a caveat, because refusing to mention a model we
    might already have on disk would be worse than mentioning one we might not."""
    ceiling = _ladder_ceiling(pref.profile)
    good = [q for q in ceiling if q.quality_prior >= QUALITY_FLOOR_PRIOR]
    contexts = context_ladder(target_context, entry.context_native)
    facts_cache: Dict[str, Optional[HubFacts]] = {}

    for quants in (good, ceiling):
        for single_pool_only in (True, False):
            for context in contexts:
                for quant in quants:
                    estimated = entry.weights_bytes(quant)
                    if quant.name not in facts_cache:
                        facts_cache[quant.name] = hub_fn(entry.id, quant.name)
                    facts = facts_cache[quant.name]
                    size = int(facts.size_bytes) if (facts and facts.size_bytes > 0) else estimated
                    if facts is not None and not facts.local and not pref.allow_download:
                        continue
                    if pref.max_disk_bytes is not None and size > int(pref.max_disk_bytes):
                        continue
                    model = _model_profile(entry, quant, size)
                    request = PlanRequest(context=context, quant=quant,
                                          allow_extreme=bool(pref.allow_extreme))
                    plan = plan_fn(hardware, model, request)
                    if not plan.feasibility.feasible:
                        continue
                    mode = plan.config.mode
                    if mode is ExecutionMode.EXTREME_SSD and not pref.allow_extreme:
                        continue
                    if single_pool_only and mode not in _SINGLE_POOL_MODES:
                        continue
                    cand = RankedCandidate(entry=entry, quant=quant, context=context, plan=plan,
                                           hub=facts, estimated_size_bytes=estimated)
                    cand.capability = capability_factor(entry, use_cases, quant)
                    cand.performance = performance_factor(plan.prediction)
                    cand.fit = fit_factor(plan, context, target_context, facts, estimated)
                    cand.reliability = reliability_factor(plan, facts)
                    cand.utility = (cand.capability * cand.performance * cand.fit
                                    * cand.reliability)
                    return cand
    return None


def _model_profile(entry: CatalogEntry, quant: QuantProfile, weights_bytes: int) -> ModelProfile:
    """Adapt a catalog row to the shared :class:`~forgeloop.fleet.types.ModelProfile` contract.

    Architecture fields (layers, heads, embedding width) stay 0 = UNKNOWN, because the catalog does
    not carry them and inventing them would be worse than admitting it: ``source="heuristic"`` is
    the contract's own label for "inferred, widen your margins". A planner that has read the real
    GGUF will have all of them and should ignore this shape entirely."""
    return ModelProfile(
        repo_id=entry.hf_repo, architecture=entry.family, kind=entry.kind,
        params_total=entry.params_total, params_active=entry.params_active,
        context_native=entry.context_native, quant=quant.name, weights_bytes=int(weights_bytes),
        source="heuristic", name=entry.display_name,
    )


# =============================================================================================
# Narration — the user-facing half
# =============================================================================================
#: Below this predicted rate the recommendation carries an explicit "this will be painful" caveat.
#: 5 tok/s is roughly where streamed output stops keeping up with reading.
SLOW_TPS: float = 5.0


def _bandwidth_phrase(pred: PerfPrediction) -> str:
    """Where the decode rate's bandwidth term came from, in a clause that fits the "why" sentence.

    Reads the provenance :func:`_predict_decode` recorded as the prediction's first note (see
    :data:`PRIOR_BANDWIDTH_NOTE`). The default when there is no note at all is the PRIOR wording:
    an unlabelled number is an unmeasured one, and the failure this exists to prevent is the
    headline claiming a measurement the machine never took."""
    for note in pred.notes:
        if note == MEASURED_BANDWIDTH_NOTE:
            return "computed from this machine's measured memory bandwidth"
        if note == PRIOR_BANDWIDTH_NOTE:
            return ("computed from a memory-bandwidth PRIOR for hardware like this, not measured "
                    "here")
    return "computed from a memory-bandwidth PRIOR for hardware like this, not measured here"


def _narrate(cand: RankedCandidate, use_cases: Dict[str, float],
             target_context: int) -> None:
    """Fill in ``why``, ``caveats`` and ``capability_by_use_case`` in plain English.

    Everything here is presentation, and it follows one rule: a number that was estimated must be
    labelled estimated in the same sentence it appears in. The reader has to be able to disagree
    with the recommendation on the evidence, and they cannot do that if the evidence is dressed up
    as measurement."""
    entry, plan, quant = cand.entry, cand.plan, cand.quant
    est, pred = plan.estimate, plan.prediction

    per_use_case: Dict[str, float] = {}
    for label in use_cases:
        per_use_case[label] = round(
            clamp(capability_score(entry, label) * quant.quality_prior, 0.0, 1.0), 4)
    per_use_case["overall"] = round(cand.capability, 4)
    cand.capability_by_use_case = per_use_case

    labels = ", ".join(sorted(use_cases)) or "general"
    why: List[str] = [
        f"{entry.display_name} at {quant.name} — scores {cand.capability:.2f} on your requested "
        f"mix ({labels}); that is a hand-set prior from the catalog, not a benchmark result.",
        f"Predicted ~{fmt_tps(pred.decode_tps)} decode ({pred.basis} — {_bandwidth_phrase(pred)}; "
        "no model has actually been run here yet).",
    ]

    mode = plan.config.mode
    margin = plan.feasibility.margin_bytes
    if mode is ExecutionMode.FULL_GPU:
        where = (f"Everything resident on the GPU: {fmt_bytes(est.vram_bytes)} of VRAM, "
                 f"{fmt_bytes(margin)} of the memory budget left over.")
    elif mode in (ExecutionMode.HYBRID, ExecutionMode.MOE_STREAM):
        where = (f"Split: {fmt_bytes(est.vram_bytes)} on the GPU and {fmt_bytes(est.ram_bytes)} in "
                 "system RAM — the RAM half sets the pace.")
    elif mode is ExecutionMode.EXTREME_SSD:
        where = (f"Streamed from disk: {fmt_bytes(est.disk_bytes)} of weights paged through "
                 f"{fmt_bytes(est.ram_bytes)} of RAM.")
    else:
        where = (f"CPU only: {fmt_bytes(est.ram_bytes)} in system RAM, {fmt_bytes(margin)} of the "
                 "memory budget left over.")
    why.append(where)
    why.append(f"{cand.context:,}-token context, KV cache {fmt_bytes(est.kv_bytes)}.")

    if entry.is_moe:
        why.append(
            f"Mixture-of-experts: {entry.params_total / 1e9:.0f}B parameters stored but only about "
            f"{entry.params_active / 1e9:.1f}B active per token, which is why a model this large is "
            "even on the list here.")

    caveats: List[str] = []
    download = cand.download_bytes
    if download > 0:
        exact = cand.hub is not None and cand.hub.exact and cand.hub.size_bytes > 0
        if exact:
            caveats.append(f"needs a {fmt_bytes(download)} download")
        else:
            caveats.append(f"needs a ~{fmt_bytes(download)} download (size estimated from "
                           "bits-per-weight; the hub stage confirms the real file)")
    elif cand.hub is not None and cand.hub.local:
        caveats.append("already on disk — no download")

    if cand.context < entry.context_native:
        caveats.append(f"{_ctx(cand.context)} context, not the model's full "
                       f"{_ctx(entry.context_native)}")
    if cand.context < target_context:
        if cand.context == entry.context_native:
            caveats.append(f"you asked for a {_ctx(target_context)} context; this model's native "
                           f"window is only {_ctx(entry.context_native)}")
        else:
            caveats.append(f"you asked for a {_ctx(target_context)} context; only "
                           f"{_ctx(cand.context)} of it fits on this machine")
    if quant.quality_prior < QUALITY_FLOOR_PRIOR:
        caveats.append(f"{quant.name} is below the quality floor this engine chooses willingly — "
                       "expect visible degradation, especially on code and maths")
    if pred.decode_tps < SLOW_TPS:
        caveats.append(f"~{fmt_tps(pred.decode_tps)} is slow enough to feel like batch work rather "
                       "than a conversation")
    if mode is ExecutionMode.EXTREME_SSD:
        caveats.append("streams weights from disk; expect sub-1 tok/s and heavy I/O")
    if entry.is_non_commercial:
        caveats.append(f"licence is {entry.license} — read it before using this commercially")
    for note in pred.notes:
        if "assumed a conservative" in note:
            caveats.append(note)
    caveats.append("capability numbers are hand-set priors, not measured benchmark results")

    cand.why = why
    cand.caveats = caveats


def _ctx(n: int) -> str:
    """Format a context length the way people say it: 8192 -> ``"8K"``, 12000 -> ``"12000"``."""
    n = int(n)
    if n >= 1024 and n % 1024 == 0:
        return f"{n // 1024}K"
    return f"{n:,}"


def explain_choice(rec: Recommendation, alternatives: Sequence[Recommendation]) -> str:
    """Render "why this one, and what else was close" as a short text block.

    Shape::

        #1 Qwen2.5-Coder-32B-Instruct — IQ4_XS, ~21.3 tok/s predicted, 18.9 GB
           <why lines>
           Caveats: needs a ~18.9 GB download; 8K context, not the model's full 32K.
        Alternatives — Qwen3-14B Q5_K_M faster but weaker; Qwen3-32B IQ4_XS slightly stronger but
        slower.

    Each alternative is described RELATIVE to the winner on the two axes a user actually trades
    between: expected capability (from the reserved ``capability["overall"]`` key) and predicted
    tokens/second. The thresholds are named constants below so the wording is reproducible rather
    than vibes: within 8% is "slightly", within 15% on speed is "similar speed"."""
    tps = rec.expected.decode_tps
    head = (f"#1 {rec.display_name} — {rec.quant}, ~{fmt_tps(tps)} predicted, "
            f"{fmt_bytes(rec.estimate.total_bytes)}")
    lines = [head]
    for line in rec.why:
        lines.append(f"   {line}")
    if rec.caveats:
        lines.append("   Caveats: " + "; ".join(rec.caveats) + ".")

    others = [a for a in alternatives if a.model_id != rec.model_id]
    if others:
        parts = [f"{a.display_name} {a.quant} {_compare(rec, a)}" for a in others]
        lines.append("Alternatives — " + "; ".join(parts) + ".")
    else:
        lines.append("Alternatives — none; nothing else in the catalog fits this machine.")
    return "\n".join(lines)


#: Relative gaps below these are described as "slightly"; above, plainly. Named so the wording of an
#: explanation is a documented decision and not an accident of formatting.
SLIGHT_CAPABILITY_GAP: float = 0.08
SIMILAR_SPEED_GAP: float = 0.15


def _compare(best: Recommendation, alt: Recommendation) -> str:
    """One phrase describing ``alt`` relative to ``best``: "faster but weaker", "slightly stronger
    but slower", "similar speed and strength"."""
    b_cap = float(best.capability.get("overall", best.score))
    a_cap = float(alt.capability.get("overall", alt.score))
    b_tps = float(best.expected.decode_tps)
    a_tps = float(alt.expected.decode_tps)

    cap_gap = (a_cap - b_cap) / b_cap if b_cap > 0 else 0.0
    if abs(cap_gap) < 0.01:
        strength = ""
    elif cap_gap > 0:
        strength = "slightly stronger" if cap_gap < SLIGHT_CAPABILITY_GAP else "stronger"
    else:
        strength = "slightly weaker" if -cap_gap < SLIGHT_CAPABILITY_GAP else "weaker"

    speed_gap = (a_tps - b_tps) / b_tps if b_tps > 0 else 0.0
    if abs(speed_gap) < SIMILAR_SPEED_GAP:
        speed = "similar speed"
    elif speed_gap > 0:
        speed = f"faster ({fmt_tps(a_tps)})"
    else:
        speed = f"slower ({fmt_tps(a_tps)})"

    if not strength:
        return speed
    if speed == "similar speed":
        return f"{strength}, {speed}"
    stronger, faster = ("stronger" in strength), ("faster" in speed)
    joiner = " but " if stronger != faster else " and "
    # Lead with whichever clause is the good news, so the phrase reads as a trade-off the way a
    # person would say it: "faster but weaker", "slightly stronger but slower".
    ordered = [speed, strength] if (faster and not stronger) else [strength, speed]
    return join_nonempty(ordered, joiner)
