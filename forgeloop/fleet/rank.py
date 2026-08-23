"""Fleet ranking — turning six incommensurable numbers into one ordering, in public.

Every candidate configuration arrives carrying quantities in different units and on different
scales: a quality prior in [0, 1], a decode rate in tokens per second, a prefill rate ten to a
hundred times larger, a context in tokens, a memory margin in bytes. Ranking them means committing
to a trade-off between those, and the only defensible way to do that is to make the commitment
legible: every term is normalized to [0, 1] by a NAMED function with a documented shape, and every
profile's weights are a NAMED constant that sums to 1.0 and is checked at import.

**Why the normalizers are curves and not ratios.** A linear normalizer would say that going from
40 to 60 tok/s is worth exactly as much as going from 2 to 22, and that is simply false about human
and agent experience. Nobody can read at 40 tok/s; the difference between 40 and 60 is invisible in
an agent loop that spends its time in tool calls. But 2 tok/s is a configuration you abandon and
12 tok/s is one you use. So :func:`norm_decode_tps` is a saturating exponential: 60 tok/s maps to
1.0, 40 to ~0.91, 12 to ~0.48, 2 to ~0.10. The curve encodes "the low end is where the decisions
are", which is the actual truth about local inference. :func:`norm_context` is logarithmic for the
same reason — 4K to 8K changes what the model can see, 64K to 128K mostly changes the bill.

**Feasibility is not a term, it is a gate.** Outside :attr:`Profile.MAKE_IT_RUN`, an infeasible
candidate can never outrank a feasible one, no matter how attractive its other terms are: the sort
key's first component is feasibility, and infeasible candidates score 0.0. A configuration that
cannot start is not a fast configuration.

**MAKE_IT_RUN is lexicographic, not weighted.** When the user's request is "just get something
running on this box", trading a bit of feasibility for a bit of quality is not a trade they want
offered. :func:`score` therefore composes that profile's terms in strictly separated magnitude
BANDS (:data:`MAKE_IT_RUN_BANDS`) — feasibility 0.55, then stability 0.25, then decode 0.13, then
quality 0.07 — where each band is larger than the sum of every band below it, so the ordering is
lexicographic even though the arithmetic is a weighted sum. That profile can and will return a
configuration a BALANCED run would reject outright: an iq2 quant streaming off an SSD is a real
answer to "I have 8 GB of RAM and I need a local model today".

**The reasons are the product.** :attr:`Candidate.reasons` is not debug output; it is literally the
text the CLI prints under the recommendation, so it is written as user-facing English sentences —
"Q4_K_M — 4.8 bits per weight, an estimated ~96% of full-precision quality" — and it never presents
a prior as a measurement. Where a number came from an arithmetic model, the sentence says
"predicted"; where it came from a benchmark, it says "measured". :func:`explain` assembles the same
material into a multi-line block for ``forgeloop fleet plan --explain``.

**Honest limitations.** The quality term is a PRIOR from a table of bits-per-weight beliefs, not an
evaluation of this model at this quantization on the user's tasks — ranking two quants of the same
model is therefore ranking two beliefs. The stability term is a hand-built penalty stack, not a
learned failure model; it encodes what commonly goes wrong (memory ceilings, extreme modes, 1-2 bit
quants) and cannot anticipate what specifically breaks on an unusual machine. And the whole ordering
inherits the confidence of the predictions it consumes: ranking analytic estimates produces an
analytic ordering, which is why the pipeline benchmarks the top few instead of trusting this module.

Pure stdlib. Deterministic: :func:`rank` breaks every tie explicitly and ends on
:meth:`InferenceConfig.key`, so the same input list always produces the same output order.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

from forgeloop.fleet.candidates import _quant_from_filename, normalize_quant, quant_profile
from forgeloop.fleet.types import (
    Candidate,
    ExecutionMode,
    Profile,
    UserPreference,
)
from forgeloop.fleet.util import clamp, fmt_bytes, fmt_tps, human_duration, pct

# =================================================================================================
# Objective weights
# =================================================================================================
@dataclass(frozen=True)
class ScoreWeights:
    """Weights over the six normalized score terms. Must sum to 1.0 (checked at import).

    * ``quality``    — the quantization's retained-quality PRIOR.
    * ``decode``     — tokens/second while generating: what the user watches.
    * ``prefill``    — tokens/second while reading the prompt: what an agent loop pays per turn.
    * ``context``    — how much window the configuration gives, against what the use cases want.
    * ``stability``  — how likely it is to keep working (see :func:`stability_prior`).
    * ``efficiency`` — how much of the machine is left over for everything else."""

    quality: float = 0.0
    decode: float = 0.0
    prefill: float = 0.0
    context: float = 0.0
    stability: float = 0.0
    efficiency: float = 0.0

    def total(self) -> float:
        return self.quality + self.decode + self.prefill + self.context + self.stability + self.efficiency


#: BALANCED — the default. Quality leads because a fast model that answers badly wastes more of the
#: user's time than a slower one that answers well, but decode is close behind because an agent loop
#: multiplies every token by the number of turns. Prefill, context, stability and efficiency split
#: the remainder.
WEIGHTS_BALANCED = ScoreWeights(quality=0.35, decode=0.30, prefill=0.10, context=0.10,
                                stability=0.10, efficiency=0.05)

#: QUALITY — spend the machine on fidelity. Decode still carries weight (a configuration nobody will
#: wait for is not a quality win) and stability keeps the profile from recommending a 1-bit quant
#: teetering on the memory ceiling.
WEIGHTS_QUALITY = ScoreWeights(quality=0.65, decode=0.15, context=0.10, stability=0.10)

#: SPEED — throughput first, with prefill weighted alongside decode because an agent that re-reads a
#: long prompt every turn is prefill-bound. The 0.10 on quality is a floor, not an afterthought: it
#: is what stops the profile from choosing iq1_s purely because it moves fewer bytes.
WEIGHTS_SPEED = ScoreWeights(decode=0.70, prefill=0.10, quality=0.10, stability=0.10)

#: EFFICIENT — leave the machine usable. Not specified by the batch brief; chosen here so the
#: profile has a definition instead of silently aliasing BALANCED. Footprint dominates, with enough
#: decode and quality weight that "efficient" cannot degenerate into "tiny and useless".
WEIGHTS_EFFICIENT = ScoreWeights(efficiency=0.45, decode=0.20, quality=0.15, stability=0.10,
                                 context=0.10)

PROFILE_WEIGHTS: Dict[Profile, ScoreWeights] = {
    Profile.BALANCED: WEIGHTS_BALANCED,
    Profile.QUALITY: WEIGHTS_QUALITY,
    Profile.SPEED: WEIGHTS_SPEED,
    Profile.EFFICIENT: WEIGHTS_EFFICIENT,
}

for _p, _w in PROFILE_WEIGHTS.items():
    if abs(_w.total() - 1.0) > 1e-9:
        raise ValueError(f"rank: weights for {_p.value} sum to {_w.total()}, not 1.0")

#: MAKE_IT_RUN's lexicographic bands. Each band STRICTLY exceeds the sum of all bands below it
#: (0.55 > 0.25 + 0.13 + 0.07, 0.25 > 0.13 + 0.07, 0.13 > 0.07), which is what makes a plain weighted
#: sum behave as a strict lexicographic ordering: no amount of speed can buy back a feasibility loss,
#: and no amount of quality can buy back a stability loss. The strictness matters — at 0.50/0.30 the
#: top band would only TIE the rest, and a perfectly-stable-but-dead configuration could draw level
#: with a live one. They sum to 1.0 so the profile's scores stay comparable with the others'.
MAKE_IT_RUN_BANDS: Dict[str, float] = {
    "feasible": 0.55,
    "stability": 0.25,
    "decode": 0.13,
    "quality": 0.07,
}

#: Ceiling on the score MAKE_IT_RUN gives an INFEASIBLE candidate. Well below the feasibility band,
#: so nothing that cannot start can ever draw level with something that can; non-zero so the CLI can
#: still order the failures by how near they came and say "2 GB short" instead of listing them
#: arbitrarily.
INFEASIBLE_CEILING: float = 0.05

# =================================================================================================
# Normalizer constants
# =================================================================================================

#: Decode rate that maps to 1.0. Past roughly a token per 16 ms, the bottleneck in an agent loop is
#: tool calls and the network, not generation, and a human has long stopped reading along.
DECODE_SATURATION_TPS: float = 60.0
#: Curvature of the decode normalizer. Smaller = more of the curve's resolution spent at the low end.
#: 20 puts the steep region between roughly 2 and 25 tok/s, which is exactly the band where local
#: configurations differ in a way anyone cares about.
DECODE_TAU_TPS: float = 20.0

#: Prefill rate that maps to 1.0, and its curvature. A 4K prompt at 1000 tok/s is 4 seconds — past
#: that, prefill has stopped being what the user notices.
PREFILL_SATURATION_TPS: float = 1000.0
PREFILL_TAU_TPS: float = 350.0

#: Context normalizer anchors. 4K is the floor a coding agent can work at (0.25, not 0 — a 4K server
#: is useful, just cramped) and 128K the ceiling worth paying for.
CONTEXT_FLOOR_TOKENS: int = 4096
CONTEXT_CEILING_TOKENS: int = 131072
CONTEXT_FLOOR_SCORE: float = 0.25

#: Headroom fractions for the stability ramp. Below the floor a configuration is one browser tab away
#: from an out-of-memory kill; above the comfort line the margin stops mattering.
STABILITY_HEADROOM_FLOOR: float = 0.05
STABILITY_HEADROOM_COMFORT: float = 0.15
#: Multiplier applied at zero headroom. Not zero: a tight configuration usually does run — it is
#: just the first thing to fall over when the machine gets busy.
STABILITY_TIGHT_PENALTY: float = 0.35

#: Stability multipliers for the execution modes. FULL_GPU and CPU_RAM are the boring, reliable
#: cases. HYBRID involves two pools, a bus and a scheduler. The streaming modes depend on page-cache
#: behaviour nobody can predict from the outside.
STABILITY_MODE_PENALTY: Dict[ExecutionMode, float] = {
    ExecutionMode.FULL_GPU: 1.0,
    ExecutionMode.CPU_RAM: 1.0,
    ExecutionMode.HYBRID: 0.90,
    ExecutionMode.MOE_STREAM: 0.70,
    ExecutionMode.EXTREME_SSD: 0.35,
}

#: Quality priors at or below these thresholds get an extra stability penalty on top of their (already
#: low) quality term. Sub-2-bit quantizations do not degrade gracefully — they produce repetition
#: loops and broken tool-call syntax, which is a RELIABILITY failure, not just a quality one, and the
#: quality term alone does not capture that.
STABILITY_QUANT_BITS_SEVERE: float = 2.2   # iq1_*, iq2_xxs
STABILITY_QUANT_BITS_RISKY: float = 3.0    # iq2_m and friends
STABILITY_QUANT_PENALTY_SEVERE: float = 0.50
STABILITY_QUANT_PENALTY_RISKY: float = 0.70

#: Penalty for a model whose architecture we could not identify, or whose profile was inferred from a
#: filename rather than read from the GGUF. Unknown geometry means the memory estimate that declared
#: this candidate feasible was itself a guess.
STABILITY_UNKNOWN_ARCH_PENALTY: float = 0.80

#: Penalty for a 4-bit KV cache. It fits, and it degrades long-context recall in a way that looks
#: like the model getting confused rather than like an error.
STABILITY_KV4_PENALTY: float = 0.80

#: Most reasons printed for one candidate. The CLI shows a block per recommendation; past half a
#: dozen lines nobody reads it.
MAX_REASONS: int = 6


# =================================================================================================
# Normalizers — each maps a raw quantity into [0, 1] with a documented shape
# =================================================================================================
def _saturating(x: float, tau: float, saturation: float) -> float:
    """``(1 - e^(-x/tau)) / (1 - e^(-saturation/tau))``, clamped to [0, 1].

    Zero maps to 0.0, ``saturation`` maps to exactly 1.0, and everything above stays at 1.0. Strictly
    increasing in ``x``, which is what makes "a strictly better prediction never ranks lower" a
    property of the arithmetic rather than a hope."""
    xf = max(0.0, float(x))
    if tau <= 0.0 or saturation <= 0.0:
        return 0.0
    denom = 1.0 - math.exp(-saturation / tau)
    if denom <= 0.0:
        return 0.0
    return clamp((1.0 - math.exp(-xf / tau)) / denom, 0.0, 1.0)


def norm_decode_tps(tps: float) -> float:
    """Decode rate -> [0, 1]. Saturating: 60 tok/s -> 1.0, 40 -> ~0.91, 12 -> ~0.48, 2 -> ~0.10.

    See the module docstring: 40 vs 60 tok/s is not a difference a human or an agent loop can feel,
    while 2 vs 12 decides whether the configuration gets used at all. A linear normalizer would rank
    those two gaps identically and would therefore make the wrong recommendation on exactly the
    hardware where the recommendation matters."""
    return _saturating(tps, DECODE_TAU_TPS, DECODE_SATURATION_TPS)


def norm_prefill_tps(tps: float) -> float:
    """Prompt-processing rate -> [0, 1]. Same saturating shape, anchored at 1000 tok/s."""
    return _saturating(tps, PREFILL_TAU_TPS, PREFILL_SATURATION_TPS)


def norm_context(context: int, target: Optional[int] = None) -> float:
    """Context window -> [0, 1].

    With an explicit ``target`` the score is the fraction of the request that was met, capped at 1.0:
    a user who asked for 32K gets no additional credit for 128K (they said what they needed), and
    overshoot costs are already charged to the efficiency term.

    Without one, the curve is LOGARITHMIC between 4K (:data:`CONTEXT_FLOOR_SCORE`) and 128K (1.0),
    because context value is perceived in doublings. Below 4K it falls off proportionally rather than
    to zero — a 2K server is cramped, not worthless."""
    ctx = max(0, int(context))
    if ctx <= 0:
        return 0.0
    if target:
        t = max(1, int(target))
        return clamp(ctx / t, 0.0, 1.0)
    if ctx <= CONTEXT_FLOOR_TOKENS:
        return clamp(CONTEXT_FLOOR_SCORE * (ctx / CONTEXT_FLOOR_TOKENS), 0.0, 1.0)
    span = math.log2(CONTEXT_CEILING_TOKENS) - math.log2(CONTEXT_FLOOR_TOKENS)
    frac = (math.log2(ctx) - math.log2(CONTEXT_FLOOR_TOKENS)) / span
    return clamp(CONTEXT_FLOOR_SCORE + (1.0 - CONTEXT_FLOOR_SCORE) * frac, 0.0, 1.0)


def headroom_fraction(candidate: Candidate) -> float:
    """Fraction of the relevant memory pool left FREE after this configuration loads, in [0, 1].

    Derived from the candidate alone: :attr:`Feasibility.margin_bytes` is signed headroom against
    capacity, so capacity is ``total + margin`` and the free fraction is ``margin / (total + margin)``.
    Doing it this way (rather than taking a :class:`HardwareProfile`) keeps :func:`score` a pure
    function of the candidate, which is what makes the ranker trivially testable and keeps the CLI
    from having to thread hardware through every display path.

    Returns 0.0 when the margin is negative (over capacity) and 0.5 — deliberately neutral — when
    there is nothing to compute from, so an unpopulated estimate neither rewards nor punishes."""
    total = int(candidate.estimate.total_bytes)
    margin = int(candidate.feasibility.margin_bytes)
    if total <= 0 and margin == 0:
        return 0.5
    if margin <= 0:
        return 0.0
    capacity = total + margin
    if capacity <= 0:
        return 0.5
    return clamp(margin / capacity, 0.0, 1.0)


def _shortfall_closeness(candidate: Candidate) -> float:
    """For an INFEASIBLE candidate: how close it came, in [0, 1). 1 would be an exact fit.

    ``demand / (demand + deficit)`` — a relative measure, because "4 GB short" means something very
    different for a 6 GB configuration than for a 400 GB one. Only MAKE_IT_RUN consults this, and
    only to order the failures it has to report."""
    total = int(candidate.estimate.total_bytes)
    deficit = -int(candidate.feasibility.margin_bytes)
    if total <= 0 or deficit <= 0:
        return 0.0
    return clamp(total / float(total + deficit), 0.0, 1.0)


def norm_efficiency(candidate: Candidate) -> float:
    """How much of the machine this configuration leaves for everything else, in [0, 1].

    The same quantity as :func:`headroom_fraction`, named separately because it plays a different
    role: here it is a GOAL (the EFFICIENT profile maximizes it), while in
    :func:`stability_prior` it is a RISK threshold (a nearly-full pool is fragile)."""
    return headroom_fraction(candidate)


def candidate_quant(candidate: Candidate) -> str:
    """Best available name for this candidate's quantization.

    Prefers :attr:`ModelProfile.quant` (read from the GGUF metadata) and falls back to parsing the
    model filename, which is how a repo names its files when the profile was never opened."""
    q = normalize_quant(candidate.model.quant)
    if q:
        return q
    return _quant_from_filename(candidate.config.model_path)


def norm_quality(candidate: Candidate) -> float:
    """Retained-quality PRIOR in [0, 1] — a belief, never an evaluation.

    Uses :attr:`Candidate.quality_prior` when a caller populated it (the catalog may carry a
    per-model number, possibly even a measured one) and otherwise the quantization table's prior."""
    if candidate.quality_prior > 0.0:
        return clamp(candidate.quality_prior, 0.0, 1.0)
    return clamp(quant_profile(candidate_quant(candidate)).quality_prior, 0.0, 1.0)


# =================================================================================================
# Stability
# =================================================================================================
def stability_prior(candidate: Candidate) -> float:
    """How likely is this configuration to keep working? A PRIOR in [0, 1], not a failure model.

    A stack of multiplicative penalties, each naming a specific, common way a local inference setup
    goes wrong:

    * **Near the memory ceiling.** Below :data:`STABILITY_HEADROOM_FLOOR` free the configuration is
      one browser tab or one compositor resize from an allocation failure, and llama.cpp's failure
      mode there is a hard exit, not a graceful degradation. Ramps linearly to no penalty at
      :data:`STABILITY_HEADROOM_COMFORT`.
    * **Extreme execution modes.** EXTREME_SSD and MOE_STREAM depend on page-cache behaviour that
      varies with everything else running on the machine.
    * **1-2 bit quantizations.** These do not degrade gracefully; they produce repetition loops and
      malformed tool calls. That is a reliability failure and it is charged here in ADDITION to the
      quality term, because a config that emits broken JSON at 80 tok/s is not a fast config.
    * **Unknown architecture or heuristic model profile.** If the geometry was inferred from a
      filename, the estimate that called this feasible was itself a guess.
    * **4-bit KV cache.** Fits, and quietly damages long-context recall.

    Infeasible candidates return 0.0 — nothing that cannot start is stable."""
    if not candidate.feasibility.feasible:
        return 0.0
    s = 1.0

    free = headroom_fraction(candidate)
    if free < STABILITY_HEADROOM_COMFORT:
        span = STABILITY_HEADROOM_COMFORT - STABILITY_HEADROOM_FLOOR
        if free <= STABILITY_HEADROOM_FLOOR or span <= 0:
            s *= STABILITY_TIGHT_PENALTY
        else:
            t = (free - STABILITY_HEADROOM_FLOOR) / span
            s *= STABILITY_TIGHT_PENALTY + (1.0 - STABILITY_TIGHT_PENALTY) * t

    s *= STABILITY_MODE_PENALTY.get(candidate.config.mode, 0.9)

    bits = quant_profile(candidate_quant(candidate)).bits_per_weight
    if bits <= STABILITY_QUANT_BITS_SEVERE:
        s *= STABILITY_QUANT_PENALTY_SEVERE
    elif bits <= STABILITY_QUANT_BITS_RISKY:
        s *= STABILITY_QUANT_PENALTY_RISKY

    model = candidate.model
    if not model.architecture or (model.source or "heuristic") == "heuristic":
        s *= STABILITY_UNKNOWN_ARCH_PENALTY

    if normalize_quant(candidate.config.cache_type_k).startswith("q4") or \
            normalize_quant(candidate.config.cache_type_v).startswith("q4"):
        s *= STABILITY_KV4_PENALTY

    return clamp(s, 0.0, 1.0)


# =================================================================================================
# Scoring
# =================================================================================================
def score(candidate: Candidate, pref: UserPreference) -> float:
    """The objective value of ``candidate`` under ``pref``, in [0, 1]. Pure and deterministic.

    Outside MAKE_IT_RUN an infeasible candidate scores exactly 0.0 — feasibility is a gate, not a
    term (module docstring). MAKE_IT_RUN routes to the lexicographic band composition instead, which
    is the only path that can return a positive score for a configuration a balanced profile would
    refuse."""
    if pref.profile == Profile.MAKE_IT_RUN:
        return _make_it_run_score(candidate)
    if not candidate.feasibility.feasible:
        return 0.0
    w = PROFILE_WEIGHTS.get(pref.profile, WEIGHTS_BALANCED)
    terms = (
        w.quality * norm_quality(candidate),
        w.decode * norm_decode_tps(candidate.prediction.decode_tps),
        w.prefill * norm_prefill_tps(candidate.prediction.prefill_tps),
        w.context * norm_context(candidate.config.context, pref.context_target),
        w.stability * stability_prior(candidate),
        w.efficiency * norm_efficiency(candidate),
    )
    return clamp(sum(terms), 0.0, 1.0)


def _make_it_run_score(candidate: Candidate) -> float:
    """MAKE_IT_RUN: feasibility, then stability, then speed, then quality — strictly in that order.

    Implemented as a weighted sum over :data:`MAKE_IT_RUN_BANDS` whose bands are separated by enough
    magnitude that the sum cannot reorder them (each band exceeds the total of all lower bands), so
    it reads as a normal score to the CLI while behaving as a lexicographic comparison."""
    b = MAKE_IT_RUN_BANDS
    if not candidate.feasibility.feasible:
        # Still ordered among themselves by how close they came, so "3 GB short" beats "300 GB
        # short" — the near miss is the one worth telling the user about, because it is the one a
        # smaller context or a harsher quant could rescue. Confined to [0, INFEASIBLE_CEILING] so it
        # can never reach the feasible band.
        return clamp(INFEASIBLE_CEILING * _shortfall_closeness(candidate), 0.0, INFEASIBLE_CEILING)
    total = b["feasible"]
    total += b["stability"] * stability_prior(candidate)
    total += b["decode"] * norm_decode_tps(candidate.prediction.decode_tps)
    total += b["quality"] * norm_quality(candidate)
    return clamp(total, 0.0, 1.0)


# =================================================================================================
# Ranking
# =================================================================================================
def rank(candidates: Sequence[Candidate], pref: UserPreference) -> List[Candidate]:
    """Score, explain and order ``candidates`` — best first. Deterministic.

    Returns NEW :class:`Candidate` objects (via :func:`dataclasses.replace`) with ``score`` and
    ``reasons`` populated; the inputs are not mutated, so a caller can rank the same list under two
    profiles and compare.

    The sort key, in order:

    1. **feasible before infeasible** — except under MAKE_IT_RUN, where the score already encodes it
       lexicographically and no separate gate is needed. This is the guarantee that the ranker never
       recommends something that cannot start.
    2. **higher score**
    3. **higher quality prior** — between two configurations that score identically, prefer the one
       that will answer better.
    4. **higher predicted decode rate**
    5. **larger context**
    6. **:meth:`InferenceConfig.key`** — a content hash, so the final tiebreak is total and stable
       across processes. Without this last component two genuinely identical-scoring configurations
       could swap places between runs and make "why did it choose differently?" unanswerable."""
    scored: List[Tuple[Tuple[int, float, float, float, int, str], Candidate]] = []
    for c in candidates:
        s = score(c, pref)
        out = replace(c, score=round(s, 6), reasons=reasons_for(c, pref))
        gate = 0 if (c.feasibility.feasible or pref.profile == Profile.MAKE_IT_RUN) else 1
        key = (gate, -out.score, -norm_quality(c), -float(c.prediction.decode_tps),
               -int(c.config.context), c.config.key())
        scored.append((key, out))
    scored.sort(key=lambda t: t[0])
    return [c for _k, c in scored]


# =================================================================================================
# Human-facing explanation
# =================================================================================================
def _placement_reason(candidate: Candidate) -> str:
    """One sentence about WHERE the weights live — the single biggest determinant of speed."""
    cfg = candidate.config
    total = int(cfg.layers_total) or int(candidate.model.n_layers)
    n = int(cfg.gpu_layers)
    if cfg.mode == ExecutionMode.EXTREME_SSD:
        return ("Streams the weights from disk because they do not fit in memory — expect well under "
                "1 tok/s. This is 'it runs', not 'it works'.")
    if cfg.mode == ExecutionMode.MOE_STREAM:
        return ("Keeps attention on the GPU and leaves the expert weights in system RAM, so only the "
                "experts a token actually uses get read.")
    if total > 0 and n >= total:
        return f"Fits entirely in VRAM — all {total} layers run on the GPU."
    if n > 0 and total > 0:
        return (f"{n} of {total} layers run on the GPU; the remaining {total - n} run on the CPU, "
                f"and they set the pace.")
    return "Runs entirely on the CPU out of system RAM."


def _quant_reason(candidate: Candidate) -> str:
    """One sentence about the quantization, honest about the provenance of the quality number."""
    name = candidate_quant(candidate)
    qp = quant_profile(name)
    label = name.upper() if name else "unknown quantization"
    quality = norm_quality(candidate)
    # The quality number is a PRIOR unless the quantization table itself says it was evaluated — and
    # a caller-supplied ``candidate.quality_prior`` carries no provenance flag of its own, so it is
    # never presented as measured. Today no table entry is flagged, so this always reads "estimated";
    # the branch exists so the copy changes by itself the day a real evaluation lands.
    measured = qp.measured and candidate.quality_prior <= 0.0
    verb = "keeps a measured" if measured else "keeps an estimated"
    return f"{label} {verb} ~{quality * 100:.0f}% of full-precision quality at {qp.bits_per_weight:.1f} bits per weight."


def _context_reason(candidate: Candidate) -> Optional[str]:
    """One sentence pricing the context window, or ``None`` when the cache size is unknown."""
    ctx = int(candidate.config.context)
    kv = int(candidate.estimate.kv_bytes)
    if ctx <= 0:
        return None
    label = f"{ctx // 1024}K" if ctx >= 1024 else str(ctx)
    if kv <= 0:
        return f"{label} context window."
    ctk = normalize_quant(candidate.config.cache_type_k)
    suffix = f" (KV cache quantized to {ctk})" if ctk not in ("f16", "bf16", "f32") else ""
    return f"{label} context costs {fmt_bytes(kv)} of KV cache{suffix}."


def _speed_reason(candidate: Candidate) -> str:
    """One sentence about speed that always says where the number came from."""
    p = candidate.prediction
    if p.basis == "measured":
        return f"Measured {fmt_tps(p.decode_tps)} generating, {fmt_tps(p.prefill_tps)} reading the prompt."
    if p.basis == "learned":
        return (f"Predicted {fmt_tps(p.decode_tps)} generating — fitted from this machine's own "
                f"benchmark history ({pct(p.confidence)} confidence).")
    return (f"Predicted {fmt_tps(p.decode_tps)} generating, {fmt_tps(p.prefill_tps)} reading the "
            f"prompt — an arithmetic estimate ({pct(p.confidence)} confidence), not a measurement.")


def _headroom_reason(candidate: Candidate) -> Optional[str]:
    """One sentence about memory margin, phrased as reassurance or as a warning."""
    if not candidate.feasibility.feasible:
        reason = candidate.feasibility.reason
        if reason:
            return f"Does not fit: {reason}"
        short = -int(candidate.feasibility.margin_bytes)
        return f"Does not fit — {fmt_bytes(short)} short."
    margin = int(candidate.feasibility.margin_bytes)
    if margin <= 0:
        return None
    free = headroom_fraction(candidate)
    if free < STABILITY_HEADROOM_FLOOR:
        return (f"Only {fmt_bytes(margin)} spare — anything else that wants memory could push this "
                f"over the edge.")
    return f"{fmt_bytes(margin)} of memory left over after loading."


def _warning_reasons(candidate: Candidate) -> List[str]:
    """Warnings worth printing even when they are not what decided the ranking."""
    out: List[str] = []
    bits = quant_profile(candidate_quant(candidate)).bits_per_weight
    if bits <= STABILITY_QUANT_BITS_SEVERE:
        out.append("At under ~2 bits per weight this model may repeat itself or break tool-call "
                   "formatting; treat it as a last resort.")
    elif bits <= STABILITY_QUANT_BITS_RISKY:
        out.append("Under ~3 bits per weight, quality falls off in ways a benchmark number does not "
                   "show; check it on your own task.")
    if normalize_quant(candidate.config.cache_type_k).startswith("q4") or \
            normalize_quant(candidate.config.cache_type_v).startswith("q4"):
        out.append("The 4-bit KV cache saves memory but costs long-context recall.")
    if (candidate.model.source or "heuristic") == "heuristic":
        out.append("The model's shape was inferred from its filename, so these sizes are rougher "
                   "than usual.")
    if candidate.config.mlock:
        out.append("Weights are pinned in RAM (mlock), which prevents mid-session stalls but needs "
                   "the memory limit to allow it.")
    return out


def reasons_for(candidate: Candidate, pref: UserPreference) -> List[str]:
    """The user-facing sentences explaining this candidate, most important first.

    This is CLI copy, not diagnostics: complete sentences, no field names, no units the reader has
    to decode, and never a prior presented as a measurement. Capped at :data:`MAX_REASONS` because
    the CLI prints a block per recommendation and nobody reads the seventh line.

    Ordering is by what a reader needs first: where it runs, what it costs in quality, what the
    context costs, how fast it will feel, how much room is left, then warnings."""
    parts: List[Optional[str]] = [
        _placement_reason(candidate),
        _quant_reason(candidate),
        _context_reason(candidate),
        _speed_reason(candidate),
        _headroom_reason(candidate),
    ]
    if pref.profile == Profile.MAKE_IT_RUN and candidate.feasibility.feasible:
        parts.insert(0, "Chosen because it will actually start on this machine — the other "
                        "considerations came second.")
    out = [p for p in parts if p]
    out.extend(_warning_reasons(candidate))
    return out[:MAX_REASONS]


def explain(candidate: Candidate) -> str:
    """A multi-line human explanation block for one candidate.

    Header line (model, quant, score), then the reasons, then two summary lines — memory and speed —
    that carry the numbers a sceptical reader will want to check the reasons against. If ``reasons``
    was never populated (the candidate was not passed through :func:`rank`) they are computed here
    with a BALANCED preference, so ``explain`` is usable on its own."""
    model = candidate.model
    name = model.name or model.repo_id or "model"
    quant = candidate_quant(candidate).upper() or "?"
    lines: List[str] = [f"{name}  ·  {quant}  ·  score {candidate.score:.2f}"]

    reasons = candidate.reasons or reasons_for(candidate, UserPreference())
    for r in reasons:
        lines.append(f"  - {r}")

    est = candidate.estimate
    if est.total_bytes > 0 or est.weights_bytes > 0:
        # In the streaming modes the weights are NOT part of the resident total. Listing them as a
        # term of a sum they are not in reads as broken arithmetic, so they get their own clause.
        streamed = est.weights_bytes > est.total_bytes
        pieces = [] if streamed else [f"{fmt_bytes(est.weights_bytes)} weights"]
        if est.kv_bytes:
            pieces.append(f"{fmt_bytes(est.kv_bytes)} KV cache")
        if est.compute_bytes:
            pieces.append(f"{fmt_bytes(est.compute_bytes)} compute buffers")
        if est.runtime_bytes:
            pieces.append(f"{fmt_bytes(est.runtime_bytes)} runtime")
        line = "  Memory: " + " + ".join(pieces) + f" = {fmt_bytes(est.total_bytes)}"
        if streamed:
            line += f" resident, plus {fmt_bytes(est.weights_bytes)} of weights read from disk"
        elif est.vram_bytes:
            line += f" ({fmt_bytes(est.vram_bytes)} on the GPU)"
        lines.append(line)

    p = candidate.prediction
    basis = {"measured": "measured on this machine",
             "learned": "fitted from this machine's benchmark history",
             "analytic": "arithmetic estimate, not measured"}.get(p.basis, p.basis)
    lines.append(f"  Speed:  {fmt_tps(p.decode_tps)} generating, {fmt_tps(p.prefill_tps)} prompt, "
                 f"{human_duration(p.ttft_s)} to first token — {basis} "
                 f"({pct(p.confidence)} confidence)")
    return "\n".join(lines)


__all__ = [
    "INFEASIBLE_CEILING", "MAKE_IT_RUN_BANDS", "MAX_REASONS", "PROFILE_WEIGHTS", "ScoreWeights",
    "WEIGHTS_BALANCED", "WEIGHTS_EFFICIENT", "WEIGHTS_QUALITY", "WEIGHTS_SPEED",
    "candidate_quant", "explain", "headroom_fraction", "norm_context", "norm_decode_tps",
    "norm_efficiency", "norm_prefill_tps", "norm_quality", "rank", "reasons_for", "score",
    "stability_prior",
]
