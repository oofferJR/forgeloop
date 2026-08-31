"""Fleet candidate generation — a small PRINCIPLED search where a blind one would be enormous.

The question this module answers is "which configurations of this model are worth thinking about on
this machine?", and the only honest way to answer it is to enumerate a set that (a) contains the
configuration a perfect oracle would pick, (b) is small enough that the benchmark stage can measure
a meaningful fraction of it in the user's lifetime, and (c) is produced by rules a human can read
and disagree with. Everything below is in service of those three properties.

**The naive cross product, counted.** llama.cpp's tuning surface for one model is roughly:

    quants available in a repo      ~8   (f16, q8_0, q6_K, q5_K_M, q4_K_M, q4_K_S, q3_K_M, iq3_xxs)
  x context rungs                    6   (4K, 8K, 16K, 32K, 64K, 128K)
  x gpu_layers points                5   (0, half, three-quarters, max-that-fits, all)
  x KV cache types                   3   (f16, q8_0, q4_0)
  x batch/ubatch pairs               2   (2048/512, 512/128)
  x thread counts                    2   (physical, physical-1)
  x flash_attn                       2   (off, on)
  x mmap/mlock                       2   (mmap only, mmap+mlock)
  ------------------------------------------------------------------------------
  = 8 x 6 x 5 x 3 x 2 x 2 x 2 x 2  = 11,520 configurations

At the ~20 s a single honest load-and-generate benchmark costs, measuring that product is 64 hours.
:func:`generate` emits **at most 64** (:data:`MAX_CANDIDATES`), and each cut is a rule, not a
truncation:

1. **flash_attn is not a search axis** (x2 -> x1). Where the backend implements it, flash attention
   is a strict improvement — less KV traffic, less attention scratch, same numerics class. Where the
   backend does not, the server refuses the flag and fails to start. There is nothing to explore:
   it is on iff :meth:`RuntimeProfile.supports` says the build has it and we are actually offloading.
   An empty ``features`` set means "we could not tell", and per the contract in ``types.py`` that
   means we do NOT pass the flag.
2. **mmap is not a search axis** (x2 -> x1 base). mmap-on is how the loader is meant to work and is
   the mechanism EXTREME_SSD depends on. ``mlock`` is emitted as a *variant* (one extra config)
   only where it is meaningful and safe — CPU-resident weights that fit in the RAM budget with
   :data:`MLOCK_MARGIN_FRACTION` to spare — because pinning pages prevents the mid-session eviction
   stalls that make a good config look bad, but fails outright under a low ``RLIMIT_MEMLOCK`` and
   can wedge a machine when it is wrong.
3. **Hybrid split points vanish when full offload fits** (x5 -> x1). If every layer fits in VRAM,
   any partial split is *dominated*: identical weights, identical output, plus a slow CPU leg the
   full-offload config does not pay. Dominated points are not candidates.
4. **Thread count collapses under FULL_GPU** (x2 -> x1). With every layer resident on the device the
   CPU only tokenizes and samples; searching thread counts there spends benchmark minutes to
   measure noise.
5. **Quantized KV is gated on the runtime declaring ``kv_quant``**, and ``q4_0`` KV is emitted only
   under :attr:`Profile.MAKE_IT_RUN` — 4.5-bit keys and values measurably degrade long-context
   recall, which is precisely the thing a user asked for when they asked for long context. It is a
   fit-or-die tool, not a tuning knob.
6. **Context is three rungs, not six.** The ladder is 4K/8K/16K/32K/64K/128K capped at
   ``model.context_native``, but we emit only the rung implied by the use-case mix and its two
   neighbours (see :func:`_context_points`). A user who asked for 32K does not want a 4K server, and
   a 128K KV cache on a model nobody will prompt past 8K is memory set on fire.
7. **Infeasible points are dropped here, not ranked later.** A configuration whose screened
   footprint exceeds the machine's pools cannot start; emitting it would spend a candidate slot and
   force every later stage to re-check the same arithmetic.

**The cap is safe, and here is why.** Candidates are ordered by a lexicographic *preference rank*:

    (quant, fits-entirely-on-the-GPU, context, offload point, KV type, batch, threads, variant)

rank 0 on each axis being the value this :class:`Profile` prefers. Truncating that order therefore
discards the least-preferred corner of the space, never the favourite.

The second component earns its position ahead of context. Full offload is not one more point on the
offload axis, it is a different REGIME: crossing from 63 layers to 64 removes the CPU leg entirely
and can multiply decode by ten, while dropping 32K context to 16K costs a bounded amount of working
memory. Ordering context first (as an earlier revision did) meant the longest-context rung claimed
every early slot, so a quant whose full-offload configuration only exists at a shorter context had
that configuration cut — the cap silently discarding the best plan for that quant, which is exactly
what the ordering is supposed to make impossible.

On top of that, before the list is filled we reserve up to :data:`SPINE_MAX` slots for a **spine**:
the single best configuration of *each* available quant. Without the spine, a repo with ten quants
and a deep context ladder could spend all 64 slots inside the first two quants and never emit the
q3_K_M that is the only thing that fits on a 6 GB card.

**What is measured and what is a prior.** Weight sizes come from :class:`ModelFile.size_bytes` —
real bytes from the repo listing — whenever they are available; only when they are not do we fall
back to ``params_total * bits_per_weight / 8``. Bits-per-weight in :data:`QUANT_PRIORS` is
arithmetic (a block layout's cost, e.g. q4_0 = (32x4 + 16)/32 = 4.5 bits). ``quality_prior`` in the
same table is exactly what its name says — a BELIEF about retained quality, ``measured=False``,
never presented as an evaluation. The footprint numbers from :func:`screen_footprint` are a COARSE
SCREEN whose only job is to prune this search; the authoritative estimate belongs to the memory
stage and lands in :attr:`Candidate.estimate`.

**Limitations, stated plainly.** ``max_gpu_layers`` divides weight bytes evenly across layers, so it
mis-sizes the embedding/output tensors (which on a large-vocabulary model can be a few hundred MB
sitting in one place, not spread). It knows nothing about fragmentation, about another process
taking VRAM between the screen and the launch, or about the runtime's own per-backend scratch. That
is why the offload ladder includes points *below* the computed maximum, why the budgets carry
headroom fractions, and why the autotuner (:func:`expand_around`) exists at all: the arithmetic gets
us into the right neighbourhood, and reality picks the winner.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

from forgeloop.fleet import placement as _placement
from forgeloop.fleet import promptcache as _promptcache
from forgeloop.fleet import quant as _quant_registry
from forgeloop.fleet import residency as _residency
from forgeloop.fleet.memory import KV_TYPE_BITS as _KV_TYPE_BITS
from forgeloop.fleet.quant import strip_shard_suffix as _strip_shard_suffix
from forgeloop.fleet.types import (
    ExecutionMode,
    FleetError,
    HardwareProfile,
    InferenceConfig,
    MemoryEstimate,
    ModelFile,
    ModelProfile,
    Profile,
    QuantProfile,
    RuntimeProfile,
    UserPreference,
)
from forgeloop.fleet.util import GIB, MIB, clamp, fmt_bytes

# =================================================================================================
# Quantization table
#
# ``bits_per_weight`` is ARITHMETIC: it is what the format's block layout costs, e.g. q4_0 stores 32
# weights as 32 nibbles plus one fp16 scale = (32*4 + 16)/32 = 4.5 bits/weight, and q8_0 as
# (32*8 + 16)/32 = 8.5. The k-quant figures are the published effective rates for the mixed layouts
# those formats use (they spend more bits on attention and output tensors than on the feed-forward
# ones, so the effective rate is not a clean fraction).
#
# ``quality_prior`` is a PRIOR — a belief about retained quality relative to the fp16 original. The
# CURVE matters more than any single value, and it is deliberately CONVEX: nearly flat above ~5 bits
# (where the widely-reproduced perplexity deltas are in the third decimal place), bending at 4, and
# falling steeply below 3 (where the same measurements show damage an order of magnitude larger and
# where degenerate output starts to appear). A linearly-spaced table would say a 3-bit quant is only
# slightly worse than a 4-bit one, and a ranker fed that would happily trade the community's default
# format away for a couple of tokens per second. Every entry carries ``measured=False``. Nothing in
# ForgeLoop may print these as an evaluation result, and the ranker's user-facing sentences say
# "estimated" out loud. If a real evaluation of a specific model+quant ever lands, it belongs in a
# per-model catalog entry with ``measured=True``, not here.
# =================================================================================================
_QUANT_QUALITY_PRIORS: Dict[str, float] = {
    # name        quality prior (bits/weight and family come from forgeloop.fleet.quant)
    "f32":         1.000,
    "f16":         1.000,
    "bf16":        1.000,
    "q8_0":        0.995,
    "q6_k":        0.990,
    "q5_1":        0.970,
    "q5_k_m":      0.980,
    "q5_k_s":      0.975,
    "q5_0":        0.965,
    "q4_1":        0.935,
    "q4_k_m":      0.955,
    "q4_k_s":      0.940,
    "q4_0":        0.920,
    "iq4_nl":      0.945,
    "q3_k_l":      0.900,
    "iq4_xs":      0.935,
    "q3_k_m":      0.860,
    "iq3_m":       0.870,
    "q3_k_s":      0.810,
    "q2_k":        0.700,
    "iq3_xxs":     0.800,
    "iq2_m":       0.640,
    "iq2_xxs":     0.520,
    "iq1_m":       0.380,
    "iq1_s":       0.300,
}

#: Quantization names we recognize, as :class:`QuantProfile` records. Built once; treat as read-only.
#:
#: ``bits_per_weight`` and ``family`` are taken from :mod:`forgeloop.fleet.quant`, which is the one
#: owner of what a format costs per weight; only the quality prior is this module's own. A local copy
#: of the sizes had already drifted (Q5_K_M at 5.68 against the registry's 5.67, Q6_K at 6.56 against
#: 6.5625) — harmless magnitudes, but two tables that disagree at all will eventually disagree by a
#: lot, and the planner sizes memory with one while the hub sorts downloads with the other.
QUANT_PRIORS: Dict[str, QuantProfile] = {
    name: replace(
        _quant_registry.get(name), name=name, quality_prior=prior, measured=False,
        notes="bits/weight is the format's effective file cost (forgeloop.fleet.quant); "
              "quality is a ForgeLoop prior, not an evaluation",
    )
    for name, prior in _QUANT_QUALITY_PRIORS.items()
}

# Matches a quantization token inside a GGUF filename: q4_K_M, IQ3_XXS, Q8_0, f16, bf16 ...
_QUANT_IN_NAME = re.compile(r"(?:^|[-._])((?:i?q\d(?:_[a-z0-9]+)*)|f32|f16|bf16|fp16)(?=[-._]|$)", re.I)
# The shard suffix produced by gguf-split is NOT spelled here; forgeloop.fleet.quant owns it.

# =================================================================================================
# Search-space constants. Every one of these is a documented choice, not a magic number.
# =================================================================================================

#: Hard cap on emitted candidates. 64 x ~20 s of honest benchmarking is already ~20 minutes if a
#: caller measured all of them; in practice the ranker forwards a handful. The cap exists so the
#: search cannot blow up on a repo that publishes twenty quants.
MAX_CANDIDATES: int = 64

#: Slots reserved for the per-quant spine (see the module docstring). A quarter of the budget: large
#: enough that every quant a real repo publishes gets a seat, small enough that the remaining 48
#: slots can still explore context/offload around the preferred quant.
SPINE_MAX: int = 16

#: The context ladder. Powers of two because KV cache cost is linear in context and a user thinks in
#: doublings; 4K is the floor at which a coding agent can still see a file, 128K the ceiling beyond
#: which local KV cost dwarfs the weights.
CONTEXT_LADDER: Tuple[int, ...] = (4096, 8192, 16384, 32768, 65536, 131072)

#: Context we assume when the model's native window is unknown. Deliberately the bottom rung: asking
#: for 32K on a model that natively does 4K is a launch failure, and an unknown must not become an
#: optimistic guess.
CONTEXT_FALLBACK: int = 4096

#: Per use-case context prior (tokens). A coding agent pastes files and diffs; a tool-calling loop
#: accumulates observations; a chat turn rarely needs more than a few thousand. Priors, not
#: measurements — they only decide which rung of the ladder we centre the search on.
USE_CASE_CONTEXT_PRIOR: Dict[str, int] = {
    "code": 32768,
    "tools": 16384,
    "reasoning": 16384,
    "chat": 8192,
    "general": 8192,
}

#: (batch, ubatch) pairs. llama.cpp's ``--batch-size`` is the logical prompt batch and
#: ``--ubatch-size`` the physical microbatch actually handed to the kernels; ubatch <= batch always.
#: 2048/512 is the upstream default and maximizes prefill throughput; 512/128 is the low-memory pair
#: (compute scratch and the logits buffer both scale with ubatch) that rescues a config which is a
#: few hundred MB short.
BATCH_PAIRS: Tuple[Tuple[int, int], ...] = ((2048, 512), (512, 128))

#: KV element sizes in BYTES per element, DERIVED from :data:`forgeloop.fleet.memory.KV_TYPE_BITS`
#: rather than written out again.
#:
#: This used to be a hand-copied second table, and a hand-copied table is a table that will
#: eventually disagree: the screen here and the estimator in ``memory`` would then size the same
#: cache differently, and the one that is wrong is whichever one you did not read. ``memory`` owns
#: the bit widths (including the block-scale overhead that makes q8_0 8.5 bits and not 8); this is
#: the same numbers divided by 8. Deriving it also picks up ``iq4_nl``, which the copy had missed
#: and which therefore used to fall back to the f16 default.
KV_ELEMENT_BYTES: Dict[str, float] = {
    name: bits / 8.0 for name, bits in _KV_TYPE_BITS.items()
}

#: Fraction of a GPU's pool we are willing to ask for. The remaining 8% absorbs allocator
#: fragmentation, the display compositor growing its surface, and the fact that
#: ``vram_available_bytes`` is a snapshot taken before we launch anything.
VRAM_USABLE_FRACTION: float = 0.92

#: Fraction of system RAM we are willing to ask for. Lower than the VRAM fraction because the OS,
#: the user's editor and ForgeLoop itself all live in this pool, and swapping a weight file is
#: indistinguishable from a hang.
RAM_USABLE_FRACTION: float = 0.85

#: Assumed RAM when detection reported nothing at all. A conservative desktop floor: it lets the
#: generator produce a cautious answer on a locked-down box instead of declaring the machine unable
#: to run anything. Anything sized against this is an assumption and the CLI should say so.
RAM_UNKNOWN_PRIOR_BYTES: int = 8 * GIB

#: On unified-memory machines (Apple Silicon, iGPUs) "VRAM" is a window onto system RAM, so the two
#: pools must never be summed. macOS lets the GPU wire roughly three quarters of physical RAM by
#: default (``iogpu.wired_limit_mb``); we take that as the ceiling for the device-side pool.
UNIFIED_VRAM_FRACTION: float = 0.75

#: Process/driver overhead that is NOT weights or KV: CUDA context, kernel images, allocator slack.
#: A prior in the low hundreds of MB per device; the memory stage refines it.
GPU_RUNTIME_BYTES: int = 600 * MIB
#: The same for a CPU-only process: interpreter, runtime, tokenizer, allocator slack.
CPU_RUNTIME_BYTES: int = 300 * MIB

#: Compute scratch prior: llama.cpp's graph buffers scale with the physical microbatch and the
#: hidden size. ``ubatch * n_embd * 2 bytes`` is one activation tensor; a graph holds on the order of
#: a dozen live at once. Floor of 128 MB covers the small-model case where the formula underflows.
COMPUTE_SCRATCH_TENSORS: int = 12
COMPUTE_SCRATCH_FLOOR_BYTES: int = 128 * MIB

#: Spare RAM (as a fraction of the weights) required before we will offer an ``mlock`` variant.
MLOCK_MARGIN_FRACTION: float = 0.25

#: Bits-per-weight the BALANCED profile treats as the sweet spot. q4_K_M sits at 4.83 and is the
#: format the local-inference community converged on for exactly this trade-off.
BALANCED_SWEET_SPOT_BPW: float = 4.83

#: Quality priors below these floors are pushed to the back of the quant ordering for the throughput
#: profiles. SPEED wants small, but not "the model has stopped being the model" small: 0.85 keeps the
#: 3-bit k-quants in play (a real speed/quality trade a user might want) while pushing q3_K_S, q2_K
#: and the sub-2-bit i-quants to the back. EFFICIENT is stricter because a small footprint that
#: cannot do the job has not saved anything.
SPEED_QUALITY_FLOOR: float = 0.85
EFFICIENT_QUALITY_FLOOR: float = 0.90

#: Offload ladder rungs BELOW the computed maximum, as fractions of it. They exist because
#: ``max_gpu_layers`` is arithmetic over an estimate: if it is 4% optimistic the top rung fails to
#: launch, and without intermediate rungs the fallback is a cliff straight to CPU-only.
OFFLOAD_LADDER_FRACTIONS: Tuple[float, ...] = (0.5, 0.75)


# =================================================================================================
# Quantization helpers
# =================================================================================================
def normalize_quant(name: Optional[str]) -> str:
    """Canonical lowercase quant key (``"Q4_K_M"`` -> ``"q4_k_m"``, ``"IQ3-XXS"`` -> ``"iq3_xxs"``).

    Repos are inconsistent about case and separator, and a table lookup that misses silently would
    turn a known format into a guessed one."""
    if not name:
        return ""
    return re.sub(r"[-\s]+", "_", str(name).strip().lower())


def quant_profile(name: Optional[str]) -> QuantProfile:
    """Look up a :class:`QuantProfile`, inferring a coarse one for names we do not know.

    **The single seam for quantization beliefs in the planner.** ``candidates``, ``predict`` and
    ``rank`` all reach quantization facts through this one function, so repointing it at another
    table (e.g. a catalog entry carrying a real, ``measured=True`` evaluation for a specific model)
    is a one-line change rather than a hunt. The ranker's weights are calibrated against the CURVE in
    :data:`QUANT_PRIORS`, so anything substituted here should be checked against the same sanity
    case the curve was: on a card where both fit entirely, BALANCED must still prefer q4_K_M to
    q3_K_M rather than trading the community's default format for a few tokens per second.

    The fallback parses the leading ``q<digit>``/``iq<digit>`` and assumes ``digit + 0.5`` bits (the
    half bit being the per-block scale every llama.cpp format carries) with a quality prior
    interpolated from the neighbouring known formats. It is explicitly marked in ``notes`` as
    inferred, because a repo that ships a new mixed format we have never seen must degrade to "we
    guessed from the name", not to silence."""
    key = normalize_quant(name)
    known = QUANT_PRIORS.get(key)
    if known is not None:
        return known
    m = re.match(r"^(i?q)(\d)", key)
    if m:
        bits = float(m.group(2)) + 0.5
        # Quality prior anchored on the known ladder: ~0.99 at 6 bits, ~0.96 at 4.8, ~0.80 at 3.35.
        prior = clamp(0.30 + 0.115 * bits, 0.30, 0.995)
        return QuantProfile(name=key or "unknown", bits_per_weight=bits, quality_prior=prior,
                            family="i" if key.startswith("i") else "k", measured=False,
                            notes="unknown quantization; bits and quality INFERRED from the name")
    # Nothing parseable: assume the pessimistic-but-common 4-bit class and say so.
    return QuantProfile(name=key or "unknown", bits_per_weight=4.5, quality_prior=0.90,
                        family="k", measured=False,
                        notes="unrecognized quantization; assumed 4-bit class (a guess)")


def _quant_from_filename(filename: str) -> str:
    """Extract the quant token from a GGUF filename, or ``""``.

    The shard suffix is stripped first so ``...-Q4_K_M-00001-of-00003.gguf`` does not end at the
    shard numbers, and the LAST match wins because model names themselves contain digits and dashes
    (``Qwen2.5-7B-Instruct-Q4_K_M``).

    Stripping goes through :func:`forgeloop.fleet.quant.strip_shard_suffix`, the one owner of the
    shard marker. A private pattern here only matched 4-6 zero-padded digits, so a hand-rolled
    ``-1-of-3`` set kept its suffix and the quant token had to be found around it.

    Deliberately NOT :func:`forgeloop.fleet.quant.parse_quant`: that returns only names in the
    registry, and this must also surface an UNKNOWN token so :func:`quant_profile` can say "we
    guessed from the name" instead of silently pretending the file is a 4-bit class."""
    stem = _strip_shard_suffix(str(filename or ""))
    stem = re.sub(r"\.gguf$", "", stem, flags=re.I)
    found = _QUANT_IN_NAME.findall(stem)
    return normalize_quant(found[-1]) if found else ""


def available_quants(model_files: Sequence[ModelFile]) -> List[str]:
    """Distinct quantizations present in ``model_files``, ordered LARGEST bits-per-weight first.

    Uses :attr:`ModelFile.quant` when the resolver set it and falls back to parsing the filename.
    Ordering is by (bits desc, name) so the result is deterministic even when two formats claim the
    same rate; the profile-specific preference ordering happens later in :func:`_quant_order`."""
    seen: Dict[str, None] = {}
    for f in model_files or ():
        q = normalize_quant(f.quant) or _quant_from_filename(f.filename)
        if q:
            seen.setdefault(q, None)
    return sorted(seen, key=lambda q: (-quant_profile(q).bits_per_weight, q))


def weights_bytes_for_quant(model_files: Sequence[ModelFile], model: ModelProfile, quant: str) -> Tuple[int, bool]:
    """Bytes of weights for one quant, and whether that number is REAL.

    Returns ``(bytes, from_listing)``. ``from_listing=True`` means the number is the sum of actual
    file sizes reported by the repo (shards included) — a fact. ``False`` means we computed
    ``params_total * bits_per_weight / 8``, which ignores metadata, the token embedding's separate
    (often higher) precision, and any padding, and is therefore an estimate that downstream code
    must not present as a file size."""
    key = normalize_quant(quant)
    total = 0
    for f in model_files or ():
        fq = normalize_quant(f.quant) or _quant_from_filename(f.filename)
        if fq == key and int(f.size_bytes) > 0:
            total += int(f.size_bytes)
    if total > 0:
        return total, True
    if int(model.weights_bytes) > 0 and normalize_quant(model.quant) == key:
        return int(model.weights_bytes), True
    params = int(model.params_total)
    if params <= 0:
        return 0, False
    return int(params * quant_profile(key).bits_per_weight / 8.0), False


# =================================================================================================
# Machine budgets
# =================================================================================================
def ram_budget_bytes(hardware: HardwareProfile) -> int:
    """Bytes of system RAM the fleet is willing to consume.

    Prefers the *available* figure (what is free now) over the total, because a machine with 64 GB
    of which 50 GB is a database's page cache cannot host a 40 GB model no matter what the sticker
    says. When RAM is entirely undetected we fall back to :data:`RAM_UNKNOWN_PRIOR_BYTES` rather
    than returning zero — a zero would declare every configuration infeasible on a box where
    detection was merely blocked, which is worse than a cautious assumption clearly labelled as one."""
    total = int(hardware.memory.total_bytes)
    avail = int(hardware.memory.available_bytes)
    pool = avail if avail > 0 else total
    if pool <= 0:
        pool = RAM_UNKNOWN_PRIOR_BYTES
    return int(pool * RAM_USABLE_FRACTION)


def vram_budget_bytes(hardware: HardwareProfile) -> int:
    """Bytes of device memory the fleet is willing to consume across all GPUs.

    Discrete GPUs contribute ``available or total`` scaled by :data:`VRAM_USABLE_FRACTION`. Unified
    memory devices contribute a *window onto RAM* (:data:`UNIFIED_VRAM_FRACTION` of the RAM budget)
    and are capped by their reported VRAM figure when there is one — summing a unified device's
    "VRAM" with system RAM would double-count the same physical DIMMs and produce a machine twice as
    capable as the one on the desk."""
    total = 0
    unified_seen = False
    for g in hardware.gpus:
        pool = int(g.vram_available_bytes) or int(g.vram_total_bytes)
        if g.unified_memory:
            unified_seen = True
            window = int(ram_budget_bytes(hardware) * UNIFIED_VRAM_FRACTION)
            total += min(window, pool) if pool > 0 else window
        else:
            total += int(pool * VRAM_USABLE_FRACTION)
    if unified_seen:
        # Never promise more device memory than the shared pool actually holds.
        total = min(total, ram_budget_bytes(hardware))
    return max(0, total)


def solver_vram_budget_bytes(hardware: HardwareProfile) -> int:
    """Device memory a SOLVER may fill: the tighter of this module's budget and the gate's.

    Two VRAM budgets exist in this package and they are different on purpose.
    :func:`vram_budget_bytes` is a GENERATION budget — a fraction of the free snapshot, used to
    decide which configurations are worth enumerating at all.
    :func:`forgeloop.fleet.feasibility.usable_vram_bytes` is the GATE — the free snapshot minus a
    margin sized from the device total, plus a Windows desktop allowance — and it is what every
    candidate is ultimately judged against.

    For an enumerated candidate the difference is harmless: the generator proposes, the gate
    disposes, and a proposal that misses is one of sixty-four. For a SOLVED placement it is not.
    :func:`forgeloop.fleet.placement.solve_cpu_moe` fills whatever budget it is handed to the byte,
    so handing it the looser number guarantees the single configuration it produces overshoots the
    gate — which is exactly what happened: 4.9 GB solved, 4.3 GB enforced, the one plan that runs a
    30B MoE on a 6 GB card refused by 455 MB.

    Taking the minimum is deliberate rather than "just use the gate": a solver must not be allowed
    to exceed EITHER limit, and the two are computed from different quantities, so which one binds
    depends on the machine."""
    from forgeloop.fleet import feasibility as _feasibility

    generation = vram_budget_bytes(hardware)
    gate = _feasibility.usable_vram_bytes(hardware)
    if gate <= 0:
        return generation
    return max(0, min(generation, gate))


def has_gpu(hardware: HardwareProfile) -> bool:
    """True when at least one GPU with a non-CPU backend and some memory was detected."""
    return any(int(g.vram_total_bytes) > 0 or (g.backend or "cpu") != "cpu" for g in hardware.gpus)


def _storage_free_bytes(hardware: HardwareProfile) -> int:
    s = hardware.primary_storage
    return int(s.free_bytes) if s is not None else 0


# =================================================================================================
# Coarse footprint screen
# =================================================================================================
def kv_bytes(model: ModelProfile, context: int, cache_type_k: str, cache_type_v: str) -> int:
    """KV cache bytes for ``context`` tokens: ``layers x context x kv_heads x head_dim x (K + V)``.

    Grouped-query attention is why this uses ``n_kv_heads`` and not ``n_heads``; getting that wrong
    over-sizes a modern 8-head-KV model by 4-8x. Returns 0 when the geometry is unknown
    (``kv_head_dim == 0`` or no layers) — a 0 here means "cannot size the cache", and every caller
    treats it as unknown rather than as free."""
    layers = int(model.n_layers)
    kv_heads = int(model.n_kv_heads) or int(model.n_heads)
    dim = int(model.kv_head_dim)
    ctx = int(context)
    if layers <= 0 or kv_heads <= 0 or dim <= 0 or ctx <= 0:
        return 0
    per_token_per_layer = kv_heads * dim
    k_bytes = per_token_per_layer * ctx * layers * KV_ELEMENT_BYTES.get(normalize_quant(cache_type_k), 2.0)
    v_bytes = per_token_per_layer * ctx * layers * KV_ELEMENT_BYTES.get(normalize_quant(cache_type_v), 2.0)
    return int(k_bytes + v_bytes)


#: Fallback share of the ACTIVE parameters assumed to be non-expert (attention, shared experts,
#: embeddings, norms) when the expert counts are missing and the split cannot be solved exactly. A
#: guess, used only to keep the MoE-offload path from dividing by an unknown.
MOE_NONEXPERT_FALLBACK: float = 0.5


def moe_split(model: ModelProfile) -> Tuple[float, float]:
    """Fractions of TOTAL parameters that are (non-expert, active-expert). Arithmetic, not a guess.

    A mixture-of-experts model's parameters divide into a part every token uses — attention,
    embeddings, norms, shared experts — and the routed experts. The metadata already pins that split
    exactly, because it gives two equations:

        params_active = non_expert + n_expert_used  x per_expert
        params_total  = non_expert + n_expert       x per_expert

    Subtracting gives ``per_expert = (total - active) / (n_expert - n_expert_used)`` and hence
    ``non_expert = active - n_expert_used x per_expert``. For a 671B/37B model with 256 experts of
    which 8 are used, that is ~2.6B per expert and ~16.5B of always-resident parameters — about 2.5%
    of the model. That number is the entire reason expert offload works: the part that must sit on
    the GPU is small enough to fit on a consumer card while the experts stay in host memory.

    Falls back to :data:`MOE_NONEXPERT_FALLBACK` of the active parameters when the expert counts are
    missing (some GGUFs omit them), and returns ``(1.0, 0.0)`` for a dense model, where every weight
    is "non-expert" by definition."""
    total, active = int(model.params_total), int(model.params_active)
    if not model.is_moe or total <= 0 or active <= 0 or active >= total:
        return 1.0, 0.0
    n, u = int(model.n_expert), int(model.n_expert_used)
    if n > u > 0:
        per_expert = (total - active) / float(n - u)
        non_expert = active - u * per_expert
    else:
        non_expert = active * MOE_NONEXPERT_FALLBACK
    non_expert = clamp(non_expert, 0.0, float(active))
    return non_expert / total, (active - non_expert) / total


def compute_bytes(model: ModelProfile, ubatch: int) -> int:
    """Graph/scratch buffer prior, scaling with the physical microbatch and hidden size.

    Coarse by construction (see :data:`COMPUTE_SCRATCH_TENSORS`): the real graph depends on the
    architecture, the backend and whether flash attention folded the attention scratch away. It is
    here so that the difference between a 2048/512 and a 512/128 configuration shows up in the
    screen at all, which is the whole reason the small pair is in the search."""
    n_embd = int(model.n_embd)
    ub = max(1, int(ubatch))
    if n_embd <= 0:
        return COMPUTE_SCRATCH_FLOOR_BYTES
    return max(COMPUTE_SCRATCH_FLOOR_BYTES, ub * n_embd * 2 * COMPUTE_SCRATCH_TENSORS)


def screen_footprint(config: InferenceConfig, model: ModelProfile, weights_bytes: int) -> MemoryEstimate:
    """A COARSE footprint screen — the arithmetic the generator uses to prune, nothing more.

    This is deliberately NOT the memory stage. It exists so candidate generation does not have to
    import (or wait for) the authoritative estimator, and it makes exactly three simplifications
    that the estimator does not have to make:

    * weights are spread evenly over ``n_layers``, so the embedding and output tensors — which on a
      150k-vocabulary model are hundreds of MB living in one place — are smeared across the split;
    * KV for offloaded layers is assumed to live on the device in proportion to the offloaded
      fraction, which is what llama.cpp does but not exactly (the split is per-tensor);
    * runtime overhead is a flat per-process prior.

    Under EXTREME_SSD the weights are charged to ``disk_bytes``: they are not resident, they are
    paged in and out of whatever RAM is left, which is precisely why that mode is slow.

    Under MOE_STREAM the weights are SPLIT by :func:`moe_split`: the always-used tensors go wherever
    the offload fraction says, and the routed experts stay in host RAM regardless. Charging all of a
    671B MoE's weights to VRAM because every layer was "offloaded" would make the one configuration
    that actually works on a 24 GB card look impossible.
    """
    layers_total = int(config.layers_total) or int(model.n_layers)
    gpu_layers = int(clamp(int(config.gpu_layers), 0, max(0, layers_total)))
    frac = (gpu_layers / layers_total) if layers_total > 0 else 0.0
    kv = kv_bytes(model, config.context, config.cache_type_k, config.cache_type_v)
    comp = compute_bytes(model, config.ubatch)
    on_gpu = gpu_layers > 0
    runtime = GPU_RUNTIME_BYTES if on_gpu else CPU_RUNTIME_BYTES
    w = max(0, int(weights_bytes))

    if config.mode == ExecutionMode.EXTREME_SSD:
        # Streamed from disk: only the KV cache, the scratch and the process are truly resident.
        vram = int(frac * kv) + (comp if on_gpu else 0) + (runtime if on_gpu else 0)
        ram = int((1.0 - frac) * kv) + (0 if on_gpu else comp) + (0 if on_gpu else runtime)
        disk = w
    elif config.mode == ExecutionMode.MOE_STREAM:
        non_expert_frac, active_expert_frac = moe_split(model)
        resident = w * non_expert_frac
        experts = w - resident
        vram = int(frac * (resident + kv)) + (comp + runtime if on_gpu else 0)
        ram = int((1.0 - frac) * (resident + kv)) + int(experts) + (0 if on_gpu else comp + runtime)
        disk = w
    else:
        vram = int(frac * (w + kv)) + (comp + runtime if on_gpu else 0)
        ram = int((1.0 - frac) * (w + kv)) + (0 if on_gpu else comp + runtime)
        disk = w  # the file still has to exist on disk, mmap'd or not
    total = vram + ram
    return MemoryEstimate(
        weights_bytes=w, kv_bytes=kv, compute_bytes=comp, runtime_bytes=runtime,
        total_bytes=total, vram_bytes=vram, ram_bytes=ram, disk_bytes=disk,
        breakdown={"weights": w, "kv_cache": kv, "compute": comp, "runtime": runtime},
    )


def _fits(estimate: MemoryEstimate, hardware: HardwareProfile, pref: UserPreference,
          mode: ExecutionMode) -> bool:
    """Does this screened footprint fit in the machine's pools?

    EXTREME_SSD additionally requires the user to have opted in (``allow_extreme``), the weights to
    exist on a drive with room for them, and that drive not to be a spinning disk — mmap streaming
    is merely painful on NVMe and genuinely unusable on an HDD, where a single token would wait on
    a seek storm."""
    if estimate.vram_bytes > vram_budget_bytes(hardware):
        return False
    if estimate.ram_bytes > ram_budget_bytes(hardware):
        return False
    if mode == ExecutionMode.EXTREME_SSD:
        if not pref.allow_extreme:
            return False
        free = _storage_free_bytes(hardware)
        if free > 0 and estimate.disk_bytes > free:
            return False
        s = hardware.primary_storage
        if s is not None and (s.kind or "unknown").lower() == "hdd":
            return False
    if pref.max_disk_bytes is not None and estimate.disk_bytes > int(pref.max_disk_bytes):
        return False
    return True


def max_gpu_layers(model: ModelProfile, weights_bytes: int, context: int, cache_type_k: str,
                   cache_type_v: str, ubatch: int, hardware: HardwareProfile) -> int:
    """The largest number of layers whose weights AND their share of the KV cache fit in VRAM.

    Solves ``n * (weight_per_layer + kv_per_layer) + scratch + runtime <= vram_budget`` for integer
    ``n``. Both terms scale with ``n`` because llama.cpp keeps a layer's KV on the device that owns
    the layer — sizing the weights only is the classic way to produce a config that loads 95% of the
    way and then dies on the cache allocation.

    Returns 0 when there is no GPU, no budget, or the geometry is unknown."""
    layers_total = int(model.n_layers)
    if layers_total <= 0 or not has_gpu(hardware):
        return 0
    budget = vram_budget_bytes(hardware) - compute_bytes(model, ubatch) - GPU_RUNTIME_BYTES
    if budget <= 0:
        return 0
    per_layer_w = max(1.0, float(weights_bytes) / layers_total)
    kv_total = kv_bytes(model, context, cache_type_k, cache_type_v)
    per_layer_kv = float(kv_total) / layers_total if kv_total > 0 else 0.0
    n = int(budget // (per_layer_w + per_layer_kv))
    return int(clamp(n, 0, layers_total))


# =================================================================================================
# Axis construction
# =================================================================================================
def _context_points(model: ModelProfile, pref: UserPreference) -> List[int]:
    """The context rungs worth searching, most-preferred first.

    An explicit ``pref.context_target`` is an instruction, not a hint: we emit exactly it (clamped
    to the model's native window, because asking a 4K model for 32K is a launch failure, not a
    trade-off). Under MAKE_IT_RUN we additionally emit the rungs below it, since a smaller cache is
    the cheapest thing to give up when the alternative is not running at all.

    Otherwise the use-case mix picks a centre rung — averaged in LOG space, because contexts are
    perceived in doublings and a 50/50 mix of 4K and 64K wants 16K, not 34K — and we emit that rung
    plus its two neighbours. Three rungs, not six: see the module docstring."""
    native = int(model.context_native)
    rungs = [c for c in CONTEXT_LADDER if native <= 0 or c <= native]
    if not rungs:
        rungs = [native] if native > 0 else [CONTEXT_FALLBACK]
    if native <= 0:
        # Unknown native window: do not gamble. One rung, the floor.
        rungs = [min(CONTEXT_FALLBACK, rungs[0])] if rungs else [CONTEXT_FALLBACK]

    if pref.context_target:
        want = int(pref.context_target)
        if native > 0:
            want = min(want, native)
        want = max(512, want)
        if pref.profile == Profile.MAKE_IT_RUN:
            below = [c for c in rungs if c < want]
            return [want] + sorted(below, reverse=True)
        return [want]

    weights = pref.normalized_use_cases()
    log_target = 0.0
    for label, w in weights.items():
        ctx = USE_CASE_CONTEXT_PRIOR.get(str(label).lower(), USE_CASE_CONTEXT_PRIOR["general"])
        log_target += w * math.log2(float(ctx))
    target = 2.0 ** log_target
    centre = min(rungs, key=lambda c: (abs(math.log2(c) - math.log2(target)), -c))
    idx = rungs.index(centre)
    picks = [rungs[idx]]
    for j in (idx + 1, idx - 1):  # bigger neighbour first: more context is the more useful surprise
        if 0 <= j < len(rungs):
            picks.append(rungs[j])
    return picks


def _kv_points(runtime: RuntimeProfile, pref: UserPreference, flash_attn: bool) -> List[Tuple[str, str]]:
    """(cache_type_k, cache_type_v) pairs worth searching, most-preferred first.

    f16 always. q8_0 only when the runtime declares ``kv_quant`` — and note the asymmetry: in
    llama.cpp a quantized **V** cache requires flash attention, while a quantized K cache does not.
    So without FA we emit ``(q8_0, f16)``, which is the half of the saving that is actually legal,
    instead of a pair the server would reject. q4_0 is MAKE_IT_RUN only (module docstring, rule 5)."""
    pairs: List[Tuple[str, str]] = [("f16", "f16")]
    if runtime.supports("kv_quant"):
        pairs.append(("q8_0", "q8_0") if flash_attn else ("q8_0", "f16"))
        if pref.profile == Profile.MAKE_IT_RUN:
            pairs.append(("q4_0", "q4_0") if flash_attn else ("q4_0", "f16"))
    return pairs


def _thread_points(hardware: HardwareProfile, full_gpu: bool) -> List[int]:
    """Thread counts worth searching, most-preferred first.

    Physical cores, not logical: llama.cpp's per-thread work is a dense FMA loop that saturates a
    core's vector units, so a second SMT thread on the same core adds scheduling overhead and cache
    pressure for no additional arithmetic. That is why we never propose ``logical_cores``.

    On a machine WITH a GPU we also propose ``physical - 1``. The reason is specific: the thread that
    submits work to the device and polls for completion is a real CPU consumer, and if every physical
    core is already running a compute thread it has to preempt one of them at every graph boundary.
    Leaving a core free is worth a few percent on hybrid splits and costs almost nothing when it is
    not needed — but it IS a guess about the scheduler, which is why it is a candidate to be measured
    rather than a default to be assumed.

    Under FULL_GPU the count collapses to one value (module docstring, rule 4)."""
    physical = int(hardware.cpu.physical_cores) or int(hardware.cpu.logical_cores) or 1
    physical = max(1, physical)
    if full_gpu:
        return [physical]
    points = [physical]
    if has_gpu(hardware) and physical >= 2:
        points.append(physical - 1)
    return points


def _offload_points(model: ModelProfile, hardware: HardwareProfile, pref: UserPreference,
                    weights: int, context: int, ctk: str, ctv: str, ubatch: int) -> List[int]:
    """gpu_layers values worth searching, most-preferred first (most offload first).

    The principled set is ``{0, ladder fractions of max_fit, max_fit, layers_total}``:

    * ``layers_total`` is the full-offload point. When ``max_fit >= layers_total`` it IS ``max_fit``
      and the two collapse; when it is not, full offload cannot start with this quant, and we do not
      emit configurations we already know will fail — the way to reach full offload is a smaller
      quant, which is a different point in the search, not a different value on this axis.
    * ``max_fit`` is the throughput optimum under the harmonic decode model: every layer moved to
      the device removes a slice of the slow CPU leg.
    * the fractional rungs exist because ``max_fit`` came from an estimate (see
      :data:`OFFLOAD_LADDER_FRACTIONS`).
    * ``0`` — pure CPU — is emitted only when there is no GPU, when nothing fits on the GPU, or under
      MAKE_IT_RUN. On a machine where offload works, CPU-only is dominated and is not a candidate;
      as the guaranteed-to-start fallback it belongs to MAKE_IT_RUN, and that is where it lives."""
    layers_total = int(model.n_layers)
    if layers_total <= 0 or not has_gpu(hardware):
        return [0]
    mf = max_gpu_layers(model, weights, context, ctk, ctv, ubatch, hardware)
    if mf <= 0:
        return [0]
    points: List[int] = []
    if mf >= layers_total:
        points.append(layers_total)
    else:
        points.append(mf)
        for frac in OFFLOAD_LADDER_FRACTIONS:
            v = int(mf * frac)
            if v > 0:
                points.append(v)
    if pref.profile == Profile.MAKE_IT_RUN or mf < 1:
        points.append(0)
    # Most offload first, deduped, deterministic.
    out: List[int] = []
    for p in sorted(set(points), reverse=True):
        out.append(p)
    return out


def _quant_order(quants: Sequence[str], profile: Profile) -> List[str]:
    """Quantizations in PREFERENCE order for this profile — index 0 is what we would pick blind.

    * QUALITY  — biggest first. The profile's whole point is "spend the machine on fidelity".
    * SPEED    — smallest first, but formats whose quality prior falls below
      :data:`SPEED_QUALITY_FLOOR` are pushed to the back: a 1.6-bit model is not a fast model, it is
      a different (worse) model, and calling that a speed win would be dishonest.
    * EFFICIENT— same shape with a stricter floor; the goal is a small resident footprint, not a
      broken one.
    * BALANCED — nearest to :data:`BALANCED_SWEET_SPOT_BPW` (q4_K_M), ties broken toward the larger
      format.
    * MAKE_IT_RUN — smallest first, no floor at all. When the alternative is nothing, iq1_s is an
      answer.

    Ties always break on the name, so the order is total and reproducible."""
    def key(q: str) -> Tuple[float, float, str]:
        p = quant_profile(q)
        bpw, quality = p.bits_per_weight, p.quality_prior
        if profile == Profile.QUALITY:
            return (0.0, -bpw, q)
        if profile == Profile.SPEED:
            return (0.0 if quality >= SPEED_QUALITY_FLOOR else 1.0, bpw, q)
        if profile == Profile.EFFICIENT:
            return (0.0 if quality >= EFFICIENT_QUALITY_FLOOR else 1.0, bpw, q)
        if profile == Profile.MAKE_IT_RUN:
            return (0.0, bpw, q)
        return (abs(bpw - BALANCED_SWEET_SPOT_BPW), -bpw, q)
    return sorted(quants, key=key)


def _mode_for(gpu_layers: int, layers_total: int, extreme: bool, moe_stream: bool) -> ExecutionMode:
    """Derive the :class:`ExecutionMode` a (gpu_layers, layers_total) pair actually describes."""
    if extreme:
        return ExecutionMode.EXTREME_SSD
    if moe_stream:
        return ExecutionMode.MOE_STREAM
    if layers_total > 0 and gpu_layers >= layers_total:
        return ExecutionMode.FULL_GPU
    if gpu_layers > 0:
        return ExecutionMode.HYBRID
    return ExecutionMode.CPU_RAM


def _flash_attn_for(runtime: RuntimeProfile, gpu_layers: int) -> bool:
    """Flash attention on iff the build declares it AND we are offloading something.

    An empty ``features`` set means detection failed; per the :class:`RuntimeProfile` contract that
    means avoid the flag rather than assume it. Not a search axis (module docstring, rule 1)."""
    return bool(runtime.supports("flash_attn")) and gpu_layers > 0


# =================================================================================================
# Generation
# =================================================================================================
def generate(model_files: Sequence[ModelFile], model: ModelProfile, hardware: HardwareProfile,
             pref: UserPreference, runtime: RuntimeProfile, *,
             workload: Any = None, spec: Any = None,
             available_flags: Optional[Sequence[str]] = None, header: Any = None,
             applied: Optional[List["Lever"]] = None) -> List[InferenceConfig]:
    """Enumerate the configurations of ``model`` worth considering on ``hardware``.

    Deterministic: the same five inputs always produce the same list, in the same order, with no
    randomness anywhere on the path. The result is ordered most-preferred first under
    ``pref.profile``, deduplicated by :meth:`InferenceConfig.key`, feasibility-screened, and capped
    at :data:`MAX_CANDIDATES` by the spine-plus-preference rule described in the module docstring.

    An EMPTY list is a legitimate, meaningful answer: it means no quantization in ``model_files``
    fits this machine's pools under this preference — **and no Batch-15 lever could change that**,
    which is a stronger statement than it was before this batch. The caller should report the
    deficit (the memory stage can size it exactly), not paper over it with a configuration that
    cannot start.

    **The Batch-15 tail, appended after the cap and never inside the cross product.** The five
    levers (see :data:`LEVER_ORDER`) are chained onto the single best proposal by
    :func:`lever_configs` and their results appended, in chain order, after the capped list. Three
    properties are worth stating because each of them is a test:

    * **Nothing applies unless its own module says so.** Expert offload is not applicable to a dense
      model, ``--no-mmap`` is not applied to a comfortable resident set, ``--no-kv-offload`` is
      refused unless the freed VRAM converts into device-resident expert layers, speculation
      requires a ``spec`` the caller supplies, and the prompt cache requires an agent workload. On a
      plain single-GPU dense model with a comfortable RAM margin this function returns EXACTLY what
      it returned before Batch 15, in the same order.
    * **The lever candidates are screened by their own owners, not by** :func:`screen_footprint`.
      That is deliberate and it is the point of the batch: the screen splits a model's weights by
      LAYER FRACTION, which cannot express the thing ``--cpu-moe`` does (cut *inside* a layer —
      attention on the device, routed experts on the host), and on a model whose experts are ~95% of
      the bytes a layer fraction rejects the one configuration that actually runs.
      :func:`forgeloop.fleet.placement.solve_cpu_moe` computes the split by tensor class and refuses
      to emit a placement it has predicted will not fit; :func:`forgeloop.fleet.residency.classify`
      does the same for the RAM ceiling. Those are stricter and better-informed screens than this
      module's, not a bypass of one.
    * **A mixture-of-experts that fits NOWHERE still gets a chance.** When the cross product
      produces nothing and the model is a MoE on a machine with an accelerator, the chain is run on
      a minimal base configuration built here rather than skipped. That is exactly the measured case
      this batch exists for: on the development machine a 17.28 GiB MoE on a 6 GB card produced no
      feasible plain candidate at all, and ``--n-cpu-moe 42 --no-mmap`` runs it at 2.08 tok/s. The chance
      is limited to that case — a dense model that does not fit is not made to fit by any flag here,
      and inventing a candidate for it would only move the refusal later.

    ``workload`` / ``spec`` / ``available_flags`` / ``header`` are the levers' inputs and every one
    defaults to "not supplied", which is why adding them changed no existing caller. ``applied`` is
    an optional out-parameter filled with the :class:`Lever` records — the refusals included — for a
    caller that wants to explain the search as well as run it."""
    quants = available_quants(model_files)
    if not quants:
        # No file listing (offline catalog entry, a local file whose name we could not parse):
        # fall back to whatever the model profile says it is, so the pipeline still produces a plan.
        fallback = normalize_quant(model.quant)
        quants = [fallback] if fallback else ["q4_k_m"]
    ordered_quants = _quant_order(quants, pref.profile)
    contexts = _context_points(model, pref)
    layers_total = int(model.n_layers)
    runtime_name = runtime.name or "llama.cpp"
    ram_budget = ram_budget_bytes(hardware)

    # (rank_tuple, quant, config) for every feasible proposal.
    proposals: List[Tuple[Tuple[int, ...], str, InferenceConfig]] = []

    for qi, quant in enumerate(ordered_quants):
        weights, _from_listing = weights_bytes_for_quant(model_files, model, quant)
        if weights <= 0:
            continue
        for ci, context in enumerate(contexts):
            for bi, (batch, ubatch) in enumerate(BATCH_PAIRS):
                # flash_attn depends only on the build and on whether we offload at all, so it is
                # resolved once per (quant, context, batch) group from the best offload point.
                probe_layers = _offload_points(model, hardware, pref, weights, context, "f16", "f16", ubatch)
                flash = _flash_attn_for(runtime, max(probe_layers) if probe_layers else 0)
                for ki, (ctk, ctv) in enumerate(_kv_points(runtime, pref, flash)):
                    points = _offload_points(model, hardware, pref, weights, context, ctk, ctv, ubatch)
                    for li, gpu_layers in enumerate(points):
                        full_gpu = layers_total > 0 and gpu_layers >= layers_total
                        for ti, threads in enumerate(_thread_points(hardware, full_gpu)):
                            for vi, variant in enumerate(_variants(model, runtime, pref, gpu_layers,
                                                                   layers_total, weights, ram_budget)):
                                cfg = _build(runtime_name, model, quant, model_files, context,
                                             gpu_layers, layers_total, ctk, ctv, batch, ubatch,
                                             threads, _flash_attn_for(runtime, gpu_layers), variant)
                                est = screen_footprint(cfg, model, weights)
                                if not _fits(est, hardware, pref, cfg.mode):
                                    continue
                                if cfg.mlock and est.ram_bytes * (1.0 + MLOCK_MARGIN_FRACTION) > ram_budget:
                                    # Pinning must clear the WHOLE resident footprint — weights plus
                                    # KV plus scratch — not just the weights. A pin that succeeds and
                                    # leaves the machine with nothing spare is the failure mode mlock
                                    # was supposed to prevent.
                                    continue
                                fi = 0 if full_gpu else 1
                                proposals.append(((qi, fi, ci, li, ki, bi, ti, vi), quant, cfg))

    if not proposals and pref.allow_extreme:
        proposals = _extreme_proposals(model_files, model, hardware, pref, runtime, ordered_quants,
                                       contexts, runtime_name)

    # The rank tuple is (quant, full-offload, context, offload point, kv, batch, threads, variant) —
    # all INDICES, so it is unique per proposal by construction and totally orders the list on its
    # own; no content hash is needed in this hot sort. (``_select`` still dedups on
    # InferenceConfig.key(), because two different index tuples CAN describe the same configuration
    # once an axis collapses — e.g. the same offload count appearing at two KV types.)
    proposals.sort(key=lambda t: t[0])
    selected = _select(proposals)

    # -- the Batch-15 tail ----------------------------------------------------------------------
    base = selected[0] if selected else _lever_base(
        model, model_files, hardware, pref, runtime, runtime_name, ordered_quants, contexts,
        layers_total,
    )
    if base is None:
        return selected
    base_quant = _quant_from_filename(base.model_path) or normalize_quant(model.quant)
    base_weights, _listed = weights_bytes_for_quant(model_files, model, base_quant)
    # The chain gets a profile describing the BASE's format, never the repo-level one. Three of the
    # five levers re-enter `memory.estimate` (residency's resident set, promptcache's slot descent,
    # the KV-offload comparison), and `estimate` reads the weight size and the quantization off the
    # ModelProfile — so handing it `model` sized every lever against whichever file the header came
    # from. On `unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF` that is the sharded BF16, and the chain
    # solved a 61 GB model for an 18.6 GB configuration: a 3.2x error that made residency call the
    # only runnable placement OVER. This is exactly `plan._model_for`'s rule, applied here so a
    # caller that never goes through `plan` gets it too.
    lever_model = model
    if base_quant:
        lever_model = replace(model, quant=base_quant,
                              weights_bytes=int(base_weights) if _listed else 0)
    # A FleetError from here is an unparseable explicit `workload`, which is a caller error and must
    # propagate: silently defaulting an agent workload to `chat` hands it the one profile that turns
    # persistence off, and a search that quietly did the opposite of what was asked is worse than a
    # search that stopped.
    extra = lever_configs(lever_model, hardware, pref, base, base_weights,
                          workload=workload, spec=spec, available_flags=available_flags,
                          header=header, applied=applied)

    # The chain runs once more per OTHER context rung, and only the configurations are kept (the
    # `applied` records come from the primary base, so the explanation stays about one search).
    #
    # Why the context ladder specifically, when the whole point of the chain is NOT to multiply the
    # cross product: because context is the one axis the chain's single base silently fixes, and
    # fixing it decides the comparison. The base is `_select`'s first proposal, which on the
    # development machine is Q4_K_M at the 8K rung; the plain candidates it then competes against
    # span the ladder up to 16K. The ranker weighs context, so the expert-offload candidate lost to
    # a plain hybrid by 0.018 of score on an axis it was never allowed to vary — a search that
    # rejected the batch's own configuration for being offered at the wrong context. Every other
    # lever is a trade at a fixed operating point; this restores the one axis that decides which
    # operating point is being compared. It adds at most `len(contexts) - 1` chains, and
    # `_context_points` emits three rungs.
    rungs: List[InferenceConfig] = []
    for context in contexts:
        if int(context) == int(base.context):
            continue
        rungs.extend(lever_configs(
            lever_model, hardware, pref, replace(base, context=int(context)), base_weights,
            workload=workload, spec=spec, available_flags=available_flags, header=header))

    # Order is part of the contract: the capped cross product, then the chain in chain order, then
    # the same chain at the other rungs. Nothing here may evict a plain candidate.
    seen: set = set()
    deduped: List[InferenceConfig] = []
    for cfg in list(selected) + list(extra) + rungs:
        if cfg.key() in seen:
            continue
        seen.add(cfg.key())
        deduped.append(cfg)
    return _resident_loads(deduped, model, model_files, hardware)


def _resident_loads(configs: List[InferenceConfig], model: ModelProfile,
                    model_files: Sequence[ModelFile],
                    hardware: HardwareProfile) -> List[InferenceConfig]:
    """Set every candidate's ``mmap`` flag from :mod:`forgeloop.fleet.residency`'s verdict.

    **Why this is a correction and not a candidate.** Every other axis in this module is a TRADE:
    a shorter context buys memory at the cost of window, a quantized cache buys memory at the cost
    of precision, and the ranker is the right place to weigh them because reasonable people differ.
    mmap is not a trade. Measured on the development machine, same model, same flags, the only
    difference being this bit: **1.68 tok/s mapped, 2.08 tok/s with ``--no-mmap`` on decode, and
    11.2 against 231.6 on PREFILL** — an order of
    magnitude, with no error, no warning, and nothing in the log to explain it. There is no
    preference under which the mapped version of a tight configuration is the better answer, so
    emitting it as a rival candidate only gives the ranker a chance to pick it.

    And it did. Before this existed, the Batch-15 chain applied ``--no-mmap`` to its own candidates
    while the sixty-four cross-product candidates kept ``mmap=True`` regardless of how much of the
    machine's RAM they were about to fill. On a 30B MoE with 16 GB of RAM free, eighteen of the
    twenty feasible candidates were mapped configurations with 12 GB resident;
    :mod:`forgeloop.fleet.predict` scores them at ~15 tok/s because it explicitly does not model
    memory pressure (it says so, and defers to :mod:`forgeloop.fleet.residency`), so one of them
    won — and the plan ForgeLoop printed was a configuration measured at a tenth of the speed of
    the one it had already solved. The lever ordering comment in :data:`LEVER_ORDER` says the mmap
    decision must never be left one step behind expert offload "because any other position would
    leave a window in which a configuration is emitted with the known-bad combination". This closes
    the same window on the other side of the search.

    A configuration whose resident set is COMFORTABLE keeps mmap, which is the pre-Batch-15
    behaviour and the reason a small model on a large machine is untouched here: mapping the file
    genuinely is cheaper when there is room for it.

    Failures are absorbed. :func:`forgeloop.fleet.residency.decide` raises when the profile reports
    no RAM at all; a candidate list is not the place to turn a detection gap into a crash, and the
    unchanged flag is the pre-existing behaviour."""
    out: List[InferenceConfig] = []
    cache: Dict[str, Tuple[int, bool]] = {}
    for cfg in configs:
        if not cfg.mmap:
            out.append(cfg)
            continue
        quant = _quant_from_filename(cfg.model_path) or normalize_quant(model.quant)
        if quant not in cache:
            cache[quant] = weights_bytes_for_quant(model_files, model, quant)
        weights, _listed = cache[quant]
        try:
            estimate = screen_footprint(cfg, model, weights)
            where = _residency.Placement.from_host_weight_bytes(
                _host_weight_bytes(cfg, model, weights), max(0, int(weights)),
                label="this configuration", mode=cfg.mode,
            )
            verdict = _residency.decide(estimate, where, hardware)
            out.append(_residency.apply_to_config(cfg, verdict))
        except FleetError:
            out.append(cfg)
    return out


def _lever_base(model: ModelProfile, model_files: Sequence[ModelFile], hardware: HardwareProfile,
                pref: UserPreference, runtime: RuntimeProfile, runtime_name: str,
                ordered_quants: Sequence[str], contexts: Sequence[int],
                layers_total: int) -> Optional[InferenceConfig]:
    """A minimal configuration for the lever chain to start from when the cross product found none.

    Returns ``None`` — meaning "no chance is offered" — for everything except a mixture-of-experts
    on a machine with an accelerator, which is the single case where a lever can turn "nothing fits"
    into "this runs". A dense model that overflows both pools overflows them with any flag in
    :data:`LEVER_ORDER` too, and manufacturing a candidate for it would replace an honest refusal at
    plan time with a failed launch later.

    Everything about the base is chosen to give the levers the most room and the least to undo: the
    SHORTEST context on the ladder (the KV cache is the term the user can most easily shrink and the
    one most likely to be what blocked the cross product), the smaller of the two
    :data:`BATCH_PAIRS` (a smaller compute buffer), full-precision KV (a quantized cache is a
    quality trade nobody asked for, and this path is about feasibility) and ``gpu_layers=0``.

    That last one looks wrong and is not: :func:`_lever_expert_offload` re-probes at
    ``layers_total + 1`` regardless, because keeping the whole non-expert trunk on the device is the
    *point* of expert offload, so the base's own offload depth never reaches the placement solver.
    What it does control is what the chain falls back to if expert offload does NOT apply — and
    ``0`` is the honest answer there, since a machine that could hold layers on the device would
    have produced a plain candidate above."""
    if not model.is_moe or not has_gpu(hardware):
        return None
    if layers_total <= 0:
        return None
    for quant in ordered_quants:
        weights, _listed = weights_bytes_for_quant(model_files, model, quant)
        if weights <= 0:
            continue
        context = min(int(c) for c in contexts) if contexts else CONTEXT_FALLBACK
        batch, ubatch = BATCH_PAIRS[-1]
        threads = _thread_points(hardware, False)[0]
        return _build(runtime_name, model, quant, model_files, context, 0, layers_total,
                      "f16", "f16", batch, ubatch, threads,
                      _flash_attn_for(runtime, 0), "base")
    return None


def _variants(model: ModelProfile, runtime: RuntimeProfile, pref: UserPreference, gpu_layers: int,
              layers_total: int, weights: int, ram_budget: int) -> List[str]:
    """Non-cross-product variants for one (quant, context, offload, ...) point, preferred first.

    ``base`` always. ``mlock`` when the weights actually live in RAM and a first-order check says
    there is room — pinning is a fix for eviction stalls, and proposing it without the headroom to
    honour it is proposing a failed launch. Note the check here is deliberately cheap and optimistic
    (weights only); :func:`generate` re-checks the mlock variant against the FULL resident footprint
    (weights + KV + scratch) once the estimate exists, and that is the check that binds. ``cpu_moe`` when the
    model is a mixture-of-experts, the build declares ``moe_offload``, and we are offloading
    something: keeping the attention/shared tensors on the device while the expert tensors stay in
    RAM is a genuinely different point in the space (it trades a big VRAM saving for the CPU leg
    touching only the ACTIVE experts), not a tweak of an existing one."""
    out = ["base"]
    cpu_resident = layers_total <= 0 or gpu_layers < layers_total
    if cpu_resident and weights > 0 and ram_budget > 0:
        cpu_share = weights * (1.0 - (gpu_layers / layers_total if layers_total > 0 else 0.0))
        if cpu_share * (1.0 + MLOCK_MARGIN_FRACTION) <= ram_budget:
            out.append("mlock")
    if model.is_moe and runtime.supports("moe_offload") and gpu_layers > 0:
        out.append("cpu_moe")
    return out


def _build(runtime_name: str, model: ModelProfile, quant: str, model_files: Sequence[ModelFile],
           context: int, gpu_layers: int, layers_total: int, ctk: str, ctv: str, batch: int,
           ubatch: int, threads: int, flash: bool, variant: str) -> InferenceConfig:
    """Assemble one :class:`InferenceConfig`. Pure; no I/O, no clock, no randomness.

    ``model_path`` is the repo-relative filename of the quant's first shard. The download/resolve
    stage rewrites it to the real cached path before launch; what matters HERE is that it differs per
    quant so two quants never collide in :meth:`InferenceConfig.key`."""
    extreme = variant == "extreme"
    moe_stream = variant == "cpu_moe"
    mode = _mode_for(gpu_layers, layers_total, extreme, moe_stream)
    # Safety net for the one illegal combination in llama.cpp: a quantized V cache requires flash
    # attention. The KV pairs are chosen per (quant, context, batch) group from that group's best
    # offload point, so a point inside the group that offloads nothing can arrive here with FA off
    # and a quantized V. Demote V to f16 rather than emit a config the server would reject.
    if not flash and normalize_quant(ctv) not in ("f16", "bf16", "f32"):
        ctv = "f16"
    extra: Dict[str, str] = {}
    if moe_stream:
        # llama.cpp's expert-offload family of flags; the launcher maps this to the build's spelling.
        extra["cpu_moe"] = "1"
    return InferenceConfig(
        runtime=runtime_name,
        model_path=_model_path_for(model_files, model, quant),
        context=int(context),
        gpu_layers=int(gpu_layers),
        layers_total=int(layers_total),
        cache_type_k=ctk,
        cache_type_v=ctv,
        batch=int(batch),
        ubatch=int(ubatch),
        threads=int(threads),
        flash_attn=bool(flash),
        mmap=True,
        mlock=(variant == "mlock"),
        mode=mode,
        extra=extra,
    )


def _model_path_for(model_files: Sequence[ModelFile], model: ModelProfile, quant: str) -> str:
    """Repo-relative filename of the first shard of ``quant``, or a synthesized name."""
    key = normalize_quant(quant)
    matches = [f for f in (model_files or ())
               if (normalize_quant(f.quant) or _quant_from_filename(f.filename)) == key]
    if matches:
        matches.sort(key=lambda f: (int(f.shard_index or 1), f.filename))
        return matches[0].filename
    base = (model.name or model.repo_id or "model").split("/")[-1]
    return f"{base}-{key}.gguf"


def _extreme_proposals(model_files: Sequence[ModelFile], model: ModelProfile,
                       hardware: HardwareProfile, pref: UserPreference, runtime: RuntimeProfile,
                       ordered_quants: Sequence[str], contexts: Sequence[int],
                       runtime_name: str) -> List[Tuple[Tuple[int, ...], str, InferenceConfig]]:
    """The escape hatch: nothing fits in RAM+VRAM, but the user said ``allow_extreme``.

    Weights stream from storage through the page cache. This is honestly slow — the predictor routes
    it through storage bandwidth and typically reports well under 1 tok/s — and it is emitted ONLY
    here, only when the ordinary search produced nothing, and only for the smallest context rung, so
    a user never receives an EXTREME_SSD plan by accident.

    Streaming the WEIGHTS does not make the KV cache free: the cache is written every token and must
    stay resident. So this path still returns nothing when the cache alone exceeds the machine's
    memory — a 61-layer model with 128 KV heads needs 8 GB of cache at 4K context, and no amount of
    disk streaming rescues that. Reporting nothing is the correct answer there, not a plan that dies
    during allocation."""
    out: List[Tuple[Tuple[int, ...], str, InferenceConfig]] = []
    context = min(contexts) if contexts else CONTEXT_FALLBACK
    layers_total = int(model.n_layers)
    for qi, quant in enumerate(ordered_quants):
        weights, _ = weights_bytes_for_quant(model_files, model, quant)
        if weights <= 0:
            continue
        for ubatch_pair_index, (batch, ubatch) in enumerate(BATCH_PAIRS[:1]):
            gpu_layers = max_gpu_layers(model, weights, context, "f16", "f16", ubatch, hardware)
            threads = _thread_points(hardware, False)[0]
            cfg = _build(runtime_name, model, quant, model_files, context, gpu_layers, layers_total,
                         "f16", "f16", batch, ubatch, threads,
                         _flash_attn_for(runtime, gpu_layers), "extreme")
            est = screen_footprint(cfg, model, weights)
            if _fits(est, hardware, pref, cfg.mode):
                out.append(((qi, 1, 0, 0, 0, ubatch_pair_index, 0, 3), quant, cfg))
    return out


def _select(proposals: Sequence[Tuple[Tuple[int, ...], str, InferenceConfig]]) -> List[InferenceConfig]:
    """Apply the spine reservation and the cap, then return in preference order.

    Step 1 reserves a slot for the best configuration of each quant, in quant-preference order, up
    to :data:`SPINE_MAX`. Step 2 fills the remainder from the globally-ordered list. Step 3 re-sorts
    the survivors into preference order so the caller sees a monotonically-decreasing preference
    sequence rather than "spine first". Dedup is on :meth:`InferenceConfig.key`, the same identity
    the benchmark cache uses, so two configurations that would benchmark identically never both take
    a slot."""
    selected: List[Tuple[Tuple[int, ...], InferenceConfig]] = []
    seen: set[str] = set()

    best_per_quant: Dict[str, Tuple[Tuple[int, ...], InferenceConfig]] = {}
    for rank, quant, cfg in proposals:
        if quant not in best_per_quant:
            best_per_quant[quant] = (rank, cfg)
    for quant, (rank, cfg) in sorted(best_per_quant.items(), key=lambda kv: kv[1][0]):
        if len(selected) >= SPINE_MAX:
            break
        k = cfg.key()
        if k not in seen:
            seen.add(k)
            selected.append((rank, cfg))

    for rank, _quant, cfg in proposals:
        if len(selected) >= MAX_CANDIDATES:
            break
        k = cfg.key()
        if k not in seen:
            seen.add(k)
            selected.append((rank, cfg))

    selected.sort(key=lambda t: (t[0], t[1].key()))
    return [cfg for _rank, cfg in selected]


# =================================================================================================
# Batch 15 — the five levers, each emitted only where its own module says it applies
#
# These do NOT go into the cross product. Every one of them is a decision another module already
# owns and has already refused in most circumstances (placement.solve_cpu_moe returns
# `applicable=False` for a dense model; residency.classify returns COMFORTABLE for anything that
# fits; placement.kv_offload_decision returns False unless the freed VRAM converts into resident
# weights; speculative.should_speculate says no by default). Multiplying five such switches into the
# existing eight axes would turn a 64-candidate search into a 2,048-candidate one to explore a space
# that is empty on almost every machine.
#
# So the levers are applied as a CHAIN on top of the single best proposal, in a fixed order, and one
# candidate is emitted after each lever that applies. On a plain single-GPU dense model with a
# comfortable RAM margin, no draft and no declared agent workload, NOTHING applies and the emitted
# list is byte-identical to what it was before Batch 15 — which is the property
# `tests/test_fleet_batch15_wiring.py` pins first, because it is the one that could rot silently.
# =================================================================================================

#: Hard ceiling on how many extra configurations the levers may add to a search. One per lever plus
#: slack; the chain cannot produce more than :data:`LEVER_ORDER` entries anyway, so this is a
#: belt-and-braces bound rather than a live constraint. It is separate from
#: :data:`MAX_CANDIDATES` because these are appended AFTER the cap has been applied to the cross
#: product: a lever candidate must never be able to evict the best plain configuration of a quant.
LEVER_MAX: int = 8

#: The chain order. It is not arbitrary and the sequence matters twice over:
#:
#: 1. **Expert offload first**, because on a card too small for the model it is the difference
#:    between a server that runs and one that does not start. Everything after it is tuning a
#:    configuration that exists.
#: 2. **mmap immediately after it**, because expert offload is what puts many gigabytes in host RAM
#:    and mmap is what silently loses a factor of ten when those gigabytes approach the RAM ceiling.
#:    Measured on the development machine, same model and same flags: 1.68/11.2 tok/s
#:    (decode/prefill) with mmap against 2.08/231.6
#:    without. Any other position in this list would leave a window in which a configuration is
#:    emitted with the known-bad combination.
#: 3. Then the three genuine TRADES — a host-resident KV cache, a second model drafting tokens, and
#:    a prompt cache — each of which buys something at a cost, and each of which therefore leaves
#:    the configuration WITHOUT it in the search so the benchmark can disagree.
LEVER_ORDER: Tuple[str, ...] = (
    "expert_offload", "no_mmap", "no_kv_offload", "speculative", "prompt_cache",
)


@dataclass(frozen=True)
class Lever:
    """One Batch-15 decision: whether it applies here, what it costs, and how to say so twice.

    Three text fields because there are three audiences and conflating them is how a tool ends up
    speaking jargon at a beginner:

    * ``plain`` — the DEFAULT CLI view. No flag names, no ``VRAM``, no ``KV``. "Keeping the expert
      layers in system memory so the graphics card can hold the rest" is this field; ``--n-cpu-moe
      30`` is not.
    * ``detail`` — the ``--advanced`` view. The literal flags and the literal numbers.
    * ``reason`` — why the answer is what it is, in either direction. Populated for levers that do
      NOT apply as well, because "ForgeLoop is not using speculative decoding" is only useful next
      to the reason, and the reason is what tells a user whether they can change it.

    ``config`` is the cumulative configuration *after* this lever was applied — ``None`` when the
    lever did not apply. ``notes`` carries whatever the owning module wanted said (a split that was
    estimated rather than read, an acceptance rate that is a prior, a cache with no measured hit
    rate) and is reproduced verbatim rather than summarised.

    ``data`` is the OWNING MODULE's own decision object, passed through untouched — a
    :class:`~forgeloop.fleet.placement.MoePlacement`, a
    :class:`~forgeloop.fleet.residency.ResidencyVerdict`, a
    :class:`~forgeloop.fleet.placement.KvOffloadDecision`, a
    :class:`~forgeloop.fleet.speculative.SpecConfig` or a
    :class:`~forgeloop.fleet.promptcache.PromptCacheConfig`, and ``None`` for a lever that never got
    far enough to produce one. It is present for two consumers and no others: a ``--json`` renderer
    that wants the arithmetic rather than the prose, and a caller that needs one lever's answer as
    an *input* to another (the CLI sizes a draft model against the expert placement this chain
    already solved, rather than solving a second one that could disagree with it). Deliberately
    typed ``Any``: :mod:`forgeloop.fleet.speculative` imports :mod:`forgeloop.fleet.predict` which
    imports this module, so naming those classes here would be an import cycle. Nothing in this
    module ever reads ``data`` back, so it cannot become a hidden channel between levers."""

    name: str
    applies: bool
    reason: str
    plain: str = ""
    detail: str = ""
    config: Optional[InferenceConfig] = None
    notes: Tuple[str, ...] = ()
    data: Any = None


def _workload_for(pref: UserPreference, workload: Any) -> Optional["_promptcache.Workload"]:
    """Resolve the prompt-cache workload, or ``None`` for "do not touch the prompt cache".

    An EXPLICIT ``workload`` (the CLI's ``--workload``) always wins and is parsed strictly — an
    unrecognised name raises rather than defaulting, because silently defaulting an agent workload
    to ``chat`` hands it the one profile that turns persistence off.

    With nothing explicit, the only thing that switches the lever on is a use-case label that
    :meth:`forgeloop.fleet.promptcache.Workload.parse` recognises as an AGENT workload — ``tools``,
    ``agent``, ``assistant``. ``code`` does not count and neither does ``chat``: the prompt cache
    earns its keep on a long stable prefix resent every turn, and inferring that from "the user
    mentioned code" would be inventing an intent. Returning ``None`` (rather than ``CHAT``) is what
    keeps the default search identical to its pre-Batch-15 shape."""
    if workload is not None:
        return _promptcache.Workload.parse(workload)
    for label in pref.normalized_use_cases():
        try:
            parsed = _promptcache.Workload.parse(label)
        except FleetError:
            continue
        if parsed is _promptcache.Workload.AGENT:
            return parsed
    return None


def _host_weight_bytes(config: InferenceConfig, model: ModelProfile, weights: int) -> int:
    """Weight bytes this configuration leaves in system RAM — the only figure mmap cares about.

    Deliberately mirrors :func:`screen_footprint`'s own split rather than re-deriving one, so the
    residency verdict and the feasibility screen can never disagree about the same configuration.
    Under ``MOE_STREAM`` the routed experts are host-resident regardless of ``-ngl`` (that is what
    the flag means); under every other mode the split is the layer fraction.

    Known coarseness, stated because it moves the verdict: this is the SCREEN's arithmetic, which
    smears the embedding/output tensors across the layers and, under ``MOE_STREAM``, splits by
    ``moe_split``'s active-parameter share rather than by the ``--n-cpu-moe N`` the placement
    actually solved. :mod:`forgeloop.fleet.placement` computes the same quantity exactly, and
    :func:`forgeloop.fleet.memory.estimate` now does too — but neither is used here, on purpose:
    generation must not depend on the authoritative estimator (see :func:`screen_footprint`), and
    the mmap verdict is a three-band classification whose boundaries this approximation does not
    reach. Expect the sentence a lever prints to name a slightly larger resident set than the
    memory stage reports for the same configuration; the BAND is what the decision rests on, and
    the two agree on that."""
    layers_total = int(config.layers_total) or int(model.n_layers)
    gpu_layers = int(clamp(int(config.gpu_layers), 0, max(0, layers_total)))
    frac = (gpu_layers / layers_total) if layers_total > 0 else 0.0
    w = max(0, int(weights))
    if config.mode == ExecutionMode.MOE_STREAM:
        non_expert_frac, _active = moe_split(model)
        trunk = w * non_expert_frac
        return int(trunk * (1.0 - frac)) + int(w - trunk)
    return int(w * (1.0 - frac))


def _lever_expert_offload(model: ModelProfile, hardware: HardwareProfile, config: InferenceConfig,
                          weights: int, *, available_flags: Optional[Sequence[str]],
                          header: Any) -> Lever:
    """``--cpu-moe`` / ``--n-cpu-moe`` / ``-ot`` — a mixture-of-experts on a card too small for it.

    The whole decision belongs to :func:`forgeloop.fleet.placement.solve_cpu_moe`, which returns
    ``applicable=False`` (with a sentence) for a dense model, a model with no expert bytes, and a
    machine with no accelerator — so this function contributes no policy of its own beyond "ask, and
    emit the flag it chose". The one thing decided here is the ``-ngl`` the placement is solved
    against: full depth plus one, which is llama.cpp's own counting for "every layer AND the
    embedding/output pair", because keeping the entire non-expert trunk on the device is the point
    of expert offload and solving against a shallower ``-ngl`` would make whole layers ineligible.

    The VRAM budget is :func:`solver_vram_budget_bytes` — the TIGHTER of this module's generation
    budget and the budget :mod:`forgeloop.fleet.feasibility` actually enforces. Using this module's
    own number alone was a real bug and it defeated the whole batch: on the development machine
    ``vram_budget_bytes`` says 4.9 GB (85% of the free snapshot) and
    :func:`forgeloop.fleet.feasibility.usable_vram_bytes` says 4.3 GB (the free snapshot minus a
    margin computed from the device total, plus the Windows allowance). ``solve_cpu_moe`` filled the
    larger one exactly, reported ``fits=True``, and the gate then rejected the only configuration
    that runs by 455 MB — a placement refused for a reason the placement was never shown."""
    layers_total = int(config.layers_total) or int(model.n_layers)
    probe = replace(config, gpu_layers=max(1, layers_total + 1), mode=ExecutionMode.MOE_STREAM)
    budget = solver_vram_budget_bytes(hardware)
    try:
        solved = _placement.solve_cpu_moe(
            model, hardware, probe, budget,
            header=header, available_flags=available_flags, quant_or_file_size=weights or None,
        )
    except FleetError as exc:
        # placement.solve_cpu_moe refuses to guess at a model whose geometry it cannot read. That is
        # a missing measurement, not a reason to abandon the whole search, so it becomes a lever
        # that does not apply and says exactly what was missing.
        return Lever(name="expert_offload", applies=False,
                     reason=f"expert offload could not be sized for this model: {exc}")
    if not solved.applicable:
        return Lever(name="expert_offload", applies=False, reason=solved.sentence,
                     notes=tuple(solved.notes), data=solved)
    flags = solved.extra_flags()
    if not flags:
        return Lever(
            name="expert_offload", applies=False,
            reason=(f"{solved.sentence} No expert-offload flag is needed or expressible here, so "
                    f"ForgeLoop adds none."),
            notes=tuple(solved.notes), data=solved,
        )
    if not solved.fits:
        return Lever(
            name="expert_offload", applies=False,
            reason=(f"{solved.sentence} ForgeLoop does not emit a placement it has already "
                    f"predicted will not fit; the remaining levers are the context, the cache type "
                    f"and a smaller version of the model."),
            notes=tuple(solved.notes), data=solved,
        )
    merged = dict(probe.extra)
    merged.update(flags)
    out = replace(probe, extra=merged)
    return Lever(
        name="expert_offload", applies=True, reason=solved.sentence,
        plain=(f"Keeping the expert layers in system memory so the graphics card can hold the rest "
               f"— {fmt_bytes(solved.expert_bytes_cpu)} of the model stays in ordinary memory and "
               f"{fmt_bytes(solved.vram_bytes)} goes on the card. Without this, a model this size "
               f"would not start on this card at all."),
        detail=(f"{solved.flag} {solved.flag_value}".strip()
                + f"  (n_cpu_moe={solved.n_cpu_moe}, {solved.gpu_expert_layers} of "
                  f"{solved.layers_total} expert layers on the device, split basis "
                  f"{solved.split_basis!r}, measured={solved.split_measured})"),
        config=out, notes=tuple(solved.notes), data=solved,
    )


def _lever_no_mmap(model: ModelProfile, hardware: HardwareProfile, config: InferenceConfig,
                   weights: int) -> Lever:
    """``--no-mmap`` — the silent ten-fold loss when the resident set approaches available RAM.

    This is the lever with the best evidence behind it and the worst failure mode without it.
    Measured on the development machine, same model and the same flags:
    **1.68 tok/s decode and 11.2 tok/s prefill with mmap, 2.08 and 231.6 with ``--no-mmap``** — no
    error, no warning, nothing in the
    log. mmap lets a file that does not fit be "loaded" anyway and then thrashes the page cache.

    The verdict is :func:`forgeloop.fleet.residency.classify`'s, computed against the configuration
    as it stands after expert offload (which is what put the gigabytes in host RAM in the first
    place). It applies when that verdict is TIGHT or OVER; a COMFORTABLE configuration keeps mmap,
    because mapping the file genuinely is cheaper when there is room for it.

    OVER is included on purpose, and it is not a typo: a configuration that cannot fit should fail
    at startup with an allocation error rather than start successfully and run at a tenth of its
    speed with nothing to explain why."""
    if not config.mmap:
        return Lever(name="no_mmap", applies=False,
                     reason="this configuration already loads without mmap")
    host_weights = _host_weight_bytes(config, model, weights)
    estimate = screen_footprint(config, model, weights)
    where = _residency.Placement.from_host_weight_bytes(
        host_weights, max(0, int(weights)), label="this configuration", mode=config.mode,
    )
    try:
        verdict = _residency.decide(estimate, where, hardware)
    except FleetError as exc:
        # residency.classify raises rather than guess when the machine reported no RAM at all. The
        # honest answer here is "we cannot judge", not "mmap is fine" and not a crash that takes the
        # whole candidate search down with it.
        return Lever(name="no_mmap", applies=False,
                     reason=(f"how this model should be loaded could not be judged on this "
                             f"machine: {exc}"))
    if verdict.use_mmap:
        return Lever(name="no_mmap", applies=False, reason=verdict.sentence, data=verdict)
    return Lever(
        name="no_mmap", applies=True, reason=verdict.sentence,
        plain=("Reading the model into memory instead of mapping the file. When a model nearly "
               "fills the memory this machine has free, mapping it makes the system shuffle pages "
               "in and out constantly — on this machine that measured ten times slower, with no "
               "error message of any kind. Loading takes longer; running is far faster."),
        detail=verdict.explain(),
        config=replace(config, mmap=False),
        notes=(verdict.advice(),) if verdict.advice() else (), data=verdict,
    )


def _ram_shortfall(model: ModelProfile, config: InferenceConfig,
                   hardware: HardwareProfile) -> int:
    """Bytes by which ``config``'s RAM demand exceeds what this machine can allocate. 0 when it fits.

    The ceiling is :func:`forgeloop.fleet.feasibility.allocatable_ram_bytes` — **the one
    :func:`forgeloop.fleet.feasibility.check` actually REFUSES on**, not
    :func:`~forgeloop.fleet.feasibility.usable_ram_bytes`, which is a recommendation budget that
    computes its margin from total RAM and subtracts it from the available snapshot. Using the
    recommendation budget here would refuse the lever on every expert-offload placement on this
    machine, including ones the gate passes and the benchmark has watched run; that is the same
    double-count ``allocatable_ram_bytes`` was added to undo, and it is worth stating because this
    function and :func:`forgeloop.fleet.promptcache.solve_slots` both got it wrong in the same way.

    Returns 0 — "no shortfall" — when the configuration cannot be sized at all. A lever must not
    refuse itself because a model profile is missing a field; the plan's own screen will reject an
    unsizeable configuration with a better message than this function could write."""
    from forgeloop.fleet import feasibility as _feasibility
    from forgeloop.fleet import memory as _memory

    budget = _feasibility.allocatable_ram_bytes(hardware)
    if budget <= 0:
        return 0
    try:
        est = _memory.estimate(model, config, hardware)
    except FleetError:
        return 0
    return max(0, int(est.ram_bytes) - int(budget))


def _lever_no_kv_offload(model: ModelProfile, hardware: HardwareProfile, config: InferenceConfig,
                         weights: int, *, available_flags: Optional[Sequence[str]],
                         header: Any) -> Lever:
    """``--no-kv-offload`` — VRAM better spent on weights than on the conversation cache.

    Entirely :func:`forgeloop.fleet.placement.kv_offload_decision`'s call, and that function answers
    it by SOLVING THE PLACEMENT BOTH WAYS and comparing: the flag is recommended only when the VRAM
    the cache stops occupying converts into at least one more device-resident expert layer. Freeing
    memory you then leave empty is a pure loss — every byte the cache gives up is attention traffic
    that now crosses the host bus on every token.

    ForgeLoop has not measured that cost on this machine or any other and does not model it, which
    is exactly why this stays a separate candidate rather than being folded into the one above: the
    configuration without it remains in the search, and ``fleet bench`` settles which is faster."""
    if _placement.no_kv_offload_requested(config):
        return Lever(name="no_kv_offload", applies=False,
                     reason="this configuration already keeps the whole cache in system memory")
    try:
        decision = _placement.kv_offload_decision(
            model, config, hardware, vram_budget=solver_vram_budget_bytes(hardware),
            header=header, available_flags=available_flags, quant_or_file_size=weights or None,
        )
    except FleetError as exc:
        return Lever(name="no_kv_offload", applies=False,
                     reason=(f"whether the conversation cache belongs in system memory could not "
                             f"be decided for this model: {exc}"))
    if not decision:
        return Lever(name="no_kv_offload", applies=False, reason=decision.reason,
                     notes=tuple(decision.notes), data=decision)
    merged = dict(config.extra)
    # The UNDERSCORED spelling, and this is not cosmetic. `memory._no_kv_offload` and
    # `placement.no_kv_offload_requested` both look for `no_kv_offload`/`nkvo` (dashed or
    # underscored, never with the leading dashes); `llamacpp.build_argv` accepts all of those and
    # emits whichever spelling this build's --help lists. Writing the flag-shaped `--no-kv-offload`
    # here would put the flag on the command line while leaving the estimator sizing a KV cache in
    # VRAM that the server is not going to allocate there — an estimate and a placement describing
    # two different servers, which surfaces as an out-of-memory at launch and as nothing before it.
    merged["no_kv_offload"] = "1"
    out = replace(config, extra=merged)
    # The other half of the trade, which `kv_offload_decision` cannot see. That function is handed a
    # VRAM budget and answers a VRAM question — does the freed device memory convert into more
    # resident expert layers — and the bytes it frees do not evaporate: they land in host RAM, on
    # top of a resident set that expert offload has usually already pushed close to the ceiling.
    # Without this check the chain emitted, on the development machine, `--n-cpu-moe 43
    # --no-kv-offload` needing 16.2 GB of RAM against 15.6 GB usable: a configuration the plan's own
    # gate rejects, produced by a lever that had only ever been asked about the card.
    over = _ram_shortfall(model, out, hardware)
    if over > 0:
        return Lever(
            name="no_kv_offload", applies=False,
            reason=(f"moving the cache to system memory would buy {decision.layers_gained} more "
                    f"device-resident expert layer(s), but the {fmt_bytes(decision.kv_bytes_freed)} "
                    f"it frees on the card has to land in RAM, and that would put the resident set "
                    f"{fmt_bytes(over)} OVER what this machine can allocate. ForgeLoop does not "
                    f"trade a VRAM problem for a larger RAM one"),
            notes=tuple(decision.notes), data=decision,
        )
    return Lever(
        name="no_kv_offload", applies=True, reason=decision.reason,
        plain=(f"Keeping the conversation cache in ordinary memory so the graphics card can hold "
               f"{decision.layers_gained} more of the model instead. The card is better spent on "
               f"the model than on the conversation, but this is a trade and ForgeLoop has not "
               f"measured what it costs — the alternative is still in the list to be tried."),
        detail=(f"--no-kv-offload  (frees {fmt_bytes(decision.kv_bytes_freed)} of VRAM, "
                f"{decision.expert_layers_without} -> {decision.expert_layers_with} device-resident "
                f"expert layers)"),
        config=replace(config, extra=merged), notes=tuple(decision.notes), data=decision,
    )


def _lever_speculative(config: InferenceConfig, spec: Any,
                       available_flags: Optional[Sequence[str]]) -> Lever:
    """``-md`` + ``--spec-draft-n-max`` — a small model proposing tokens for a big one.

    **This lever never searches for a draft and never decides to speculate.** Both of those belong
    to :mod:`forgeloop.fleet.speculative`, which needs the local model cache and the hub to answer
    them, and this module is pure. The caller passes an already-decided
    :class:`~forgeloop.fleet.speculative.SpecConfig` (the CLI's ``--draft MODEL``, or whatever
    :func:`~forgeloop.fleet.speculative.should_speculate` agreed to) and this turns it into a
    configuration. With nothing passed, the lever does not apply — which is the correct default,
    because on a fresh machine there is no compatible draft and speculating without one is not a
    thing that can be done.

    The object is duck-typed on ``enabled`` / ``describe()`` / ``apply_to_config(config, caps)``
    rather than imported, and that is a real constraint rather than a style choice:
    ``speculative`` imports ``predict`` which imports THIS module, so an import here would be a
    cycle."""
    if spec is None:
        return Lever(name="speculative", applies=False,
                     reason=("no draft model was offered to the generator, so there is nothing to "
                             "speculate with. Pass --draft MODEL to force one"))
    if not bool(getattr(spec, "enabled", False)):
        return Lever(name="speculative", applies=False,
                     reason=str(getattr(spec, "reason", "") or "speculative decoding is off"),
                     notes=tuple(getattr(spec, "notes", ()) or ()), data=spec)
    out = spec.apply_to_config(config, available_flags)
    if out.key() == config.key():
        return Lever(name="speculative", applies=False,
                     reason=("the speculative configuration is identical to the plain one, so "
                             "there is nothing to add to the search"),
                     notes=tuple(getattr(spec, "notes", ()) or ()), data=spec)
    prior = getattr(spec, "acceptance", None)
    label = str(getattr(prior, "label", "") or "not measured")
    return Lever(
        name="speculative", applies=True,
        reason=str(getattr(spec, "describe", lambda: "speculative decoding is on")()),
        plain=("Trying a second, much smaller model that guesses the next few words so the big one "
               "can check several at once. How often those guesses are right decides whether this "
               "helps at all, and ForgeLoop has not measured that on this machine — so the "
               "configuration without it stays in the list too."),
        detail=(f"-md {getattr(spec, 'draft_path', '') or getattr(spec, 'draft_repo', '')}  "
                f"--spec-draft-n-max {int(getattr(spec, 'n_max', 0) or 0)}  "
                f"(acceptance {label}; draft/target cost ratio "
                f"{float(getattr(spec, 'cost_ratio', 0.0) or 0.0):.3f})"),
        config=out, notes=tuple(getattr(spec, "notes", ()) or ()), data=spec,
    )


def _lever_prompt_cache(model: ModelProfile, hardware: HardwareProfile, config: InferenceConfig,
                        workload: Any, *, available_flags: Optional[Sequence[str]]) -> Lever:
    """``--cache-reuse`` / ``--slot-save-path`` / ``--parallel`` — the agent workload's long prefix.

    Only the AGENT workload gets this, and the asymmetry is the point rather than an oversight. A
    chat is one conversation in one slot whose prefix is already resident for free; a batch run
    shares a header, not a tail, and wants its slots spent on continuous batching instead. An agent
    resends instructions, tool schemas and repository context on every single turn, which on a box
    whose prefill is slow is the difference between a usable endpoint and an unusable one. How slow
    is a fact about the machine and this module does not assume one: prefill on the development box
    measured 231.6 tok/s under the placement ForgeLoop plans, so the saving there is seconds per
    turn rather than the hours an earlier revision of this docstring claimed.

    :func:`forgeloop.fleet.promptcache.cache_config` owns every number, including the refusal to
    grant more slots than memory allows and the refusal to enable persistence into a disk budget
    that cannot hold one entry. Its ``prefix_tokens`` is a NAMED PRIOR until somebody passes a real
    tokenized count, and no cache hit rate has been measured by this repository — both facts travel
    on ``notes`` and both must reach the user."""
    if workload is None:
        return Lever(name="prompt_cache", applies=False,
                     reason=("no agent workload was declared, so ForgeLoop leaves the prompt cache "
                             "alone. Pass --workload agent to turn it on"))
    if workload is not _promptcache.Workload.AGENT:
        return Lever(
            name="prompt_cache", applies=False,
            reason=(f"the {getattr(workload, 'value', workload)} workload does not want prefix "
                    f"persistence: "
                    f"{_promptcache.WORKLOADS[workload].why}"),
        )
    try:
        plan = _promptcache.cache_config(model, config, hardware, workload,
                                         available_flags=available_flags)
    except FleetError as exc:
        return Lever(name="prompt_cache", applies=False,
                     reason=f"the prompt cache could not be sized for this configuration: {exc}")
    out = _promptcache.apply_to_config(config, plan)
    if out.key() == config.key():
        return Lever(name="prompt_cache", applies=False,
                     reason="the prompt-cache plan changes nothing about this configuration",
                     notes=tuple(plan.notes), data=plan)
    if not bool(getattr(plan.slots, "single_slot_fits", True)):
        # `solve_slots` descends to one slot and then reports whether even that fits. When it does
        # not, the plan it returns is a description of an impossible server, and applying it put
        # ForgeLoop in the position of saying "a second slot is requested so an interleaved request
        # cannot evict the prefix" in the same paragraph as "--parallel 1" and "even ONE slot does
        # not fit". The flags themselves are cheap, but a lever that reports APPLIED while its own
        # arithmetic says the configuration is out of memory is the kind of contradiction that
        # teaches a reader to stop believing the rest of the output.
        return Lever(
            name="prompt_cache", applies=False,
            reason=(f"the prompt cache was not turned on because this configuration does not fit "
                    f"as it stands: {plan.slots.reason}"),
            notes=tuple(plan.notes) + tuple(plan.limits), data=plan,
        )
    return Lever(
        name="prompt_cache", applies=True,
        reason="; ".join(plan.reasons),
        plain=(f"Remembering the unchanging start of each request — the instructions and tool "
               f"descriptions an agent resends every turn — so it does not have to be re-read every "
               f"time. On this machine re-reading it is the slowest thing that happens. ForgeLoop "
               f"has not measured how often the saved copy is actually reusable."),
        detail=(f"--cache-reuse {plan.cache_reuse}  --parallel {plan.parallel}  "
                + (f"--slot-save-path {plan.slot_save_path}  " if plan.slot_save else "")
                + f"(aggregate context {plan.aggregate_context}, prefix {plan.prefix_tokens} tokens "
                  f"{'measured' if plan.prefix_tokens_measured else 'PRIOR'})"),
        config=out, notes=tuple(plan.notes) + tuple(plan.limits), data=plan,
    )


def levers(model: ModelProfile, hardware: HardwareProfile, pref: UserPreference,
           base: InferenceConfig, weights_bytes: int, *,
           workload: Any = None, spec: Any = None,
           available_flags: Optional[Sequence[str]] = None,
           header: Any = None) -> List[Lever]:
    """Every Batch-15 lever evaluated against ``base``, in :data:`LEVER_ORDER`, WITH the refusals.

    Returns one :class:`Lever` per entry in :data:`LEVER_ORDER`, applicable or not, because "why is
    ForgeLoop not using speculative decoding" is a question the CLI has to be able to answer and it
    cannot answer it from a filtered list. Each applicable lever's ``config`` is CUMULATIVE — it
    contains every earlier lever that applied — so the last applicable entry's config is the fully
    levered configuration.

    Deterministic and pure: no clock, no randomness, no filesystem. The prompt-cache lever computes
    a slot *path* (a string) but creates nothing, and every other lever is arithmetic over the three
    profiles it was given.

    Raises :class:`~forgeloop.fleet.types.FleetError` only for an unparseable explicit ``workload``,
    which is a caller error and must not be silently defaulted."""
    resolved_workload = _workload_for(pref, workload)
    out: List[Lever] = []
    current = base
    for name in LEVER_ORDER:
        if name == "expert_offload":
            lever = _lever_expert_offload(model, hardware, current, weights_bytes,
                                          available_flags=available_flags, header=header)
        elif name == "no_mmap":
            lever = _lever_no_mmap(model, hardware, current, weights_bytes)
        elif name == "no_kv_offload":
            lever = _lever_no_kv_offload(model, hardware, current, weights_bytes,
                                         available_flags=available_flags, header=header)
        elif name == "speculative":
            lever = _lever_speculative(current, spec, available_flags)
        else:
            lever = _lever_prompt_cache(model, hardware, current, resolved_workload,
                                        available_flags=available_flags)
        out.append(lever)
        if lever.applies and lever.config is not None:
            current = lever.config
    return out


def lever_configs(model: ModelProfile, hardware: HardwareProfile, pref: UserPreference,
                  base: InferenceConfig, weights_bytes: int, *,
                  workload: Any = None, spec: Any = None,
                  available_flags: Optional[Sequence[str]] = None,
                  header: Any = None,
                  applied: Optional[List[Lever]] = None) -> List[InferenceConfig]:
    """The configurations :func:`levers` produces, in chain order, deduplicated and bounded.

    **The one intermediate that is deliberately withheld.** Expert offload with mmap still on, when
    the mmap lever went on to fire, is a configuration ForgeLoop has measured at a tenth of the
    prefill speed of the very next entry in the chain (11.2 vs 231.6 tok/s, same model, same flags,
    and 1.68 vs 2.08 on decode). Emitting
    it would spend a candidate slot and a benchmark run on a point whose answer is already known and
    whose only possible contribution to a search is to win by accident on a noisy run. Every other
    intermediate IS emitted, because the three levers after mmap are trades whose value ForgeLoop
    has not measured and whose alternative therefore has to remain in the list.

    ``applied`` is an optional out-parameter: pass a list and it is filled with the
    :class:`Lever` records, so a caller that wants both the configurations and the reasoning does
    not have to run the chain twice."""
    records = levers(model, hardware, pref, base, weights_bytes,
                     workload=workload, spec=spec, available_flags=available_flags, header=header)
    if applied is not None:
        applied.extend(records)
    by_name = {lever.name: lever for lever in records}
    mmap_fired = by_name["no_mmap"].applies

    out: List[InferenceConfig] = []
    seen = {base.key()}
    for lever in records:
        if not lever.applies or lever.config is None:
            continue
        if lever.name == "expert_offload" and mmap_fired:
            continue  # see the docstring: the known-bad intermediate
        key = lever.config.key()
        if key in seen:
            continue
        seen.add(key)
        out.append(lever.config)
        if len(out) >= LEVER_MAX:
            break
    return out


# =================================================================================================
# Autotuner neighbourhood
# =================================================================================================
#: Offload deltas the autotuner explores around a measured configuration. +-2 catches the case where
#: the screen was one or two layers optimistic (or pessimistic); +-4 gives it a second chance without
#: turning the neighbourhood into a second full search.
OFFLOAD_DELTAS: Tuple[int, ...] = (-2, 2, -4, 4)
#: Thread deltas. +-2, not +-1, because a one-thread change is usually inside run-to-run noise.
THREAD_DELTAS: Tuple[int, ...] = (-2, 2)
#: The (batch, ubatch) ladder the autotuner steps along. One step each way from the current pair.
BATCH_LADDER: Tuple[Tuple[int, int], ...] = ((256, 64), (512, 128), (1024, 256), (2048, 512), (4096, 1024))


def expand_around(config: InferenceConfig, model: ModelProfile,
                  hardware: HardwareProfile) -> List[InferenceConfig]:
    """The autotuner's local neighbourhood of ``config`` — feasible, deduplicated, deterministic.

    This is a **coordinate-descent** neighbourhood: each returned configuration differs from the
    centre along exactly ONE axis. That is a deliberate choice about how the caller's wall clock is
    spent. The full cross product of these perturbations is 4 x 2 x 2 = 16 combinations plus their
    interactions; at ~20 s a benchmark that is five minutes to explore a region the single-axis
    probes already characterize, because these axes barely interact (thread count does not change
    what fits in VRAM; batch size changes prefill, not decode). One axis at a time, measure, move.

    Order is fixed and meaningful: offload deltas first (the only axis that can move decode by an
    order of magnitude), then threads, then batch — so a caller with time for only the first few
    probes gets the ones most likely to matter.

    Note the one place this is deliberately less conservative than :func:`generate`: the thread
    neighbourhood is clamped to ``logical_cores``, not to physical cores, so it may propose an
    SMT-oversubscribed count the generator would never emit. That is the right asymmetry — the
    generator has to ASSUME (and assumes the thing that is usually true), while the autotuner
    MEASURES, and "SMT never helps" is a rule with real exceptions on some prefill-heavy workloads.

    The centre itself is never returned: the autotuner already measured it, and re-benchmarking it
    would spend the user's clock re-learning a number it holds.

    Feasibility is screened with the same coarse arithmetic the generator uses
    (:func:`screen_footprint`), sized from ``model.weights_bytes`` when the profile carries it and
    from ``params_total * bits_per_weight`` otherwise. A neighbour that does not fit is dropped
    rather than returned-and-failed.

    ``mode`` is recomputed when the offload count changes — dropping to 0 layers really is CPU_RAM
    and reaching every layer really is FULL_GPU — except for EXTREME_SSD and MOE_STREAM, which
    describe *where the weights are streamed from* rather than how many layers are resident, and are
    preserved."""
    layers_total = int(config.layers_total) or int(model.n_layers)
    weights = int(model.weights_bytes)
    if weights <= 0 and int(model.params_total) > 0:
        weights = int(model.params_total * quant_profile(model.quant).bits_per_weight / 8.0)
    special = config.mode in (ExecutionMode.EXTREME_SSD, ExecutionMode.MOE_STREAM)

    logical = int(hardware.cpu.logical_cores) or int(hardware.cpu.physical_cores) or 1
    max_fit = max_gpu_layers(model, weights, config.context, config.cache_type_k,
                             config.cache_type_v, config.ubatch, hardware)

    out: List[InferenceConfig] = []
    seen = {config.key()}

    def push(cfg: InferenceConfig) -> None:
        k = cfg.key()
        if k in seen:
            return
        est = screen_footprint(cfg, model, weights)
        # The autotuner's neighbourhood is explored on a machine we have already launched on, so the
        # user preference that gated EXTREME at generation time is not re-litigated here; we only
        # re-check that the bytes fit.
        if est.vram_bytes > vram_budget_bytes(hardware) or est.ram_bytes > ram_budget_bytes(hardware):
            return
        seen.add(k)
        out.append(cfg)

    for d in OFFLOAD_DELTAS:
        n = int(config.gpu_layers) + d
        if n < 0 or (layers_total > 0 and n > layers_total):
            continue
        if n > max_fit and n > int(config.gpu_layers):
            # Above what the screen says fits AND above where we already are: skip. Below the centre
            # is always allowed — shedding layers can only free memory.
            continue
        mode = config.mode if special else _mode_for(n, layers_total, False, False)
        push(replace(config, gpu_layers=n, mode=mode))

    for d in THREAD_DELTAS:
        t = int(config.threads) + d
        if t < 1 or t > logical:
            continue
        push(replace(config, threads=t))

    # The rung itself is offered first, which matters only when the centre sits BETWEEN rungs (a
    # hand-written config, or one an earlier autotuner left): snapping onto the ladder is then a real
    # neighbour. When the centre is already on a rung, this candidate is the centre and dedups away.
    idx = _nearest_batch_index(config.batch, config.ubatch)
    for j in (idx, idx - 1, idx + 1):
        if 0 <= j < len(BATCH_LADDER):
            batch, ubatch = BATCH_LADDER[j]
            push(replace(config, batch=batch, ubatch=ubatch))

    return out


def _nearest_batch_index(batch: int, ubatch: int) -> int:
    """Index into :data:`BATCH_LADDER` closest to ``(batch, ubatch)`` in log space.

    Log space because the ladder is geometric: 512 is as far from 256 as it is from 1024, and a
    linear distance would make every configuration look like it sits next to 4096."""
    b = max(1, int(batch))
    u = max(1, int(ubatch))
    def dist(pair: Tuple[int, int]) -> Tuple[float, int]:
        return (abs(math.log2(pair[0]) - math.log2(b)) + abs(math.log2(pair[1]) - math.log2(u)), pair[0])
    best = min(range(len(BATCH_LADDER)), key=lambda i: dist(BATCH_LADDER[i]))
    return best


__all__ = [
    "MAX_CANDIDATES", "SPINE_MAX", "CONTEXT_LADDER", "CONTEXT_FALLBACK", "USE_CASE_CONTEXT_PRIOR",
    "BATCH_PAIRS", "BATCH_LADDER", "KV_ELEMENT_BYTES", "QUANT_PRIORS",
    "OFFLOAD_DELTAS", "THREAD_DELTAS",
    "LEVER_MAX", "LEVER_ORDER", "Lever", "lever_configs", "levers",
    "available_quants", "compute_bytes", "expand_around", "generate", "has_gpu", "kv_bytes",
    "max_gpu_layers", "moe_split", "normalize_quant", "quant_profile", "ram_budget_bytes",
    "screen_footprint",
    "solver_vram_budget_bytes", "vram_budget_bytes", "weights_bytes_for_quant",
]
