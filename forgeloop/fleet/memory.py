"""Fleet memory estimator — the arithmetic that decides what physically fits.

Everything the fleet does downstream (candidate generation, ranking, autotuning, the decision to
offload 33 layers instead of 40) rests on one question: *how many bytes does this configuration
need, and in which pool do they land?* This module answers it, and it is the one place in
``forgeloop/fleet`` where being wrong is expensive in a specific, user-visible way — an
under-estimate does not produce a slightly-off number, it produces a CUDA OOM at token 1 after the
user waited ninety seconds for a 20 GB file to load. So the bias here is deliberate and uniform:
**over-estimate, never under-estimate**, and say out loud which terms are exact arithmetic and which
are calibrated priors.

**What is exact.** The KV cache is exact: llama.cpp allocates, per layer, one K tensor and one V
tensor of ``context * n_kv_heads * kv_head_dim`` elements at the configured cache type, and this
module reproduces that row-size arithmetic in integer/``Fraction`` math with no floating drift. Two
details are load-bearing and are the reason this function exists at all rather than a one-liner:

  1. **Grouped-query attention means ``n_kv_heads``, not ``n_heads``.** Using ``n_heads`` is the
     single most common estimator bug in the wild, and it is not a rounding error: Llama-3-70B has
     64 query heads and 8 KV heads, so the naive formula inflates its cache by exactly 8x — 2.5 GB
     of real cache reported as 20 GB, which makes the planner refuse configurations that would have
     run comfortably. :attr:`ModelProfile.kv_head_dim` is used for the per-head dimension because
     several architectures set a head dim that is *not* ``n_embd / n_heads``.
  2. **K and V are sized separately.** There is no blanket factor of 2, because llama.cpp accepts
     ``--cache-type-k`` and ``--cache-type-v`` independently and the asymmetric setting (K at
     ``q8_0``, V at ``f16``) is a real, commonly-recommended configuration. A ``2 *`` in this
     formula would silently mis-size it.

Quantized KV types are handled through :data:`KV_TYPE_BITS`, whose values carry block-scale
overhead exactly the way weight quants do: a ``q8_0`` block is 32 values in 32 bytes plus one f16
scale = 34 bytes = **8.5** bits per element, not 8. ``q4_0`` is 4.5, not 4. Treating them as round
numbers under-estimates by ~6% at q8_0 and ~12% at q4_0 — again in the dangerous direction.

**What is an approximation, and calibrated which way.** :func:`compute_buffer_bytes` is the honest
weak point of this module. llama.cpp's compute buffer is whatever its graph allocator decides after
reusing scratch across nodes, which depends on the build, the backend, the fused-op set and the
graph topology; it cannot be derived from the config alone. So this module models it *explicitly*
from three named terms (logits, attention scratch, per-layer activations) whose shapes are right
even when their constants are approximate, and every constant is chosen at the high end of what
real builds report. Expect this term to over-state a real llama.cpp run, sometimes by tens of
percent. That is the intended direction, and the benchmark stage — which measures the real peak —
is what replaces the guess with a fact.

:func:`runtime_overhead_bytes` is likewise a table of per-backend priors, not a measurement. A CUDA
context costs a few hundred MiB of VRAM before a single weight is loaded, and a planner that ignores
that will confidently fill a 12 GB card with 12 GB of model.

**Weights prefer reality.** :func:`weights_bytes` uses the real file size whenever one is known
(the resolver reads it from the GGUF listing or from ``stat``) and falls back to
``params x bits-per-weight / 8`` only when it is not — and it records *which*, because a k-quant
file's true size depends on a per-tensor mixture recipe that a single bits-per-weight number can
only approximate. The estimate carries that provenance into ``MemoryEstimate.breakdown`` under
``weights_from_file_size`` (1 = measured file size, 0 = derived from a prior), so the CLI can print
"18.3 GB (file)" versus "18.3 GB (estimated)" instead of asserting both with equal confidence.

**Honest limitations, stated plainly.**

  * The per-layer weight split assumes every repeating layer is the same size. Real GGUFs quantize
    some tensors differently (``output.weight`` and ``token_embd.weight`` are routinely kept at a
    higher precision than the body), and the first/last layers can differ. Per-tensor accuracy would
    require reading the GGUF tensor table — which the resolver can do — and this module would then
    happily take the real number via ``file_size``/``ModelProfile.weights_bytes``.
  * The compute buffer ignores fused kernels, backend-specific graph optimisations and the
    allocator's reuse. It is a shape-correct upper bound, not a prediction.
  * Nothing here accounts for memory fragmentation, another process starting mid-run, or a driver
    that reserves VRAM behind the OS's back. Those are the margin policy's job
    (:mod:`forgeloop.fleet.feasibility`), not the estimator's — this module reports *demand*, and
    feasibility compares it against a deliberately-shrunk *capacity*.
  * ``MOE_STREAM`` is the least-validated branch: it models the resident set as the active-parameter
    fraction of the file, which is the right physics for expert streaming but has not been measured
    against a real MoE offload run on this codebase.

Pure stdlib, no I/O, no imports outside :mod:`forgeloop.fleet.types` / :mod:`forgeloop.fleet.util`,
and deterministic — the same inputs always produce byte-identical output, because a planner that
silently changes its mind between runs is unfalsifiable.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, Optional, Tuple, Union

from forgeloop.fleet.types import (
    ExecutionMode,
    FleetError,
    HardwareProfile,
    InferenceConfig,
    MemoryEstimate,
    ModelProfile,
    QuantProfile,
)
from forgeloop.fleet.util import MIB, clamp

# =============================================================================================
# Bit-width tables
# =============================================================================================

#: Bits per element for every type llama.cpp accepts as a KV cache type.
#:
#: These are NOT round numbers, and that is the point: a block-quantized type stores per-block
#: scales alongside the quantized values, and the scale bytes are real memory. Derivations (all
#: block size 32, all scales f16):
#:
#:   ``q8_0``  32 bytes of data + 2 bytes scale                = 34/32 bytes = **8.5** bits
#:   ``q5_1``  16 nibbles + 4 bytes high bits + 2 scale + 2 min = 24/32 bytes = **6.0** bits
#:   ``q5_0``  16 nibbles + 4 bytes high bits + 2 scale         = 22/32 bytes = **5.5** bits
#:   ``q4_1``  16 bytes of nibbles + 2 scale + 2 min            = 20/32 bytes = **5.0** bits
#:   ``q4_0``  16 bytes of nibbles + 2 scale                    = 18/32 bytes = **4.5** bits
#:
#: The float types are exact by definition. ``iq4_nl`` is included because recent llama.cpp accepts
#: it for the cache; it is a 4-bit non-linear codebook plus an f16 scale, so 4.5 bits like q4_0.
#:
#: Membership in this table is also the compatibility rule used by
#: :mod:`forgeloop.fleet.feasibility`: a cache type that is not here is one llama.cpp will reject.
KV_TYPE_BITS: Dict[str, float] = {
    "f32": 32.0,
    "f16": 16.0,
    "bf16": 16.0,
    "q8_0": 8.5,
    "q5_1": 6.0,
    "q5_0": 5.5,
    "q4_1": 5.0,
    "q4_0": 4.5,
    "iq4_nl": 4.5,
}

#: Effective bits-per-weight for whole GGUF *files*, used only when the real file size is unknown.
#:
#: Two different kinds of number live in this table and the difference matters. The uniform types
#: (``f32``/``f16``/``bf16``/``q8_0``/``q4_0``/``q4_1``/``q5_0``/``q5_1``) are exact block
#: arithmetic, identical to :data:`KV_TYPE_BITS`. The k-quant and i-quant *file* names
#: (``q4_K_M``, ``q6_K``, ``iq3_xxs``, ...) are NOT a single block layout — they are llama.cpp
#: quantization *recipes* that assign different types to different tensors (attention V and the
#: feed-forward down projection get a wider type; ``output.weight`` is usually kept at q6_K). The
#: value here is the whole-file average those recipes produce on Llama-family models, as published
#: by llama.cpp's quantization table.
#:
#: **Therefore: for mixed recipes these are PRIORS, not arithmetic.** A different architecture — a
#: different attention/FFN ratio, a much larger vocabulary, an MoE — shifts the mixture and shifts
#: the average, by a few percent typically and by more for small models with big embeddings. Any
#: size derived from this table must be presented as an estimate, which is exactly what
#: :func:`weights_bytes_detailed` reports through :attr:`WeightsEstimate.measured`.
QUANT_BITS_PER_WEIGHT: Dict[str, float] = {
    # -- exact, uniform block layouts ---------------------------------------------------------
    "f32": 32.0,
    "f16": 16.0,
    "bf16": 16.0,
    "q8_0": 8.5,
    "q5_1": 6.0,
    "q5_0": 5.5,
    "q4_1": 5.0,
    "q4_0": 4.5,
    # -- mixed k-quant recipes (whole-file averages; PRIORS) ------------------------------------
    "q8_k": 8.5,
    "q6_k": 6.5625,
    "q5_k_m": 5.68,
    "q5_k_s": 5.52,
    "q5_k": 5.68,
    "q4_k_m": 4.85,
    "q4_k_s": 4.58,
    "q4_k": 4.85,
    "q3_k_l": 4.27,
    "q3_k_m": 3.91,
    "q3_k_s": 3.50,
    "q3_k": 3.91,
    "q2_k_s": 2.96,
    "q2_k": 3.35,
    # -- mixed i-quant recipes (importance-matrix; PRIORS) --------------------------------------
    "iq4_nl": 4.5,
    "iq4_xs": 4.25,
    "iq3_m": 3.66,
    "iq3_s": 3.44,
    "iq3_xs": 3.30,
    "iq3_xxs": 3.06,
    "iq2_m": 2.70,
    "iq2_s": 2.50,
    "iq2_xs": 2.31,
    "iq2_xxs": 2.06,
    "iq1_m": 1.75,
    "iq1_s": 1.56,
}

# =============================================================================================
# Compute-buffer model constants
#
# Every constant below is a NAMED PRIOR. None of them was measured by this repository; they are
# chosen at the high end of what real llama.cpp builds report, because this term is the one whose
# under-estimate produces an OOM at the first token rather than a wrong number in a table.
# =============================================================================================

#: llama.cpp materializes logits as f32. One float per vocabulary entry per token that produces an
#: output.
LOGITS_BYTES_PER_ELEMENT: int = 4

#: The KQ score matrix and its softmax scratch, in bytes per (query token, key position, head).
#: f32 is the conservative choice — some builds keep the scores in f16.
ATTENTION_SCORE_BYTES: int = 4

#: With flash attention the KQ matrix is never materialized; what remains is the per-head
#: accumulator (O and the running max/sum), modelled as this many f32 tensors of shape
#: ``[ubatch, n_heads, kv_head_dim]``.
FLASH_ATTN_ACCUMULATOR_TENSORS: int = 2

#: The attention mask survives flash attention (it is passed to the kernel) and is f16, so the FA
#: path still grows with context — 64x more slowly than the non-FA path, not for free.
FLASH_ATTN_MASK_BYTES_PER_ELEMENT: int = 2

#: Live per-token activation bytes per embedding element, across the whole graph. A transformer
#: block holds several f32 tensors of shape ``[ubatch, n_embd]`` alive at once (residual, the
#: normalized copy, the attention output, the FFN gate/up intermediates projected back down).
#: 32 bytes = eight live f32 tensors — a prior, not a count taken from a real graph dump.
ACTIVATION_BYTES_PER_EMBD_ELEMENT: int = 32

#: Host->device staging for the input embeddings of a whole logical batch (f32).
INPUT_STAGING_BYTES_PER_EMBD_ELEMENT: int = 4

#: Fixed graph overhead: tensor metadata, node lists, allocator bookkeeping and the slack the
#: backend allocator leaves between buffers. A prior.
GRAPH_SCRATCH_BYTES: int = 32 * MIB

#: A floor for the whole compute term. Even a tiny model with a tiny ubatch does not get a
#: compute buffer of a few kilobytes in practice.
COMPUTE_BUFFER_FLOOR_BYTES: int = 64 * MIB

# =============================================================================================
# Runtime / backend fixed costs
#
# What a process pays before a single weight lands. Per-backend named constants, all priors.
# =============================================================================================

#: A CUDA primary context plus the cuBLAS handle and the resident kernel images. This is charged to
#: **VRAM** and it is large: on a 8 GB card it is ~4% of the whole device, gone before the model
#: starts loading. Observed values across driver versions cluster in the 250-400 MiB range.
CUDA_CONTEXT_BYTES: int = 300 * MIB

#: ROCm/HIP is charged more than CUDA because hipBLASLt ships fat binaries covering several GPU
#: architectures and the runtime keeps the matching kernel images resident.
ROCM_CONTEXT_BYTES: int = 400 * MIB

#: Metal has no separate device context (memory is unified), but the compiled shader library, the
#: command queue and the in-flight command buffers are real allocations out of the same pool.
METAL_CONTEXT_BYTES: int = 128 * MIB

#: Vulkan: the device, the compiled pipeline cache and the descriptor pools.
VULKAN_CONTEXT_BYTES: int = 192 * MIB

#: SYCL/oneAPI, sized like CUDA — a queue plus resident kernel bundles.
SYCL_CONTEXT_BYTES: int = 300 * MIB

#: CPU-only: the thread pool, the ggml scratch arena and allocator slack.
CPU_RUNTIME_BYTES: int = 64 * MIB

#: An unrecognised backend name. Charged at the CUDA level rather than the CPU level, because
#: guessing low on an unknown accelerator is the failure mode this module refuses to have.
UNKNOWN_BACKEND_BYTES: int = 300 * MIB

#: Host-side process cost charged in EVERY mode: the server binary, the tokenizer and vocabulary,
#: the HTTP layer, per-slot sampling state and allocator slack. Independent of where the weights
#: live, which is why it is separate from the backend table above.
HOST_PROCESS_BYTES: int = 192 * MIB

# =============================================================================================
# Splitting / streaming policy constants
# =============================================================================================

#: The largest fraction of a weight file we are willing to attribute to the non-repeating tensors
#: (``token_embd.weight`` + ``output.weight``) when splitting by layer.
#:
#: Why a cap exists: attributing MORE bytes to the non-layer tensors shrinks the per-layer figure,
#: which makes every offloaded layer look cheaper, which UNDER-estimates VRAM — the dangerous
#: direction. For a small model with a huge vocabulary the naive ``2 * vocab * n_embd`` estimate can
#: exceed a third of the file, so it is clamped here.
MAX_NON_LAYER_FRACTION: float = 0.30

#: Assumed number of vocabulary-sized matrices in a file (``token_embd`` + ``output``). Models that
#: tie their embeddings have one; most modern code models have two.
NON_LAYER_MATRICES: int = 2

#: In ``EXTREME_SSD``, the fraction of TOTAL system RAM the OS page cache is assumed to be able to
#: hold for the mmap'd weight file while everything else on the machine keeps running. A prior.
EXTREME_RESIDENT_FRACTION: float = 0.60

#: Context sizing granularity. llama.cpp pads the KV cache to a multiple of 256 (it is also the
#: unit that keeps the attention kernels on their fast path), so a context of 4000 costs the same
#: as 4096 and reporting 4000 would be a lie of precision.
CONTEXT_GRANULARITY: int = 256

#: The smallest context worth reporting. Below this a chat template plus a system prompt does not
#: fit and the endpoint is not usable for anything.
MIN_CONTEXT: int = 512

BitsLike = Union[int, float, str, QuantProfile]


# =============================================================================================
# Bit-width resolution
# =============================================================================================
def _as_half_bit_fraction(bits: float) -> Fraction:
    """Snap a bit width to the nearest half bit and return it as an exact :class:`Fraction`.

    Every ggml type is a multiple of half a bit (8.5, 6.5625 is the one exception and it is a
    weights-only recipe, never a cache type), so half-bit resolution loses nothing for the KV path
    and buys exact integer arithmetic: sizes computed as ``Fraction`` never drift, and
    :func:`max_context_for` inverts them without an off-by-one at the boundary."""
    value = float(bits)
    if not math.isfinite(value) or value <= 0.0:
        raise FleetError(f"memory: bit width must be a positive finite number (got {bits!r})")
    return Fraction(int(round(value * 2)), 2)


def _bits_fraction(bits: float) -> Fraction:
    """Exact :class:`Fraction` for an arbitrary bits-per-*weight* value.

    The weights path cannot snap to half bits the way the KV path can: k-quant recipe averages are
    values like 6.5625 (q6_K) and 4.85 (q4_K_M), and rounding them to 6.5 / 5.0 would move a 70B
    model's estimated size by a gigabyte. ``limit_denominator`` recovers the intended rational from
    the binary float (6.5625 -> 105/16) so the multiplication stays exact."""
    value = float(bits)
    if not math.isfinite(value) or value <= 0.0:
        raise FleetError(f"memory: bits per weight must be a positive finite number (got {bits!r})")
    return Fraction(value).limit_denominator(10000)


def _normalize_type_name(name: str) -> str:
    """Canonical lowercase form of a ggml type / quant name (``"-Q4_K_M"`` -> ``"q4_k_m"``).

    Leading dashes are stripped because these names are copied out of command lines as often as out
    of metadata, and a stray ``-`` should not be the reason a config is rejected."""
    return str(name).strip().lstrip("-").lower()


def kv_bits(kind: BitsLike) -> float:
    """Bits per element for a KV cache type name, or a bit count passed straight through.

    Accepts a type name (``"q8_0"``), a :class:`QuantProfile`, or a raw number of bits — which is
    why :func:`kv_cache_bytes` can be called both as ``kv_bits_k=16`` and as ``kv_bits_k="q8_0"``.
    Raises :class:`FleetError` for a name llama.cpp does not accept as a cache type, listing the
    ones it does; silently defaulting an unknown type to f16 would produce an estimate for a
    configuration that cannot launch."""
    if isinstance(kind, QuantProfile):
        return float(kind.bits_per_weight)
    if isinstance(kind, bool):
        raise FleetError(f"memory: {kind!r} is not a KV cache type or a bit width")
    if isinstance(kind, (int, float)):
        return float(kind)
    name = _normalize_type_name(kind)
    if name in KV_TYPE_BITS:
        return KV_TYPE_BITS[name]
    raise FleetError(
        f"memory: {kind!r} is not a KV cache type llama.cpp accepts "
        f"(known: {', '.join(sorted(KV_TYPE_BITS))})"
    )


def bits_per_weight(quant: BitsLike) -> float:
    """Effective bits per weight for a quantization name, profile, or raw bit count.

    Prefers an explicit :class:`QuantProfile` (the catalog owns the canonical, possibly-measured
    numbers); :data:`QUANT_BITS_PER_WEIGHT` is the self-contained fallback so that sizing a model
    never requires the catalog to have loaded. For mixed k-/i-quant recipes the returned value is a
    PRIOR — see the table's documentation."""
    if isinstance(quant, QuantProfile):
        if float(quant.bits_per_weight) <= 0.0:
            raise FleetError(f"memory: QuantProfile {quant.name!r} has no bits_per_weight")
        return float(quant.bits_per_weight)
    if isinstance(quant, bool):
        raise FleetError(f"memory: {quant!r} is not a quantization or a bit width")
    if isinstance(quant, (int, float)):
        return float(quant)
    name = _normalize_type_name(quant)
    if name in QUANT_BITS_PER_WEIGHT:
        return QUANT_BITS_PER_WEIGHT[name]
    raise FleetError(
        f"memory: unknown quantization {quant!r} "
        f"(known: {', '.join(sorted(QUANT_BITS_PER_WEIGHT))})"
    )


def _bytes_for(n_elements: int, bits: Fraction) -> int:
    """Exact byte cost of ``n_elements`` values at ``bits`` bits each, rounded UP to a whole byte.

    Exact ``Fraction`` arithmetic, then a single ceiling. Rounding up matches ggml (a partial block
    is still a whole block) and keeps the round-trip in :func:`max_context_for` honest."""
    if n_elements < 0:
        raise FleetError(f"memory: element count must be >= 0 (got {n_elements})")
    return int(math.ceil(Fraction(int(n_elements)) * bits / 8))


# =============================================================================================
# KV cache
# =============================================================================================
def _kv_dims(model: ModelProfile) -> Tuple[int, int, int]:
    """``(n_layers, n_kv_heads, kv_head_dim)`` for KV sizing, or raise if the model cannot be sized.

    **``n_kv_heads``, never ``n_heads``** — this is the whole reason the helper exists. Grouped-query
    attention shares one KV head across several query heads, so a Llama-3-70B (64 query heads, 8 KV
    heads) has a cache 8x smaller than the naive formula claims. When ``n_kv_heads`` is absent from
    the metadata we fall back to ``n_heads``, which is the *multi-head* case and therefore the
    conservative direction: for a true MHA model it is correct, and for a GQA model whose metadata
    forgot to say so it over-estimates rather than under-estimates.

    A missing ``n_layers`` or a zero ``kv_head_dim`` raises :class:`FleetError` rather than
    returning 0: per :class:`ModelProfile`, an unknown head dimension means "cannot size the KV
    cache", and treating "unknown" as "free" is how a planner produces a config that OOMs."""
    n_layers = int(model.n_layers)
    kv_heads = int(model.n_kv_heads) or int(model.n_heads)
    head_dim = int(model.kv_head_dim)
    missing = []
    if n_layers <= 0:
        missing.append("n_layers")
    if kv_heads <= 0:
        missing.append("n_kv_heads/n_heads")
    if head_dim <= 0:
        missing.append("head_dim (or n_embd/n_heads)")
    if missing:
        raise FleetError(
            f"memory: cannot size the KV cache for {model.repo_id or model.name or 'model'!r} — "
            f"missing {', '.join(missing)}"
        )
    return n_layers, kv_heads, head_dim


def kv_cache_sides(
    model: ModelProfile,
    context: int,
    *,
    kv_bits_k: BitsLike = 16,
    kv_bits_v: BitsLike = 16,
    parallel: int = 1,
) -> Tuple[int, int]:
    """``(k_bytes, v_bytes)`` — the two halves of the cache, sized independently.

    Exposed separately from :func:`kv_cache_bytes` so callers (and the CLI breakdown) can show the
    asymmetry when K and V use different types, which is a configuration llama.cpp supports and
    users are routinely advised to adopt (``-ctk q8_0 -ctv f16``)."""
    ctx = int(context)
    if ctx <= 0:
        raise FleetError(f"memory: context must be >= 1 (got {context})")
    par = int(parallel)
    if par < 1:
        raise FleetError(f"memory: parallel must be >= 1 (got {parallel})")
    n_layers, kv_heads, head_dim = _kv_dims(model)
    elements_per_side = n_layers * ctx * kv_heads * head_dim * par
    k = _bytes_for(elements_per_side, _as_half_bit_fraction(kv_bits(kv_bits_k)))
    v = _bytes_for(elements_per_side, _as_half_bit_fraction(kv_bits(kv_bits_v)))
    return k, v


def kv_cache_bytes(
    model: ModelProfile,
    context: int,
    *,
    kv_bits_k: BitsLike = 16,
    kv_bits_v: BitsLike = 16,
    parallel: int = 1,
) -> int:
    """Exact bytes of KV cache llama.cpp will allocate for ``context`` tokens.

    The formula, per side::

        per_side = n_layers * context * n_kv_heads * kv_head_dim * bytes_per_element * parallel

    and the total is ``K + V`` with the two sides computed **separately** — there is no blanket
    factor of 2, because ``--cache-type-k`` and ``--cache-type-v`` are independent flags and the
    asymmetric setting (K quantized, V left at f16) is real and common.

    **``n_kv_heads``, not ``n_heads``.** Grouped-query attention shares KV heads across query heads;
    using ``n_heads`` inflates a 70B GQA model's cache by exactly the group ratio (8x for
    Llama-3-70B). It is the most common estimator bug there is and this function exists to not have
    it. See :func:`_kv_dims` for the fallback when the metadata omits ``n_kv_heads``.

    ``kv_bits_k`` / ``kv_bits_v`` accept either a bit count (``16``) or a ggml type name
    (``"q8_0"``) resolved through :data:`KV_TYPE_BITS`. Those bit widths carry block-scale overhead
    exactly like weight quants — ``q8_0`` is 8.5 bits per element, not 8, because each 32-value
    block also stores an f16 scale.

    ``parallel`` is the number of concurrent sequence slots, and ``context`` here is the
    **per-sequence** window, so the total scales with their product. Note that llama.cpp's ``-c``
    flag is the *aggregate* context that its ``--parallel`` slots divide between them: a caller
    passing a raw ``-c`` value should leave ``parallel=1`` and a caller thinking in per-slot windows
    should pass both.

    Raises :class:`FleetError` if the model lacks the fields needed to size a cache."""
    k, v = kv_cache_sides(
        model, context, kv_bits_k=kv_bits_k, kv_bits_v=kv_bits_v, parallel=parallel
    )
    return k + v


# =============================================================================================
# Weights
# =============================================================================================
@dataclass(frozen=True)
class WeightsEstimate:
    """Weight bytes plus the provenance of that number.

    ``measured`` is True only when ``bytes`` came from a real file size (a directory listing or a
    ``stat``). When it is False the number came from ``params x bits-per-weight``, where the
    bits-per-weight for a mixed k-quant recipe is itself a prior — an estimate on top of an
    estimate, and output text must say so."""

    bytes: int
    basis: str
    measured: bool
    note: str = ""


def weights_bytes_detailed(
    model: ModelProfile,
    quant: Optional[BitsLike] = None,
    file_size: Optional[int] = None,
) -> WeightsEstimate:
    """Weight bytes with provenance. Prefers a real file size; falls back to params x bpw.

    The ladder, best first:

      1. ``file_size`` passed by the caller — the resolver stat'ed the file or read the size from
         the hub listing. This is a fact.
      2. ``model.weights_bytes`` — the same fact, recorded on the profile earlier in the pipeline.
      3. ``params_total * bits_per_weight / 8`` — arithmetic over a table whose k-quant entries are
         whole-file averages, i.e. a prior. Accurate to a few percent for Llama-shaped models and
         less accurate the further a model is from that shape.

    The real size is preferred *even though* it includes GGUF metadata and alignment padding the
    computed figure omits, because those bytes are also really allocated: llama.cpp mmaps or reads
    the whole file.

    MoE note: this is ``params_total``, never ``params_active``. Every expert's weights must be
    resident (or at least mapped) to be routed to; only bandwidth-per-token scales with the active
    parameters."""
    if file_size is not None and int(file_size) > 0:
        return WeightsEstimate(int(file_size), "file_size", True, "real file size")
    if int(model.weights_bytes) > 0:
        return WeightsEstimate(
            int(model.weights_bytes), "model.weights_bytes", True, "file size recorded on the model"
        )
    params = int(model.params_total)
    if params <= 0:
        raise FleetError(
            f"memory: cannot size the weights for {model.repo_id or model.name or 'model'!r} — "
            "no file size and no params_total"
        )
    name = quant if quant is not None else (model.quant or None)
    if name is None:
        raise FleetError(
            f"memory: cannot size the weights for {model.repo_id or model.name or 'model'!r} — "
            "no file size and no quantization to compute one from"
        )
    bpw = bits_per_weight(name)
    total = _bytes_for(params, _bits_fraction(bpw))
    label = name.name if isinstance(name, QuantProfile) else str(name)
    return WeightsEstimate(
        total,
        "params_x_bits_per_weight",
        False,
        f"estimated from {params} params at {bpw} bits/weight ({label})",
    )


def weights_bytes(
    model: ModelProfile,
    quant: Optional[BitsLike] = None,
    file_size: Optional[int] = None,
) -> int:
    """Bytes of weights. Prefers the real file size; falls back to ``params * bpw / 8``.

    Thin wrapper over :func:`weights_bytes_detailed` for call sites that only want the number. Use
    the detailed form whenever the answer will be shown to a user, so "measured" and "estimated"
    can be printed differently — :func:`estimate` records the distinction in
    ``MemoryEstimate.breakdown["weights_from_file_size"]``."""
    return weights_bytes_detailed(model, quant, file_size).bytes


def _non_layer_bytes(model: ModelProfile, total: int, bpw: Optional[float]) -> int:
    """Bytes attributed to the non-repeating tensors: ``token_embd.weight`` + ``output.weight``.

    They matter because llama.cpp's ``--n-gpu-layers`` counts *repeating* layers: ``-ngl n_layer``
    leaves the output tensor on the CPU and ``-ngl n_layer+1`` moves it to the GPU. On a
    large-vocabulary model that tensor is a gigabyte-class object, so ignoring it mis-places a
    gigabyte.

    Estimated as ``NON_LAYER_MATRICES * vocab * n_embd`` at the file's average bits-per-weight, then
    clamped to :data:`MAX_NON_LAYER_FRACTION` of the file. The clamp is the safety direction:
    over-attributing to non-layer tensors would shrink the per-layer cost and make offloading look
    cheaper than it is. Real files also keep ``output.weight`` at a wider type than the body, which
    this deliberately does not model — the resolver's per-tensor read is where that accuracy belongs.
    """
    vocab = int(model.vocab_size)
    n_embd = int(model.n_embd)
    if vocab <= 0 or n_embd <= 0 or total <= 0:
        return 0
    if bpw is None or bpw <= 0:
        return 0
    raw = _bytes_for(NON_LAYER_MATRICES * vocab * n_embd, _bits_fraction(bpw))
    return int(min(raw, int(total * MAX_NON_LAYER_FRACTION)))


# =============================================================================================
# Compute buffer
# =============================================================================================
def compute_buffer_terms(
    model: ModelProfile,
    batch: int,
    ubatch: int,
    context: int,
    flash_attn: bool,
) -> Dict[str, int]:
    """The named line items of the compute buffer, so the CLI can print the arithmetic.

    Keys: ``compute_logits``, ``compute_attention``, ``compute_activations``, ``compute_input``,
    ``compute_graph``. See :func:`compute_buffer_bytes` for what each term models and how confident
    we are in it (answer: shape-confident, constant-approximate, calibrated high)."""
    ub = max(1, int(ubatch))
    ba = max(1, int(batch), ub)
    ctx = max(1, int(context))
    n_embd = max(0, int(model.n_embd))
    n_heads = max(1, int(model.n_heads) or 1)
    head_dim = max(0, int(model.kv_head_dim))
    vocab = max(0, int(model.vocab_size))

    logits = ub * vocab * LOGITS_BYTES_PER_ELEMENT
    if flash_attn:
        # No KQ matrix is ever materialized: the kernel streams keys and keeps only the running
        # accumulator. What survives is the f16 mask, which still grows with context.
        accumulator = ub * n_heads * head_dim * LOGITS_BYTES_PER_ELEMENT * FLASH_ATTN_ACCUMULATOR_TENSORS
        mask = ub * ctx * FLASH_ATTN_MASK_BYTES_PER_ELEMENT
        attention = accumulator + mask
    else:
        # The full [n_kv, ubatch, n_heads] score matrix plus its softmax scratch. This is the term
        # that makes long context without flash attention impossible, and it is not an artifact of
        # the model: 512 x 65536 x 32 x 4 really is 4 GB.
        attention = ub * ctx * n_heads * ATTENTION_SCORE_BYTES
    activations = ub * n_embd * ACTIVATION_BYTES_PER_EMBD_ELEMENT
    staging = ba * n_embd * INPUT_STAGING_BYTES_PER_EMBD_ELEMENT
    return {
        "compute_logits": int(logits),
        "compute_attention": int(attention),
        "compute_activations": int(activations),
        "compute_input": int(staging),
        "compute_graph": int(GRAPH_SCRATCH_BYTES),
    }


def compute_buffer_bytes(
    model: ModelProfile,
    batch: int,
    ubatch: int,
    context: int,
    flash_attn: bool,
) -> int:
    """Activation / logits / graph scratch for one forward pass. **This term is an APPROXIMATION.**

    Say it plainly, because the honesty is the feature: llama.cpp's compute buffer is whatever its
    graph allocator settles on after reusing scratch between nodes, and that depends on the build,
    the backend, the fused-operator set and the graph shape. It cannot be derived from the config.
    What *can* be derived is the shape of the dominant terms, and this function models them
    explicitly rather than applying a fudge factor to the weights:

    * **logits** — ``ubatch * vocab * 4``. The worst case, where every token in the micro-batch
      produces logits (prefill with ``logits_all``, or a speculative-decoding verify step). During
      ordinary decoding only the last token does, so this over-states — intentionally. On a
      128k-vocabulary model at ubatch 512 it is 262 MB and it dominates everything else.
    * **attention scratch** — without flash attention, the full ``[context, ubatch, n_heads]`` score
      matrix in f32. With ``flash_attn`` on, the score matrix is never materialized and the term
      collapses to a per-head accumulator plus the attention mask. The mask survives — it is passed
      to the kernel — but it is f16 and has no head dimension, so it costs about ``1/(2*n_heads)``
      of the score matrix: a ~40-60x reduction at long context on a 32-head model, not the infinite
      one the phrase "flash attention removes the KQ matrix" suggests. It is still the single
      largest lever the planner has for long context.
    * **per-layer activations** — ``ubatch * n_embd * 32``, i.e. about eight live f32 tensors of
      one token-embedding each. Not multiplied by ``n_layers``: llama.cpp reuses one graph scratch
      arena across layers, which is exactly why the buffer does not scale with depth.
    * **input staging** and a fixed **graph overhead**, both small.

    The whole result is floored at :data:`COMPUTE_BUFFER_FLOOR_BYTES` and **calibrated to be
    conservative — to over-estimate rather than under-estimate — because an under-estimate here is
    what produces a CUDA OOM at token 1**, after the user has already waited out a 20 GB load. An
    over-estimate merely costs some context. The benchmark stage measures the real peak and should
    be trusted over this number whenever it exists."""
    terms = compute_buffer_terms(model, batch, ubatch, context, flash_attn)
    return max(COMPUTE_BUFFER_FLOOR_BYTES, sum(terms.values()))


# =============================================================================================
# Runtime overhead
# =============================================================================================
_BACKEND_OVERHEAD: Dict[str, int] = {
    "cuda": CUDA_CONTEXT_BYTES,
    "cublas": CUDA_CONTEXT_BYTES,
    "nvidia": CUDA_CONTEXT_BYTES,
    "rocm": ROCM_CONTEXT_BYTES,
    "hip": ROCM_CONTEXT_BYTES,
    "hipblas": ROCM_CONTEXT_BYTES,
    "metal": METAL_CONTEXT_BYTES,
    "mps": METAL_CONTEXT_BYTES,
    "vulkan": VULKAN_CONTEXT_BYTES,
    "opencl": VULKAN_CONTEXT_BYTES,
    "sycl": SYCL_CONTEXT_BYTES,
    "oneapi": SYCL_CONTEXT_BYTES,
    "cpu": CPU_RUNTIME_BYTES,
    "blas": CPU_RUNTIME_BYTES,
    "openblas": CPU_RUNTIME_BYTES,
    "none": CPU_RUNTIME_BYTES,
    "": CPU_RUNTIME_BYTES,
}


def runtime_overhead_bytes(backend: str) -> int:
    """Fixed cost of bringing up ``backend``, before a single weight is loaded.

    This is not bookkeeping — it is the difference between a plan that loads and one that does not.
    A CUDA primary context plus cuBLAS and the resident kernel images costs a few hundred MiB of
    **VRAM** on their own (:data:`CUDA_CONTEXT_BYTES`), which on an 8 GB card is 4% of the device
    gone before the model is touched. ROCm is charged more (fat kernel binaries), Metal less (no
    separate device context — but the shader library and command buffers still come out of the same
    unified pool), CPU least.

    Unknown backend names are charged at the accelerator level rather than the CPU level: guessing
    low on hardware we do not recognise is precisely the failure this module refuses to have.

    Every number in the table is a NAMED PRIOR from observed deployments, not a measurement made by
    this repository."""
    return _BACKEND_OVERHEAD.get(_normalize_type_name(backend), UNKNOWN_BACKEND_BYTES)


# =============================================================================================
# Config helpers
# =============================================================================================
_TRUEISH = {"", "1", "true", "yes", "on", "y"}
_FALSEISH = {"0", "false", "no", "off", "n"}


def normalize_extra_key(name: str) -> str:
    """The canonical form of an ``extra`` key: no leading dashes, underscores folded to dashes.

    ``InferenceConfig.extra`` is written by four different producers and they do not agree on
    spelling. :mod:`forgeloop.fleet.candidates` writes bare underscored names (``cpu_moe``,
    ``no_kv_offload``); :mod:`forgeloop.fleet.placement` writes literal llama.cpp spellings so its
    output can be dropped into a command line (``--n-cpu-moe``); a hand-edited config file uses
    whichever the author typed. Folding all of them to one form here is what lets every reader see
    every writer, and it is the fix for a real class of silent bug: before this existed,
    ``{"--no-kv-offload": ""}`` was invisible to :func:`estimate`, which then charged the whole KV
    cache to VRAM for a configuration that had explicitly asked for the opposite."""
    return name.strip().lstrip("-").replace("_", "-").lower()


def extra_value(config: InferenceConfig, *names: str) -> Optional[str]:
    """First value in ``config.extra`` matching any of ``names``, spelling-insensitively.

    ``None`` means no spelling of any name is present, which callers must distinguish from a
    present-but-empty value: an empty value is how a boolean switch is stored."""
    wanted = {normalize_extra_key(n) for n in names}
    for key, value in config.extra.items():
        if normalize_extra_key(key) in wanted:
            return str(value)
    return None


def extra_flag(config: InferenceConfig, *names: str) -> bool:
    """Is one of these llama.cpp boolean flags set in ``config.extra``?

    ``extra`` holds runtime flags as strings, and a boolean flag is conventionally stored with an
    empty value (``{"no-kv-offload": ""}``) — so *presence* means true unless the value is
    explicitly falsey. Every spelling of a name is accepted (see :func:`normalize_extra_key`),
    because the dashed, undashed and underscored conventions all coexist in this package and in
    every config file that has ever been hand-edited.

    Public because :mod:`forgeloop.fleet.placement` and :mod:`forgeloop.fleet.promptcache` read the
    same ``extra`` dict and must read it identically. They used to keep private mirrors of this
    function with a comment explaining that the copies had to stay in sync; two of the three copies
    had already drifted (neither accepted a leading ``--``)."""
    value = extra_value(config, *names)
    if value is None:
        return False
    return value.strip().lower() not in _FALSEISH


#: Backwards-compatible private alias. This module's own call sites predate the public spelling.
_extra_flag = extra_flag


#: How a slot count is spelled in ``extra``. The KV cache scales with it, so a reader that
#: recognised a spelling the estimator did not would size a different server.
PARALLEL_KEYS: Tuple[str, ...] = ("parallel", "np", "n_parallel")


def parallel_slots(config: InferenceConfig) -> Optional[int]:
    """Concurrent sequence slots declared in ``config.extra``, or ``None`` when none is.

    ``None`` rather than 1 for "not declared", because :mod:`forgeloop.fleet.promptcache` must tell
    "the user asked for one slot" apart from "the user asked for nothing" — the first is a decision
    to respect, the second is a default to fill in. :func:`_parallel` is the view for callers that
    only need a number to multiply the KV cache by."""
    value = extra_value(config, *PARALLEL_KEYS)
    if value is None:
        return None
    try:
        return max(1, int(value.strip()))
    except (TypeError, ValueError):
        return None


def _parallel(config: InferenceConfig) -> int:
    """Number of concurrent sequence slots from ``config.extra`` (``parallel`` / ``np``), min 1."""
    slots = parallel_slots(config)
    return 1 if slots is None else slots


#: ``extra`` spellings that mean "keep the whole KV cache in host RAM" (llama.cpp ``-nkvo``).
NO_KV_OFFLOAD_KEYS: Tuple[str, ...] = ("no_kv_offload", "nkvo")

#: ``extra`` spellings of llama.cpp's "all routed experts in host RAM" switch.
CPU_MOE_KEYS: Tuple[str, ...] = ("cpu_moe", "cmoe")

#: ``extra`` spellings of llama.cpp's "the first N layers' routed experts in host RAM" setting.
N_CPU_MOE_KEYS: Tuple[str, ...] = ("n_cpu_moe", "ncmoe")

#: ``extra`` spellings of llama.cpp's tensor-placement override.
OVERRIDE_TENSOR_KEYS: Tuple[str, ...] = ("override_tensor", "ot")


def _no_kv_offload(config: InferenceConfig) -> bool:
    """True when the config asks llama.cpp to keep the whole KV cache in host RAM (``-nkvo``)."""
    return extra_flag(config, *NO_KV_OFFLOAD_KEYS)


def cpu_moe_layers(config: InferenceConfig, layers_total: int) -> Optional[int]:
    """How many repeating layers keep their ROUTED EXPERTS in host RAM, or ``None`` if none do.

    This is the reader half of the flags :func:`forgeloop.fleet.placement.solve_cpu_moe` writes, and
    it exists because the estimator has to charge those bytes to the right pool. Without it,
    :func:`estimate` sizes ``-ngl 49 --n-cpu-moe 41`` on a 48-layer mixture-of-experts as "every
    weight on the device" — 17.3 GB of VRAM demand for a configuration whose entire purpose is to
    keep 14 GB of it in system memory — and the feasibility gate then rejects the one placement
    that runs.

    Returns, in the llama.cpp counting the flags themselves use:

    * ``layers_total`` for ``--cpu-moe`` (every routed expert on the host);
    * ``N`` clamped to ``[0, layers_total]`` for ``--n-cpu-moe N``;
    * ``layers_total`` for an ``-ot`` override, which is the conservative reading — this function
      does not evaluate the regex, and assuming an override moves LESS to the host than it does
      would overstate VRAM demand and reject a placement that fits. Overstating host RAM instead
      is the direction that fails safely.

    ``None`` — meaning "no expert offload was requested" — is deliberately distinct from ``0``,
    which is ``--n-cpu-moe 0``: an explicit "solve the placement, but nothing needed to move"."""
    total = max(0, int(layers_total))
    raw = extra_value(config, *N_CPU_MOE_KEYS)
    if raw is not None and raw.strip():
        try:
            return int(clamp(int(raw.strip()), 0, total))
        except (TypeError, ValueError):
            return total
    if extra_flag(config, *CPU_MOE_KEYS):
        return total
    if extra_flag(config, *OVERRIDE_TENSOR_KEYS):
        return total
    return None


def _layers_total(model: ModelProfile, config: InferenceConfig) -> int:
    """Repeating-layer count, from the config when it carries one, else from the model."""
    total = int(config.layers_total)
    if total > 0:
        return total
    return max(0, int(model.n_layers))


def _backend_for(hardware: HardwareProfile, mode: ExecutionMode) -> str:
    """The backend that will actually be brought up for this mode on this machine."""
    if mode == ExecutionMode.CPU_RAM:
        return "cpu"
    gpu = hardware.primary_gpu
    if gpu is None:
        return "cpu"
    return gpu.backend or "cpu"


# =============================================================================================
# The full estimate
# =============================================================================================
@dataclass(frozen=True)
class _Split:
    """How the weights and the KV cache divide between the GPU and the host for a given offload."""

    weights_total: int
    weights_gpu: int
    weights_cpu: int
    per_layer: int
    non_layer: int
    kv_total: int
    kv_k: int
    kv_v: int
    kv_gpu: int
    kv_cpu: int
    layers_on_gpu: int
    layers_total: int
    #: Routed-expert bytes this configuration keeps in host RAM because an expert-offload flag
    #: asked it to. 0 for every dense model and every MoE without such a flag, which is what makes
    #: the term invisible to callers that predate expert offload.
    expert_cpu: int = 0
    #: Repeating layers whose experts were moved to the host, or -1 for "no expert offload here".
    #: Distinct from 0, which is an explicit ``--n-cpu-moe 0``.
    expert_cpu_layers: int = -1
    #: Whether ``expert_cpu`` came from the model's real tensor table rather than a derivation.
    expert_measured: bool = False


def _expert_cpu_bytes(model: ModelProfile, config: InferenceConfig, weights_total: int,
                      layers_total: int, on_gpu: int, header: Any = None) -> Tuple[int, int, bool]:
    """Routed-expert bytes that an expert-offload flag pushes into host RAM.

    Returns ``(bytes, layers_moved, measured)``; ``layers_moved`` is ``-1`` when no expert-offload
    flag is present, which is the overwhelmingly common case and costs one dict lookup.

    **Why this defers to** :mod:`forgeloop.fleet.placement` **instead of dividing by layer
    fraction.** The rest of :func:`_split_for` splits weights by ``gpu_layers / layers_total``,
    which is correct for a dense model and wrong in kind for expert offload: ``--n-cpu-moe`` cuts
    *inside* a layer, keeping that layer's attention, norms and router on the device while its
    routed experts sit in host RAM. On Qwen3-30B-A3B the routed experts are ~96% of the file, so a
    layer-fraction split of the same configuration is not merely imprecise — it reports 17.3 GB of
    VRAM demand for a placement that needs 4.6 GB.

    :func:`forgeloop.fleet.placement.expert_bytes_detailed` already owns that arithmetic, including
    the per-layer figures (which are genuinely non-uniform: some MoE architectures keep their first
    layers dense) and the provenance flag that says whether they were read or derived. Using it here
    is what guarantees the estimator and the placement solver cannot disagree about the same
    configuration — they are now the same numbers, not two derivations of them.

    ``header`` completes that guarantee. Calling the same function is not enough if the two callers
    hand it different evidence: the placement solver is given the chosen file's GGUF header and
    reads the split from its tensor table, and without this parameter the estimator was calling the
    same function one rung further down the ladder and getting a different answer for the same
    configuration. On Qwen3-Coder-30B-A3B-Instruct Q4_K_M the two rungs put 957 MiB and 893 MiB in
    the non-expert trunk — 64 MiB apart, which is more than the entire headroom the plan reports on
    a 6 GB card, and in the direction that understates VRAM.

    The import is deferred because :mod:`forgeloop.fleet.placement` imports THIS module for its KV,
    compute-buffer and non-layer arithmetic. Deferring it keeps the cycle off the import graph: by
    the time any config is estimated both modules are fully initialised. It is a plain import of an
    already-loaded module on every call after the first, and it does no I/O.
    """
    if not model.is_moe or layers_total <= 0 or weights_total <= 0:
        return 0, -1, False
    n_cpu = cpu_moe_layers(config, layers_total)
    if n_cpu is None:
        return 0, -1, False

    from forgeloop.fleet import placement as _placement

    try:
        split = _placement.expert_bytes_detailed(
            model, weights_total, layers_total=layers_total, header=header)
    except FleetError:
        # placement refuses to guess at a model whose expert share it cannot derive. An unsized
        # expert offload must not silently become "no expert offload" — that is the direction that
        # under-charges host RAM and over-charges the device. Charge nothing and record that the
        # figure is underived; `estimate` keeps the layer-fraction split, which is the same answer
        # this function gave before expert offload existed.
        return 0, -1, False

    per_layer = split.per_layer_expert
    if not per_layer:
        return 0, -1, False
    # `--n-cpu-moe N` reserves the PREFIX [0, N) for the host; the device takes the suffix. Only
    # layers -ngl actually covers can host experts on the device at all, so a layer above `on_gpu`
    # is host-resident whether or not the flag names it.
    moved = 0
    for index in range(layers_total):
        if index >= len(per_layer):
            break
        if index < n_cpu or index >= on_gpu:
            moved += int(per_layer[index])
    return min(moved, weights_total), int(n_cpu), bool(split.measured)


def _split_for(
    model: ModelProfile,
    config: InferenceConfig,
    gpu_layers: int,
    weights_total: int,
    bpw: Optional[float],
    header: Any = None,
) -> _Split:
    """Divide weights and KV between GPU and host for ``gpu_layers`` offloaded layers.

    **The KV convention, stated precisely because it materially changes the answer.** llama.cpp
    allocates the KV cache *per layer, on the buffer type of the device that hosts that layer* — so
    with 20 of 32 layers offloaded, 20/32 of the cache lives in VRAM and 12/32 in RAM. That is the
    convention implemented here, and it is llama.cpp's current behaviour rather than a modelling
    choice. Two alternatives exist and both are wrong for the default configuration: "all KV on the
    GPU" (what llama.cpp did before per-layer cache buffers, and what a lot of online advice still
    assumes) over-charges VRAM and would make the planner refuse workable hybrid splits; "all KV on
    the host" is what ``--no-kv-offload`` actually does today and is honoured here when the flag is
    present in ``config.extra`` (see :func:`_no_kv_offload`).

    The weight split assumes uniform repeating layers, plus the non-repeating
    ``token_embd``/``output`` pair which follows llama.cpp's ``-ngl`` counting: those tensors move
    to the GPU only when ``gpu_layers > layers_total`` (the "+1" every llama.cpp user has typed)."""
    layers_total = _layers_total(model, config)
    on_gpu = max(0, min(int(gpu_layers), layers_total))
    offload_non_layer = int(gpu_layers) > layers_total > 0

    non_layer = _non_layer_bytes(model, weights_total, bpw)
    body = max(0, weights_total - non_layer)
    per_layer = body // layers_total if layers_total > 0 else 0

    weights_gpu = per_layer * on_gpu + (non_layer if offload_non_layer else 0)
    if layers_total > 0 and on_gpu >= layers_total and offload_non_layer:
        weights_gpu = weights_total  # absorb the integer-division remainder; nothing is left behind
    weights_gpu = min(weights_gpu, weights_total)

    # Expert offload cuts INSIDE a layer, so it is applied after the layer-fraction split rather
    # than as part of it: the layers stay on the device and their routed experts move off. Clamped
    # to what is actually on the device, so the two splits can never subtract past zero.
    expert_cpu, expert_layers, expert_measured = _expert_cpu_bytes(
        model, config, weights_total, layers_total, on_gpu, header)
    expert_cpu = min(expert_cpu, weights_gpu)
    weights_gpu -= expert_cpu

    weights_cpu = weights_total - weights_gpu

    kv_k, kv_v = kv_cache_sides(
        model,
        config.context,
        kv_bits_k=config.cache_type_k,
        kv_bits_v=config.cache_type_v,
        parallel=_parallel(config),
    )
    kv_total = kv_k + kv_v
    if _no_kv_offload(config) or layers_total <= 0:
        kv_gpu = 0
    else:
        kv_gpu = kv_total * on_gpu // layers_total
    kv_cpu = kv_total - kv_gpu

    return _Split(
        weights_total=weights_total,
        weights_gpu=weights_gpu,
        weights_cpu=weights_cpu,
        per_layer=per_layer,
        non_layer=non_layer,
        kv_total=kv_total,
        kv_k=kv_k,
        kv_v=kv_v,
        kv_gpu=kv_gpu,
        kv_cpu=kv_cpu,
        layers_on_gpu=on_gpu,
        layers_total=layers_total,
        expert_cpu=expert_cpu,
        expert_cpu_layers=expert_layers,
        expert_measured=expert_measured,
    )


def estimate(
    model: ModelProfile,
    config: InferenceConfig,
    hardware: HardwareProfile,
    *,
    header: Any = None,
) -> MemoryEstimate:
    """Full footprint of ``config`` for ``model`` on ``hardware``, split across VRAM / RAM / disk.

    The demand side is always the same four terms — weights, KV cache, compute buffer, runtime
    overhead. What changes per :class:`ExecutionMode` is *where they land*, and that placement is
    what feasibility compares against capacity:

    * ``FULL_GPU`` — every weight, the whole KV cache, the compute buffer and the backend context in
      VRAM. The host keeps only the process itself. Note that ``gpu_layers`` is ignored in this
      mode: the mode is the declaration of intent, and a ``FULL_GPU`` config is sized as full
      offload including the output/embedding tensors.
    * ``HYBRID`` — weights split by layer fraction (``gpu_layers / layers_total``) with the
      non-repeating ``token_embd``/``output`` tensors following llama.cpp's ``-ngl`` counting (they
      move to the GPU only at ``layers_total + 1``), and **the KV cache following the layers**: each
      layer's cache is allocated on the device that hosts that layer. See :func:`_split_for` for why
      that convention and not one of the two plausible alternatives. The compute buffer is charged
      to BOTH sides, because both backends build a graph; that over-states, in the safe direction.
    * ``CPU_RAM`` — everything in RAM, VRAM reported as 0. Honest caveat: a CUDA-compiled llama.cpp
      still creates a device context at ``-ngl 0`` unless the device is hidden, so a CPU_RAM plan on
      a GPU box has roughly :data:`CUDA_CONTEXT_BYTES` of VRAM this estimate does not name. It is
      not charged because it does not constrain the plan — it constrains whatever else wanted the
      card.
    * ``EXTREME_SSD`` — the resident set is capped at :data:`EXTREME_RESIDENT_FRACTION` of total RAM
      and the remainder of the weight file is reported as ``disk_bytes``. The mechanism is mmap: the
      weights are never "loaded", they are mapped, and the OS page cache holds whichever pages it
      can while the rest are faulted in from the device on every token. Only the *weight file* is
      mmap-backed — the KV cache and the compute buffer are ordinary allocations and stay resident,
      which is why they are charged to RAM in full here.
    * ``MOE_STREAM`` — as EXTREME_SSD, but the resident set is at least the active-parameter
      fraction of the file (``params_active / params_total``), which is the right physics for expert
      streaming: a token touches the shared trunk plus its routed experts, not every expert. The
      least-validated branch in this module.

    ``breakdown`` carries every named term so the CLI can print the full arithmetic. Two of its keys
    are FLAGS rather than byte counts, and are named so: ``weights_from_file_size`` (1 = the weight
    figure is a measured file size, 0 = derived from a bits-per-weight prior) and ``unified_memory``
    (1 = VRAM and RAM are one physical pool, so a consumer must not treat them as independent).

    ``total_bytes`` is ``vram + ram + disk``: the whole demand, including the host process term that
    the four component fields do not name.

    Raises :class:`FleetError` when the model cannot be sized at all (no KV dimensions, or no weight
    size and no quantization to derive one from) — "unknown" must never silently become "free"."""
    mode = config.mode if isinstance(config.mode, ExecutionMode) else ExecutionMode(config.mode)
    layers_total = _layers_total(model, config)

    quant_name: Optional[str] = model.quant or None  # the model profile is the authority
    detailed = weights_bytes_detailed(model, quant_name)
    weights_total = detailed.bytes
    try:
        bpw: Optional[float] = bits_per_weight(quant_name) if quant_name else None
    except FleetError:
        bpw = None
    if bpw is None and int(model.params_total) > 0 and weights_total > 0:
        # Back out an average bits-per-weight from the real file size, so the non-layer split still
        # works for a model whose quant name we do not recognise.
        bpw = weights_total * 8.0 / float(model.params_total)

    if mode == ExecutionMode.FULL_GPU:
        effective_gpu_layers = layers_total + 1
    elif mode == ExecutionMode.CPU_RAM:
        effective_gpu_layers = 0
    else:
        effective_gpu_layers = int(config.gpu_layers)

    split = _split_for(model, config, effective_gpu_layers, weights_total, bpw, header)

    compute_terms = compute_buffer_terms(
        model, config.batch, config.ubatch, config.context, config.flash_attn
    )
    compute = max(COMPUTE_BUFFER_FLOOR_BYTES, sum(compute_terms.values()))
    backend = _backend_for(hardware, mode)
    runtime = runtime_overhead_bytes(backend)
    gpu = hardware.primary_gpu
    unified = bool(gpu is not None and gpu.unified_memory and mode != ExecutionMode.CPU_RAM)

    breakdown: Dict[str, int] = {
        "weights_total": split.weights_total,
        "weights_from_file_size": 1 if detailed.measured else 0,
        "weights_per_layer": split.per_layer,
        "weights_non_layer": split.non_layer,
        "kv_total": split.kv_total,
        "kv_k": split.kv_k,
        "kv_v": split.kv_v,
        "unified_memory": 1 if unified else 0,
    }
    breakdown.update(compute_terms)
    breakdown["compute_total"] = compute
    breakdown["host_process"] = HOST_PROCESS_BYTES
    if split.expert_cpu_layers >= 0:
        # Only present when an expert-offload flag was actually read, so a consumer can tell
        # "no experts were moved" from "this configuration does not move experts".
        breakdown["expert_offload_layers"] = split.expert_cpu_layers
        breakdown["expert_weights_ram"] = split.expert_cpu
        breakdown["expert_split_measured"] = 1 if split.expert_measured else 0

    vram = 0
    ram = HOST_PROCESS_BYTES
    disk = 0

    # An expert-offload flag on a configuration whose -ngl covers every layer would otherwise be
    # sized as FULL_GPU and charged the whole file to the device, which is the exact opposite of
    # what the flag does. The split already knows better; route it through the hybrid arithmetic.
    if mode == ExecutionMode.FULL_GPU and split.expert_cpu > 0:
        mode = ExecutionMode.HYBRID

    if mode == ExecutionMode.FULL_GPU:
        vram = split.weights_total + split.kv_total + compute + runtime
        breakdown.update({
            "weights_vram": split.weights_total,
            "weights_ram": 0,
            "kv_vram": split.kv_total,
            "kv_ram": 0,
            "compute_vram": compute,
            "compute_ram": 0,
            "runtime_vram": runtime,
            "runtime_ram": 0,
        })

    elif mode == ExecutionMode.CPU_RAM:
        ram += split.weights_total + split.kv_total + compute + runtime
        breakdown.update({
            "weights_vram": 0,
            "weights_ram": split.weights_total,
            "kv_vram": 0,
            "kv_ram": split.kv_total,
            "compute_vram": 0,
            "compute_ram": compute,
            "runtime_vram": 0,
            "runtime_ram": runtime,
        })

    elif mode == ExecutionMode.HYBRID:
        vram = split.weights_gpu + split.kv_gpu + compute + runtime
        ram += split.weights_cpu + split.kv_cpu + compute + CPU_RUNTIME_BYTES
        breakdown.update({
            "weights_vram": split.weights_gpu,
            "weights_ram": split.weights_cpu,
            "kv_vram": split.kv_gpu,
            "kv_ram": split.kv_cpu,
            "compute_vram": compute,
            "compute_ram": compute,
            "runtime_vram": runtime,
            "runtime_ram": CPU_RUNTIME_BYTES,
            "layers_on_gpu": split.layers_on_gpu,
            "layers_total": split.layers_total,
        })

    else:  # EXTREME_SSD and MOE_STREAM — mmap-backed, partially resident
        host_fixed = split.kv_cpu + compute + CPU_RUNTIME_BYTES + HOST_PROCESS_BYTES
        cap = int(hardware.memory.total_bytes * EXTREME_RESIDENT_FRACTION)
        resident_budget = max(0, cap - host_fixed)
        if mode == ExecutionMode.MOE_STREAM and int(model.params_total) > 0 and int(model.params_active) > 0:
            active_fraction = min(1.0, int(model.params_active) / int(model.params_total))
            resident_budget = max(resident_budget, int(split.weights_cpu * active_fraction))
        if not config.mmap:
            # `--no-mmap` reads the weights into anonymous memory. There is no file mapping left to
            # evict, so NOTHING here is pageable and the resident-fraction cap does not apply: the
            # whole host share is charged to RAM and feasibility is allowed to refuse it. Charging
            # part of it to "disk" instead would model this configuration as comfortable when it is
            # the one that OOMs, and would hide the case the batch exists for — an expert offload
            # sized against a RAM ceiling it does not actually clear.
            resident, paged = split.weights_cpu, 0
        else:
            resident = min(split.weights_cpu, resident_budget)
            paged = split.weights_cpu - resident
        # A streaming plan may still keep some layers on a GPU. When it does not, the device is not
        # touched at all and must be charged nothing — not even the compute buffer.
        on_gpu = split.layers_on_gpu > 0
        gpu_compute = compute if on_gpu else 0
        gpu_runtime = runtime if on_gpu else 0
        vram = split.weights_gpu + split.kv_gpu + gpu_compute + gpu_runtime
        ram += resident + split.kv_cpu + compute + CPU_RUNTIME_BYTES
        disk = paged
        breakdown.update({
            "weights_vram": split.weights_gpu,
            "weights_ram": resident,
            "weights_mmap_resident": resident,
            "weights_mmap_paged": paged,
            "weights_disk": paged,
            "kv_vram": split.kv_gpu,
            "kv_ram": split.kv_cpu,
            "compute_vram": gpu_compute,
            "compute_ram": compute,
            "runtime_vram": gpu_runtime,
            "runtime_ram": CPU_RUNTIME_BYTES,
        })

    breakdown["vram_total"] = vram
    breakdown["ram_total"] = ram
    breakdown["disk_total"] = disk

    return MemoryEstimate(
        weights_bytes=split.weights_total,
        kv_bytes=split.kv_total,
        compute_bytes=compute,
        runtime_bytes=runtime,
        total_bytes=vram + ram + disk,
        vram_bytes=vram,
        ram_bytes=ram,
        disk_bytes=disk,
        breakdown=breakdown,
    )


# =============================================================================================
# Inversions — the automatic sizing primitives
# =============================================================================================
def max_context_for(
    model: ModelProfile,
    config: InferenceConfig,
    budget_bytes: int,
    *,
    cap: Optional[int] = None,
) -> int:
    """Largest context whose **KV cache** fits ``budget_bytes``, rounded down to a 256 multiple.

    This is :func:`kv_cache_bytes` inverted. The cache is exactly linear in context, so the
    inversion is exact::

        bytes_per_token = n_layers * n_kv_heads * kv_head_dim * parallel * (bits_k + bits_v) / 8
        context         = floor(budget / bytes_per_token)

    computed in :class:`~fractions.Fraction` arithmetic (no float drift at the boundary) and then
    floored to :data:`CONTEXT_GRANULARITY`, because llama.cpp pads the cache to a multiple of 256
    and reporting 4000 when the machine will allocate 4096 would be a lie of precision. A short
    verification loop re-checks the answer against :func:`kv_cache_bytes` itself, so the round-trip
    property holds by construction: the returned N fits and N+256 does not.

    Returns **0** when not even :data:`MIN_CONTEXT` (512) tokens fit — the only honest answer, and
    the caller must treat it as "this budget cannot host this model", not as "unlimited".

    ``cap`` optionally bounds the result (pass ``model.context_native`` to refuse to promise a
    window the model was never trained for; that is a policy decision and so it is the caller's).

    **Limitation, stated because it is easy to trip over:** this inverts the KV term ONLY. The
    compute buffer also grows with context — steeply without flash attention, where the attention
    scratch is ``ubatch * context * n_heads * 4`` — so a caller sizing a real configuration must
    hand this function a budget already net of weights, compute, runtime and margin, or verify the
    result with :func:`estimate`. This function is deliberately not that verifier: the planner owns
    the policy of what a budget means."""
    budget = int(budget_bytes)
    if budget <= 0:
        return 0
    n_layers, kv_heads, head_dim = _kv_dims(model)
    par = _parallel(config)
    bits = _as_half_bit_fraction(kv_bits(config.cache_type_k)) + _as_half_bit_fraction(
        kv_bits(config.cache_type_v)
    )
    per_token = Fraction(n_layers * kv_heads * head_dim * par) * bits / 8
    if per_token <= 0:
        return 0
    ctx = int(Fraction(budget) / per_token)  # floor: Fraction -> int truncates, and both are > 0
    if cap is not None:
        ctx = min(ctx, int(cap))
    ctx -= ctx % CONTEXT_GRANULARITY
    while ctx >= MIN_CONTEXT:
        used = kv_cache_bytes(
            model,
            ctx,
            kv_bits_k=config.cache_type_k,
            kv_bits_v=config.cache_type_v,
            parallel=par,
        )
        if used <= budget:
            return ctx
        ctx -= CONTEXT_GRANULARITY
    return 0


def _hybrid_vram_bytes(
    model: ModelProfile,
    config: InferenceConfig,
    gpu_layers: int,
    weights_total: int,
    bpw: Optional[float],
    backend: str,
) -> int:
    """VRAM a HYBRID split with ``gpu_layers`` offloaded layers would occupy.

    Deliberately identical arithmetic to the ``HYBRID`` branch of :func:`estimate` (offloaded
    weights + the KV that follows those layers + the compute buffer + the backend context), so that
    :func:`max_gpu_layers_for` and :func:`estimate` can never disagree about the same split."""
    split = _split_for(model, config, gpu_layers, weights_total, bpw)
    compute = compute_buffer_bytes(model, config.batch, config.ubatch, config.context, config.flash_attn)
    return split.weights_gpu + split.kv_gpu + compute + runtime_overhead_bytes(backend)


def max_gpu_layers_for(
    model: ModelProfile,
    config: InferenceConfig,
    vram_budget: int,
    *,
    backend: str = "cuda",
) -> int:
    """Most repeating layers that can be offloaded within ``vram_budget``.

    The same inversion as :func:`max_context_for`, applied to offload. Each offloaded layer costs
    its share of the weights **plus its share of the KV cache** — because llama.cpp allocates the
    cache on the device that hosts the layer, a fact that roughly doubles the marginal cost of a
    layer at long context and is the reason a naive weights-only inversion over-promises. The fixed
    costs (compute buffer + backend context) are subtracted first; if they alone exceed the budget
    the answer is 0.

    An analytic seed followed by a bounded verification loop against :func:`_hybrid_vram_bytes` —
    the same arithmetic :func:`estimate` uses — so the result is guaranteed self-consistent with
    the estimator rather than merely close to it.

    Returns a value in ``[0, layers_total]``. It never returns the ``layers_total + 1`` that
    llama.cpp uses to also offload ``output.weight``: that last step costs a vocabulary-sized tensor
    on top of the layers, so promoting a full-layer split to ``FULL_GPU`` is a decision the caller
    must verify with :func:`estimate`.

    ``backend`` selects the fixed context cost; pass the real ``GpuInfo.backend`` when you have a
    hardware profile. The ``"cuda"`` default is the common case, not the most expensive one — a
    ROCm box will be charged 100 MiB more than this default assumes unless it is passed."""
    budget = int(vram_budget)
    layers_total = _layers_total(model, config)
    if budget <= 0 or layers_total <= 0:
        return 0

    quant_name: Optional[str] = model.quant or None  # the model profile is the authority
    weights_total = weights_bytes(model, quant_name)
    try:
        bpw: Optional[float] = bits_per_weight(quant_name) if quant_name else None
    except FleetError:
        bpw = None
    if bpw is None and int(model.params_total) > 0 and weights_total > 0:
        bpw = weights_total * 8.0 / float(model.params_total)

    split = _split_for(model, config, 0, weights_total, bpw)
    per_layer = split.per_layer + (0 if _no_kv_offload(config) else split.kv_total // layers_total)
    fixed = compute_buffer_bytes(
        model, config.batch, config.ubatch, config.context, config.flash_attn
    ) + runtime_overhead_bytes(backend)
    if per_layer <= 0:
        n = layers_total if fixed <= budget else 0
    else:
        n = int((budget - fixed) // per_layer)
    n = max(0, min(n, layers_total))

    while n > 0 and _hybrid_vram_bytes(model, config, n, weights_total, bpw, backend) > budget:
        n -= 1
    return n


__all__ = [
    "KV_TYPE_BITS",
    "QUANT_BITS_PER_WEIGHT",
    "CUDA_CONTEXT_BYTES",
    "ROCM_CONTEXT_BYTES",
    "METAL_CONTEXT_BYTES",
    "VULKAN_CONTEXT_BYTES",
    "SYCL_CONTEXT_BYTES",
    "CPU_RUNTIME_BYTES",
    "UNKNOWN_BACKEND_BYTES",
    "HOST_PROCESS_BYTES",
    "COMPUTE_BUFFER_FLOOR_BYTES",
    "EXTREME_RESIDENT_FRACTION",
    "CONTEXT_GRANULARITY",
    "MIN_CONTEXT",
    "PARALLEL_KEYS",
    "NO_KV_OFFLOAD_KEYS",
    "CPU_MOE_KEYS",
    "N_CPU_MOE_KEYS",
    "OVERRIDE_TENSOR_KEYS",
    "WeightsEstimate",
    "bits_per_weight",
    "cpu_moe_layers",
    "extra_flag",
    "extra_value",
    "normalize_extra_key",
    "parallel_slots",
    "compute_buffer_bytes",
    "compute_buffer_terms",
    "estimate",
    "kv_bits",
    "kv_cache_bytes",
    "kv_cache_sides",
    "max_context_for",
    "max_gpu_layers_for",
    "runtime_overhead_bytes",
    "weights_bytes",
    "weights_bytes_detailed",
]
