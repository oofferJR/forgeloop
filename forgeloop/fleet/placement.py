"""MoE expert placement — which TENSORS go where, when whole LAYERS are the wrong unit.

:mod:`forgeloop.fleet.memory` splits a model by layer: ``-ngl 20`` of 32 puts 20/32 of the weights
and 20/32 of the cache on the device. That arithmetic is correct for a dense transformer and it is
the wrong shape entirely for a mixture-of-experts, because a MoE's bytes are not distributed evenly
across the things a layer contains. In Qwen3-30B-A3B the routed experts are ~95% of the parameters
and the attention/norm/router/embedding trunk is the remaining ~5%; a layer-fraction split therefore
says "12 of 48 layers is 25% of the file" when the useful question is "the 5% that is not experts is
under a gigabyte, and a gigabyte fits on a 6 GB card while 17 GiB does not".

That difference is not academic. It is the difference, measured on this repository's development
machine (RTX 2060, 6 GB VRAM; 31.8 GB RAM with ~16.3 GiB available, llama.cpp b10588 CUDA, ctx 8192,
rates read from ``llama-server``'s own ``timings`` block), between:

    ==========================================  ==============  ===============
    placement                                   decode (tok/s)  prefill (tok/s)
    ==========================================  ==============  ===============
    plain hybrid ``-ngl 11/48``, mapped         0.489           0.57
    ``--cpu-moe``, mapped                       1.17            39.4
    ``--n-cpu-moe 42``, mapped                  1.68            11.2
    ``--n-cpu-moe 42 --no-mmap``                2.08            231.6
    ``--cpu-moe --no-mmap``                     does not load
    plain hybrid ``--no-mmap``                  does not load
    ==========================================  ==============  ===============

Those are MEASUREMENTS on that one machine, quoted here because this module exists because of them.
They are not a model, no scaling law is derived from them, and nothing in this file predicts a token
rate — :mod:`forgeloop.fleet.predict` owns that, and the benchmark stage owns the truth. The two
"does not load" rows are the same failure: llama.cpp asks the host for the routed-expert set as ONE
contiguous buffer, and 17.7 GB of it does not fit in ~16.3 GiB. That is why the PARTIAL split is not
merely a refinement of ``--cpu-moe`` — on this machine it is the only expert placement that both
loads and unmaps.

**What this module is.** Pure functions over an architecture and a byte budget:

  * :func:`expert_bytes` — split a model's weights into the routed-expert tensors and everything
    else. This is the number the rest of the file is built on.
  * :func:`solve_cpu_moe` — choose between ``--cpu-moe`` (ALL experts on the CPU, coarse) and
    ``--n-cpu-moe N`` (the first N layers' experts on the CPU, the rest on the GPU), and solve for
    the largest number of GPU-resident expert layers that fits a VRAM budget.
  * :func:`override_tensor_spec` — the same placement written as llama.cpp's ``-ot`` regex, for
    builds that have ``--override-tensor`` but not ``--n-cpu-moe``, and for placements that are not
    a contiguous prefix.
  * :func:`kv_offload_decision` — whether moving the KV cache to host RAM (``-nkvo``) frees enough
    VRAM to buy *more expert layers*, which is the only reason to pay its cost.
  * :func:`estimate_placement` — a :class:`~forgeloop.fleet.types.MemoryEstimate` for a placement,
    modelled by tensor CLASS rather than by layer fraction.

**Why the estimate lives here and not in memory.py.** ``memory.estimate`` divides the weights by
whole layers, which is the right model for ``-ngl`` and cannot express "the attention of layer 30 is
on the GPU and its experts are in RAM". Approximating a class split with a layer fraction is not a
small error: for Qwen3-30B-A3B it mis-states the VRAM of a ``--cpu-moe`` plan by an order of
magnitude in the dangerous direction. So the class-split arithmetic is written out here and
:func:`estimate_placement` is exported from THIS module. ``memory.py`` is not edited; it is imported
for every term this module does not own (the KV cache, the compute buffer, the backend context, the
bits-per-weight tables), so the two can never disagree about a term they share.

**The ladder of confidence for the split, best first.** This is the whole honesty story of the
module, because everything downstream is only as good as the split:

  1. **The real tensor table.** Given a :class:`~forgeloop.fleet.gguf.GGUFHeader` that carries one,
     every expert tensor's size is read from the file's own shape and type records and summed per
     layer. Exact, not estimated — ``TensorInfo.n_bytes`` is ggml's own block arithmetic. Expert
     tensors are recognised with :data:`~forgeloop.fleet.inspect.EXPERT_TENSOR_RE` and
     :data:`~forgeloop.fleet.inspect.ALWAYS_ACTIVE_MOE_RE`, i.e. exactly the patterns
     :mod:`forgeloop.fleet.inspect` already uses to count active parameters, so a model cannot be
     MoE for the parameter counter and dense for the placer.
  2. **The architecture.** ``n_layers x n_expert x 3 x n_embd x expert_ffn_width`` parameters of
     routed expert, converted to bytes by the routed share of ``params_total``. Requires an expert
     FFN width, which :class:`~forgeloop.fleet.types.ModelProfile` does not carry today — pass it as
     ``moe_ff``/``n_ff`` (the GGUF ``expert_feed_forward_length`` /
     ``feed_forward_length`` keys, which :mod:`forgeloop.fleet.inspect` reads) or it is skipped.
  3. **The active/total parameter algebra.** ``params_active = always + routed * used / count``
     inverts exactly to ``routed = (params_total - params_active) * count / (count - used)``. No
     prior, no invented constant: it is arithmetic over four numbers the profile already records.
     It needs ``0 < n_expert_used < n_expert``.

Levels 2 and 3 both convert a PARAMETER share into a BYTE share, which assumes the expert tensors
and the non-expert tensors carry the same average bits per weight. Real k-quant recipes do not: they
assign different ggml types to different tensor names, so the byte share can differ from the
parameter share by a few percent in either direction. That is exactly why level 1 is preferred and
why :attr:`ExpertSplit.measured` exists — output text must say which one it got.

**Direction of error, stated once.** This module reports DEMAND and applies no safety margin. That
is the same division of labour ``memory.py`` and ``feasibility.py`` already use: the estimator says
what a configuration needs, the margin policy shrinks the capacity it is compared against. A caller
that hands :func:`solve_cpu_moe` a raw ``vram_available_bytes`` will get a placement with no
headroom; hand it :func:`forgeloop.fleet.feasibility.usable_vram_bytes` instead. Where a rounding
choice is free, it is made in the direction that charges the GPU more (see
:func:`_split_estimated` on where remainders go, and :func:`expert_bytes_detailed` on where GGUF
metadata and alignment padding land).

**mmap.** Expert offload puts many gigabytes in host RAM, and how those bytes get there decides
whether the plan is usable. Measured on the machine above, same model and same placement
(``--n-cpu-moe 42``): mmap costs **1.24x on decode and 20.7x on prefill**, with no error and no
warning, because mmap lets the file be "loaded" when it does not fit and then thrashes the page
cache. The penalty concentrates in prefill because prefill reads many weights at once. This module
cannot predict the loss, so it does not try; it raises :data:`MMAP_THRASH_NOTE` as a note whenever
the host-resident share of a placement crosses :data:`MMAP_RESIDENT_WARN_FRACTION` of available RAM,
and names the measurements as measurements.

Pure stdlib, no I/O, no clock, no randomness. The same inputs always produce byte-identical output,
including every generated regex — a placement that changed between runs would be untestable and
un-reviewable.
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from forgeloop.fleet.gguf import GGUFHeader
from forgeloop.fleet.inspect import ALWAYS_ACTIVE_MOE_RE, EXPERT_TENSOR_RE
from forgeloop.fleet.memory import (
    CPU_MOE_KEYS,
    CPU_RUNTIME_BYTES,
    HOST_PROCESS_BYTES,
    MAX_NON_LAYER_FRACTION,
    NON_LAYER_MATRICES,
    NO_KV_OFFLOAD_KEYS,
    N_CPU_MOE_KEYS,
    OVERRIDE_TENSOR_KEYS,
    bits_per_weight,
    compute_buffer_bytes,
    compute_buffer_terms,
    kv_cache_sides,
    runtime_overhead_bytes,
    weights_bytes_detailed,
)
from forgeloop.fleet.memory import extra_flag as _memory_extra_flag
from forgeloop.fleet.memory import parallel_slots as _memory_parallel_slots
from forgeloop.fleet.types import (
    ExecutionMode,
    FleetError,
    HardwareProfile,
    InferenceConfig,
    MemoryEstimate,
    ModelProfile,
    QuantProfile,
)
from forgeloop.fleet.util import fmt_bytes

# =============================================================================================
# Tensor-name vocabulary
#
# Every pattern here is matched against REAL llama.cpp GGUF tensor names. Getting one wrong does
# not raise: a too-narrow `-ot` regex places NOTHING and the server starts, loads 17 GiB into a
# 6 GB card's worth of VRAM plus host memory, and either OOMs or crawls; a too-wide one exiles the
# router or the shared experts — tensors that fire on EVERY token — to the CPU and turns a 2.08
# tok/s plan into a much slower one. Both failures are silent, which is why the tests assert the
# generated pattern in both directions against names taken from a synthetic GGUF.
# =============================================================================================

#: ``blk.<N>.`` prefix — llama.cpp's name for repeating-layer tensors. The capture group is the
#: layer index, which is how per-layer byte totals are built from a flat tensor table. Anchored at
#: the start because a layer index is a prefix, never a substring.
BLOCK_TENSOR_RE = re.compile(r"^blk\.(\d+)\.")

#: The routed-expert tensor tail, as a regex FRAGMENT for :func:`expert_override_pattern`.
#:
#: Two spellings, both real and both already recognised by
#: :data:`~forgeloop.fleet.inspect.EXPERT_TENSOR_RE`: the fused ``ffn_gate_exps.weight`` (all
#: experts stacked into one tensor — what every current converter emits) and the older un-fused
#: ``ffn_gate.3.weight`` (one tensor per expert). The three projection names are enumerated rather
#: than matched with ``.*`` precisely so that ``ffn_gate_inp`` (the ROUTER) and ``ffn_*_shexp`` (the
#: SHARED experts) cannot match: both of those run on every token and belong wherever the attention
#: is. The trailing ``\.`` is load-bearing — without it ``ffn_gate_exps`` would also match a
#: hypothetical longer name, and with it the pattern stops exactly at the ``.weight``/``.bias``
#: boundary.
EXPERT_TENSOR_TAIL: str = r"ffn_(?:gate|up|down)(?:_exps|\.[0-9]+)\."

#: llama.cpp's buffer-type name for host memory in an ``--override-tensor`` value. The value's shape
#: is ``<regex>=<buffer type>``; ``CPU`` is the host buffer and ``CUDA0``/``CUDA1``/... are devices.
OVERRIDE_BUFFER_CPU: str = "CPU"

# =============================================================================================
# Policy constants — thresholds, not measurements
# =============================================================================================

#: Fraction of AVAILABLE host RAM above which a host-resident placement is flagged as at risk of
#: page-cache thrash under mmap. A policy threshold chosen to fire before the cliff rather than at
#: it; it is not a measured breaking point and no number in this module is derived from it.
MMAP_RESIDENT_WARN_FRACTION: float = 0.85

#: The one hard data point this repository has about mmap and large MoE offload, quoted verbatim
#: wherever the risk is raised. Two measurements from one machine — not a model, and nothing here
#: extrapolates from them.
MMAP_THRASH_NOTE: str = (
    "mmap risk: the host-resident share of this placement is close to (or above) the RAM this "
    "machine reports as available. Measured on the ForgeLoop development machine (RTX 2060 6 GB, "
    "31.8 GB RAM with ~16.3 GiB available, Qwen3-Coder-30B-A3B-Instruct Q4_K_M at 17.28 GiB, "
    "--n-cpu-moe 42), the SAME flags gave 1.68 tok/s decode / 11.2 tok/s prefill with mmap and "
    "2.08 / 231.6 with --no-mmap -- 1.24x on decode and 20.7x on prefill, because mmap lets a file "
    "that does not fit be 'loaded' anyway and then thrashes the page cache, with no error and no "
    "warning. Those are measurements from one machine, one sample each, not a model. Prefer "
    "--no-mmap for this placement, and expect the load to take longer (115 s against 47 s here) "
    "because the bytes are actually read."
)

#: Fraction of ALLOCATABLE host RAM above which the single contiguous buffer an expert-offload
#: placement asks for is called marginal.
#:
#: **This is the constraint that decides whether the plan starts, and it is not "does the total
#: fit".** With ``--no-mmap``, llama.cpp does not allocate the host-resident expert set in per-layer
#: pieces: ggml asks the CPU backend for the whole thing as ONE buffer, and Windows either has that
#: much contiguous address space and free memory or it does not. A placement can therefore pass
#: every total-demand check in this package — :func:`forgeloop.fleet.feasibility.check`,
#: :mod:`forgeloop.fleet.residency` — and still fail at load with
#: ``ggml_backend_cpu_buffer_type_alloc_buffer: failed to allocate buffer of size N``.
#:
#: **What was measured, including the part that makes it a warning rather than a rule.** Same
#: machine (RTX 2060, 31.8 GiB RAM), same file, same flags, ``--no-mmap``, two sessions minutes
#: apart:
#:
#: ===============  =================  =====================  ==========
#: ``--n-cpu-moe``  contiguous buffer  available RAM at load  outcome
#: ===============  =================  =====================  ==========
#: 42               14.32 GiB          16.27 GiB              **loaded**
#: 43               14.69 GiB          16.27 GiB              failed
#: 43               14.69 GiB          16.45 GiB              **loaded**
#: 42               14.32 GiB          16.58 GiB              failed
#: ===============  =================  =====================  ==========
#:
#: Read those four rows carefully: **the same buffer size both succeeded and failed, and the larger
#: request succeeded on the run where the smaller one failed.** There is no threshold to find here.
#: Above roughly 85-90% of available RAM the allocation depends on host memory fragmentation at that
#: instant, and ForgeLoop cannot predict it. So this constant does not gate a placement and does not
#: change which one is chosen — it decides when the user is TOLD the load is a coin flip and what to
#: do about it. 0.85 is a policy chosen below the lowest observed failure, in the direction that
#: warns early; it is not a measured breaking point and nothing is derived from it.
CONTIGUOUS_HOST_BUFFER_WARN_FRACTION: float = 0.85

#: The four runs above, as the sentence raised whenever a placement crosses the fraction. Quoted
#: verbatim rather than summarised, because the non-determinism IS the finding and a paraphrase
#: would round it into a threshold.
CONTIGUOUS_HOST_BUFFER_NOTE: str = (
    "contiguous-allocation risk: with --no-mmap, llama.cpp asks the host for the ENTIRE "
    "host-resident expert set as ONE buffer, not per layer, and that single request is close to "
    "this machine's available RAM. This is not the same question as 'does the total fit' and no "
    "other check in ForgeLoop asks it. Measured on the ForgeLoop development machine "
    "(Qwen3-Coder-30B-A3B-Instruct Q4_K_M, --no-mmap, ~16.3-16.6 GiB available), the SAME "
    "configuration both loaded and failed on different runs: --n-cpu-moe 42 (14.32 GiB buffer) "
    "loaded once and failed once, and --n-cpu-moe 43 (14.69 GiB) did the same, in opposite runs. "
    "The failure is immediate and explicit -- 'ggml_backend_cpu_buffer_type_alloc_buffer: failed "
    "to allocate buffer of size N' -- so it costs a minute, not a wrong answer. If it happens: "
    "retry after closing something, or drop --no-mmap, which allocates nothing contiguous and "
    "loaded on every run here, at the cost of the prefill penalty in MMAP_THRASH_NOTE."
)

#: ``ExecutionMode`` reported for a placement that keeps some experts in host RAM. ``MOE_STREAM`` is
#: the mode the shared contract already reserves for "a MoE with only part of the experts resident",
#: which is precisely what ``--cpu-moe`` / ``--n-cpu-moe`` produce.
PLACEMENT_MODE: ExecutionMode = ExecutionMode.MOE_STREAM

BitsLike = Union[int, float, str, QuantProfile]


# =============================================================================================
# Small shared helpers (deliberate mirrors of memory.py privates — see each docstring)
# =============================================================================================
_FALSEISH = {"0", "false", "no", "off", "n"}


#: The ``extra`` reader, imported rather than mirrored. This module used to carry private copies of
#: ``memory._extra_flag`` and ``memory._parallel`` with a comment explaining that the copies had to
#: stay in sync with the originals. They had already drifted — neither copy accepted a key written
#: with its leading dashes (``"--no-kv-offload"``), which is exactly the spelling THIS module emits
#: — so a placement could not read back a flag it had itself written. There is one reader now.
_flag_set = _memory_extra_flag


def no_kv_offload_requested(config: InferenceConfig) -> bool:
    """True when ``config`` already asks llama.cpp to keep the whole KV cache in host RAM.

    Recognises every spelling of ``no_kv_offload`` / ``nkvo`` that
    :func:`forgeloop.fleet.memory.extra_flag` recognises, which is the point: this must agree with
    ``memory.estimate``'s reading of the same config exactly, or an estimate and a placement would
    describe different servers."""
    return _memory_extra_flag(config, *NO_KV_OFFLOAD_KEYS)


def _parallel(config: InferenceConfig) -> int:
    """Concurrent sequence slots from ``extra`` (``parallel``/``np``), minimum 1.

    :mod:`forgeloop.fleet.memory` owns this: the KV cache scales with the slot count, and a
    placement that sized the cache differently from the estimator would be a bug that only showed
    up as an OOM."""
    slots = _memory_parallel_slots(config)
    return 1 if slots is None else slots


def _layers_total(model: ModelProfile, config: InferenceConfig) -> int:
    """Repeating-layer count: the config's when it carries one, otherwise the model's."""
    total = int(config.layers_total)
    if total > 0:
        return total
    return max(0, int(model.n_layers))


def _backend_for(hardware: HardwareProfile) -> str:
    """Backend that will be brought up on this machine (``"cpu"`` when there is no GPU)."""
    gpu = hardware.primary_gpu
    if gpu is None:
        return "cpu"
    return gpu.backend or "cpu"


def _model_label(model: ModelProfile) -> str:
    """A stable human name for sentences: the display name, else the repo id, else a placeholder."""
    return str(model.name or model.repo_id or "this model")


def _bytes_at(params: int, bpw: float) -> int:
    """Bytes for ``params`` weights at ``bpw`` bits each, exact rational arithmetic, ceilinged.

    ``Fraction`` rather than float because k-quant recipe averages are values like 4.85 and 6.5625
    and a float multiplication over billions of parameters drifts by enough to move a gigabyte-class
    answer by a visible amount."""
    if params <= 0 or bpw <= 0:
        return 0
    return int(math.ceil(Fraction(int(params)) * Fraction(float(bpw)).limit_denominator(10000) / 8))


def _effective_bpw(model: ModelProfile, total_bytes: int) -> Optional[float]:
    """Average bits per weight for this file: from the quant name, else backed out of the size.

    The same ladder ``memory.estimate`` walks, so the non-layer estimate below lands on the same
    number the layer-split estimator would have used for the same model."""
    name = model.quant or None
    if name:
        try:
            return bits_per_weight(name)
        except FleetError:
            pass
    params = int(model.params_total)
    if params > 0 and total_bytes > 0:
        return total_bytes * 8.0 / float(params)
    return None


# =============================================================================================
# The expert / non-expert split
# =============================================================================================
@dataclass(frozen=True)
class ExpertSplit:
    """A model's weights divided by tensor CLASS, plus where that division came from.

    The four byte figures are a partition of ``total_bytes`` and the module maintains that as an
    invariant::

        total_bytes == expert_bytes + sum(per_layer_non_expert) + non_layer_bytes
        expert_bytes == sum(per_layer_expert)

    so a caller can add up any subset of a placement without wondering where the missing bytes went.

    ``per_layer_expert`` is indexed by repeating-layer number and is what makes ``--n-cpu-moe N``
    solvable: it is *not* assumed uniform, because it genuinely is not for every architecture (some
    MoE models keep the first layers dense, and those layers contribute 0 here). When the split came
    from the tensor table these are the file's real per-layer sizes; when it was estimated they are
    a uniform division and ``measured`` is False.

    ``non_layer_bytes`` is everything outside ``blk.<N>.`` — ``token_embd.weight``,
    ``output.weight``, the final norm — and it follows llama.cpp's ``-ngl`` counting: those tensors
    move to the GPU only at ``-ngl > n_layer``.

    ``measured`` is True only for the tensor-table path. ``basis`` names it exactly
    (``"tensor_table"``, ``"architecture"``, ``"active_param_algebra"``) so output text can say
    "16.4 GiB of experts (from the file)" rather than asserting a derived figure with the same
    confidence as a read one."""

    total_bytes: int
    expert_bytes: int
    non_expert_bytes: int
    non_layer_bytes: int
    per_layer_expert: Tuple[int, ...]
    per_layer_non_expert: Tuple[int, ...]
    layers_total: int
    basis: str
    measured: bool
    note: str = ""

    @property
    def expert_fraction(self) -> float:
        """Expert share of the weights, in ``[0, 1]``. 0 when the model has no expert tensors."""
        if self.total_bytes <= 0:
            return 0.0
        return self.expert_bytes / float(self.total_bytes)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _layer_index(name: str) -> Optional[int]:
    """Repeating-layer index of a tensor name (``blk.31.attn_q.weight`` -> 31), or ``None``."""
    match = BLOCK_TENSOR_RE.match(name)
    if match is None:
        return None
    return int(match.group(1))


def is_routed_expert_tensor(name: str) -> bool:
    """Is this tensor one of the ROUTED experts — the ones ``--cpu-moe`` moves?

    Exactly :mod:`forgeloop.fleet.inspect`'s definition, re-exported here as a predicate so the
    placer and the parameter counter can never disagree: an expert tensor for one is an expert
    tensor for the other. The two exclusions are the whole subtlety and both are deliberate — the
    ROUTER (``ffn_gate_inp``) picks which experts fire and is tiny, and the SHARED experts
    (``ffn_*_shexp``) fire on *every* token. Neither should ever be exiled to host memory to save
    VRAM; doing so costs bandwidth on every single token for almost no space."""
    return bool(EXPERT_TENSOR_RE.search(name)) and not ALWAYS_ACTIVE_MOE_RE.search(name)


#: How far a header's own tensor-table sum may sit from the weight total being split before the
#: header is judged to describe a DIFFERENT file and refused.
#:
#: This is a guard, not a tuning knob, and it exists because :func:`_split_from_tensor_table` is
#: exact only if the table and the total are the same file. Two real ways they are not:
#:
#: * **A different quantization.** ``plan`` reads ONE header per repo, from the first file the hub
#:   lists — on ``unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF`` that is the BF16 (61.1 GB) while the
#:   configuration being placed is the Q4_K_M (18.6 GB). Splitting 18.6 GB with BF16's table would
#:   have reported 61.1 GB of weights for a file a third that size, because the table wins ties.
#: * **A shard past the first.** A sharded model's header carries only its own shard's tensors, so
#:   the table sums to a fraction of the whole-model total the resolver computed.
#:
#: 5% is wide enough to absorb what legitimately separates a file's size from its tensor sum (GGUF
#: metadata, the tensor-info records, alignment padding — 5.7 MiB on the 17.28 GiB file measured
#: here, 0.03%) and far narrower than either failure above, which are off by 30% and 230%.
HEADER_MATCH_TOLERANCE: float = 0.05


def _header_describes(header: GGUFHeader, total_bytes: int, measured: bool) -> bool:
    """Is ``header``'s tensor table plausibly the table OF the file ``total_bytes`` measures?

    Returns False for a header from another quantization or from one shard of a sharded model — see
    :data:`HEADER_MATCH_TOLERANCE` for why both reach this function in practice. A False here is not
    an error: :func:`expert_bytes_detailed` simply falls through to the architecture and algebra
    rungs of its ladder, which are quant-independent, and reports the basis it actually used.

    **``measured`` is what makes this safe to apply at all.** The comparison is only meaningful when
    ``total_bytes`` is a fact — a real file size from a listing or a ``stat``. When it came from
    ``params x bits-per-weight`` it is a PRIOR, and a prior disagreeing with a file's own tensor
    table says nothing about whether the header is the right one; it says the prior is wrong. In
    that case the table wins unconditionally, which is the long-standing behaviour
    :func:`_split_from_tensor_table` documents and the test suite pins.

    A ``total_bytes`` of zero or less carries no information either way, so the header is accepted:
    the caller resolved no size at all and the table is then the only evidence there is."""
    accounted = sum(int(t.n_bytes) for t in header.tensors)
    if accounted <= 0:
        return False
    if int(total_bytes) <= 0 or not measured:
        return True
    return abs(accounted - int(total_bytes)) <= HEADER_MATCH_TOLERANCE * int(total_bytes)


def _split_from_tensor_table(
    header: GGUFHeader, layers_total: int, total_bytes: int
) -> ExpertSplit:
    """EXACT split from a GGUF tensor table. Every byte comes from the file's own records.

    Per-tensor sizes are ``TensorInfo.n_bytes``, which is ggml's block arithmetic
    (``ceil(ne0/block) * type_size * ne1 * ne2 * ne3``) over the shape and type the file declares —
    not a bits-per-weight average, and therefore correct even for a k-quant recipe that gives
    ``ffn_down_exps`` a wider type than ``ffn_up_exps``. That per-tensor mixture is exactly what a
    single bits-per-weight number cannot represent, and it is why this path exists.

    Two accounting decisions, both made toward charging the GPU MORE:

    * ``total_bytes`` is the caller's resolved weight total, which is normally the real FILE size
      and therefore slightly larger than the sum of the tensor table (GGUF metadata, the tensor-info
      records themselves, and alignment padding sit between them). That difference is attributed to
      ``non_layer_bytes`` — the pool that is GPU-resident whenever ``-ngl`` exceeds the layer count
      — rather than to the expert pool, so the residual can only make a placement look more
      expensive than it is.
    * A tensor whose ggml type this build does not know reports 0 bytes
      (:attr:`GGUFHeader.unknown_type_ids`). Those bytes are then invisible in the class split and
      fall into the same residual, which again lands on the non-expert side. The note says so.

    A header with no tensor table (metadata-only, or a shard past the first) is not this function's
    problem — the caller checks ``header.tensors`` before calling."""
    per_expert = [0] * max(0, layers_total)
    per_non_expert = [0] * max(0, layers_total)
    expert_total = 0
    body_total = 0
    non_layer = 0
    out_of_range = 0

    for tensor in header.tensors:
        size = int(tensor.n_bytes)
        idx = _layer_index(tensor.name)
        expert = is_routed_expert_tensor(tensor.name)
        if idx is None or not (0 <= idx < layers_total):
            # Non-repeating tensors (embeddings, output head, final norm) and — defensively — any
            # blk.N whose N is outside the declared layer count, which would mean the metadata and
            # the tensor table disagree. Both are charged to the always-on-device pool.
            if idx is not None:
                out_of_range += 1
            non_layer += size
            continue
        if expert:
            per_expert[idx] += size
            expert_total += size
        else:
            per_non_expert[idx] += size
            body_total += size

    accounted = expert_total + body_total + non_layer
    # A file cannot be smaller than the tensors it declares. When the caller's resolved total came
    # from a bits-per-weight PRIOR rather than a real file size it can land below the table's own
    # sum, and in that case the table wins: it is arithmetic over the file's records, and taking the
    # smaller number would under-state the demand.
    total = max(int(total_bytes), accounted)
    residual = total - accounted
    non_layer += residual

    notes: List[str] = ["expert sizes read from the GGUF tensor table (exact per-tensor bytes)"]
    if total > int(total_bytes):
        notes.append(
            f"the resolved weight total ({fmt_bytes(int(total_bytes))}) was below the tensor "
            f"table's own sum ({fmt_bytes(accounted)}); the table was used instead"
        )
    if residual:
        notes.append(
            f"{fmt_bytes(residual)} of the resolved weight total is not in the tensor table "
            f"(GGUF metadata, tensor-info records, alignment padding) and is charged to the "
            f"non-expert pool"
        )
    unknown = header.unknown_type_ids
    if unknown:
        notes.append(
            f"the file uses ggml type id(s) {sorted(unknown)} this build cannot size; those "
            f"tensors contribute 0 to the class split and land in the non-expert residual"
        )
    if out_of_range:
        notes.append(
            f"{out_of_range} tensor(s) name a layer index outside the declared block count; they "
            f"were charged to the non-layer pool"
        )

    non_expert_total = total - expert_total
    return ExpertSplit(
        total_bytes=total,
        expert_bytes=expert_total,
        non_expert_bytes=non_expert_total,
        non_layer_bytes=non_layer,
        per_layer_expert=tuple(per_expert),
        per_layer_non_expert=tuple(per_non_expert),
        layers_total=int(layers_total),
        basis="tensor_table",
        measured=True,
        note="; ".join(notes),
    )


def _routed_params_from_architecture(
    model: ModelProfile, layers_total: int, expert_ff: int
) -> int:
    """Routed-expert parameter count from the architecture. ESTIMATED.

    ``n_layers x n_expert x 3 x n_embd x expert_ff`` — the three SwiGLU matrices (gate, up, down)
    of every expert in every layer. It deliberately matches the MoE term of
    :func:`forgeloop.fleet.inspect.estimate_params_from_arch` so the two modules cannot disagree
    about what a routed expert is, and it inherits that function's blind spots: it assumes a gated
    three-matrix expert, and it assumes every layer is a MoE layer (architectures that keep the
    first k layers dense are over-counted by those layers' worth of experts)."""
    n_expert = int(model.n_expert)
    n_embd = int(model.n_embd)
    if layers_total <= 0 or n_expert <= 0 or n_embd <= 0 or expert_ff <= 0:
        return 0
    return layers_total * n_expert * 3 * n_embd * int(expert_ff)


def _routed_params_from_active(model: ModelProfile) -> int:
    """Routed-expert parameter count backed out of ``params_active``. EXACT ALGEBRA, estimated inputs.

    The definition :mod:`forgeloop.fleet.inspect` uses is::

        params_active = always_active + routed * n_expert_used / n_expert

    which inverts, with no prior and no fitted constant, to::

        routed = (params_total - params_active) * n_expert / (n_expert - n_expert_used)

    The algebra is exact. What is estimated is its *inputs*: for a GGUF-sourced profile
    ``params_total`` is a real tensor-table count and ``params_active`` is derived from the same
    table, so this is very nearly a measurement; for a heuristic profile both are guesses and this
    inherits their error. Needs ``0 < n_expert_used < n_expert`` — a model where every expert fires
    has no routed share to recover, and a model that declares no routing width is one
    :mod:`forgeloop.fleet.inspect` refuses to guess for, so this refuses too.

    Returns 0 when the inputs do not support the inversion."""
    total = int(model.params_total)
    active = int(model.params_active)
    n_expert = int(model.n_expert)
    used = int(model.n_expert_used)
    if total <= 0 or active <= 0 or active >= total:
        return 0
    if n_expert <= 1 or used <= 0 or used >= n_expert:
        return 0
    routed = (total - active) * n_expert // (n_expert - used)
    return max(0, min(routed, total))


def _non_layer_estimate(model: ModelProfile, total_bytes: int, bpw: Optional[float]) -> int:
    """Bytes attributed to ``token_embd.weight`` + ``output.weight`` when there is no tensor table.

    Deliberately the same formula and the same clamp as ``memory._non_layer_bytes``
    (:data:`~forgeloop.fleet.memory.NON_LAYER_MATRICES` vocabulary-sized matrices at the file's
    average bits-per-weight, capped at :data:`~forgeloop.fleet.memory.MAX_NON_LAYER_FRACTION` of the
    file), reusing that module's public policy constants so the cap can only be changed in one
    place. It is re-implemented rather than imported because the source is a module private; if the
    numbers here ever diverged from ``memory``'s, a plan and its estimate would describe different
    machines.

    The clamp direction is the safety direction: attributing more bytes to the non-layer pool would
    shrink the per-layer figures and make every offloaded layer look cheaper than it is."""
    vocab = int(model.vocab_size)
    n_embd = int(model.n_embd)
    if vocab <= 0 or n_embd <= 0 or total_bytes <= 0 or not bpw or bpw <= 0:
        return 0
    raw = _bytes_at(NON_LAYER_MATRICES * vocab * n_embd, bpw)
    return int(min(raw, int(total_bytes * MAX_NON_LAYER_FRACTION)))


def _split_estimated(
    model: ModelProfile,
    layers_total: int,
    total_bytes: int,
    routed_params: int,
    basis: str,
    note: str,
) -> ExpertSplit:
    """Turn a routed-PARAMETER count into a byte split. ESTIMATED — the conversion is the estimate.

    ``expert_bytes = total_bytes * routed_params / params_total``: the expert share of the bytes is
    assumed equal to the expert share of the parameters. That assumption is exactly what a per-tensor
    quantization recipe violates — llama.cpp's k-quant mixtures assign different ggml types to
    different tensor names, and MoE recipes in particular are not uniform across the expert/non-expert
    boundary. The error is a few percent for a typical file and it can point either way, which is why
    :attr:`ExpertSplit.measured` is False here and why callers must print the number as an estimate.

    **Where the rounding remainders go.** The per-layer expert figure is ``expert // n_layers`` with
    the ``expert % n_layers`` leftover bytes given to the HIGHEST-indexed layers. Those are the
    layers ``--n-cpu-moe`` puts on the GPU first, so the free rounding choice charges the device
    rather than the host. The leftover is smaller than the layer count in bytes — this is a
    statement about which side of a coin-flip we take, not a material quantity."""
    params_total = int(model.params_total)
    layers = max(0, int(layers_total))
    total = max(0, int(total_bytes))
    if params_total <= 0 or total <= 0 or routed_params <= 0 or layers <= 0:
        raise FleetError(
            f"placement: cannot split {_model_label(model)!r} into expert and non-expert weights — "
            "no GGUF tensor table, and not enough of (params_total, params_active, n_expert, "
            "n_expert_used, n_embd, expert FFN width, n_layers) to derive one"
        )

    expert = min(total, total * int(routed_params) // params_total)
    non_expert = total - expert

    bpw = _effective_bpw(model, total)
    non_layer = min(non_expert, _non_layer_estimate(model, total, bpw))
    body = non_expert - non_layer
    per_non_expert = [body // layers] * layers
    # Whatever the body division could not spread evenly stays in the non-layer pool, which keeps
    # the partition exact without inventing a per-layer byte that is not there.
    non_layer = non_expert - sum(per_non_expert)

    base, rem = divmod(expert, layers)
    per_expert = [base] * layers
    for i in range(rem):
        per_expert[layers - 1 - i] += 1

    return ExpertSplit(
        total_bytes=total,
        expert_bytes=expert,
        non_expert_bytes=non_expert,
        non_layer_bytes=non_layer,
        per_layer_expert=tuple(per_expert),
        per_layer_non_expert=tuple(per_non_expert),
        layers_total=layers,
        basis=basis,
        measured=False,
        note=note,
    )


def expert_bytes_detailed(
    model: ModelProfile,
    quant_or_file_size: Optional[Union[int, BitsLike]] = None,
    *,
    header: Optional[GGUFHeader] = None,
    layers_total: int = 0,
    moe_ff: int = 0,
    n_ff: int = 0,
) -> ExpertSplit:
    """Split ``model``'s weights into routed-expert bytes and everything else, with provenance.

    This is the number the whole module rests on. For Qwen3-30B-A3B it is the crux: the routed
    experts are the overwhelming majority of the file and the non-expert remainder is what fits on a
    6 GB card, so a placement is only as trustworthy as this split.

    ``quant_or_file_size`` sizes the WHOLE file and is passed through to
    :func:`forgeloop.fleet.memory.weights_bytes_detailed`, which owns that ladder: an ``int`` is
    taken as a real file size (a fact), a ``str`` / :class:`~forgeloop.fleet.types.QuantProfile` as a
    quantization to compute one from (a prior), and ``None`` lets the model profile decide. The
    split is then applied to whatever total that produced, so a measured total plus a measured split
    gives two measured numbers and a derived total plus a derived split says so twice.

    ``header`` is the fast lane and should be passed whenever the caller has one:
    :func:`_split_from_tensor_table` reads the real per-tensor sizes and produces an EXACT class
    split, including per-layer figures that are not assumed uniform.

    ``moe_ff`` / ``n_ff`` are the expert feed-forward width for the architecture derivation. They are
    parameters rather than profile fields because :class:`~forgeloop.fleet.types.ModelProfile` does
    not carry an FFN width today; :mod:`forgeloop.fleet.inspect` reads
    ``{arch}.expert_feed_forward_length`` and ``{arch}.feed_forward_length`` and a caller that has a
    header has both. If the profile ever gains an ``n_ff`` field it is picked up automatically.

    ``layers_total`` overrides ``model.n_layers`` for callers whose config disagrees with the
    profile.

    Raises :class:`~forgeloop.fleet.types.FleetError` for a model that cannot be split at all — no
    tensor table and not enough architecture to derive one. It never returns a zero split for a MoE:
    "unknown" must not silently become "there are no experts", which would produce a plan that puts
    17 GiB on a 6 GB card.

    A DENSE model is not an error: it returns a split with ``expert_bytes == 0`` and everything in
    the non-expert pool, which is the true answer and which makes :func:`solve_cpu_moe` report "not
    applicable" cleanly rather than inventing a placement."""
    file_size: Optional[int] = None
    quant: Optional[BitsLike] = None
    if isinstance(quant_or_file_size, bool):
        raise FleetError(f"placement: {quant_or_file_size!r} is not a file size or a quantization")
    if isinstance(quant_or_file_size, int):
        file_size = int(quant_or_file_size)
    elif quant_or_file_size is not None:
        quant = quant_or_file_size

    detailed = weights_bytes_detailed(model, quant, file_size)
    total = int(detailed.bytes)

    layers = int(layers_total) if int(layers_total) > 0 else max(0, int(model.n_layers))
    if layers <= 0:
        raise FleetError(
            f"placement: cannot split {_model_label(model)!r} by layer — n_layers is unknown, and "
            "expert placement is expressed per layer (--n-cpu-moe N / blk.N in an -ot regex)"
        )

    # -- 1. the real tensor table --------------------------------------------------------------
    if header is not None and header.tensors and _header_describes(
            header, total, bool(detailed.measured)):
        return _split_from_tensor_table(header, layers, total)

    if not model.is_moe:
        # Dense: the answer is zero experts, and it is a fact rather than a fallback.
        bpw = _effective_bpw(model, total)
        non_layer = min(total, _non_layer_estimate(model, total, bpw))
        body = total - non_layer
        per_non_expert = [body // layers] * layers
        non_layer = total - sum(per_non_expert)
        return ExpertSplit(
            total_bytes=total,
            expert_bytes=0,
            non_expert_bytes=total,
            non_layer_bytes=non_layer,
            per_layer_expert=tuple([0] * layers),
            per_layer_non_expert=tuple(per_non_expert),
            layers_total=layers,
            basis="dense",
            measured=detailed.measured,
            note="dense model: there are no routed expert tensors to place",
        )

    # -- 2. the architecture -------------------------------------------------------------------
    expert_ff = int(moe_ff) or int(n_ff) or int(getattr(model, "n_ff", 0) or 0)
    routed = _routed_params_from_architecture(model, layers, expert_ff)
    if routed > 0:
        return _split_estimated(
            model,
            layers,
            total,
            routed,
            "architecture",
            f"ESTIMATE: routed expert parameters derived as n_layers x n_expert x 3 x n_embd x "
            f"{expert_ff} and converted to bytes by the routed share of params_total, which "
            f"assumes expert and non-expert tensors carry the same average bits per weight",
        )

    # -- 3. the active/total parameter algebra -------------------------------------------------
    routed = _routed_params_from_active(model)
    if routed > 0:
        return _split_estimated(
            model,
            layers,
            total,
            routed,
            "active_param_algebra",
            f"ESTIMATE: routed expert parameters recovered from params_total - params_active with "
            f"{model.n_expert_used} of {model.n_expert} experts routed (exact algebra over the "
            f"profile's own numbers), converted to bytes by parameter share, which assumes expert "
            f"and non-expert tensors carry the same average bits per weight",
        )

    raise FleetError(
        f"placement: {_model_label(model)!r} declares experts (n_expert={model.n_expert}) but "
        "there is no tensor table, no expert FFN width, and no usable params_active/n_expert_used "
        "pair to derive the expert share from. Refusing to guess: treating the experts as free "
        "would produce a plan that puts the whole file on the GPU"
    )


def expert_bytes(
    model: ModelProfile,
    quant_or_file_size: Optional[Union[int, BitsLike]] = None,
    *,
    header: Optional[GGUFHeader] = None,
    layers_total: int = 0,
    moe_ff: int = 0,
    n_ff: int = 0,
) -> Tuple[int, int]:
    """``(expert_bytes, non_expert_bytes)`` for a model's weights.

    Thin wrapper over :func:`expert_bytes_detailed` for callers that only want the two numbers. Use
    the detailed form whenever the answer will be shown to a user or fed to a solver: it carries the
    per-layer breakdown ``--n-cpu-moe`` needs and the ``measured`` flag that decides whether the
    number may be printed as a fact.

    The two figures always sum to the model's full weight total, so ``non_expert_bytes`` is the
    complete "everything that is not a routed expert" pool — attention, norms, the router, the
    SHARED experts, the token embedding and the output head."""
    split = expert_bytes_detailed(
        model, quant_or_file_size, header=header, layers_total=layers_total, moe_ff=moe_ff, n_ff=n_ff
    )
    return split.expert_bytes, split.non_expert_bytes


# =============================================================================================
# -ot regex generation
# =============================================================================================
def _same_length_alternatives(lo: str, hi: str) -> List[str]:
    """Regex alternatives matching every decimal string from ``lo`` to ``hi``, both same length.

    The classic digit-by-digit range decomposition: share the common prefix, then peel the partial
    first block, the whole middle blocks (a single character class followed by ``[0-9]`` for each
    remaining digit) and the partial last block. Every alternative it returns matches strings of
    exactly ``len(lo)`` characters, which is what makes the fixed-width classes safe to concatenate
    with a following ``\\.``.

    Exhaustively tested rather than argued: the tests compile the generated pattern and run it
    against ``blk.<i>.ffn_up_exps.weight`` for every ``i`` in a window far wider than the range,
    asserting a match exactly on the intended indices and no match on any other."""
    if lo == hi:
        return [lo]
    if len(lo) == 1:
        return [f"[{lo}-{hi}]"]
    if lo[0] == hi[0]:
        return [lo[0] + part for part in _same_length_alternatives(lo[1:], hi[1:])]

    tail = len(lo) - 1
    zeros = "0" * tail
    nines = "9" * tail
    out: List[str] = []

    if lo[1:] == zeros:
        mid_lo = int(lo[0])
    else:
        out.extend(lo[0] + part for part in _same_length_alternatives(lo[1:], nines))
        mid_lo = int(lo[0]) + 1

    if hi[1:] == nines:
        mid_hi = int(hi[0])
        trailer: List[str] = []
    else:
        mid_hi = int(hi[0]) - 1
        trailer = [hi[0] + part for part in _same_length_alternatives(zeros, hi[1:])]

    if mid_lo <= mid_hi:
        head = str(mid_lo) if mid_lo == mid_hi else f"[{mid_lo}-{mid_hi}]"
        out.append(head + "[0-9]" * tail)

    out.extend(trailer)
    return out


def _range_alternatives(lo: int, hi: int) -> List[str]:
    """Regex alternatives matching the decimal form of every integer in ``[lo, hi]``, and no other.

    Numbers of different digit-lengths are decomposed separately, because a fixed-width class
    (``[1-3][0-9]``) can only match a fixed width — which is the property that stops a pattern built
    for layers 0-19 from matching ``blk.105.``. Layer indices in a GGUF are written without leading
    zeros, so the digit-length partition is exactly the numeric partition.

    Deterministic and ordered smallest-length-first, so the same layer set always compiles to the
    same string."""
    lo = max(0, int(lo))
    hi = int(hi)
    if hi < lo:
        return []
    out: List[str] = []
    for length in range(len(str(lo)), len(str(hi)) + 1):
        low_bound = 0 if length == 1 else 10 ** (length - 1)
        high_bound = 10 ** length - 1
        a = max(lo, low_bound)
        b = min(hi, high_bound)
        if a > b:
            continue
        out.extend(_same_length_alternatives(str(a), str(b)))
    return out


def _contiguous_runs(values: Iterable[int]) -> List[Tuple[int, int]]:
    """Sorted unique integers collapsed into inclusive ``(start, end)`` runs."""
    ordered = sorted({int(v) for v in values if int(v) >= 0})
    runs: List[Tuple[int, int]] = []
    for value in ordered:
        if runs and value == runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], value)
        else:
            runs.append((value, value))
    return runs


def expert_override_pattern(
    layers: Iterable[int], *, buffer_type: str = OVERRIDE_BUFFER_CPU
) -> Optional[str]:
    """The ``--override-tensor`` value that places these layers' ROUTED experts on ``buffer_type``.

    Shape of the result, which is llama.cpp's ``-ot`` value format::

        blk\\.(?:2[0-9]|3[0-9])\\.ffn_(?:gate|up|down)(?:_exps|\\.[0-9]+)\\.=CPU
        \\_____ layer set _____/\\________ routed expert tensors ________/ \\buffer

    llama.cpp matches this with a *search*, not a full match, so the pattern is written to be
    unambiguous anywhere inside a tensor name rather than relying on anchors.

    **Why the tensor tail is enumerated and not ``ffn_.*_exps``.** Getting an ``-ot`` regex wrong is
    silent in both directions. Too narrow and it places NOTHING: the server starts, prints no
    warning, and tries to fit the whole model on the card. Too wide and it exiles the ROUTER
    (``ffn_gate_inp``) or the SHARED experts (``ffn_*_shexp``) to host memory — tensors that run on
    every single token, so the cost is paid continuously for almost no space saved. Enumerating
    ``gate|up|down`` and requiring either the fused ``_exps`` suffix or an un-fused ``.<index>``
    makes both failures impossible by construction, and the tests assert it against real tensor-name
    strings in both directions.

    Returns ``None`` for an empty layer set — there is nothing to override, and emitting a pattern
    that matches nothing would be strictly worse than emitting no flag.

    ``buffer_type`` is llama.cpp's buffer name: ``CPU`` for host memory, ``CUDA0`` / ``CUDA1`` to
    pin a tensor class to a specific device.

    **Honest limit.** :data:`~forgeloop.fleet.inspect.EXPERT_TENSOR_RE` recognises any
    ``ffn_<word>_exps`` as a routed expert, while this pattern enumerates the SwiGLU triple
    ``gate|up|down`` that every current converter emits. If an architecture ever introduced a fourth
    projection name, the byte split would count it as an expert and this regex would leave it on the
    device — an under-placement, which shows up as more VRAM used than predicted rather than as a
    silent mis-route. ``--cpu-moe`` / ``--n-cpu-moe`` have no such gap because llama.cpp resolves
    the tensor set internally, which is a reason to prefer them when the build has them."""
    runs = _contiguous_runs(layers)
    if not runs:
        return None
    alternatives: List[str] = []
    for start, end in runs:
        alternatives.extend(_range_alternatives(start, end))
    if not alternatives:
        return None
    return (
        r"blk\.(?:" + "|".join(alternatives) + r")\." + EXPERT_TENSOR_TAIL + "=" + str(buffer_type)
    )


# =============================================================================================
# The placement
# =============================================================================================
@dataclass(frozen=True)
class MoePlacement:
    """Where a MoE's tensors go, which flag says so, and what that costs in VRAM and RAM.

    ``applicable`` is False for a dense model, for a model with no expert bytes, and for a machine
    with no GPU. Every other field is then zero and ``sentence`` says why: a placement that reported
    ``--cpu-moe`` for a dense model would be a nonsense flag on a real command line.

    ``fits`` is meaningful only when ``applicable`` is True, and it answers one question:
    ``vram_bytes <= vram_budget``. False means even ``--cpu-moe`` — every expert in host RAM — does
    not fit the budget, which is a real outcome on a small card at a long context and must be
    reported rather than rounded away.

    ``flag`` / ``flag_value`` are literal llama.cpp spellings, so ``extra_flags()`` can be dropped
    straight into :attr:`~forgeloop.fleet.types.InferenceConfig.extra` and
    :func:`forgeloop.fleet.runtimes.llamacpp.build_argv` will gate them against the build's own
    ``--help`` like any other flag.

    ``vram_bytes`` and ``ram_bytes`` are ESTIMATES. The KV, compute-buffer and backend-context terms
    come from :mod:`forgeloop.fleet.memory` and carry that module's honesty (the compute buffer in
    particular is a shape-correct upper bound, not a prediction); the weight terms are as good as
    ``split_measured`` says."""

    applicable: bool
    fits: bool
    flag: str
    flag_value: str
    n_cpu_moe: int
    gpu_expert_layers: int
    eligible_layers: int
    layers_total: int
    expert_bytes_total: int
    expert_bytes_gpu: int
    expert_bytes_cpu: int
    non_expert_bytes_total: int
    non_expert_bytes_gpu: int
    non_expert_bytes_cpu: int
    kv_bytes_total: int
    kv_bytes_gpu: int
    kv_bytes_cpu: int
    compute_bytes: int
    runtime_bytes: int
    vram_bytes: int
    ram_bytes: int
    vram_budget: int
    per_layer_expert_bytes: Tuple[int, ...] = ()
    split_basis: str = ""
    split_measured: bool = False
    sentence: str = ""
    notes: Tuple[str, ...] = ()

    @property
    def vram_headroom_bytes(self) -> int:
        """Budget minus predicted VRAM. Negative means the placement does not fit."""
        return int(self.vram_budget) - int(self.vram_bytes)

    def extra_flags(self) -> Dict[str, str]:
        """This placement as ``InferenceConfig.extra`` entries, ready for ``build_argv``.

        Empty when no flag is needed (a dense model, or a MoE whose experts all fit on the device).
        A boolean switch is stored with an empty value, which is the convention ``extra`` already
        uses and which ``build_argv``'s passthrough turns into a bare flag."""
        if not self.applicable or not self.flag:
            return {}
        return {self.flag: str(self.flag_value)}

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _not_applicable(
    model: ModelProfile,
    layers_total: int,
    vram_budget: int,
    reason: str,
    notes: Sequence[str] = (),
) -> MoePlacement:
    """A zeroed placement that says "expert offload does not apply here", and why.

    Returned instead of a made-up flag for a dense model, a model with no expert bytes, or a machine
    with no accelerator. Everything numeric is 0 so a consumer that adds these up gets 0, and
    ``sentence`` carries the explanation a user reads."""
    return MoePlacement(
        applicable=False,
        fits=False,
        flag="",
        flag_value="",
        n_cpu_moe=0,
        gpu_expert_layers=0,
        eligible_layers=0,
        layers_total=int(layers_total),
        expert_bytes_total=0,
        expert_bytes_gpu=0,
        expert_bytes_cpu=0,
        non_expert_bytes_total=0,
        non_expert_bytes_gpu=0,
        non_expert_bytes_cpu=0,
        kv_bytes_total=0,
        kv_bytes_gpu=0,
        kv_bytes_cpu=0,
        compute_bytes=0,
        runtime_bytes=0,
        vram_bytes=0,
        ram_bytes=0,
        vram_budget=max(0, int(vram_budget)),
        per_layer_expert_bytes=(),
        split_basis="not_applicable",
        split_measured=False,
        sentence=f"{_model_label(model)}: {reason}",
        notes=tuple(notes),
    )


def solve_cpu_moe(
    model: ModelProfile,
    hardware: HardwareProfile,
    config: InferenceConfig,
    vram_budget: int,
    *,
    header: Optional[GGUFHeader] = None,
    split: Optional[ExpertSplit] = None,
    available_flags: Optional[Sequence[str]] = None,
    quant_or_file_size: Optional[Union[int, BitsLike]] = None,
    moe_ff: int = 0,
    n_ff: int = 0,
) -> MoePlacement:
    """Solve for the largest number of GPU-resident expert layers that fits ``vram_budget``.

    **The two flags and why the choice matters.** ``--cpu-moe`` puts *all* routed experts in host
    RAM. On a 6 GB card facing a 17 GiB MoE that is the difference between "will not start" and
    "runs" — measured on this repository's development machine, 1.17 tok/s decode with ``--cpu-moe``
    against 0.489 for the plain layer-fraction hybrid. But it is coarse, and on THIS machine it is
    also not enough on its own: ``--cpu-moe --no-mmap`` asks the host for the whole expert set as a
    single 17.7 GB buffer and does not load, so the coarse flag can only be used mapped, which costs
    the prefill penalty in :data:`MMAP_THRASH_NOTE`. And it is coarse in the ordinary sense too: once the non-expert trunk, the KV cache, the compute buffer and the CUDA context are
    placed, whatever VRAM is left over is simply wasted, and on this model each expert layer left in
    RAM is bytes crossing the host bus on every token that touches it. ``--n-cpu-moe N`` keeps the
    experts of the FIRST N layers on the CPU and lets the GPU take the remaining ``L - N``. This
    function solves for the smallest such N.

    **The monotonicity this relies on, stated because the solution is only exact because of it.**
    Let ``V(k)`` be the VRAM demand of a placement with ``k`` GPU-resident expert layers, where the
    layers are taken from the highest index downwards — which is exactly what ``--n-cpu-moe N``
    does, since it reserves a *prefix* ``[0, N)`` for the host and hands the *suffix* ``[N, L)`` to
    the device. Then::

        V(k + 1) - V(k) = per_layer_expert_bytes[E - 1 - k]  >=  0     (E = min(-ngl, L))

    because every other term (the non-expert trunk, the KV cache, the compute buffer, the backend
    context) is independent of ``k``, and a tensor cannot have negative size. ``V`` is therefore
    non-decreasing in ``k``, the feasible set ``{k : V(k) <= budget}`` is a down-closed prefix
    ``{0, 1, ..., K}``, and the greedy walk from the top is exact — it cannot skip a feasible ``k``
    and there is no better ``k`` past the first infeasible one. Note that this holds **without**
    assuming the per-layer expert bytes are equal: they are read per layer from the tensor table
    when one is available, and architectures whose first layers are dense contribute 0 for those
    layers. It also means the property the tests assert — *more VRAM never yields fewer GPU expert
    layers* — is a theorem about this function and not a coincidence of a fixture.

    **What is charged to VRAM.** Split by tensor CLASS, never by layer fraction:

    * the backend context (:func:`forgeloop.fleet.memory.runtime_overhead_bytes`) and the compute
      buffer (:func:`forgeloop.fleet.memory.compute_buffer_bytes`) — both fixed in ``k``;
    * the non-expert tensors of every layer ``-ngl`` covers, plus the ``token_embd``/``output`` pair
      when ``config.gpu_layers`` exceeds the layer count, which is llama.cpp's own ``-ngl``
      counting;
    * the KV cache of the layers ``-ngl`` covers — the attention stays on the device under expert
      offload, so the cache follows it — unless the config sets ``-nkvo``, in which case none of it
      is;
    * the routed experts of layers ``[N, min(-ngl, L))``.

    ``config.gpu_layers`` bounds which layers are eligible at all: a layer whose attention is on the
    host cannot have its experts on the device. The companion setting for this placement is
    therefore ``-ngl`` at full depth — keeping the whole non-expert trunk resident is the *point* of
    expert offload — and a note is added when the config asks for less.

    **No margin is applied.** ``vram_budget`` is used exactly as given, matching this package's
    division of labour: the estimator reports demand and :mod:`forgeloop.fleet.feasibility` owns the
    margin. Pass :func:`forgeloop.fleet.feasibility.usable_vram_bytes`, not a raw device total.

    ``available_flags`` is the literal flag vocabulary of the target build — pass
    ``HelpCapabilities.flags`` from :mod:`forgeloop.fleet.runtimes.llamacpp`. It is a plain sequence
    of strings rather than a runtime object so this module keeps no dependency on the runtime layer.
    When it is omitted, ``--n-cpu-moe`` and ``--override-tensor`` are assumed available and a note
    says so; ``build_argv`` gates every flag against the real ``--help`` regardless, so the worst
    case is a reported drop rather than a failed launch. When ``--n-cpu-moe`` is absent but
    ``-ot`` is present the same placement is emitted as an override regex; when neither is present
    the placement is DEMOTED to ``--cpu-moe`` and re-costed, because the returned numbers must
    describe the server that will actually run.

    Returns a :class:`MoePlacement`. A dense model, a model with no expert bytes, or a machine with
    no GPU returns ``applicable=False`` with an explanatory sentence — never a fabricated flag."""
    layers = _layers_total(model, config)
    budget = max(0, int(vram_budget))

    if layers <= 0:
        return _not_applicable(
            model, layers, budget,
            "the layer count is unknown, and expert placement is expressed per layer "
            "(--n-cpu-moe N, or blk.N in an -ot regex)",
        )
    if not model.is_moe:
        return _not_applicable(
            model, layers, budget,
            "this is a dense model — it has no routed expert tensors, so --cpu-moe and "
            "--n-cpu-moe have nothing to move. Size it with memory.max_gpu_layers_for instead",
        )

    gpu = hardware.primary_gpu
    if gpu is None:
        return _not_applicable(
            model, layers, budget,
            "this machine has no accelerator, so there is no VRAM to keep experts out of; the "
            "whole model runs from host RAM already",
        )

    if split is None:
        split = expert_bytes_detailed(
            model,
            quant_or_file_size,
            header=header,
            layers_total=layers,
            moe_ff=moe_ff,
            n_ff=n_ff,
        )
    if split.expert_bytes <= 0:
        return _not_applicable(
            model, layers, budget,
            "no routed expert bytes were found in this model's weights, so there is nothing for "
            f"expert offload to move (split basis: {split.basis})",
        )

    notes: List[str] = []
    if not split.measured:
        notes.append(f"expert/non-expert split is an ESTIMATE ({split.basis}): {split.note}")
    elif split.note:
        notes.append(split.note)

    # -- what -ngl makes eligible ---------------------------------------------------------------
    ngl = int(config.gpu_layers)
    eligible = max(0, min(ngl, layers))
    offload_non_layer = ngl > layers
    if eligible <= 0:
        # -ngl 0: nothing is device-resident, so there is no VRAM for experts to be kept out of.
        # --cpu-moe here would be a no-op flag on a CPU-only configuration, and reporting one would
        # be worse than reporting none.
        return _not_applicable(
            model, layers, budget,
            f"-ngl {ngl} places nothing on the GPU, so there is no device residency for expert "
            "offload to protect; --cpu-moe is a no-op on a CPU-only configuration",
            notes=notes,
        )
    if eligible < layers:
        notes.append(
            f"-ngl {ngl} keeps the attention of layers {eligible}-{layers - 1} on the host, so "
            f"their experts cannot be device-resident either; expert offload works best with -ngl "
            f"at full depth ({layers + 1}), which is the configuration this placement is designed "
            f"for"
        )

    per_layer_expert = list(split.per_layer_expert)
    if len(per_layer_expert) < layers:
        per_layer_expert += [0] * (layers - len(per_layer_expert))
    per_layer_non_expert = list(split.per_layer_non_expert)
    if len(per_layer_non_expert) < layers:
        per_layer_non_expert += [0] * (layers - len(per_layer_non_expert))

    # -- fixed terms ----------------------------------------------------------------------------
    backend = _backend_for(hardware)
    runtime = runtime_overhead_bytes(backend)
    compute = compute_buffer_bytes(model, config.batch, config.ubatch, config.context, config.flash_attn)

    kv_k, kv_v = kv_cache_sides(
        model,
        config.context,
        kv_bits_k=config.cache_type_k,
        kv_bits_v=config.cache_type_v,
        parallel=_parallel(config),
    )
    kv_total = kv_k + kv_v
    kv_gpu = 0 if no_kv_offload_requested(config) else kv_total * eligible // layers
    kv_cpu = kv_total - kv_gpu

    non_expert_gpu = sum(per_layer_non_expert[:eligible]) + (
        split.non_layer_bytes if offload_non_layer else 0
    )
    non_expert_gpu = min(non_expert_gpu, split.non_expert_bytes)
    non_expert_cpu = split.non_expert_bytes - non_expert_gpu

    fixed = runtime + compute + non_expert_gpu + kv_gpu

    # -- the solve: walk down from the highest layer while it still fits ------------------------
    # Exact because V(k) is non-decreasing in k (see the docstring). No search, no binary chop:
    # a single pass over at most `eligible` layers, taken from the top, which is the order
    # --n-cpu-moe hands them to the device in.
    remaining = budget - fixed
    n_cpu_moe = eligible
    expert_gpu = 0
    while n_cpu_moe > 0:
        cost = per_layer_expert[n_cpu_moe - 1]
        if expert_gpu + cost > remaining:
            break
        expert_gpu += cost
        n_cpu_moe -= 1

    # Layers past -ngl are always host-resident; the flag value is a count of the LEADING layers
    # kept on the host, so it must cover them too.
    n_flag = n_cpu_moe + (layers - eligible)
    gpu_expert_layers = max(0, eligible - n_cpu_moe)

    # -- flag selection, then re-cost if the build forces a coarser placement --------------------
    has_n_cpu_moe = available_flags is None or "--n-cpu-moe" in set(available_flags)
    has_cpu_moe = available_flags is None or "--cpu-moe" in set(available_flags)
    # The build's own spelling wins: a help text that lists only `-ot` must not be handed
    # `--override-tensor`, which is the same rule build_argv applies to every other flag.
    if available_flags is None:
        ot_spelling: Optional[str] = "--override-tensor"
    else:
        flag_set = set(available_flags)
        ot_spelling = next(
            (name for name in ("--override-tensor", "-ot") if name in flag_set), None
        )
    has_ot = ot_spelling is not None
    if available_flags is None:
        notes.append(
            "the target build's flag vocabulary was not supplied; --n-cpu-moe / --override-tensor "
            "are assumed available. build_argv gates every flag against the build's own --help, so "
            "an absent flag is reported as a drop rather than failing the launch"
        )

    flag = ""
    flag_value = ""
    if gpu_expert_layers <= 0:
        # Every expert on the host anyway: --cpu-moe says it in one word and exists on more builds.
        n_flag = layers
        n_cpu_moe = layers
        gpu_expert_layers = 0
        expert_gpu = 0
        if has_cpu_moe:
            flag, flag_value = "--cpu-moe", ""
        elif has_ot:
            flag, flag_value = str(ot_spelling), ""  # value filled in below
        else:
            notes.append(
                "this build accepts neither --cpu-moe nor --override-tensor: expert offload cannot "
                "be expressed, and this model will not fit"
            )
    elif n_flag <= 0:
        # Everything fits on the device; no expert offload flag is needed at all.
        notes.append(
            "the whole model fits in the VRAM budget: no expert offload is needed, and adding "
            "--cpu-moe here would move bytes to the host for no reason"
        )
    elif has_n_cpu_moe:
        flag, flag_value = "--n-cpu-moe", str(n_flag)
    elif has_ot:
        flag, flag_value = str(ot_spelling), ""  # value filled in below
    elif has_cpu_moe:
        # Demotion: the build can only express "all experts on the host", so that is what will run
        # and that is what must be costed. Re-cost rather than report a placement that cannot happen.
        notes.append(
            f"this build has --cpu-moe but not --n-cpu-moe or --override-tensor, so the "
            f"{gpu_expert_layers} expert layer(s) that would have fit on the device cannot be "
            f"expressed; demoting to --cpu-moe (all experts in host RAM)"
        )
        flag, flag_value = "--cpu-moe", ""
        n_flag = layers
        n_cpu_moe = layers
        gpu_expert_layers = 0
        expert_gpu = 0
    else:
        notes.append(
            "this build accepts no expert-offload flag at all; the placement below is what would "
            "happen with none of them, which for this model does not fit"
        )
        n_flag = 0
        n_cpu_moe = 0
        gpu_expert_layers = eligible
        expert_gpu = sum(per_layer_expert[:eligible])

    if flag in ("--override-tensor", "-ot"):
        spec = expert_override_pattern(range(0, n_flag))
        flag_value = spec or ""
        if not spec:
            flag, flag_value = "", ""

    expert_cpu = split.expert_bytes - expert_gpu
    vram = fixed + expert_gpu
    ram = (
        HOST_PROCESS_BYTES
        + non_expert_cpu
        + expert_cpu
        + kv_cpu
        + compute
        + CPU_RUNTIME_BYTES
    )
    fits = vram <= budget

    # -- mmap: the silent prefill penalty ---------------------------------------------------------
    host_resident = expert_cpu + non_expert_cpu
    available_ram = int(hardware.memory.available_bytes) or int(hardware.memory.total_bytes)
    if config.mmap and host_resident > 0 and available_ram > 0:
        if host_resident >= available_ram * MMAP_RESIDENT_WARN_FRACTION:
            notes.append(MMAP_THRASH_NOTE)

    # -- the contiguous host buffer: the constraint that decides whether it STARTS -----------------
    # Only under --no-mmap, because that is what makes ggml allocate rather than map. `expert_cpu`
    # alone, not `host_resident`: the non-expert trunk is a different set of buffers and only the
    # routed-expert set is requested in one piece. See CONTIGUOUS_HOST_BUFFER_WARN_FRACTION for the
    # four measured runs and for why this warns instead of gating.
    if not config.mmap and expert_cpu > 0 and available_ram > 0:
        if expert_cpu >= available_ram * CONTIGUOUS_HOST_BUFFER_WARN_FRACTION:
            notes.append(
                f"{CONTIGUOUS_HOST_BUFFER_NOTE} This placement's single request is "
                f"{fmt_bytes(expert_cpu)} against {fmt_bytes(available_ram)} available "
                f"({expert_cpu / available_ram:.0%})."
            )

    if not fits:
        notes.append(
            f"this placement still needs {fmt_bytes(vram)} of VRAM against a {fmt_bytes(budget)} "
            f"budget even with every expert it can move to the host. The remaining levers are the "
            f"context (the KV cache and the compute buffer both scale with it), a quantized KV "
            f"cache, and -ngl"
        )

    sentence = _placement_sentence(
        model=model,
        split=split,
        flag=flag,
        flag_value=flag_value,
        n_flag=n_flag,
        gpu_expert_layers=gpu_expert_layers,
        layers=layers,
        vram=vram,
        ram=ram,
        budget=budget,
        fits=fits,
    )

    return MoePlacement(
        applicable=True,
        fits=fits,
        flag=flag,
        flag_value=flag_value,
        n_cpu_moe=n_flag,
        gpu_expert_layers=gpu_expert_layers,
        eligible_layers=eligible,
        layers_total=layers,
        expert_bytes_total=split.expert_bytes,
        expert_bytes_gpu=expert_gpu,
        expert_bytes_cpu=expert_cpu,
        non_expert_bytes_total=split.non_expert_bytes,
        non_expert_bytes_gpu=non_expert_gpu,
        non_expert_bytes_cpu=non_expert_cpu,
        kv_bytes_total=kv_total,
        kv_bytes_gpu=kv_gpu,
        kv_bytes_cpu=kv_cpu,
        compute_bytes=compute,
        runtime_bytes=runtime,
        vram_bytes=vram,
        ram_bytes=ram,
        vram_budget=budget,
        per_layer_expert_bytes=tuple(per_layer_expert),
        split_basis=split.basis,
        split_measured=split.measured,
        sentence=sentence,
        notes=tuple(notes),
    )


def _placement_sentence(
    *,
    model: ModelProfile,
    split: ExpertSplit,
    flag: str,
    flag_value: str,
    n_flag: int,
    gpu_expert_layers: int,
    layers: int,
    vram: int,
    ram: int,
    budget: int,
    fits: bool,
) -> str:
    """One deterministic English sentence describing a placement, for the CLI and the plan log.

    Always names the provenance of the expert figure and always labels the memory numbers as
    predictions: the point of this module is that a user on a 6 GB card can see *why* a 30B model is
    about to run, and a sentence that presented an estimate as a measurement would defeat that."""
    label = _model_label(model)
    provenance = "from the GGUF tensor table" if split.measured else f"estimated, {split.basis}"
    head = (
        f"{label}: {fmt_bytes(split.expert_bytes)} of routed experts and "
        f"{fmt_bytes(split.non_expert_bytes)} of everything else ({provenance})."
    )

    if flag == "--cpu-moe":
        action = " --cpu-moe keeps every expert in host RAM and the whole non-expert trunk on the GPU"
    elif flag == "--n-cpu-moe":
        action = (
            f" --n-cpu-moe {flag_value} keeps the first {n_flag} of {layers} layers' experts in "
            f"host RAM and puts the other {gpu_expert_layers} on the GPU alongside the non-expert "
            f"trunk"
        )
    elif flag in ("--override-tensor", "-ot"):
        action = (
            f" an -ot override keeps the first {n_flag} of {layers} layers' experts in host RAM and "
            f"puts the other {gpu_expert_layers} on the GPU alongside the non-expert trunk"
        )
    elif fits:
        action = " no expert offload is needed: the model fits the VRAM budget as it is"
    else:
        # No flag AND it does not fit: the build could not express any expert offload, so what is
        # costed below is every expert on the device. Saying "no offload is needed" here would be a
        # lie in the one case where the user most needs the truth.
        action = (
            " no expert-offload flag is available on this build, so every expert stays on the "
            "device and the figures below are what that would cost"
        )

    verdict = "fits" if fits else "DOES NOT FIT"
    tail = (
        f". Predicted {fmt_bytes(vram)} VRAM against a {fmt_bytes(budget)} budget ({verdict}) and "
        f"{fmt_bytes(ram)} RAM. Both are ESTIMATES; the benchmark measures the truth."
    )
    return head + action + tail


def override_tensor_spec(
    placement: MoePlacement, *, buffer_type: str = OVERRIDE_BUFFER_CPU
) -> Optional[str]:
    """A placement written as llama.cpp's ``-ot`` value, or ``None`` when there is nothing to place.

    Two reasons to want this instead of ``--n-cpu-moe``:

    * **The build has ``-ot`` but not ``--n-cpu-moe``.** ``--override-tensor`` is the older and more
      widely present flag; ``--cpu-moe`` / ``--n-cpu-moe`` arrived later. On such a build this is
      the only way to express a partial expert placement, and :func:`solve_cpu_moe` already selects
      it when told the build's flag vocabulary.
    * **Finer control than a prefix count.** ``--n-cpu-moe N`` can only express "the first N
      layers"; an ``-ot`` regex can name any set of layers, and any buffer — pass
      ``buffer_type="CUDA1"`` to pin a class of tensors to a second device.

    Returns ``None`` when the placement is not applicable or keeps no experts on the host, because
    an ``-ot`` pattern that matches nothing is worse than no flag: llama.cpp accepts it, places
    nothing, prints no warning, and the user is left with a server that behaves as if the flag were
    never passed. See :func:`expert_override_pattern` for the pattern's construction and for why
    the router and the shared experts are excluded by shape rather than by hope."""
    if not placement.applicable or placement.n_cpu_moe <= 0:
        return None
    return expert_override_pattern(range(0, int(placement.n_cpu_moe)), buffer_type=buffer_type)


# =============================================================================================
# --no-kv-offload
# =============================================================================================
@dataclass(frozen=True)
class KvOffloadDecision:
    """Whether to pass ``-nkvo``, what it buys, and what it costs.

    Truthy exactly when :attr:`no_kv_offload` is True, so a caller may write
    ``if kv_offload_decision(...):`` and get the boolean the flag question asks for, while a caller
    that wants to print the reasoning has it on the same object. The reasoning is the point: this is
    a trade, and a trade with an unstated other side is advice, not analysis."""

    no_kv_offload: bool
    reason: str
    kv_bytes_total: int
    kv_bytes_freed: int
    expert_layers_without: int
    expert_layers_with: int
    layers_gained: int
    vram_without: int
    vram_with: int
    vram_budget: int
    notes: Tuple[str, ...] = ()

    def __bool__(self) -> bool:
        return bool(self.no_kv_offload)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def kv_offload_decision(
    model: ModelProfile,
    config: InferenceConfig,
    hardware: HardwareProfile,
    *,
    vram_budget: Optional[int] = None,
    header: Optional[GGUFHeader] = None,
    split: Optional[ExpertSplit] = None,
    available_flags: Optional[Sequence[str]] = None,
    quant_or_file_size: Optional[Union[int, BitsLike]] = None,
    moe_ff: int = 0,
    n_ff: int = 0,
) -> KvOffloadDecision:
    """Should this configuration pass ``--no-kv-offload``? Answers by SOLVING BOTH PLACEMENTS.

    ``-nkvo`` moves the whole KV cache from VRAM to host RAM. On a 6 GB card that is real money:
    the cache freed is VRAM that can hold WEIGHTS instead, and under expert offload weights are
    counted in expert layers, so the flag can be the difference between (say) 20 and 30
    device-resident expert layers. It is not free — attention then reads and writes its cache across
    the host bus on every token, which is exactly the traffic a GPU exists to avoid — so it is only
    worth paying when the VRAM it frees is actually SPENT.

    **The rule, and it is the whole function: freeing VRAM you then leave empty is a pure loss.**
    Every byte the cache stops occupying is a byte of attention bandwidth given up. If the freed
    VRAM does not convert into at least one more device-resident expert layer — because the budget
    was not the binding constraint, or because one expert layer is larger than the whole cache — the
    answer is False and the reason says which of those it was. This function does not estimate that
    conversion; it runs :func:`solve_cpu_moe` twice, once with the config as given and once with
    ``-nkvo`` forced, and compares the two answers. The comparison is therefore exactly as accurate
    as the placement solver, and cannot drift away from it.

    **What is NOT modelled, said plainly.** The cost side is qualitative. This repository has not
    measured the attention slowdown from a host-resident KV cache on this machine or any other, and
    it will not invent one: there is no tokens-per-second number here, no assumed PCIe efficiency,
    and no threshold tuned to a benchmark that was never run. The decision is made purely on whether
    the trade buys resident weights, and :mod:`forgeloop.fleet.bench` is what settles whether the
    trade was good.

    ``vram_budget`` defaults to the primary GPU's reported available VRAM **with no safety margin**,
    and a note says so. Pass :func:`forgeloop.fleet.feasibility.usable_vram_bytes` for a real
    decision.

    Returns a :class:`KvOffloadDecision`, which is truthy exactly when the flag is recommended. A
    dense model, a machine with no GPU, and a config that already sets ``-nkvo`` all return a
    False-with-a-reason rather than an exception."""
    notes: List[str] = []
    gpu = hardware.primary_gpu
    layers = _layers_total(model, config)

    def _no(reason: str, **kw: int) -> KvOffloadDecision:
        base: Dict[str, int] = {
            "kv_bytes_total": 0,
            "kv_bytes_freed": 0,
            "expert_layers_without": 0,
            "expert_layers_with": 0,
            "layers_gained": 0,
            "vram_without": 0,
            "vram_with": 0,
            "vram_budget": int(budget),
        }
        base.update(kw)
        return KvOffloadDecision(no_kv_offload=False, reason=reason, notes=tuple(notes), **base)

    if vram_budget is None:
        if gpu is None:
            budget = 0
        else:
            budget = int(gpu.vram_available_bytes) or int(gpu.vram_total_bytes)
            notes.append(
                "vram_budget was not supplied, so the GPU's reported available VRAM was used with "
                "NO safety margin; pass feasibility.usable_vram_bytes for a decision that accounts "
                "for driver reservations and the desktop compositor"
            )
    else:
        budget = max(0, int(vram_budget))

    if gpu is None:
        return _no("this machine has no accelerator: there is no KV cache in VRAM to move")
    if not model.is_moe:
        return _no(
            "this is a dense model: --no-kv-offload frees VRAM here too, but what it would buy is "
            "whole layers, which memory.max_gpu_layers_for sizes. This function only reasons about "
            "expert placement"
        )
    if no_kv_offload_requested(config):
        return _no("this configuration already sets --no-kv-offload")

    if split is None:
        split = expert_bytes_detailed(
            model,
            quant_or_file_size,
            header=header,
            layers_total=layers,
            moe_ff=moe_ff,
            n_ff=n_ff,
        )

    without = solve_cpu_moe(
        model, hardware, config, budget, split=split, available_flags=available_flags
    )
    forced = replace(config, extra={**dict(config.extra), "no-kv-offload": ""})
    with_flag = solve_cpu_moe(
        model, hardware, forced, budget, split=split, available_flags=available_flags
    )

    if not without.applicable:
        return _no(f"expert placement does not apply here: {without.sentence}")

    freed = without.kv_bytes_gpu
    gained = with_flag.gpu_expert_layers - without.gpu_expert_layers
    common = {
        "kv_bytes_total": without.kv_bytes_total,
        "kv_bytes_freed": freed,
        "expert_layers_without": without.gpu_expert_layers,
        "expert_layers_with": with_flag.gpu_expert_layers,
        "layers_gained": gained,
        "vram_without": without.vram_bytes,
        "vram_with": with_flag.vram_bytes,
        "vram_budget": budget,
    }

    if freed <= 0:
        return _no(
            "no part of the KV cache is in VRAM in this configuration, so --no-kv-offload would "
            "free nothing and cost attention bandwidth for it",
            **common,
        )
    if gained <= 0:
        if without.vram_headroom_bytes > 0 and without.gpu_expert_layers >= without.eligible_layers:
            why = (
                f"every eligible expert layer is already on the GPU with "
                f"{fmt_bytes(without.vram_headroom_bytes)} of the budget unused, so the "
                f"{fmt_bytes(freed)} this would free has nothing to buy"
            )
        else:
            largest = max(without.per_layer_expert_bytes) if without.per_layer_expert_bytes else 0
            why = (
                f"the {fmt_bytes(freed)} it would free is less than the {fmt_bytes(largest)} an "
                f"expert layer costs, so it buys no additional resident weights"
            )
        return _no(
            f"NO: {why}. Freeing VRAM that is then left empty is a pure loss — the attention would "
            f"read and write its cache over the host bus on every token and get nothing back",
            **common,
        )

    reason = (
        f"YES: moving {fmt_bytes(freed)} of KV cache to host RAM buys {gained} more "
        f"device-resident expert layer(s) ({without.gpu_expert_layers} -> "
        f"{with_flag.gpu_expert_layers} of {with_flag.eligible_layers}). The cost is real and is "
        f"NOT quantified here: attention then reads and writes its cache across the host bus on "
        f"every token, and ForgeLoop has measured no number for that slowdown on this machine. The "
        f"benchmark stage is what settles whether the trade was worth it"
    )
    return KvOffloadDecision(no_kv_offload=True, reason=reason, notes=tuple(notes), **common)


# =============================================================================================
# The memory estimate for a placement
# =============================================================================================
def estimate_placement(
    model: ModelProfile,
    config: InferenceConfig,
    hardware: HardwareProfile,
    placement: MoePlacement,
) -> MemoryEstimate:
    """A :class:`~forgeloop.fleet.types.MemoryEstimate` for a MoE placement, split by tensor CLASS.

    **Why this is not ``memory.estimate``.** ``memory.estimate``'s ``HYBRID`` branch divides the
    weights by ``gpu_layers / layers_total``: every layer is assumed to cost the same and to move as
    a unit. That is the correct model for ``-ngl`` and it cannot express what ``--cpu-moe`` does,
    which is to cut *inside* a layer — attention and norms on the device, routed experts on the
    host. Approximating the class split with a layer fraction is not a small error for a model like
    Qwen3-30B-A3B, where the experts are ~95% of the bytes: a layer fraction would put ~95% of a
    ``--cpu-moe`` plan's weights in the wrong pool, in the direction that causes an OOM. So the
    arithmetic is written out here, in the module that owns the class split, and ``memory.py`` is
    left alone (another module's estimate must not silently change shape underneath its callers).

    Every term this module does not own comes from :mod:`forgeloop.fleet.memory` and is already in
    the placement: the KV cache (exact), the compute buffer (a shape-correct upper bound, charged to
    BOTH sides because both backends build a graph — the same over-statement ``memory.estimate``
    makes, in the same safe direction), and the backend context (a named prior).

    ``breakdown`` carries the whole arithmetic, including the MoE-specific keys a layer-split
    estimate has no room for: ``expert_total`` / ``expert_vram`` / ``expert_ram``,
    ``non_expert_total`` / ``non_expert_vram`` / ``non_expert_ram``, ``moe_n_cpu_moe``,
    ``moe_gpu_expert_layers``, ``moe_layers_total``. Three keys are FLAGS rather than byte counts
    and are named so: ``expert_split_measured`` (1 = the class split was read from a GGUF tensor
    table, 0 = derived), ``moe_placement_fits`` (1 = the placement is within the budget it was
    solved against), and ``mmap_thrash_risk`` (1 = the host-resident share is at or above
    :data:`MMAP_RESIDENT_WARN_FRACTION` of this machine's available RAM while ``mmap`` is on — see
    :data:`MMAP_THRASH_NOTE` for the two measurements behind that warning).

    ``disk_bytes`` is 0 even under mmap. That is deliberate: with ``--no-mmap`` the host-resident
    bytes are genuinely resident, and with mmap they are page-cache-backed with no honest way to say
    how much stays hot. Reporting a fabricated resident fraction would be worse than reporting the
    full demand and raising the risk flag, so this reports the full demand.

    A non-applicable placement (a dense model) returns a zeroed estimate rather than raising: the
    caller asked what a placement costs and the answer is "there is no placement"."""
    if not placement.applicable:
        return MemoryEstimate(breakdown={"moe_placement_applicable": 0})

    compute_terms = compute_buffer_terms(
        model, config.batch, config.ubatch, config.context, config.flash_attn
    )
    weights_total = placement.expert_bytes_total + placement.non_expert_bytes_total
    vram = int(placement.vram_bytes)
    ram = int(placement.ram_bytes)

    available_ram = int(hardware.memory.available_bytes) or int(hardware.memory.total_bytes)
    host_resident = placement.expert_bytes_cpu + placement.non_expert_bytes_cpu
    thrash = bool(
        config.mmap
        and available_ram > 0
        and host_resident >= available_ram * MMAP_RESIDENT_WARN_FRACTION
    )

    gpu = hardware.primary_gpu
    unified = bool(gpu is not None and gpu.unified_memory)

    breakdown: Dict[str, int] = {
        "weights_total": weights_total,
        "weights_vram": placement.expert_bytes_gpu + placement.non_expert_bytes_gpu,
        "weights_ram": placement.expert_bytes_cpu + placement.non_expert_bytes_cpu,
        "expert_total": placement.expert_bytes_total,
        "expert_vram": placement.expert_bytes_gpu,
        "expert_ram": placement.expert_bytes_cpu,
        "non_expert_total": placement.non_expert_bytes_total,
        "non_expert_vram": placement.non_expert_bytes_gpu,
        "non_expert_ram": placement.non_expert_bytes_cpu,
        "expert_split_measured": 1 if placement.split_measured else 0,
        "kv_total": placement.kv_bytes_total,
        "kv_vram": placement.kv_bytes_gpu,
        "kv_ram": placement.kv_bytes_cpu,
        "compute_vram": placement.compute_bytes,
        "compute_ram": placement.compute_bytes,
        "runtime_vram": placement.runtime_bytes,
        "runtime_ram": CPU_RUNTIME_BYTES,
        "host_process": HOST_PROCESS_BYTES,
        "moe_placement_applicable": 1,
        "moe_placement_fits": 1 if placement.fits else 0,
        "moe_n_cpu_moe": placement.n_cpu_moe,
        "moe_gpu_expert_layers": placement.gpu_expert_layers,
        "moe_eligible_layers": placement.eligible_layers,
        "moe_layers_total": placement.layers_total,
        "mmap_thrash_risk": 1 if thrash else 0,
        "unified_memory": 1 if unified else 0,
        "vram_budget": placement.vram_budget,
        "vram_total": vram,
        "ram_total": ram,
        "disk_total": 0,
    }
    breakdown.update(compute_terms)
    breakdown["compute_total"] = placement.compute_bytes

    return MemoryEstimate(
        weights_bytes=weights_total,
        kv_bytes=placement.kv_bytes_total,
        compute_bytes=placement.compute_bytes,
        runtime_bytes=placement.runtime_bytes,
        total_bytes=vram + ram,
        vram_bytes=vram,
        ram_bytes=ram,
        disk_bytes=0,
        breakdown=breakdown,
    )


__all__ = [
    "BLOCK_TENSOR_RE",
    "EXPERT_TENSOR_TAIL",
    "OVERRIDE_BUFFER_CPU",
    "MMAP_RESIDENT_WARN_FRACTION",
    "MMAP_THRASH_NOTE", "CONTIGUOUS_HOST_BUFFER_NOTE",
    "CONTIGUOUS_HOST_BUFFER_WARN_FRACTION",
    "PLACEMENT_MODE",
    "ExpertSplit",
    "KvOffloadDecision",
    "MoePlacement",
    "estimate_placement",
    "expert_bytes",
    "expert_bytes_detailed",
    "expert_override_pattern",
    "is_routed_expert_tensor",
    "kv_offload_decision",
    "no_kv_offload_requested",
    "override_tensor_spec",
    "solve_cpu_moe",
]
