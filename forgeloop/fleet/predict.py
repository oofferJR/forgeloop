"""Fleet performance prediction — an ANALYTIC model, labelled as one, that says why it is wrong.

Ranking configurations requires a tokens-per-second number for each of them before any of them has
been run. This module produces that number from arithmetic over bandwidths and byte counts, and the
single most important thing about it is the honesty of its label: every :class:`PerfPrediction` it
returns carries ``basis="analytic"``, a ``confidence`` that falls as the inputs leave the region the
model was built for, and a ``notes`` list naming every assumption that went into the figure. The
benchmark stage exists because this module is a prior, not an oracle.

**Decode is memory-bandwidth bound, and that is not an approximation.** Generating one token with
batch size 1 reads every weight the token touches exactly once and does about two floating-point
operations per weight read. At two flops per two bytes (fp16) — or per half a byte (q4) — the
arithmetic intensity is around 1-4 flop/byte, while a modern GPU wants 100-300 flop/byte to saturate
its ALUs and a modern CPU wants 20-60. Decode therefore idles the compute units and waits on memory,
which is why:

    tokens/second = effective_bandwidth / bytes_per_token

and why ``bytes_per_token`` is the whole game. It is the ACTIVE weight bytes — ``params_active`` for
a mixture-of-experts, not ``params_total``, since a token routes through a small subset of experts —
plus the KV cache read for the current context, which grows linearly with the conversation and is
why a 128K-context server slows down as the window fills.

**Hybrid splits combine HARMONICALLY, and that is the point.** When 60% of the layers are on the GPU
and 40% on the CPU, the token must traverse *both*: it pays ``0.6 * B / bw_gpu`` and then
``0.4 * B / bw_cpu``, and the reciprocal of that sum is a weighted harmonic mean of the two
bandwidths. A harmonic mean is dominated by its smallest term, so a 90/10 split with a 1000 GB/s GPU
and a 40 GB/s CPU yields an effective ~285 GB/s — not the ~900 an arithmetic average would promise.
That is exactly how bad partial offload really is, and modelling it any other way makes the planner
recommend hybrid configurations a user will hate.

**Prefill is compute bound**, being a matrix-matrix product over hundreds of tokens at once, so it
is estimated from FLOPS: a small vendor-spec-sheet table for GPUs we recognize
(:data:`GPU_FP16_TFLOPS`, peak dense FP16 tensor throughput — a number no llama.cpp build has ever
reached), a bandwidth-derived fallback for GPUs we do not, and ``cores x ISA width x clock`` for
CPUs. ``ttft = prompt_tokens / prefill_tps + load_amortization``.

**EXTREME_SSD routes through storage bandwidth.** In that mode weights are not resident; they are
paged from disk through whatever RAM is left, so the effective bandwidth is a harmonic combination
of the resident fraction at RAM speed and the remainder at NVMe speed. This is what lets the CLI
print "0.3 tok/s" and mean it, instead of quietly presenting the RAM-speed number for a model that
does not fit in RAM.

**Every efficiency constant here is a coarse PRIOR, not a measurement.** :data:`BANDWIDTH_EFFICIENCY`
and the two prefill efficiencies encode the widely-observed fact that real llama.cpp lands well under
peak — sampler overhead, kernel launch gaps, imperfect tiling, thermal behaviour, a graph that is not
one big GEMM. ForgeLoop did not measure them; they are documented starting points chosen to be
plausible and are the first thing a learned predictor should replace. Nothing in this module may be
reported as a benchmark result.

**The learned seam.** :func:`predict_learned` returns ``None`` today and is where a gradient-boosted
model fitted on this machine's own :class:`BenchmarkResult` history plugs in, at which point ``basis``
becomes ``"learned"``. It deliberately adds no dependency and fabricates no model:
:func:`feature_vector` names the features such a model would consume, so the seam is concrete rather
than aspirational.

Pure stdlib, and not even much of that. No I/O, no clock, no randomness: the same inputs always produce the same
prediction, which is what makes the ranking path reproducible.
"""
from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Tuple

from forgeloop.fleet.candidates import (
    kv_bytes as _kv_bytes,
    moe_split as _moe_split,
    quant_profile,
    ram_budget_bytes,
)
from forgeloop.fleet.types import (
    ExecutionMode,
    GpuInfo,
    HardwareProfile,
    InferenceConfig,
    MemoryEstimate,
    ModelProfile,
    PerfPrediction,
)
from forgeloop.fleet.util import GIB, clamp, fmt_bytes

# =================================================================================================
# Units — BINARY, because that is what the numbers arriving here already are
#
# There are two GB/s in the world: DECIMAL (10^9 B/s, what vendor spec sheets quote) and BINARY
# (2^30 B/s = GiB/s, what nvidia-smi, Task Manager and `util.fmt_bytes` mean by "GB"). They differ
# by 7.4%. Mixing them silently is exactly the unfalsifiable wobble this package refuses to ship,
# so the fleet picks one: **binary**, stated in `util` ("a GB printed by the fleet always means
# 2^30 bytes") and implemented in `bandwidth._gbps`, which divides measured byte counts by GIB.
#
# This module consumes those measured figures — `MemoryInfo.effective_bandwidth_gbps`,
# `StorageInfo.measured_seq_read_gbps`, `InterconnectInfo.h2d_gbps` — so its conversion constant
# MUST be binary. It used to be 1.0e9, which under-read every measured bandwidth by 7.4% and
# therefore over-stated every decode latency by the same amount; `recommend.py` (which multiplies
# by GIB) and this module disagreed about the same machine. They no longer do.
#
# Honest wrinkle, named rather than hidden: three tables below hold figures that genuinely came off
# DECIMAL spec sheets — RAM_BANDWIDTH_PRIOR_GBPS, STORAGE_BANDWIDTH_PRIOR_GBPS and PCIE_X16_GBPS
# (PCIe Gen3 x16 really is 15.75 decimal GB/s). Read under the binary convention they are ~7%
# optimistic. That is immaterial next to their own error bars — these are 2-3x priors, and every
# prediction that leans on one says so in its notes and drops its confidence — whereas the measured
# figures, which are facts, are now converted correctly. `recommend.py` records the same trade-off
# in the same terms.
# =================================================================================================
GBPS_TO_BYTES: float = float(GIB)

# =================================================================================================
# Efficiency priors. Coarse, documented, and the first thing a learned predictor should replace.
# =================================================================================================

#: Fraction of peak memory bandwidth a real llama.cpp decode loop achieves. Dequantization, the
#: sampler, per-token kernel launches and a graph made of many small ops all cost, and no
#: implementation streams weights at the number on the box. 0.70 is a coarse prior sitting inside
#: the roughly 0.6-0.8 band commonly observed across backends. NOT a ForgeLoop measurement.
BANDWIDTH_EFFICIENCY: float = 0.70

#: Fraction of peak FP16 tensor throughput a GPU prefill achieves. Much lower than the bandwidth
#: figure because peak tensor TFLOPS assumes large, perfectly-tiled GEMMs, and a transformer prefill
#: at a 512-token microbatch is neither. Coarse prior.
PREFILL_EFFICIENCY_GPU: float = 0.30

#: The same for a CPU prefill against ``cores x ISA width x clock``. CPUs reach a larger fraction of
#: their (much smaller) peak than GPUs do, because the peak itself is less optimistic. Coarse prior.
PREFILL_EFFICIENCY_CPU: float = 0.35

#: Fraction of theoretical PCIe bandwidth achieved in practice (protocol overhead, non-pinned host
#: buffers, small transfers). Coarse prior.
PCIE_EFFICIENCY: float = 0.80

#: How full we assume the KV cache is when quoting a decode rate. A decode step reads the cache for
#: every token generated so far, so the rate at an EMPTY cache is optimistic and at a FULL one
#: pessimistic. We model the midpoint and say so in ``notes``: the quoted number is the rate at a
#: HALF-FULL context window, not the first token's and not the last's.
KV_OCCUPANCY_PRIOR: float = 0.5

#: Prompt length assumed for TTFT when the caller does not supply one. 512 tokens is a short-ish
#: coding-agent turn: a system prompt, a file fragment and a question.
DEFAULT_PROMPT_TOKENS: int = 512

#: Requests a launched server is assumed to serve before it is torn down. Model load is paid ONCE
#: (the fleet launches a persistent server), so charging every request the full load time would be
#: wrong — but charging none of it would present a 40 GB model that takes 90 s to become useful as
#: free. We amortize over a nominal session. A prior about usage, not about hardware.
LOAD_AMORTIZATION_REQUESTS: int = 32

# =================================================================================================
# Hardware priors used only when detection came back empty.
# =================================================================================================

#: System RAM bandwidth by memory kind, used ONLY when nothing was measured. These came off
#: DECIMAL spec sheets and are read here under the fleet's BINARY convention (see the Units block),
#: so they are ~7% optimistic — inside their own error bar, and named rather than hidden. These are
#: mid-range achievable-streaming figures for dual-channel desktop configurations, not peak
#: theoretical (channels x speed x width), because peak overstates streaming by 30-50% and this
#: number is multiplied straight into a tokens/second claim. Every use adds a note and cuts
#: confidence.
RAM_BANDWIDTH_PRIOR_GBPS: Dict[str, float] = {
    "ddr3": 15.0, "ddr4": 35.0, "ddr5": 60.0, "lpddr4": 30.0, "lpddr5": 60.0,
    "unified": 100.0, "unknown": 25.0,
}

#: Assumed VRAM bandwidth for a GPU that reported none. Roughly a mid-range discrete card; wrong by
#: 3x in both directions at the ends of the market, hence the confidence penalty.
UNKNOWN_GPU_BANDWIDTH_PRIOR_GBPS: float = 300.0

#: Compute-to-bandwidth ratio used to derive FLOPS for a GPU that is not in the table. Modern
#: accelerators cluster around 100-200 dense FP16 flop per byte/s of bandwidth (RTX 4090: 165e12 /
#: 1008e9 = 164; RTX 3060: 142; A100: 200). 150 is the middle of that cluster.
UNKNOWN_GPU_FLOPS_PER_BYTE: float = 150.0

#: Storage sequential read bandwidth by device class, used only when unmeasured; decimal spec
#: figures read under the binary convention, see the Units block. NVMe
#: is a conservative Gen3-class figure; ``hdd`` is deliberately brutal because streaming weights off
#: a spinning disk is not a slow configuration, it is a broken one.
STORAGE_BANDWIDTH_PRIOR_GBPS: Dict[str, float] = {
    "nvme": 3.0, "ssd": 0.55, "hdd": 0.15, "unknown": 0.5,
}

#: Theoretical PCIe bandwidth per lane-width by generation, for x16. These are DECIMAL figures
#: (Gen3 x16 = 8 GT/s x 16 lanes x 128/130 / 8 = 15.75 decimal GB/s) read under the binary
#: convention, so ~7% optimistic; see the Units block.
PCIE_X16_GBPS: Dict[int, float] = {1: 4.0, 2: 8.0, 3: 16.0, 4: 32.0, 5: 64.0, 6: 128.0}
#: Assumed PCIe link when the generation/width could not be read: Gen3 x16, the conservative floor
#: for any machine new enough to run this.
PCIE_FALLBACK_GBPS: float = 16.0

#: Peak floating-point operations per clock cycle per core, by ISA tier. Spec-sheet arithmetic:
#: AVX2 = 2 FMA ports x 8 fp32 lanes x 2 flop = 32; AVX-512 = 2 x 16 x 2 = 64 (many CLIENT chips
#: have only one 512-bit FMA unit and reach half of this, which is one reason the CPU prefill number
#: is a coarse estimate); AVX = 1 mul + 1 add port x 8 = 16; NEON = 2 x 4 x 2 = 16; AMX is quoted
#: conservatively at half its BF16 tile peak. These are PEAKS, never achieved.
ISA_FLOPS_PER_CYCLE: Dict[str, float] = {
    "amx": 512.0, "avx512": 64.0, "avx2": 32.0, "avx": 16.0, "neon": 16.0, "baseline": 8.0,
}

#: Assumed sustained all-core clock when the CPU reported none.
CPU_CLOCK_PRIOR_MHZ: float = 3000.0

# =================================================================================================
# GPU FP16 table
#
# VENDOR SPEC-SHEET FIGURES ONLY: peak DENSE FP16 tensor throughput in TFLOPS (no 2:1 sparsity, no
# FP8), as published by the manufacturer. They are upper bounds on what silicon can do, not claims
# about what llama.cpp does — PREFILL_EFFICIENCY_GPU is the (equally coarse) bridge between the two.
# Keys are lowercase substrings matched against the detected GPU name, longest key first so
# "rtx 4070 ti" wins over "rtx 4070". Unlisted GPUs fall back to a bandwidth-derived estimate.
# =================================================================================================
GPU_FP16_TFLOPS: Dict[str, float] = {
    "h100": 495.0,        # SXM/PCIe, dense FP16 tensor (the widely-quoted 989 includes sparsity)
    "a100": 312.0,
    "l40s": 181.0,
    "a6000": 155.0,
    "mi300x": 1307.0,
    "rtx 5090": 209.0,
    "rtx 4090": 165.0,
    "rtx 4080": 97.0,
    "rtx 4070 ti": 80.0,
    "rtx 4070": 58.0,
    "rtx 4060": 30.0,
    "rtx 3090": 71.0,
    "rtx 3080": 59.0,
    "rtx 3070": 40.0,
    "rtx 3060": 25.0,
    "rtx 2080 ti": 57.0,  # FP32-accumulate figure; the FP16-accumulate number is double and unused here
    "arc a770": 39.0,
    "apple m4 max": 18.0,
    "apple m3 max": 14.0,
    "apple m2 max": 13.0,
    "apple m1 max": 10.0,
}


# =================================================================================================
# Small helpers
# =================================================================================================
def _norm_gpu_name(gpu: Optional[GpuInfo]) -> str:
    if gpu is None:
        return ""
    name = (gpu.name or "").lower()
    for noise in ("nvidia ", "geforce ", "amd ", "intel(r) ", "intel ", "(r)", "(tm)"):
        name = name.replace(noise, " ")
    return " ".join(name.split())


def gpu_fp16_tflops(gpu: Optional[GpuInfo]) -> Tuple[Optional[float], str]:
    """Peak dense FP16 TFLOPS for ``gpu`` and where the number came from.

    Returns ``(tflops, source)`` where ``source`` is ``"spec_table"`` (a vendor figure from
    :data:`GPU_FP16_TFLOPS`), ``"bandwidth_derived"`` (unlisted GPU, estimated from its reported
    bandwidth via :data:`UNKNOWN_GPU_FLOPS_PER_BYTE`) or ``"unknown"`` (nothing to go on)."""
    if gpu is None:
        return None, "unknown"
    name = _norm_gpu_name(gpu)
    for key in sorted(GPU_FP16_TFLOPS, key=len, reverse=True):
        if key in name:
            return GPU_FP16_TFLOPS[key], "spec_table"
    bw = gpu.bandwidth_gbps
    if bw:
        return float(bw) * UNKNOWN_GPU_FLOPS_PER_BYTE / 1000.0, "bandwidth_derived"
    return None, "unknown"


def gpu_bandwidth_bytes(gpu: Optional[GpuInfo]) -> Tuple[float, bool]:
    """Device memory bandwidth in bytes/s, and whether it was actually reported.

    ``(bytes_per_second, known)``. An unknown GPU falls back to
    :data:`UNKNOWN_GPU_BANDWIDTH_PRIOR_GBPS` with ``known=False`` so the caller can both use the
    number and penalize the confidence for having used it."""
    if gpu is not None and gpu.bandwidth_gbps:
        return float(gpu.bandwidth_gbps) * GBPS_TO_BYTES, True
    return UNKNOWN_GPU_BANDWIDTH_PRIOR_GBPS * GBPS_TO_BYTES, False


def ram_bandwidth_bytes(hardware: HardwareProfile) -> Tuple[float, bool]:
    """System memory bandwidth in bytes/s, and whether it was MEASURED.

    Prefers :attr:`MemoryInfo.effective_bandwidth_gbps` — which the contract defines as measured-only
    and ``None`` otherwise — and falls back to :data:`RAM_BANDWIDTH_PRIOR_GBPS` keyed on the memory
    kind. The distinction is surfaced to the caller rather than hidden, because a decode rate derived
    from a guessed bandwidth is a guess wearing a decimal point."""
    measured = hardware.memory.effective_bandwidth_gbps
    if measured:
        return float(measured) * GBPS_TO_BYTES, True
    kind = (hardware.memory.kind or "unknown").lower()
    prior = RAM_BANDWIDTH_PRIOR_GBPS.get(kind, RAM_BANDWIDTH_PRIOR_GBPS["unknown"])
    return prior * GBPS_TO_BYTES, False


def storage_bandwidth_bytes(hardware: HardwareProfile) -> Tuple[float, bool]:
    """Sequential read bandwidth of the primary storage in bytes/s, and whether it was measured."""
    s = hardware.primary_storage
    if s is not None and s.measured_seq_read_gbps:
        return float(s.measured_seq_read_gbps) * GBPS_TO_BYTES, True
    kind = (s.kind if s is not None else "unknown") or "unknown"
    prior = STORAGE_BANDWIDTH_PRIOR_GBPS.get(kind.lower(), STORAGE_BANDWIDTH_PRIOR_GBPS["unknown"])
    return prior * GBPS_TO_BYTES, False


def pcie_bandwidth_bytes(hardware: HardwareProfile) -> Tuple[float, bool]:
    """Host-to-device bandwidth in bytes/s, and whether it was measured.

    Prefers a measured ``interconnect.h2d_gbps``. Otherwise scales the generation's x16 figure by the
    detected link width and by :data:`PCIE_EFFICIENCY`; an x8 link on a Gen4 board really does halve
    this, which is a common and invisible cause of a slow hybrid split."""
    ic = hardware.interconnect
    if ic.h2d_gbps:
        return float(ic.h2d_gbps) * GBPS_TO_BYTES, True
    gpu = hardware.primary_gpu
    gen = int(gpu.pcie_gen) if gpu is not None else 0
    width = int(gpu.pcie_width) if gpu is not None else 0
    base = PCIE_X16_GBPS.get(gen, PCIE_FALLBACK_GBPS)
    if width > 0:
        base = base * (width / 16.0)
    return base * PCIE_EFFICIENCY * GBPS_TO_BYTES, False


def cpu_flops(hardware: HardwareProfile) -> Tuple[float, bool]:
    """Peak CPU floating-point throughput in flop/s, and whether the clock was actually reported.

    ``physical_cores x ISA_FLOPS_PER_CYCLE[tier] x sustained_clock``. Physical cores because the
    kernel saturates a core's vector units and SMT adds no arithmetic. The sustained clock prefers
    ``base_mhz`` over ``max_mhz``: a single-core turbo figure is not reachable with every core
    running an FMA-saturated loop, and using it would inflate the estimate by 20-40% on exactly the
    machines where CPU inference is the only option."""
    cpu = hardware.cpu
    cores = int(cpu.physical_cores) or int(cpu.logical_cores) or 1
    per_cycle = ISA_FLOPS_PER_CYCLE.get(cpu.isa_tier, ISA_FLOPS_PER_CYCLE["baseline"])
    if cpu.base_mhz:
        mhz, known = float(cpu.base_mhz), True
    elif cpu.max_mhz:
        # Sustained all-core sits below the boost ceiling; 0.8 is a coarse derating prior.
        mhz, known = float(cpu.max_mhz) * 0.8, True
    else:
        mhz, known = CPU_CLOCK_PRIOR_MHZ, False
    return cores * per_cycle * mhz * 1.0e6, known


# =================================================================================================
# Byte accounting
# =================================================================================================
def active_weight_bytes(model: ModelProfile, estimate: MemoryEstimate) -> Tuple[int, float]:
    """Weight bytes a SINGLE decode step actually reads, and the active fraction it used.

    For a dense model that is every weight. For a mixture-of-experts it is
    ``weights x params_active / params_total`` — the router sends each token through a small subset
    of experts, so the bytes touched per token scale with the ACTIVE parameter count while capacity
    scales with the total. This single ratio is why a 671B/37B MoE decodes roughly eighteen times
    faster than a dense 671B on identical hardware, and getting it wrong (using ``params_total``)
    would make the planner reject the only architecture that is viable on small machines.

    Honest caveat: the ratio is applied uniformly to the weight bytes, which slightly understates the
    always-resident attention and shared-expert tensors' share on architectures whose ``params_active``
    accounting excludes them. It is right to within a few percent and wrong by 18x in the other
    direction if you use the total."""
    total_bytes = int(estimate.weights_bytes) or int(model.weights_bytes)
    if total_bytes <= 0 and int(model.params_total) > 0:
        total_bytes = int(model.params_total * quant_profile(model.quant).bits_per_weight / 8.0)
    if total_bytes <= 0:
        return 0, 1.0
    ratio = 1.0
    if model.is_moe and int(model.params_total) > 0 and int(model.params_active) > 0:
        ratio = clamp(float(model.params_active) / float(model.params_total), 0.01, 1.0)
    return int(total_bytes * ratio), ratio


def bytes_per_token(model: ModelProfile, config: InferenceConfig,
                    estimate: MemoryEstimate) -> Tuple[int, int, float]:
    """``(total_bytes_read_per_decode_step, kv_component, active_ratio)``.

    Weights plus the KV cache read. The KV term is the ALLOCATED cache scaled by
    :data:`KV_OCCUPANCY_PRIOR`, i.e. the steady state of a half-full window; see that constant for
    why the model quotes a midpoint rather than a best or worst case."""
    w, ratio = active_weight_bytes(model, estimate)
    kv_alloc = int(estimate.kv_bytes) or _kv_bytes(model, config.context, config.cache_type_k,
                                                   config.cache_type_v)
    kv = int(kv_alloc * KV_OCCUPANCY_PRIOR)
    return w + kv, kv, ratio


# =================================================================================================
# The prediction
# =================================================================================================
def predict(model: ModelProfile, config: InferenceConfig, hardware: HardwareProfile,
            estimate: MemoryEstimate, prompt_tokens: int = DEFAULT_PROMPT_TOKENS) -> PerfPrediction:
    """Predict decode rate, prefill rate and time-to-first-token for one configuration.

    Always returns ``basis="analytic"``. The returned ``notes`` list names every assumption used —
    which bandwidths were measured and which were priors, whether the GPU was recognized, what the
    KV occupancy assumption was, and which execution mode's arithmetic ran — so a reader can audit
    the number rather than believe it. ``confidence`` starts at :data:`BASE_CONFIDENCE` and is
    multiplied down by each unknown; see :func:`_confidence`.

    ``prompt_tokens`` only affects ``ttft_s``. It is a keyword with a documented default rather than
    part of the shared contract, so callers that know their prompt shape can pass it.
    """
    notes: List[str] = []
    layers_total = int(config.layers_total) or int(model.n_layers)
    # With an unknown layer count we cannot express a fraction, so an offloading config is treated as
    # fully offloaded (and the missing geometry costs confidence below). The ceiling never goes
    # negative, so a nonsense gpu_layers clamps instead of raising.
    ceiling = layers_total if layers_total > 0 else max(0, int(config.gpu_layers))
    gpu_layers = int(clamp(int(config.gpu_layers), 0, ceiling))
    gpu_frac = (gpu_layers / layers_total) if layers_total > 0 else (1.0 if gpu_layers > 0 else 0.0)
    gpu_frac = clamp(gpu_frac, 0.0, 1.0)
    gpu = hardware.primary_gpu

    b_total, kv_component, active_ratio = bytes_per_token(model, config, estimate)
    if b_total <= 0:
        notes.append("model size unknown: no weight bytes and no parameter count, so no rate can be derived")
        return PerfPrediction(decode_tps=0.0, prefill_tps=0.0, ttft_s=0.0, basis="analytic",
                              confidence=0.0, notes=notes)

    if active_ratio < 1.0:
        notes.append(
            f"MoE: only {active_ratio * 100:.1f}% of weights are read per token "
            f"({model.params_active / 1e9:.0f}B active of {model.params_total / 1e9:.0f}B total)")
    notes.append(f"KV cache assumed {KV_OCCUPANCY_PRIOR * 100:.0f}% full "
                 f"(rate quoted for a half-full {config.context} token window)")

    ram_bw, ram_measured = ram_bandwidth_bytes(hardware)
    if ram_measured:
        notes.append(f"system RAM bandwidth {ram_bw / GBPS_TO_BYTES:.1f} GB/s (measured)")
    else:
        notes.append(f"system RAM bandwidth {ram_bw / GBPS_TO_BYTES:.1f} GB/s "
                     f"(PRIOR for '{hardware.memory.kind or 'unknown'}' memory, not measured)")

    gpu_known = True
    if gpu_layers > 0:
        gpu_bw, gpu_known = gpu_bandwidth_bytes(gpu)
        if gpu_known:
            notes.append(f"VRAM bandwidth {gpu_bw / GBPS_TO_BYTES:.0f} GB/s (device-reported spec)")
        else:
            notes.append(f"VRAM bandwidth {gpu_bw / GBPS_TO_BYTES:.0f} GB/s (PRIOR: the GPU did not "
                         f"report one)")
    else:
        gpu_bw = 0.0

    # -- decode ---------------------------------------------------------------------------------
    decode_tps, decode_notes = _decode_tps(model, config, hardware, estimate, b_total, kv_component,
                                           gpu_frac, gpu_bw, ram_bw)
    notes.extend(decode_notes)

    # -- prefill --------------------------------------------------------------------------------
    prefill_tps, prefill_notes, tflops_source = _prefill_tps(model, hardware, gpu_frac, gpu)
    notes.extend(prefill_notes)

    # -- time to first token --------------------------------------------------------------------
    prompt = max(1, int(prompt_tokens))
    ttft = (prompt / prefill_tps) if prefill_tps > 0 else 0.0
    load_s, load_notes = _load_time_s(config, estimate, hardware)
    notes.extend(load_notes)
    ttft += load_s / LOAD_AMORTIZATION_REQUESTS

    conf = _confidence(model, config, hardware, ram_measured, gpu_known, tflops_source, gpu_frac)
    notes.append("basis=analytic: an arithmetic upper bound, systematically optimistic; "
                 "benchmark to replace with a measurement")

    return PerfPrediction(decode_tps=round(decode_tps, 3), prefill_tps=round(prefill_tps, 2),
                          ttft_s=round(ttft, 4), basis="analytic", confidence=round(conf, 3),
                          notes=notes)


def _decode_tps(model: ModelProfile, config: InferenceConfig, hardware: HardwareProfile,
                estimate: MemoryEstimate, b_total: int, kv_bytes_read: int, gpu_frac: float,
                gpu_bw: float, ram_bw: float) -> Tuple[float, List[str]]:
    """Decode tokens/second, by execution mode. Returns ``(tps, notes)``.

    The general form is ``1 / (t_gpu + t_cpu + t_pcie)``: the token traverses each leg in turn, so
    the TIMES add and the bandwidths combine harmonically. EXTREME_SSD swaps the CPU leg for a
    resident/streamed split against storage; MOE_STREAM splits the weights by
    :func:`~forgeloop.fleet.candidates.moe_split` and charges the routed experts to the bus."""
    notes: List[str] = []
    eff_gpu = gpu_bw * BANDWIDTH_EFFICIENCY
    eff_ram = ram_bw * BANDWIDTH_EFFICIENCY

    if config.mode == ExecutionMode.MOE_STREAM and model.is_moe:
        return _moe_stream_tps(model, hardware, b_total, kv_bytes_read, gpu_frac, eff_gpu, eff_ram)

    if config.mode == ExecutionMode.EXTREME_SSD:
        storage_bw, storage_measured = storage_bandwidth_bytes(hardware)
        weights_total = int(estimate.weights_bytes) or b_total
        resident = clamp(ram_budget_bytes(hardware) / max(1.0, float(weights_total)), 0.0, 1.0)
        eff_storage = storage_bw * BANDWIDTH_EFFICIENCY
        t = b_total * (resident / max(1.0, eff_ram) + (1.0 - resident) / max(1.0, eff_storage))
        device = (hardware.primary_storage.kind if hardware.primary_storage else "") or "unknown"
        provenance = "measured" if storage_measured else f"PRIOR for a '{device}' device"
        notes.append(
            f"EXTREME_SSD: {resident * 100:.0f}% of the weights fit the page cache, the rest stream "
            f"from storage at {storage_bw / GBPS_TO_BYTES:.2f} GB/s ({provenance})")
        notes.append("EXTREME_SSD rates are dominated by storage and are expected to be under "
                     "1 tok/s; this is a running configuration, not a usable one")
        return (1.0 / t if t > 0 else 0.0), notes

    t_gpu = (b_total * gpu_frac) / eff_gpu if (gpu_frac > 0.0 and eff_gpu > 0.0) else 0.0
    t_cpu = (b_total * (1.0 - gpu_frac)) / eff_ram if (gpu_frac < 1.0 and eff_ram > 0.0) else 0.0
    t_pcie, pcie_notes = _pcie_time_s(model, config, hardware, estimate, b_total, gpu_frac)
    notes.extend(pcie_notes)
    t = t_gpu + t_cpu + t_pcie
    if t <= 0:
        return 0.0, notes

    if 0.0 < gpu_frac < 1.0:
        effective = b_total / t
        notes.append(
            f"hybrid split: {gpu_frac * 100:.0f}% of layers on the GPU gives an effective "
            f"{effective / GBPS_TO_BYTES:.0f} GB/s — the HARMONIC combination of the two legs, "
            f"because every token must traverse both")
    elif gpu_frac >= 1.0:
        notes.append("all layers resident on the GPU: bound by VRAM bandwidth alone")
    else:
        notes.append("CPU-only: bound by system RAM bandwidth alone")
    notes.append(f"bandwidth efficiency prior {BANDWIDTH_EFFICIENCY:.2f} applied "
                 "(real runtimes land well under peak; NOT measured here)")
    return 1.0 / t, notes


def _moe_stream_tps(model: ModelProfile, hardware: HardwareProfile, b_total: int,
                    kv_bytes_read: int, gpu_frac: float, eff_gpu: float,
                    eff_ram: float) -> Tuple[float, List[str]]:
    """Decode rate for expert offload: resident tensors at device speed, routed experts over the bus.

    :func:`~forgeloop.fleet.candidates.moe_split` says how the weights divide. The always-used part
    (attention, embeddings, shared experts) is small enough to sit on the GPU and is read at VRAM
    speed together with the KV cache; the routed experts a token actually selects live in host memory
    and must cross PCIe every token. Because the bus is an order of magnitude slower than VRAM, that
    transfer usually IS the decode time — which is the honest reason expert offload is a way to run a
    model you could not otherwise load, not a way to run it quickly.

    Simplification worth naming: the host-side RAM read that feeds the DMA engine is not added
    separately. It overlaps with the transfer and the bus is the narrower of the two on every machine
    we have seen, so counting both would double-charge the same bytes."""
    notes: List[str] = []
    non_expert_frac, active_expert_frac = _moe_split(model)
    weights_active = max(0, b_total - kv_bytes_read)
    ratio = non_expert_frac + active_expert_frac
    w_total = weights_active / ratio if ratio > 0 else float(weights_active)
    resident = w_total * non_expert_frac
    streamed = w_total * active_expert_frac

    pcie_bw, measured = pcie_bandwidth_bytes(hardware)
    t = 0.0
    if eff_gpu > 0 and gpu_frac > 0:
        t += (resident * gpu_frac + kv_bytes_read) / eff_gpu
    if eff_ram > 0:
        t += (resident * (1.0 - gpu_frac)) / eff_ram
        if gpu_frac <= 0:
            t += kv_bytes_read / eff_ram
    if pcie_bw > 0:
        t += streamed / (pcie_bw * PCIE_EFFICIENCY)
    notes.append(
        f"MOE_STREAM: {fmt_bytes(resident)} of always-used tensors stay resident while "
        f"{fmt_bytes(streamed)} of routed expert weights cross PCIe per token at "
        f"{pcie_bw / GBPS_TO_BYTES:.1f} GB/s "
        f"({'measured' if measured else 'derived from the link generation and width'})")
    notes.append("MOE_STREAM: the expert/non-expert split is solved from n_expert and "
                 "n_expert_used, but page-residency of the experts is not modelled")
    return (1.0 / t if t > 0 else 0.0), notes


def _pcie_time_s(model: ModelProfile, config: InferenceConfig, hardware: HardwareProfile,
                 estimate: MemoryEstimate, b_total: int, gpu_frac: float) -> Tuple[float, List[str]]:
    """Per-token PCIe cost for the ordinary modes, in seconds.

    In a HYBRID split nothing streams: each side owns its layers' weights and only the ACTIVATIONS
    cross the boundary — ``n_embd`` values, twice (into the device at the split, back out for the
    tail). That is kilobytes, microseconds, and is included for completeness rather than because it
    matters. Expert streaming is handled by :func:`_moe_stream_tps`, not here."""
    notes: List[str] = []
    bw, measured = pcie_bandwidth_bytes(hardware)
    if bw <= 0:
        return 0.0, notes
    if 0.0 < gpu_frac < 1.0 and int(model.n_embd) > 0:
        activation_bytes = 2 * int(model.n_embd) * 2  # two crossings, fp16 activations
        notes.append("hybrid activation transfer across PCIe included (kilobytes per token; "
                     "negligible next to the memory legs, but not assumed away)")
        return activation_bytes / bw, notes
    return 0.0, notes


def _prefill_tps(model: ModelProfile, hardware: HardwareProfile, gpu_frac: float,
                 gpu: Optional[GpuInfo]) -> Tuple[float, List[str], str]:
    """Prompt-processing tokens/second. Returns ``(tps, notes, tflops_source)``.

    Two flops per active parameter per token (one multiply-accumulate per weight) is the standard
    accounting. The GPU and CPU legs are combined harmonically for the same reason decode is: the
    prompt passes through every layer, so the times add."""
    notes: List[str] = []
    params_active = int(model.params_active) or int(model.params_total)
    if params_active <= 0:
        notes.append("parameter count unknown: prefill rate not estimated")
        return 0.0, notes, "unknown"
    flops_per_token = 2.0 * params_active

    tflops, source = gpu_fp16_tflops(gpu) if gpu_frac > 0.0 else (None, "unknown")
    gpu_tps = 0.0
    if tflops:
        gpu_tps = (tflops * 1.0e12 * PREFILL_EFFICIENCY_GPU) / flops_per_token
        if source == "spec_table":
            notes.append(f"prefill GPU: {tflops:.0f} TFLOPS FP16 (VENDOR SPEC SHEET, dense, no "
                         f"sparsity) x {PREFILL_EFFICIENCY_GPU:.2f} efficiency prior")
        else:
            notes.append(f"prefill GPU: {tflops:.0f} TFLOPS ESTIMATED from memory bandwidth "
                         f"({UNKNOWN_GPU_FLOPS_PER_BYTE:.0f} flop per byte/s) — this GPU is not in "
                         f"the spec table")

    cpu_f, clock_known = cpu_flops(hardware)
    cpu_tps = (cpu_f * PREFILL_EFFICIENCY_CPU) / flops_per_token if cpu_f > 0 else 0.0
    clock_note = "reported" if clock_known else f"ASSUMED {int(CPU_CLOCK_PRIOR_MHZ)} MHz"
    notes.append(f"prefill CPU: {hardware.cpu.physical_cores or '?'} cores x "
                 f"{ISA_FLOPS_PER_CYCLE.get(hardware.cpu.isa_tier, 0):.0f} flop/cycle "
                 f"({hardware.cpu.isa_tier}) x {clock_note} clock")

    if gpu_frac >= 1.0 and gpu_tps > 0:
        return gpu_tps, notes, source
    if gpu_frac <= 0.0 or gpu_tps <= 0:
        return cpu_tps, notes, source
    if cpu_tps <= 0:
        return gpu_tps, notes, source
    t = gpu_frac / gpu_tps + (1.0 - gpu_frac) / cpu_tps
    return (1.0 / t if t > 0 else 0.0), notes, source


def _load_time_s(config: InferenceConfig, estimate: MemoryEstimate,
                 hardware: HardwareProfile) -> Tuple[float, List[str]]:
    """Seconds to read the weights off storage once, and the notes explaining the amortization.

    A cold load reads the whole file at sequential-read speed. The fleet launches a PERSISTENT
    server, so that cost is paid once and spread over the session — see
    :data:`LOAD_AMORTIZATION_REQUESTS`. A warm page cache makes it nearly free; we do not model that,
    which makes ``ttft_s`` mildly pessimistic for the second and later launches."""
    notes: List[str] = []
    weights = int(estimate.weights_bytes)
    if weights <= 0:
        return 0.0, notes
    bw, measured = storage_bandwidth_bytes(hardware)
    if bw <= 0:
        return 0.0, notes
    load = weights / bw
    notes.append(f"model load {load:.1f} s at {bw / GBPS_TO_BYTES:.2f} GB/s "
                 f"({'measured' if measured else 'PRIOR'}), amortized over "
                 f"{LOAD_AMORTIZATION_REQUESTS} requests into TTFT")
    return load, notes


# =================================================================================================
# Confidence
# =================================================================================================
#: Ceiling for an analytic prediction. Never 1.0: this model ignores sampler overhead, kernel launch
#: latency, thermal throttling, NUMA effects and the runtime's own inefficiencies, so even with every
#: input measured it is an upper bound with real error bars.
BASE_CONFIDENCE: float = 0.60

#: Multiplicative penalties. Each one names a specific way the inputs left the region this model was
#: designed around. They multiply, so an unknown GPU on an unmeasured machine in EXTREME mode ends up
#: near the floor — which is the honest answer.
CONFIDENCE_PENALTIES: Dict[str, float] = {
    "ram_bandwidth_unmeasured": 0.75,   # the decode number is derived from a table, not this machine
    "gpu_unknown_bandwidth": 0.70,      # a 3x-wrong bandwidth is a 3x-wrong decode rate
    "gpu_not_in_spec_table": 0.85,      # prefill only
    "hybrid_split": 0.85,               # the least reliable regime: two pools, a bus and a scheduler
    "moe_active_ratio": 0.90,           # the uniform active-fraction assumption
    "extreme_mode": 0.40,               # page-cache behaviour is not predictable from first principles
    "moe_stream_mode": 0.55,            # ditto for expert streaming
    "model_geometry_heuristic": 0.70,   # the profile itself was inferred from a filename
    "quantized_kv": 0.90,               # dequantization cost on the KV path is not modelled
}

#: Floor and ceiling for the reported confidence. Never 0 (we did produce a number from real
#: structure) and never above the base.
CONFIDENCE_FLOOR: float = 0.05


def _confidence(model: ModelProfile, config: InferenceConfig, hardware: HardwareProfile,
                ram_measured: bool, gpu_bandwidth_known: bool, tflops_source: str,
                gpu_frac: float) -> float:
    """Self-reported confidence in [``CONFIDENCE_FLOOR``, :data:`BASE_CONFIDENCE`].

    Not a statistical interval — there is no distribution here to integrate. It is a structured
    admission of how many of this prediction's inputs were assumptions."""
    c = BASE_CONFIDENCE
    if not ram_measured:
        c *= CONFIDENCE_PENALTIES["ram_bandwidth_unmeasured"]
    if gpu_frac > 0.0 and not gpu_bandwidth_known:
        c *= CONFIDENCE_PENALTIES["gpu_unknown_bandwidth"]
    if gpu_frac > 0.0 and tflops_source != "spec_table":
        c *= CONFIDENCE_PENALTIES["gpu_not_in_spec_table"]
    if 0.0 < gpu_frac < 1.0:
        c *= CONFIDENCE_PENALTIES["hybrid_split"]
    if model.is_moe:
        c *= CONFIDENCE_PENALTIES["moe_active_ratio"]
    if config.mode == ExecutionMode.EXTREME_SSD:
        c *= CONFIDENCE_PENALTIES["extreme_mode"]
    if config.mode == ExecutionMode.MOE_STREAM:
        c *= CONFIDENCE_PENALTIES["moe_stream_mode"]
    if (model.source or "heuristic") == "heuristic":
        c *= CONFIDENCE_PENALTIES["model_geometry_heuristic"]
    if config.cache_type_k not in ("f16", "bf16", "f32") or config.cache_type_v not in ("f16", "bf16", "f32"):
        c *= CONFIDENCE_PENALTIES["quantized_kv"]
    return clamp(c, CONFIDENCE_FLOOR, BASE_CONFIDENCE)


# =================================================================================================
# The learned seam
# =================================================================================================
def feature_vector(model: ModelProfile, config: InferenceConfig,
                   hardware: HardwareProfile) -> Dict[str, float]:
    """The features a learned predictor would consume. Deterministic, dependency-free, unused today.

    This exists so :func:`predict_learned` is a real seam rather than a comment. The features are
    the quantities the analytic model already proves matter — bytes touched per token, the offload
    fraction, the two bandwidths, the context, the active-parameter ratio — expressed as plain floats
    that any tabular learner can take. A fit would be keyed on
    :meth:`HardwareProfile.fingerprint` so a model learned on one machine is never silently applied
    to another."""
    layers_total = int(config.layers_total) or int(model.n_layers)
    gpu = hardware.primary_gpu
    gpu_bw, gpu_known = gpu_bandwidth_bytes(gpu)
    ram_bw, ram_known = ram_bandwidth_bytes(hardware)
    weights = int(model.weights_bytes)
    if weights <= 0 and int(model.params_total) > 0:
        weights = int(model.params_total * quant_profile(model.quant).bits_per_weight / 8.0)
    active_ratio = 1.0
    if model.is_moe and int(model.params_total) > 0 and int(model.params_active) > 0:
        active_ratio = float(model.params_active) / float(model.params_total)
    gpu_frac = (int(config.gpu_layers) / layers_total) if layers_total > 0 else 0.0
    return {
        "weights_bytes": float(weights),
        "active_ratio": float(active_ratio),
        "kv_bytes": float(_kv_bytes(model, config.context, config.cache_type_k, config.cache_type_v)),
        "context": float(config.context),
        "gpu_fraction": float(clamp(gpu_frac, 0.0, 1.0)),
        "gpu_bandwidth_bytes": float(gpu_bw),
        "gpu_bandwidth_known": 1.0 if gpu_known else 0.0,
        "ram_bandwidth_bytes": float(ram_bw),
        "ram_bandwidth_measured": 1.0 if ram_known else 0.0,
        "threads": float(config.threads),
        "batch": float(config.batch),
        "ubatch": float(config.ubatch),
        "flash_attn": 1.0 if config.flash_attn else 0.0,
        "n_layers": float(layers_total),
        "n_embd": float(model.n_embd),
        "is_moe": 1.0 if model.is_moe else 0.0,
    }


def predict_learned(features: Mapping[str, float]) -> Optional[PerfPrediction]:
    """The seam for a LEARNED predictor. Returns ``None`` today — always, on every input.

    The design it is waiting for: ForgeLoop accumulates :class:`BenchmarkResult` records keyed on
    ``(HardwareProfile.fingerprint(), InferenceConfig.key())``. Once a machine has a few dozen of
    them, a small gradient-boosted regressor over :func:`feature_vector` predicts decode and prefill
    rates far better than any closed-form model can, because it learns THIS machine's actual
    efficiency — its thermal behaviour, its driver, its memory timings — instead of a population
    prior. A prediction returned from here would carry ``basis="learned"`` and a confidence derived
    from the fit's held-out error, and :func:`predict` would prefer it over the analytic path.

    It returns ``None`` because that model does not exist yet. ForgeLoop does not ship fabricated
    numbers and does not add a dependency (scikit-learn, xgboost) to hold a place for one: a stdlib
    regression-tree ensemble is perfectly buildable when there is real data to fit it to. Callers
    must treat ``None`` as "no learned model available, fall through to analytic"."""
    return None


__all__ = [
    "BANDWIDTH_EFFICIENCY", "BASE_CONFIDENCE", "CONFIDENCE_PENALTIES", "DEFAULT_PROMPT_TOKENS",
    "GPU_FP16_TFLOPS", "ISA_FLOPS_PER_CYCLE", "KV_OCCUPANCY_PRIOR", "LOAD_AMORTIZATION_REQUESTS",
    "PREFILL_EFFICIENCY_CPU", "PREFILL_EFFICIENCY_GPU", "RAM_BANDWIDTH_PRIOR_GBPS",
    "STORAGE_BANDWIDTH_PRIOR_GBPS",
    "active_weight_bytes", "bytes_per_token", "cpu_flops", "feature_vector", "gpu_bandwidth_bytes",
    "gpu_fp16_tflops", "pcie_bandwidth_bytes", "predict", "predict_learned",
    "ram_bandwidth_bytes",
    "storage_bandwidth_bytes",
]
