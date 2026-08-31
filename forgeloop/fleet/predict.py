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

-----------------------------------------------------------------------------------------------
Batch 15 — three placements this module used to model wrongly, quietly, or not at all
-----------------------------------------------------------------------------------------------

**Expert offload (``--cpu-moe`` / ``--n-cpu-moe`` / ``-ot``) does not stream weights over PCIe.**
This module used to price ``MOE_STREAM`` as "the routed experts cross the bus on every token". That
is the wrong mechanism. ``--cpu-moe`` places the routed-expert tensors in the CPU *buffer*, and
ggml's scheduler then runs the ops that read them on the CPU *backend*: the weights are read out of
host DRAM by the host, and what crosses PCIe is the activation vector, twice per host-resident
expert layer — kilobytes, not gigabytes. :func:`expert_offload_view` splits the per-token byte count
by tensor CLASS and by where each class actually lives (``params_active`` over a mixed VRAM/RAM
path, never a layer fraction), and :func:`_expert_offload_tps` charges each side to the pool that
owns it plus a CPU-arithmetic term for the host leg.

**Speculative decoding is arithmetic over an ASSUMED acceptance rate.** :func:`speculative_view`
applies :func:`forgeloop.fleet.speculative.speculative_speedup` to the decode figure, and every
prediction it touches comes back with a lower ``confidence``
(:data:`CONFIDENCE_PENALTIES`\\ ``["speculative_acceptance_prior"]``) and a note that says, in those
words, that the acceptance rate has **not** been measured — here or anywhere by this repository. A
speculative decode rate is a prior multiplied by a roofline; it is the least trustworthy number this
module produces, and it says so on every single one.

**Prompt caching changes the SECOND turn, not the first.** ``ttft_s`` remains the cold, nothing-
cached time to first token, because that is what the first request actually pays. The saving lands
in :func:`cached_ttft_s`, which returns the pair ``(first_turn, subsequent_turn)`` explicitly, and
in a note on the prediction. Folding an assumed cache hit into the headline TTFT would improve a
number the user has not yet earned, on the strength of a hit rate nobody has measured.

**What was done with the real measurements, and what was not.** :data:`MEASURED_CALIBRATION_POINTS`
is every end-to-end figure this repository has: Qwen3-4B Q4_K_M fully on the GPU at 27 tok/s decode,
and four placements of Qwen3-Coder-30B-A3B-Instruct Q4_K_M on a 6 GB card. They were used as a
**sanity check on the order of magnitude** of the new code paths and for nothing else. No constant
in this file was fitted to them, no coefficient was chosen to make any of them come out right, and
no number in the table is used in any arithmetic. A handful of points from one machine is not a
calibration set; presenting a division by three as one would be exactly the fabricated-benchmark
failure this repository does not forgive. What they DID buy is a standing, testable statement of the
model's error on the one box we can check:

* the full-GPU decode path predicts roughly **3-4x optimistic** against the 27 tok/s point;
* the expert-offload decode path predicts roughly **5-8x optimistic** against the 2.08 tok/s point,
  and the gap is dominated by a host-side effect this module does not model — llama.cpp's CPU
  ``mul_mat_id`` gathers a different slice of a multi-gigabyte expert tensor for every token and
  dequantizes every block it touches, and ForgeLoop has measured neither the achieved bandwidth nor
  the achieved arithmetic rate of that path;
* the expert-offload PREFILL path is roughly **an order of magnitude PESSIMISTIC** — 27 tok/s
  predicted against 232 tok/s measured — which is the opposite sign to every other error here and
  is the module's largest known miss. Prefill batches the expert gather across hundreds of tokens
  and the CPU reaches a far higher fraction of peak than the per-token decode path does; this module
  charges prefill the decode path's efficiency. ``fleet bench`` is what settles it.

**A correction, recorded because it was believed for a whole batch.** Earlier revisions of this
table carried ``--cpu-moe --no-mmap`` at 2.78 tok/s decode / 0.38 tok/s prefill and treated the
prefill figure as the central fact about this hardware — it is what the prompt-cache module's
"hours of prefill" argument was built on, and what the paragraph above used to call an unexplained
two-order-of-magnitude gap. Neither figure survived re-measurement. ``--cpu-moe --no-mmap`` **does
not load on this machine at all** (:data:`MEASURED_LOAD_FAILURES`), and no placement of this model
prefills anywhere near 0.38 tok/s: the slowest measured here is 11 tok/s and the configuration
ForgeLoop actually plans reaches 232. A prefill rate of 0.38 tok/s is what you get by dividing a
prompt by a time that includes the model load, and that is the most likely origin. The lesson is
kept in the code rather than in a commit message: a rate is a measurement only when its METHOD is
recorded next to it, which is why :data:`MEASURED_CALIBRATION_POINTS` now names the field of the
``timings`` block each number came from.

``tests/test_fleet_batch15_wiring.py`` pins those bands so the statement above cannot rot into
prose while the arithmetic drifts away underneath it.

Pure stdlib, and not even much of that. No I/O, no clock, no randomness: the same inputs always produce the same
prediction, which is what makes the ranking path reproducible.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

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

#: Fraction of peak CPU FMA throughput the HOST-RESIDENT expert path reaches during DECODE.
#:
#: Batch-1 decode through ``--cpu-moe`` is not a GEMM and is not a clean stream either. llama.cpp
#: routes it through ``mul_mat_id``, which for every token selects ``n_expert_used`` of ``n_expert``
#: slices out of a multi-gigabyte tensor, dequantizes each k-quant block as it touches it, and can
#: amortize none of that over a batch. Both of the terms that would bound it — achieved DRAM
#: bandwidth under that gather, and achieved arithmetic rate through that dequantization — are
#: unmeasured by this repository.
#:
#: So this is set **equal to** :data:`PREFILL_EFFICIENCY_CPU` rather than to some smaller number.
#: That is deliberate and it is the honest choice: a lower value would visibly improve the fit
#: against the expert-offload measurements ForgeLoop has (2.08 tok/s for the placement it plans —
#: see :data:`MEASURED_CALIBRATION_POINTS`), and a constant chosen because it improves the fit to a
#: handful of data points from one machine is a fitted coefficient wearing a prior's clothes. It is named separately from the
#: prefill constant so that a real measurement can replace THIS number without silently moving the
#: prefill model too.
DECODE_EFFICIENCY_CPU: float = PREFILL_EFFICIENCY_CPU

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
# The two real measurements — a record, never an input
# =================================================================================================
#: Every end-to-end figure this repository has actually MEASURED, as data rather than as prose.
#:
#: Both were taken on the ForgeLoop development machine (NVIDIA RTX 2060, 6 GB VRAM; 31.8 GB RAM
#: with ~16 GB available; NVMe; llama.cpp b10588 CUDA) with ``llama-server``'s own timings.
#:
#: **Nothing in this module reads this table.** It is not a lookup, not a correction and not a
#: calibration set: no function consults it, no constant was fitted to it, and no prediction is
#: adjusted by it. Two points from one machine cannot calibrate anything, and dividing every
#: prediction by their average error would be a fabricated benchmark with extra steps. What the
#: table is for is (a) documenting, in the module that would be tempted, exactly which numbers are
#: real; and (b) giving ``tests/test_fleet_batch15_wiring.py`` something to pin the ORDER OF
#: MAGNITUDE of the new code paths against, so "roughly 3x optimistic" stops being a claim in a
#: docstring and becomes an assertion that fails when it stops being true.
#:
#: **Method, because a rate without one is not a measurement.** Every figure below is
#: ``llama-server``'s own ``timings`` block from a single ``/completion`` request on an already-warm
#: server: ``predicted_per_second`` for decode, ``prompt_per_second`` for prefill. Model load is NOT
#: in either — it is reported separately — and neither is the request's wall clock. One sample per
#: configuration; treat two significant figures as generous.
#:
#: Keys are ``(model, placement)``; values are ``(decode_tps, prefill_tps)`` with ``0.0`` for a rate
#: that was not recorded.
MEASURED_CALIBRATION_POINTS: Dict[Tuple[str, str], Tuple[float, float]] = {
    ("Qwen3-4B Q4_K_M", "fully on GPU"): (27.0, 0.0),
    # -- the 30B MoE, re-measured end to end during the Batch-15 adversarial review ---------------
    # RTX 2060 6 GB / 31.8 GiB RAM (~16.3 GiB available) / NVMe / Windows 10, llama.cpp b10588 CUDA.
    # ctx 8192, KV f16/f16, flash-attn on, batch 2048 / ubatch 512, 6 threads, a 1072-token prompt
    # and 48 generated tokens. All four ran back to back on one binary and one file, so they are
    # comparable to each other and to nothing else.
    ("Qwen3-Coder-30B-A3B-Instruct Q4_K_M", "--n-cpu-moe 42 --no-mmap"): (2.08, 231.6),
    ("Qwen3-Coder-30B-A3B-Instruct Q4_K_M", "--n-cpu-moe 42, mapped"): (1.68, 11.19),
    ("Qwen3-Coder-30B-A3B-Instruct Q4_K_M", "--cpu-moe, mapped"): (1.17, 39.38),
    # The rival the ranker preferred: a plain layer-fraction hybrid on the same file. It is the
    # reason `_drop_dominated_moe_hybrids` exists in `forgeloop.fleet.plan`. Its `--no-mmap` form is
    # absent from this table because it does not LOAD on this machine — a contiguous host buffer
    # Windows refuses — so the mapped figure is the best this configuration achieves here.
    ("Qwen3-Coder-30B-A3B-Instruct Q4_K_M", "-ngl 11/48 layer-fraction hybrid, mapped"):
        (0.489, 0.57),
    # A SECOND operating point, not comparable to the four above: ctx 16384 with a q8_0 KV cache —
    # which is the configuration `fleet plan` emits on this machine, run end to end to check that
    # the batch's headline claim holds. It loads and it generates. Prefill is four times lower than
    # the 8192/f16 row above at the same placement, which is what a longer window and a quantized
    # cache cost; decode is unchanged, which is what the bandwidth model predicts.
    ("Qwen3-Coder-30B-A3B-Instruct Q4_K_M", "--n-cpu-moe 43 --no-mmap, ctx 16384 q8_0"):
        (2.034, 53.42),
}

#: Configurations that were RUN and did not start. A negative result is a measurement, and this one
#: is load-bearing twice over: it is why :mod:`forgeloop.fleet.residency` needs a third state, and it
#: is why ``--cpu-moe --no-mmap`` is not in the table above.
MEASURED_LOAD_FAILURES: Dict[Tuple[str, str], str] = {
    ("Qwen3-Coder-30B-A3B-Instruct Q4_K_M", "--cpu-moe --no-mmap"): (
        "does not load on this machine: ggml_backend_cpu_buffer_type_alloc_buffer fails on a "
        "single 17,728,192,512-byte CPU buffer (the whole expert set, contiguous) against ~16.3 GiB "
        "of available RAM. --n-cpu-moe leaves some experts on the device and asks for a smaller "
        "host buffer, which is why the partial split loads where the coarse flag does not."
    ),
    ("Qwen3-Coder-30B-A3B-Instruct Q4_K_M", "-ngl 11/48 layer-fraction hybrid, --no-mmap"): (
        "does not load on this machine: the same contiguous-host-buffer allocation failure"
    ),
}

#: Peak device memory ``nvidia-smi`` reported while each measured placement was serving, in MiB, on
#: a card whose total is 6144 MiB and whose idle baseline was 552 MiB.
#:
#: Recorded because it is the one number that decides whether a plan is launchable, and because it
#: is the term this module's estimator is checked against: with the chosen file's GGUF tensor table
#: wired through (see :func:`forgeloop.fleet.plan.header_for`) ForgeLoop predicts 4667 MiB for the
#: ``--n-cpu-moe 42`` placement against 4705 MiB on the card — within 1% — and 4349 against 4368 for
#: the ``--n-cpu-moe 43`` one. Read against the card TOTAL those are close; read against the
#: process alone (total minus the 552 MiB idle desktop) the estimate is 12-14% conservative, which
#: is the safe direction and the one the gate needs.
MEASURED_VRAM_MIB: Dict[Tuple[str, str], int] = {
    ("Qwen3-Coder-30B-A3B-Instruct Q4_K_M", "--n-cpu-moe 42 --no-mmap"): 4705,
    ("Qwen3-Coder-30B-A3B-Instruct Q4_K_M", "--n-cpu-moe 42, mapped"): 4705,
    ("Qwen3-Coder-30B-A3B-Instruct Q4_K_M", "--cpu-moe, mapped"): 2465,
    ("Qwen3-Coder-30B-A3B-Instruct Q4_K_M", "--n-cpu-moe 43 --no-mmap, ctx 16384 q8_0"): 4368,
    ("Qwen3-Coder-30B-A3B-Instruct Q4_K_M", "-ot blk.0-42 experts=CPU, mapped"): 4311,
}

#: The single contiguous host buffer ``--no-mmap`` asks for, and whether the allocator granted it,
#: across four runs on the same machine minutes apart.
#:
#: ``(n_cpu_moe, buffer_bytes, available_bytes_at_load, loaded)``. **The same buffer size appears
#: with both outcomes**, and the larger request succeeded on the run where the smaller one failed:
#: above roughly 85-90% of available RAM this allocation is decided by host memory fragmentation at
#: that instant, not by a threshold. That is why
#: :data:`forgeloop.fleet.placement.CONTIGUOUS_HOST_BUFFER_WARN_FRACTION` warns and does not gate.
MEASURED_CONTIGUOUS_HOST_ALLOCATIONS: Tuple[Tuple[int, int, int, bool], ...] = (
    (42, 15_378_333_696, int(16.27 * 1024 ** 3), True),
    (43, 15_769_976_832, int(16.27 * 1024 ** 3), False),
    (43, 15_769_976_832, int(16.45 * 1024 ** 3), True),
    (42, 15_378_333_696, int(16.58 * 1024 ** 3), False),
)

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
            estimate: MemoryEstimate, prompt_tokens: int = DEFAULT_PROMPT_TOKENS,
            *, spec: Any = None, prompt_cache: Any = None) -> PerfPrediction:
    """Predict decode rate, prefill rate and time-to-first-token for one configuration.

    Always returns ``basis="analytic"``. The returned ``notes`` list names every assumption used —
    which bandwidths were measured and which were priors, whether the GPU was recognized, what the
    KV occupancy assumption was, and which execution mode's arithmetic ran — so a reader can audit
    the number rather than believe it. ``confidence`` starts at :data:`BASE_CONFIDENCE` and is
    multiplied down by each unknown; see :func:`_confidence`.

    ``prompt_tokens`` only affects ``ttft_s``. It is a keyword with a documented default rather than
    part of the shared contract, so callers that know their prompt shape can pass it.

    **``spec`` — speculative decoding, and why it costs confidence.** Pass a
    :class:`~forgeloop.fleet.speculative.SpecConfig` (or anything with ``enabled`` / ``n_max`` /
    ``cost_ratio`` / ``acceptance``). ``decode_tps`` is then multiplied by
    :func:`~forgeloop.fleet.speculative.speculative_speedup` at the prior's CENTRAL acceptance rate,
    the band's two ends travel in the notes, ``confidence`` takes
    :data:`CONFIDENCE_PENALTIES`\\ ``["speculative_acceptance_prior"]``, and a note states in words
    that the acceptance rate has not been measured on this machine or any other. A config that
    carries a ``draft_model`` but no ``spec`` gets the note and the penalty **without** the speedup:
    the configuration is speculative, ForgeLoop just cannot size it, and reporting the
    non-speculative rate as if it were the answer would be the quiet kind of wrong.

    **``prompt_cache`` — the second turn, never the first.** Pass a
    :class:`~forgeloop.fleet.promptcache.PromptCacheConfig` (or anything with ``prefix_tokens`` /
    ``cache_reuse``). ``ttft_s`` does **not** move: it is the cold time to first token and the first
    request really does pay it. What arrives is a note, and :func:`cached_ttft_s` for the caller that
    wants the warm figure as a separate number it has to ask for.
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
    # Expert offload moves the ARITHMETIC, not just the bytes: the share of the prompt's flops that
    # runs on the CPU follows the tensors, and on a --cpu-moe placement that share is most of them
    # even when -ngl says every layer is on the device.
    host_flops_frac: Optional[float] = None
    if config.mode == ExecutionMode.MOE_STREAM and model.is_moe:
        view = expert_offload_view(model, config, estimate)
        if view.basis != "unknown" and view.active_params > 0:
            host_flops_frac = view.host_flop_fraction
    prefill_tps, prefill_notes, tflops_source = _prefill_tps(model, hardware, gpu_frac, gpu,
                                                            host_flops_frac)
    notes.extend(prefill_notes)
    if host_flops_frac is not None:
        notes.append(
            "expert-offload PREFILL is the least trustworthy figure this module produces, and it "
            "is the one place the arithmetic is known to err PESSIMISTICALLY. Measured on the "
            "ForgeLoop development machine (Qwen3-Coder-30B-A3B-Instruct Q4_K_M, --n-cpu-moe 42 "
            "--no-mmap, RTX 2060, from llama-server's own timings): 231.6 tok/s prefill, against "
            "roughly 27 tok/s from this arithmetic - about an order of magnitude FASTER than "
            "predicted, because prefill batches the host expert gather across hundreds of tokens "
            "and this module charges it the per-token decode path's efficiency. Do not plan "
            "against this number in either direction; run `fleet bench`")

    # -- time to first token --------------------------------------------------------------------
    prompt = max(1, int(prompt_tokens))
    ttft = (prompt / prefill_tps) if prefill_tps > 0 else 0.0
    load_s, load_notes = _load_time_s(config, estimate, hardware)
    notes.extend(load_notes)
    ttft += load_s / LOAD_AMORTIZATION_REQUESTS

    conf = _confidence(model, config, hardware, ram_measured, gpu_known, tflops_source, gpu_frac)

    # -- speculative decoding -------------------------------------------------------------------
    decode_tps, spec_notes, spec_penalty = speculative_view(decode_tps, config, spec)
    notes.extend(spec_notes)
    conf *= spec_penalty

    # -- prompt caching -------------------------------------------------------------------------
    notes.extend(_prompt_cache_notes(prompt_cache, prefill_tps, prompt))

    conf = clamp(conf, CONFIDENCE_FLOOR, BASE_CONFIDENCE)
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
    resident/streamed split against storage; MOE_STREAM hands off to
    :func:`_expert_offload_tps`, which splits the weights by tensor CLASS
    (:func:`expert_offload_view`) and charges the host-resident experts to system RAM and the CPU —
    not to the bus, which is where an earlier revision of this module wrongly put them."""
    notes: List[str] = []
    eff_gpu = gpu_bw * BANDWIDTH_EFFICIENCY
    eff_ram = ram_bw * BANDWIDTH_EFFICIENCY

    if config.mode == ExecutionMode.MOE_STREAM and model.is_moe:
        view = expert_offload_view(model, config, estimate)
        if view.basis != "unknown":
            return _expert_offload_tps(model, hardware, view, kv_bytes_read, gpu_frac,
                                       eff_gpu, eff_ram)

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


@dataclass(frozen=True)
class ExpertOffloadView:
    """Per-token byte and FLOP accounting for an expert-offload placement, split by WHERE it runs.

    The unit is one decode step. Every field is bytes read (or floating-point operations issued) by
    a single token, already reduced to the ACTIVE share — ``n_expert_used`` of ``n_expert`` routed
    experts, not the whole pool — because that is what a token touches.

    ``basis`` names where the split came from, and it is the field to read before trusting the rest:

    * ``"placement"`` — a solved :class:`~forgeloop.fleet.placement.MoePlacement` was in the
      estimate's ``breakdown``, so the expert / non-expert division and the per-layer GPU/host split
      are the placement solver's own numbers. This is the good case.
    * ``"moe_split"`` — no placement was available, so the class split came from
      :func:`~forgeloop.fleet.candidates.moe_split` (exact arithmetic over ``n_expert`` /
      ``n_expert_used``) and **every** routed expert was assumed host-resident, which is what a bare
      ``--cpu-moe`` does and is the conservative reading of an unsolved placement.
    * ``"unknown"`` — nothing could be derived; the caller must not use the numbers.

    ``host_flop_fraction`` is the share of the token's active FLOPs that executes on the CPU. It is
    the number the PREFILL model needs and cannot get from bytes, because prefill is compute bound
    while decode is not."""

    vram_weight_bytes: int = 0
    ram_weight_bytes: int = 0
    host_expert_layers: int = 0
    gpu_expert_layers: int = 0
    layers_total: int = 0
    host_active_params: int = 0
    active_params: int = 0
    basis: str = "unknown"

    @property
    def host_flop_fraction(self) -> float:
        """Share of this token's active FLOPs that runs on the CPU, in ``[0, 1]``."""
        if self.active_params <= 0:
            return 0.0
        return clamp(self.host_active_params / float(self.active_params), 0.0, 1.0)


def expert_offload_view(model: ModelProfile, config: InferenceConfig,
                        estimate: MemoryEstimate) -> ExpertOffloadView:
    """Split one decode step's ACTIVE bytes across the VRAM path and the RAM path. No layer fraction.

    **Why a layer fraction is the wrong tool here, stated once.** ``memory.estimate``'s hybrid
    arithmetic scales the whole weight file by ``gpu_layers / layers_total``. For a dense model that
    is right. For a mixture-of-experts under ``--cpu-moe`` it is wrong in the most expensive
    direction available: the routed experts are ~95% of Qwen3-30B-A3B's bytes and ~5% of the bytes a
    *token* reads, so a layer fraction simultaneously over-states what sits on the device and
    over-states what a token pulls from it. The split has to be by tensor CLASS first (expert vs
    everything else), then by residency, then reduced to the active share. That is what this does.

    **Where each class is read from, and it is not the bus.** ``--cpu-moe`` (and ``--n-cpu-moe N``,
    and an ``-ot ...=CPU`` override) put expert tensors in the CPU buffer; ggml then runs the ops
    that consume them on the CPU backend. The weights therefore never cross PCIe — the host reads
    them out of its own DRAM. What crosses is the activation vector, once into the host and once
    back, per host-resident expert layer. :func:`_expert_offload_tps` charges all three.

    Prefers the placement solver's own numbers when the estimate carries them (see
    :func:`forgeloop.fleet.placement.estimate_placement`, which writes ``expert_vram`` /
    ``expert_ram`` / ``moe_gpu_expert_layers`` into ``breakdown``). Falls back to
    :func:`~forgeloop.fleet.candidates.moe_split` with every expert on the host — the conservative
    reading — and says so in ``basis``.

    Returns a zeroed view with ``basis="unknown"`` for a dense model or a model whose parameter
    counts do not support the arithmetic. The caller must check ``basis``; there is no safe default
    number to invent here."""
    layers_total = int(config.layers_total) or int(model.n_layers)
    active_params = int(model.params_active) or int(model.params_total)
    if not model.is_moe or active_params <= 0:
        return ExpertOffloadView(layers_total=max(0, layers_total))

    non_expert_frac, active_expert_frac = _moe_split(model)
    # Fraction of the routed-expert POOL a single token actually reads. ``n_expert_used`` of
    # ``n_expert`` when the metadata carries both; otherwise the same quantity recovered from the
    # active/total parameter algebra ``moe_split`` already solved, so a GGUF that omits the expert
    # counts does not silently charge a token for all 128 experts.
    n_expert, n_used = int(model.n_expert), int(model.n_expert_used)
    if n_expert > n_used > 0:
        routed_active_share = n_used / float(n_expert)
    elif (1.0 - non_expert_frac) > 0.0:
        routed_active_share = clamp(active_expert_frac / (1.0 - non_expert_frac), 0.0, 1.0)
    else:
        routed_active_share = 1.0

    total_params = int(model.params_total) or active_params
    trunk_params = int(total_params * non_expert_frac)

    bd = dict(estimate.breakdown or {})
    if int(bd.get("moe_placement_applicable", 0)) == 1:
        expert_vram = int(bd.get("expert_vram", 0))
        expert_ram = int(bd.get("expert_ram", 0))
        non_expert_vram = int(bd.get("non_expert_vram", 0))
        non_expert_ram = int(bd.get("non_expert_ram", 0))
        host_layers = int(bd.get("moe_n_cpu_moe", 0))
        gpu_layers = int(bd.get("moe_gpu_expert_layers", 0))
        layers_total = int(bd.get("moe_layers_total", layers_total)) or layers_total
        # The always-active trunk is read whole; only the routed experts are reduced to the share a
        # token routes through.
        vram = non_expert_vram + int(expert_vram * routed_active_share)
        ram = non_expert_ram + int(expert_ram * routed_active_share)
        # The FLOP split follows the same shape: every tensor's arithmetic runs on the backend that
        # owns its buffer, so the trunk's share follows the trunk's bytes and the experts' share
        # follows the layer split.
        trunk_bytes_total = non_expert_vram + non_expert_ram
        trunk_host_share = (non_expert_ram / float(trunk_bytes_total)) if trunk_bytes_total > 0 else 0.0
        expert_params = max(0, active_params - trunk_params)
        host_expert_params = (
            int(expert_params * host_layers / layers_total) if layers_total > 0 else expert_params
        )
        host_params = host_expert_params + int(trunk_params * trunk_host_share)
        return ExpertOffloadView(
            vram_weight_bytes=max(0, vram), ram_weight_bytes=max(0, ram),
            host_expert_layers=max(0, host_layers), gpu_expert_layers=max(0, gpu_layers),
            layers_total=max(0, layers_total),
            host_active_params=max(0, host_params), active_params=active_params,
            basis="placement",
        )

    # No solved placement. Derive the class split from the architecture and assume the coarse flag:
    # --cpu-moe, every routed expert on the host. That is what a MOE_STREAM configuration means when
    # nobody has solved a finer one, and assuming the OPPOSITE would flatter the prediction.
    weights_total = int(estimate.weights_bytes) or int(model.weights_bytes)
    if weights_total <= 0 and int(model.params_total) > 0:
        weights_total = int(model.params_total * quant_profile(model.quant).bits_per_weight / 8.0)
    if weights_total <= 0 or (non_expert_frac + active_expert_frac) <= 0.0:
        return ExpertOffloadView(layers_total=max(0, layers_total), active_params=active_params)

    trunk_bytes = int(weights_total * non_expert_frac)
    # moe_split's second term is ALREADY the active-expert share of the total parameters, so the
    # routed_active_share multiplier must not be applied on top of it.
    expert_active_bytes = int(weights_total * active_expert_frac)
    gpu_frac = clamp((int(config.gpu_layers) / layers_total) if layers_total > 0 else 0.0, 0.0, 1.0)
    return ExpertOffloadView(
        vram_weight_bytes=int(trunk_bytes * gpu_frac),
        ram_weight_bytes=int(trunk_bytes * (1.0 - gpu_frac)) + expert_active_bytes,
        host_expert_layers=max(0, layers_total),
        gpu_expert_layers=0,
        layers_total=max(0, layers_total),
        host_active_params=max(0, active_params - trunk_params),
        active_params=active_params,
        basis="moe_split",
    )


def _expert_offload_tps(model: ModelProfile, hardware: HardwareProfile, view: ExpertOffloadView,
                        kv_bytes_read: int, gpu_frac: float, eff_gpu: float,
                        eff_ram: float) -> Tuple[float, List[str]]:
    """Decode rate for expert offload: device bytes at VRAM speed, host bytes at DRAM speed, plus CPU.

    Three serial legs, summed the way every other mode in this module sums them, because a token
    really does traverse them in order:

    1. **The device leg.** The non-expert trunk that ``-ngl`` kept resident, the routed-expert layers
       that fit beside it, and the KV cache (attention stays with the trunk), all at
       ``VRAM bandwidth x BANDWIDTH_EFFICIENCY``.
    2. **The host leg.** The expert tensors llama.cpp placed in the CPU buffer, read out of DRAM by
       the CPU that is about to multiply them, at ``RAM bandwidth x BANDWIDTH_EFFICIENCY`` — **not**
       over PCIe. Plus the arithmetic to actually run them, at
       ``cpu_flops x DECODE_EFFICIENCY_CPU``. Both are charged: on this path the load and the
       dequantize-and-multiply are not the overlapped stream a GPU kernel gets, and pretending one
       hides the other is the assumption that made the old model wrong in the flattering direction.
    3. **The bus.** Two activation crossings per host-resident expert layer — ``n_embd`` values each
       way. Kilobytes per token, included because it is real and because its *latency* (not its
       bytes) is one of the named unmodelled effects below.

    **What this does NOT model, and the direction each omission points.** All of them make the real
    machine slower than this figure:

    * the achieved bandwidth of a gather across a multi-gigabyte expert tensor, which is not the
      sequential-stream figure ``ram_bandwidth_bytes`` reports;
    * per-crossing PCIe and synchronization LATENCY, paid ``2 x host_expert_layers`` times per token;
    * memory pressure — a host-resident share close to available RAM costs ~20x on prefill (and a
      much smaller 1.24x on decode) and is :mod:`forgeloop.fleet.residency`'s subject, not this
      module's.

    Against the one measurement ForgeLoop has for a configuration of exactly this shape
    (:data:`MEASURED_CALIBRATION_POINTS`), this arithmetic comes out several times optimistic. That
    is stated in a note on every prediction it produces, and no constant here was moved to make it
    come out otherwise."""
    notes: List[str] = []
    t = 0.0

    device_bytes = int(view.vram_weight_bytes) + int(kv_bytes_read if gpu_frac > 0 else 0)
    if eff_gpu > 0 and device_bytes > 0:
        t += device_bytes / eff_gpu
    host_bytes = int(view.ram_weight_bytes) + int(0 if gpu_frac > 0 else kv_bytes_read)
    if eff_ram > 0 and host_bytes > 0:
        t += host_bytes / eff_ram

    cpu_f, _clock_known = cpu_flops(hardware)
    host_flops = 2.0 * float(view.host_active_params)
    t_cpu = (host_flops / (cpu_f * DECODE_EFFICIENCY_CPU)) if (cpu_f > 0 and host_flops > 0) else 0.0
    t += t_cpu

    pcie_bw, pcie_measured = pcie_bandwidth_bytes(hardware)
    crossings = 2 * max(0, int(view.host_expert_layers))
    activation_bytes = crossings * max(0, int(model.n_embd)) * 2  # fp16 activations
    if pcie_bw > 0 and activation_bytes > 0:
        t += activation_bytes / (pcie_bw * PCIE_EFFICIENCY)

    notes.append(
        f"expert offload ({view.basis} split): {fmt_bytes(view.vram_weight_bytes)} of weights read "
        f"per token from VRAM and {fmt_bytes(view.ram_weight_bytes)} from system RAM — the routed "
        f"experts are placed in the CPU buffer and are COMPUTED THERE, so they are read at host "
        f"memory bandwidth and do not cross PCIe. {view.gpu_expert_layers} of "
        f"{view.layers_total} expert layers are on the device")
    notes.append(
        f"expert offload: {fmt_bytes(activation_bytes)} of activations do cross PCIe per token "
        f"({crossings} crossings at {pcie_bw / GBPS_TO_BYTES:.1f} GB/s, "
        f"{'measured' if pcie_measured else 'derived from the link generation and width'}); the "
        f"per-crossing LATENCY is real and is NOT modelled")
    notes.append(
        f"expert offload: the host expert leg is also charged "
        f"{t_cpu * 1000.0:.1f} ms of CPU arithmetic at {DECODE_EFFICIENCY_CPU:.2f} of peak — a "
        f"PRIOR, not a measurement, and deliberately not lowered to fit the one figure below")
    notes.append(
        "expert offload: ForgeLoop measured 2.08 tok/s decode for Qwen3-Coder-30B-A3B-Instruct "
        "Q4_K_M under --n-cpu-moe 42 --no-mmap on an RTX 2060 with ~16 GB of available RAM (and "
        "1.68 tok/s for the same placement with mmap on, 1.17 tok/s for the coarser --cpu-moe). "
        "This arithmetic runs SEVERAL TIMES optimistic against those points, because the gather "
        "pattern of llama.cpp's CPU mul_mat_id, the per-crossing bus latency and host memory "
        "pressure are none of them modelled here. Treat this rate as a ceiling and run "
        "`fleet bench`")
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
                 gpu: Optional[GpuInfo],
                 host_flop_fraction: Optional[float] = None) -> Tuple[float, List[str], str]:
    """Prompt-processing tokens/second. Returns ``(tps, notes, tflops_source)``.

    Two flops per active parameter per token (one multiply-accumulate per weight) is the standard
    accounting. The GPU and CPU legs are combined harmonically for the same reason decode is: the
    prompt passes through every layer, so the times add.

    ``host_flop_fraction`` overrides ``1 - gpu_frac`` as the share of the work that runs on the CPU.
    It exists for expert offload, where the two are wildly different numbers: ``-ngl`` may say every
    layer is on the device while ``--cpu-moe`` has moved the *majority of the arithmetic* to the
    host, and using the layer fraction there would report a GPU-only prefill rate for a prompt that
    is about to be processed by six CPU cores. Pass
    :attr:`ExpertOffloadView.host_flop_fraction`; ``None`` keeps the layer-fraction behaviour every
    other mode wants."""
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

    host_share = (clamp(float(host_flop_fraction), 0.0, 1.0)
                  if host_flop_fraction is not None else clamp(1.0 - gpu_frac, 0.0, 1.0))
    device_share = 1.0 - host_share
    if host_flop_fraction is not None:
        notes.append(
            f"prefill: {host_share * 100:.0f}% of this prompt's arithmetic runs on the CPU because "
            f"the expert tensors were placed in the host buffer — that share follows the TENSORS, "
            f"not -ngl, and it is why a fully-offloaded expert-offload configuration does not get a "
            f"GPU prefill rate")

    if device_share >= 1.0 and gpu_tps > 0:
        return gpu_tps, notes, source
    if device_share <= 0.0 or gpu_tps <= 0:
        return cpu_tps, notes, source
    if cpu_tps <= 0:
        return gpu_tps, notes, source
    t = device_share / gpu_tps + host_share / cpu_tps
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
# Speculative decoding — arithmetic over an assumption, labelled as one
# =================================================================================================
def speculative_view(decode_tps: float, config: InferenceConfig,
                     spec: Any = None) -> Tuple[float, List[str], float]:
    """``(decode_tps, notes, confidence_multiplier)`` for a speculative configuration.

    **The rule this function exists to enforce: a speculative rate is never reported as if it were
    the same kind of number as a non-speculative one.** Every path through here that touches the
    rate also returns a confidence multiplier below 1.0 and a note containing the words "has NOT
    been measured", because the entire mechanism turns on an acceptance rate that this repository
    has measured on no machine, for no pairing, ever.

    Four cases, and three of them do not multiply anything:

    * **No speculation.** ``spec`` is ``None`` and ``config.draft_model`` is empty: nothing happens,
      no note, no penalty. This is the overwhelmingly common path and it must stay free.
    * **A draft is configured but could not be sized.** ``config.draft_model`` is set and ``spec`` is
      ``None`` or disabled. The rate is left ALONE — inventing a speedup for a pairing nobody sized
      would be worse than under-reporting — but the note says the launched server will speculate and
      that this figure does not account for it, and the confidence penalty still applies, because a
      prediction that does not describe the configuration is exactly a prediction to distrust.
    * **A sized speculation with no usable arithmetic** (``cost_ratio <= 0``). Same treatment, with
      the reason named.
    * **A sized speculation.** ``decode_tps`` is multiplied by
      :func:`~forgeloop.fleet.speculative.speculative_speedup` at the acceptance prior's CENTRAL
      rate, and the band's two ends are reported alongside it so the reader can see that the
      pessimistic end may be below 1.0 — i.e. a slowdown.

    :mod:`forgeloop.fleet.speculative` is imported lazily, inside the function, and that is not
    laziness: that module imports *this* one (it needs the byte accounting to price a draft forward
    pass), so a module-level import here would be a cycle. The import is safe at call time and keeps
    :func:`~forgeloop.fleet.speculative.speculative_speedup` as the single owner of the formula
    rather than copying two lines of it into this file where it could drift."""
    notes: List[str] = []
    has_draft = bool(str(getattr(config, "draft_model", "") or "").strip())
    enabled = bool(getattr(spec, "enabled", False))
    if not has_draft and not enabled:
        return float(decode_tps), notes, 1.0

    penalty = CONFIDENCE_PENALTIES["speculative_acceptance_prior"]
    if not enabled:
        notes.append(
            "speculative decoding: this configuration names a draft model but ForgeLoop was not "
            "given a sized speculation for it, so the decode rate above is the NON-speculative "
            "arithmetic and does not describe what will run. Confidence is reduced accordingly")
        return float(decode_tps), notes, penalty

    n_max = int(getattr(spec, "n_max", 0) or 0)
    cost_ratio = float(getattr(spec, "cost_ratio", 0.0) or 0.0)
    prior = getattr(spec, "acceptance", None)
    rate = float(getattr(prior, "rate", 0.0) or 0.0)
    low = float(getattr(prior, "low", rate) or rate)
    high = float(getattr(prior, "high", rate) or rate)
    name = str(getattr(prior, "name", "") or "unnamed")
    measured = bool(getattr(prior, "measured", False))

    if n_max <= 0 or cost_ratio <= 0.0 or rate <= 0.0:
        notes.append(
            "speculative decoding: enabled, but the draft's cost relative to the target could not "
            "be computed, so no speedup is applied to the rate above. The launched server will "
            "still speculate; this figure does not model it")
        return float(decode_tps), notes, penalty

    from forgeloop.fleet.speculative import speculative_speedup  # local: speculative imports predict

    factor = speculative_speedup(rate, n_max, cost_ratio)
    lo = speculative_speedup(low, n_max, cost_ratio)
    hi = speculative_speedup(high, n_max, cost_ratio)
    adjusted = float(decode_tps) * factor
    notes.append(
        f"speculative decoding: the decode rate above has been multiplied by {factor:.2f}x "
        f"(draft length {n_max}, draft/target cost ratio {cost_ratio:.3f}). The acceptance rate "
        f"behind that multiplier is a PRIOR named {name!r} at {rate:.2f}, and it has NOT been "
        f"measured — not on this machine, and not on any machine, by this repository. Across the "
        f"prior's own band the multiplier runs {lo:.2f}x to {hi:.2f}x"
        + ("" if measured else ", and the band is the width of our ignorance rather than a "
                              "confidence interval"))
    if lo < 1.0:
        notes.append(
            f"speculative decoding: at the pessimistic end of that band the multiplier is "
            f"{lo:.2f}x — a SLOWDOWN. If acceptance comes in at the bottom of the prior this "
            f"configuration is worse than not speculating at all")
    return adjusted, notes, penalty


# =================================================================================================
# Prompt caching — the second turn, stated as the second turn
# =================================================================================================
def cached_ttft_s(prefill_tps: float, prompt_tokens: int, prefix_tokens: int) -> Tuple[float, float, str]:
    """``(first_turn_s, subsequent_turn_s, note)`` — what a cache saves, and when it starts saving.

    **Why this is a separate function and not a smaller ``ttft_s``.** A prompt cache does nothing on
    the first request: there is nothing cached yet, and the full prompt is prefilled. It pays from
    the SECOND turn onward, and only for the tokens that are genuinely a shared prefix. Folding an
    assumed hit into :attr:`~forgeloop.fleet.types.PerfPrediction.ttft_s` would make every plan look
    faster than the first thing the user actually does, on the strength of a hit rate this
    repository has never measured. So the headline number stays cold and the warm number is
    something a caller has to ask for by name.

    The arithmetic is deliberately trivial and entirely mechanical::

        first       = prompt_tokens / prefill_tps
        subsequent  = max(0, prompt_tokens - prefix_tokens) / prefill_tps

    i.e. the cached prefix costs nothing and everything after it is prefilled as usual. That is the
    BEST case and it is labelled as such in the note: it assumes a perfect hit on the whole prefix,
    which requires the prefix to be byte-identical between turns — one edited system prompt, one
    reordered tool definition, and the saving is zero, not smaller. See
    :data:`forgeloop.fleet.promptcache.LIMITS`.

    ``prefill_tps <= 0`` returns ``(0.0, 0.0, ...)`` with a note saying no time could be stated,
    which is the honest output when the prefill rate itself is unknown: the token counts are real
    and the seconds are not derivable from them."""
    prompt = max(0, int(prompt_tokens))
    prefix = clamp(int(prefix_tokens), 0, prompt)
    if float(prefill_tps) <= 0.0:
        return 0.0, 0.0, (
            "prompt cache: the prefill rate is unknown, so ForgeLoop states no time saving at all. "
            f"What is known is the shape: {prefix:,} of {prompt:,} prompt tokens would be a "
            f"reusable prefix")
    first = prompt / float(prefill_tps)
    subsequent = max(0, prompt - int(prefix)) / float(prefill_tps)
    return first, subsequent, (
        f"prompt cache: first turn still prefills all {prompt:,} tokens ({first:.2f} s at this "
        f"ESTIMATED prefill rate); a later turn that reuses the {int(prefix):,}-token prefix "
        f"prefills {prompt - int(prefix):,} ({subsequent:.2f} s). That is the BEST case — it "
        f"assumes the prefix is byte-identical between turns, and a single edit anywhere in it "
        f"takes the saving to zero rather than reducing it")


def _prompt_cache_notes(plan: Any, prefill_tps: float, prompt_tokens: int) -> List[str]:
    """Notes for a prediction whose configuration carries a prompt-cache plan. Never changes a rate.

    Accepts anything with ``prefix_tokens``/``cache_reuse`` (a
    :class:`~forgeloop.fleet.promptcache.PromptCacheConfig`) so this module keeps no import
    dependency on the prompt-cache planner — which is the right direction for the dependency, since
    the planner already depends on the memory estimator and does not need a second edge."""
    if plan is None:
        return []
    prefix = int(getattr(plan, "prefix_tokens", 0) or 0)
    if prefix <= 0:
        return []
    measured = bool(getattr(plan, "prefix_tokens_measured", False))
    _first, _later, note = cached_ttft_s(prefill_tps, prompt_tokens, prefix)
    out = [note]
    if not measured:
        out.append(
            f"prompt cache: the {prefix:,}-token prefix is a NAMED PRIOR for this workload, not a "
            f"tokenized count, and no cache HIT RATE has been measured by this repository. The "
            f"time-to-first-token reported above is the FIRST turn and is unaffected by any of this")
    return out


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
    # The rate was multiplied by (or describes a configuration that will use) speculative decoding,
    # whose acceptance rate is a PRIOR this repository has measured nowhere. Harsher than any other
    # penalty in this table because it is the only one where an unmeasured assumption is applied
    # MULTIPLICATIVELY to the headline number rather than sitting underneath it.
    "speculative_acceptance_prior": 0.50,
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
    "BANDWIDTH_EFFICIENCY", "BASE_CONFIDENCE", "CONFIDENCE_PENALTIES", "DECODE_EFFICIENCY_CPU",
    "DEFAULT_PROMPT_TOKENS",
    "GPU_FP16_TFLOPS", "ISA_FLOPS_PER_CYCLE", "KV_OCCUPANCY_PRIOR", "LOAD_AMORTIZATION_REQUESTS",
    "MEASURED_CALIBRATION_POINTS",
    "PREFILL_EFFICIENCY_CPU", "PREFILL_EFFICIENCY_GPU", "RAM_BANDWIDTH_PRIOR_GBPS",
    "STORAGE_BANDWIDTH_PRIOR_GBPS",
    "ExpertOffloadView",
    "active_weight_bytes", "bytes_per_token", "cached_ttft_s", "cpu_flops",
    "expert_offload_view", "feature_vector", "gpu_bandwidth_bytes",
    "gpu_fp16_tflops", "pcie_bandwidth_bytes", "predict", "predict_learned",
    "ram_bandwidth_bytes", "speculative_view",
    "storage_bandwidth_bytes",
]
