"""Fleet recovery — never show a user a raw CUDA error, and never give up on the first try.

When a local model fails to start, the runtime says something like
``ggml_backend_cuda_buffer_type_alloc_buffer: allocating 4416.00 MiB on device 0 failed: out of
memory``. That sentence is true, precise, and useless to the person who typed ``forgeloop fleet
up``. It does not say what is wrong (the model does not fit), what to do (use fewer GPU layers or a
smaller context), or whether ForgeLoop can do it for them (yes). This module turns that string into
a decision.

Three pieces:

* :func:`classify_failure` maps real runtime stderr onto a small closed set of
  :class:`FailureKind`\\ s. It is regex over lowercased text — no ML, no heuristics that drift —
  and the rule ORDER is part of the contract, because a real failure log usually contains several
  markers at once. A CUDA OOM log also says "out of memory" (which would match the host rule) and
  usually ends with a health-check timeout (which would match the timeout rule). The order below
  encodes "which of these is the cause and which are the consequences".

* :class:`RecoveryLadder` turns a kind plus the failed config into the next config to try. It is a
  fixed, per-kind SEQUENCE — not a search — because the user is watching a spinner and every
  attempt costs a model load. The ordering is documented per ladder and follows one rule: **spend
  the cheapest thing first.** Batch size costs prefill throughput. KV quantization costs a little
  quality. Context costs capability the user asked for. Offloading layers to the CPU costs an order
  of magnitude of speed. So they are tried in that order, and never the other way round.

  Termination is structural, not hopeful: each ladder is a finite list, each step is taken at most
  once per kind, every produced config is checked against the set already tried, and the whole thing
  is additionally capped at :data:`MAX_RECOVERY_ATTEMPTS`. The VRAM ladder ends at a configuration
  that uses no VRAM at all — so it is not merely bounded, it is bounded by an outcome that cannot
  fail for the reason we were recovering from.

* :func:`format_recovery` writes the message the user actually sees: what the runtime reported, what
  that means in English, what ForgeLoop changed, the before/after estimate, and the outcome.

**Monotonic shrinkage, and the honest caveat.** Every step must free memory in the pool that is
under pressure — the VRAM ladder never increases VRAM demand, the RAM ladder never increases RAM
demand — and :func:`pressure` is the crude proxy that lets the ladder (and the test suite) verify
it. Read its docstring before using it for anything else: it is an ORDERING device with made-up
constants, not a memory estimate. ``forgeloop/fleet/memory.py`` owns real estimation. Note also what
the invariant deliberately does NOT claim: moving layers off the GPU frees VRAM and *grows* RAM, so
the guarantee is per-pool and per-kind, never global. Claiming otherwise would be a lie that the
arithmetic would eventually contradict.

**What this module cannot do.** It cannot fix a model whose architecture the runtime does not
support, a corrupt download, or a missing binary. Those kinds are TERMINAL: the ladder returns
``None`` and :func:`terminal_advice` explains what the human has to do. A recovery system that
pretends to retry an unfixable failure just wastes the user's time twice.
"""
from __future__ import annotations

import inspect
import logging
import re
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Callable, Dict, List, Optional, Tuple

from forgeloop.fleet.types import (
    ExecutionMode,
    HardwareProfile,
    InferenceConfig,
    MemoryEstimate,
    ModelProfile,
)
from forgeloop.fleet.memory import KV_TYPE_BITS as _MEMORY_KV_TYPE_BITS
from forgeloop.fleet.util import fmt_bytes, short_hash

LOG = logging.getLogger("forgeloop.fleet.recovery")


# =============================================================================================
# Failure classification
# =============================================================================================
class FailureKind(str, Enum):
    """Why a launch failed, at the granularity at which the responses differ.

    Deliberately small. Two failure strings belong to the same kind exactly when ForgeLoop would do
    the same thing about them — the enum is a table of RESPONSES, not a taxonomy of errors.

    * ``VRAM_OOM``          — the GPU ran out of video memory. Recoverable: shrink.
    * ``RAM_OOM``           — the host ran out of system memory. Recoverable: shrink differently.
    * ``UNSUPPORTED_ARCH``  — the runtime does not know this model architecture. Terminal.
    * ``UNSUPPORTED_QUANT`` — the runtime cannot read this quantization format. Terminal.
    * ``MISSING_FILE``      — the model file is not where we said it was. Terminal (re-download).
    * ``CORRUPT_MODEL``     — the file is there and it is not a valid model. Terminal (re-download).
    * ``PORT_IN_USE``       — something else is on the port. Recoverable: move.
    * ``BINARY_MISSING``    — the runtime executable or its libraries are not installed. Terminal.
    * ``TIMEOUT``           — it never became ready. Weakly recoverable: shrink and hope.
    * ``UNKNOWN``           — nothing matched. One conservative retry, then stop."""

    VRAM_OOM = "vram_oom"
    RAM_OOM = "ram_oom"
    UNSUPPORTED_ARCH = "unsupported_arch"
    UNSUPPORTED_QUANT = "unsupported_quant"
    MISSING_FILE = "missing_file"
    CORRUPT_MODEL = "corrupt_model"
    PORT_IN_USE = "port_in_use"
    BINARY_MISSING = "binary_missing"
    TIMEOUT = "timeout"
    UNKNOWN = "unknown"


#: The classification table, IN PRIORITY ORDER. First kind with a matching pattern wins.
#:
#: The order is the interesting part, because a real crash log contains several markers. Reading it
#: as a sequence of claims about causality:
#:
#: 1. ``VRAM_OOM`` before ``RAM_OOM`` — a CUDA allocation failure also contains the bare words "out
#:    of memory", which is the host rule's own marker. The device-specific evidence is the stronger
#:    claim, so it is tested first.
#: 2. ``UNSUPPORTED_QUANT`` before ``UNSUPPORTED_ARCH`` — "unsupported type" appears in both worlds;
#:    the quant patterns name a type, the arch patterns name an architecture, and the narrower rule
#:    goes first.
#: 3. ``BINARY_MISSING`` before ``MISSING_FILE`` — "no such file or directory" is what the OS says
#:    about a missing llama-server exactly as it says about a missing .gguf. Only the binary rules
#:    can tell them apart, so they must run while the generic rule has not yet claimed the text.
#: 4. ``TIMEOUT`` LAST. A timeout is almost always the SYMPTOM: the server OOM'd, died, and the
#:    health check then timed out. If any other kind matches, that kind is the cause. Only when
#:    nothing else matches is "it simply never came up" the real story.
_RULES: Tuple[Tuple[FailureKind, Tuple[str, ...]], ...] = (
    (FailureKind.VRAM_OOM, (
        r"cuda error:?\s*out of memory",
        r"cuda(?:host)?malloc[^\n]*out of memory",
        r"cuda out of memory",
        r"out of memory[^\n]*tried to allocate",
        r"ggml_backend_cuda_buffer_type_alloc_buffer[^\n]*failed",
        r"ggml_cuda[^\n]*failed to allocate",
        r"unable to allocate (?:cuda |backend )?buffer",
        r"failed to allocate (?:compute )?buffers?[^\n]*(?:cuda|gpu|device|vram)",
        r"(?:hip|rocm) error:?\s*out of memory",
        r"hipmalloc[^\n]*(?:failed|out of memory)",
        r"errorout ?of ?device ?memory",
        r"vk::(?:device|physicaldevice)::allocatememory",
        r"ggml_vulkan[^\n]*memory allocation of [\d,]+ bytes failed",
        r"(?:insufficient|not enough) (?:vram|video memory|device memory)",
        r"llama_kv_cache[^\n]*failed to allocate",
        r"failed to allocate[^\n]*(?:vram|on device)",
        r"mtlbuffer[^\n]*(?:failed|nil)",
        r"ggml_metal[^\n]*failed to allocate",
    )),
    (FailureKind.RAM_OOM, (
        r"std::bad_alloc",
        r"cannot allocate memory",
        r"memoryerror",
        r"oom[- ]killer",
        r"killed process \d+",
        r"out of memory: kill(?:ed)?",
        r"failed to allocate[^\n]*(?:host|system|cpu) (?:memory|buffer)",
        r"(?:failed to |unable to )?mmap[^\n]*failed",
        r"llama_model_load[^\n]*failed to allocate",
        r"\bout of memory\b",
    )),
    (FailureKind.UNSUPPORTED_QUANT, (
        r"unsupported quantization",
        r"unknown quantization type",
        r"(?:unsupported|unknown) ggml type",
        r"quantization type[^\n]*(?:not supported|unsupported)",
        r"(?:invalid|unknown|unsupported) ftype",
        r"\b(?:i?q\d[_a-z0-9]*)\b[^\n]*not supported",
        r"requires a build with[^\n]*support",
    )),
    (FailureKind.UNSUPPORTED_ARCH, (
        r"unknown model architecture",
        r"unsupported model architecture",
        r"unknown architecture",
        r"architecture[^\n]*(?:is )?not supported",
        r"unsupported architecture",
        r"model type [^\n]*(?:is )?not supported",
        r"error loading model architecture",
    )),
    (FailureKind.CORRUPT_MODEL, (
        r"invalid magic",
        r"wrong magic",
        r"unexpected end of file",
        r"failed to read tensor",
        r"tensor [^\n]*(?:invalid|malformed|wrong (?:shape|size|type))",
        r"corrupt(?:ed)?",
        r"checksum mismatch",
        r"invalid gguf",
        r"file (?:is )?(?:too small|truncated)",
        r"not a valid[^\n]*model file",
    )),
    (FailureKind.BINARY_MISSING, (
        r"is not recognized as an internal or external command",
        r"the term '[^']*' is not recognized",
        r"command not found",
        r"error while loading shared libraries",
        r"cannot open shared object file",
        r"cannot execute binary file",
        r"exec format error",
        r"dll load failed",
        r"(?:llama[-_.]?server|llama\.cpp|vllm|ollama)[^\n]*(?:not found|no such file)",
        r"(?:not found|no such file)[^\n]*(?:llama[-_.]?server|vllm|ollama)",
    )),
    (FailureKind.MISSING_FILE, (
        r"no such file or directory",
        r"the system cannot find the (?:file|path) specified",
        r"file not found",
        r"failed to open[^\n]*(?:\.gguf|\.safetensors)",
        r"failed to load model[^\n]*does not exist",
        # llama.cpp b10588 says this BARE, with no "failed to load model" preamble for the rule
        # above to anchor on. Observed verbatim on this machine as
        # "model file does not exist: Qwen3-4B-Q4_K_M.gguf" — classified UNKNOWN, so the ladder
        # answered a missing file by shrinking memory and narrating a VRAM reduction that had
        # nothing to do with the failure. A misclassification here does not just lose a good
        # message; it spends a retry on a change that cannot help.
        r"model file does not exist",
        r"errno 2\b",
    )),
    (FailureKind.PORT_IN_USE, (
        r"address (?:already )?in use",
        r"eaddrinuse",
        r"only one usage of each socket address",
        r"failed to bind",
        r"couldn'?t bind",
        r"bind[^\n]*(?:10048|98)\b",
    )),
    (FailureKind.TIMEOUT, (
        r"timed out",
        r"timeout(?:expired)?\b",
        r"deadline exceeded",
        r"did not become ready",
        r"no response (?:after|from)",
        r"server (?:startup|start) exceeded",
    )),
)

_COMPILED: Tuple[Tuple[FailureKind, Tuple[re.Pattern[str], ...]], ...] = tuple(
    (kind, tuple(re.compile(p, re.IGNORECASE) for p in patterns)) for kind, patterns in _RULES
)

#: One plain-language sentence per kind — what the failure MEANS, for a reader who does not know
#: what a KV cache is. Used by :func:`format_recovery` so the user never reads the raw driver text
#: without a translation next to it.
FAILURE_SUMMARY: Dict[FailureKind, str] = {
    FailureKind.VRAM_OOM: "the graphics card ran out of video memory",
    FailureKind.RAM_OOM: "the computer ran out of system memory",
    FailureKind.UNSUPPORTED_ARCH: "this runtime does not know how to run this kind of model",
    FailureKind.UNSUPPORTED_QUANT: "this runtime cannot read this model's compression format",
    FailureKind.MISSING_FILE: "the model file is not where ForgeLoop expected it",
    FailureKind.CORRUPT_MODEL: "the model file is damaged or incomplete",
    FailureKind.PORT_IN_USE: "another program is already using that network port",
    FailureKind.BINARY_MISSING: "the inference program is not installed, or is missing a library",
    FailureKind.TIMEOUT: "the model server never finished starting up",
    FailureKind.UNKNOWN: "ForgeLoop could not tell why it failed",
}

#: What a human must do for the kinds ForgeLoop cannot fix by changing a setting. Empty string for
#: the recoverable kinds — the ladder handles those and the user needs no instructions.
_TERMINAL_ADVICE: Dict[FailureKind, str] = {
    FailureKind.UNSUPPORTED_ARCH: (
        "Update the runtime (a newer llama.cpp build usually adds the architecture), or pick a "
        "model built on an architecture this runtime already supports."),
    FailureKind.UNSUPPORTED_QUANT: (
        "Update the runtime, or download a different quantization of the same model — a q4_K_M "
        "build is understood by essentially every recent llama.cpp."),
    FailureKind.MISSING_FILE: (
        "The model file is missing. Re-run the download; ForgeLoop resumes rather than starting "
        "over."),
    FailureKind.CORRUPT_MODEL: (
        "The file is damaged. Delete it and download it again — ForgeLoop verifies the checksum "
        "this time and will refuse a bad copy."),
    FailureKind.BINARY_MISSING: (
        "The inference program could not be started. Install it, or point FORGELOOP_LLAMA_SERVER "
        "at the executable."),
}


@dataclass
class Diagnosis:
    """A classification plus the line of log that produced it.

    The evidence line is carried because :func:`format_recovery` quotes it: telling a user "the
    graphics card ran out of memory" is kind, and showing them the driver's own words underneath is
    what lets them verify that ForgeLoop understood their machine correctly rather than guessed."""

    kind: FailureKind = FailureKind.UNKNOWN
    evidence: str = ""
    pattern: str = ""


def classify_failure(text: Optional[str]) -> FailureKind:
    """Map runtime stderr onto a :class:`FailureKind`. Never raises; ``UNKNOWN`` for no match.

    Case-insensitive regex against the whole blob (not line by line), because llama.cpp wraps its
    allocation failures across lines. Empty or ``None`` input is ``UNKNOWN`` rather than an error —
    a process that died without writing anything is a real thing that happens, and the caller should
    get a kind it can pass to the ladder, not an exception to handle separately."""
    return diagnose(text).kind


def diagnose(text: Optional[str]) -> Diagnosis:
    """:func:`classify_failure` plus the matching line and pattern, for display.

    Scans the rules in the documented priority order and returns on the first hit. The evidence is
    the first LINE containing the match, trimmed — usually the one line out of two hundred that a
    user or a bug report actually needs."""
    blob = str(text or "")
    if not blob.strip():
        return Diagnosis(FailureKind.UNKNOWN, "", "")
    for kind, patterns in _COMPILED:
        for pattern in patterns:
            match = pattern.search(blob)
            if match is None:
                continue
            start = blob.rfind("\n", 0, match.start()) + 1
            end = blob.find("\n", match.end())
            line = blob[start:end if end != -1 else len(blob)].strip()
            return Diagnosis(kind, line[:400], pattern.pattern)
    return Diagnosis(FailureKind.UNKNOWN, blob.strip().splitlines()[-1][:400], "")


def terminal_advice(kind: FailureKind) -> str:
    """What the user must do for a failure ForgeLoop cannot fix, or ``""`` if it can fix it."""
    return _TERMINAL_ADVICE.get(kind, "")


# =============================================================================================
# The shrink transforms
# =============================================================================================
#: Never propose a context below this. Under ~512 tokens a coding model cannot hold a function and
#: its prompt, so a "successful" launch at 128 tokens is a failure wearing a success's hat.
MIN_CONTEXT = 512

#: Never propose a batch below this. Prefill batching below ~64 is dominated by per-call overhead;
#: shrinking further costs throughput and frees almost nothing.
MIN_BATCH = 64

#: Fraction of the currently-offloaded layers to pull back per ``shed_gpu_layers`` step. A quarter
#: is a compromise: big enough to escape a marginal OOM in one attempt, small enough not to throw
#: away most of the GPU on the first stumble. It is a chosen step size, not a measured optimum.
GPU_LAYER_SHED_FRACTION = 0.25

#: Hard cap on recovery attempts across all kinds, on top of the per-ladder limits. Six model loads
#: is already a minute or two of a user staring at a terminal; past that the answer is a message,
#: not another attempt.
MAX_RECOVERY_ATTEMPTS = 6

#: Bits per element for each KV cache type llama.cpp accepts. Used only by :func:`pressure`.
#:
#: Imported from :data:`forgeloop.fleet.memory.KV_TYPE_BITS` rather than copied. ``memory`` is the
#: one owner of what a cache type costs per element, and it is as safe a dependency as ``types``:
#: pure stdlib, no I/O, and it imports nothing but ``types`` and ``util`` itself — so this does not
#: cost recovery the standalone importability its module docstring promises. What a second copy
#: WOULD cost is a silent disagreement about the size of the very thing the ladder is shrinking.
_KV_BITS: Dict[str, float] = dict(_MEMORY_KV_TYPE_BITS)

#: PRIOR, not a measurement: the fraction of an mmap'd model that we assume stays resident under
#: memory pressure. Used only inside :func:`pressure`, only to order two configurations, and never
#: reported to a user as a footprint. The real answer depends on the page cache, the access pattern
#: and how much else is running — which is exactly why the real estimator does not live here.
MMAP_RESIDENT_PRIOR = 0.25


def _identity(config: InferenceConfig) -> str:
    """The ladder's "have I already tried this?" identity: the tuning key PLUS host and port.

    :meth:`~forgeloop.fleet.types.InferenceConfig.key` deliberately excludes ``host`` and ``port``,
    because moving a configuration to another port cannot change its tokens/second and
    re-benchmarking for it would waste the user's wall clock. That is right for the benchmark cache
    and wrong here: the ``PORT_IN_USE`` rung changes exactly those two fields, so under the tuning
    key every port bump would look like a configuration the ladder had already tried, and the one
    fix for the failure would be rejected as a repeat."""
    return short_hash(config.key(), config.host, config.port)


def _mode_for(gpu_layers: int, layers_total: int) -> ExecutionMode:
    """The execution mode implied by a layer split, so ``mode`` never contradicts ``gpu_layers``.

    Kept in one place because an inconsistent pair is a nasty bug: a config claiming ``FULL_GPU``
    with ``gpu_layers=0`` would be scored as a GPU config and run as a CPU one, and the benchmark
    would then "prove" the GPU is slow."""
    if gpu_layers <= 0:
        return ExecutionMode.CPU_RAM
    if layers_total > 0 and gpu_layers >= layers_total:
        return ExecutionMode.FULL_GPU
    return ExecutionMode.HYBRID


def reduce_batch(config: InferenceConfig, model: Optional[ModelProfile] = None,
                 hardware: Optional[HardwareProfile] = None) -> Optional[InferenceConfig]:
    """Halve ``batch`` and ``ubatch`` (floor :data:`MIN_BATCH`). ``None`` when already at the floor.

    The cheapest step on the ladder: it costs prompt-processing throughput and nothing else. No
    quality, no capability, no tokens/second at generation time — the compute buffers it frees are
    proportional to the micro-batch, and generation uses a micro-batch of one."""
    batch = max(int(config.batch) // 2, MIN_BATCH)
    ubatch = max(int(config.ubatch) // 2, MIN_BATCH)
    ubatch = min(ubatch, batch)  # llama.cpp requires ubatch <= batch
    if batch >= int(config.batch) and ubatch >= int(config.ubatch):
        return None
    return replace(config, batch=batch, ubatch=ubatch)


def quantize_kv(config: InferenceConfig, model: Optional[ModelProfile] = None,
                hardware: Optional[HardwareProfile] = None) -> Optional[InferenceConfig]:
    """Move an f16 KV cache to ``q8_0``, roughly halving it. ``None`` if it is already quantized.

    One step only, deliberately. ``q8_0`` KV is close to free in quality terms and is what most
    long-context llama.cpp setups run. Going further (``q4_0`` KV) is a visible quality loss on
    exactly the long-context tasks that motivated quantizing the cache in the first place, so the
    ladder would rather give up context than take that step for you."""
    if str(config.cache_type_k).lower() != "f16" and str(config.cache_type_v).lower() != "f16":
        return None
    return replace(config, cache_type_k="q8_0", cache_type_v="q8_0")


def reduce_context(config: InferenceConfig, model: Optional[ModelProfile] = None,
                   hardware: Optional[HardwareProfile] = None) -> Optional[InferenceConfig]:
    """Halve the context window (floor :data:`MIN_CONTEXT`, rounded down to a multiple of 256).

    Costs capability the user asked for, which is why it sits below batch and KV quantization. The
    256 rounding keeps the number recognisable (3840, not 3847) and matches how runtimes bucket
    their allocations."""
    target = int(config.context) // 2
    target = (target // 256) * 256 if target >= 256 else target
    target = max(target, MIN_CONTEXT)
    if target >= int(config.context):
        return None
    return replace(config, context=target)


def shed_gpu_layers(config: InferenceConfig, model: Optional[ModelProfile] = None,
                    hardware: Optional[HardwareProfile] = None) -> Optional[InferenceConfig]:
    """Pull :data:`GPU_LAYER_SHED_FRACTION` of the offloaded layers back to the CPU.

    The expensive step, and the last resort for a VRAM problem: every layer that moves to the CPU
    costs its share of the token at DRAM bandwidth instead of VRAM bandwidth, which is an order of
    magnitude. Always removes at least one layer, so the ladder cannot stall on a rounding
    boundary, and updates ``mode`` in step. ``None`` once nothing is on the GPU."""
    current = int(config.gpu_layers)
    if current <= 0:
        return None
    step = max(1, int(current * GPU_LAYER_SHED_FRACTION))
    target = max(0, current - step)
    return replace(config, gpu_layers=target,
                   mode=_mode_for(target, int(config.layers_total)))


def disable_mlock(config: InferenceConfig, model: Optional[ModelProfile] = None,
                  hardware: Optional[HardwareProfile] = None) -> Optional[InferenceConfig]:
    """Turn ``mlock`` off. ``None`` if it is already off.

    ``mlock`` pins every weight page in physical RAM so the OS cannot evict it. On a machine that is
    running out of RAM that is precisely the wrong promise to keep, and unpinning costs only some
    tail latency if pages do get evicted. Free, so it is first on the RAM ladder."""
    if not config.mlock:
        return None
    return replace(config, mlock=False)


def enable_mmap(config: InferenceConfig, model: Optional[ModelProfile] = None,
                hardware: Optional[HardwareProfile] = None) -> Optional[InferenceConfig]:
    """Turn ``mmap`` on. ``None`` if it is already on.

    With mmap the weights are file-backed pages the kernel can drop and re-read on demand, so the
    process's irreducible RAM demand falls to the working set rather than the whole model. The cost
    is page-fault latency on a cold read, paid once."""
    if config.mmap:
        return None
    return replace(config, mmap=True)


def bump_port(config: InferenceConfig, model: Optional[ModelProfile] = None,
              hardware: Optional[HardwareProfile] = None) -> Optional[InferenceConfig]:
    """Move to the next port. The whole fix for ``PORT_IN_USE``, and it changes no memory at all."""
    port = int(config.port) + 1
    if port > 65535:
        return None
    return replace(config, port=port)


def cpu_fallback(config: InferenceConfig, model: Optional[ModelProfile] = None,
                 hardware: Optional[HardwareProfile] = None) -> Optional[InferenceConfig]:
    """The universally-safe configuration: no GPU, modest context, modest batch, mmap on.

    The bottom of every ladder that has one. It is slow and it is not what the user wanted, but it
    asks the machine for the least of anything and it is the same shape as a default-constructed
    :class:`~forgeloop.fleet.types.InferenceConfig` — which the contract already guarantees will
    start anywhere. ``None`` when the config is already there, so the ladder does not offer the
    fallback twice.

    It changes PLACEMENT and SIZE only, and deliberately leaves the KV cache types and
    ``flash_attn`` exactly as it found them. Resetting a q8_0 cache back to f16 in the name of
    "safety" would GROW memory demand at the bottom of a ladder whose entire purpose is to shrink
    it — a fallback that undoes the recovery is not a fallback."""
    target = replace(
        config,
        gpu_layers=0,
        mode=ExecutionMode.CPU_RAM,
        context=min(int(config.context), 4096),
        batch=min(int(config.batch), 256),
        ubatch=min(int(config.ubatch), 256),
        mmap=True,
        mlock=False,
        tensor_split=[],
    )
    return None if _identity(target) == _identity(config) else target


#: A ladder step: a stable slug, the transform, and the sentence explaining the trade.
Transform = Callable[[InferenceConfig, Optional[ModelProfile], Optional[HardwareProfile]],
                     Optional[InferenceConfig]]


@dataclass(frozen=True)
class LadderStep:
    """One rung: what it does, what it costs. ``note`` is user-facing."""

    action: str
    apply: Transform
    note: str


_REDUCE_BATCH = LadderStep("reduce_batch", reduce_batch,
                           "smaller prompt batches — slower to read a long prompt, same speed once "
                           "it is answering")
_QUANTIZE_KV = LadderStep("quantize_kv", quantize_kv,
                          "compressed the conversation cache to 8-bit — a small quality cost, "
                          "roughly half the memory")
_REDUCE_CONTEXT = LadderStep("reduce_context", reduce_context,
                             "halved the context window — shorter conversations before it forgets")
_SHED_LAYERS = LadderStep("shed_gpu_layers", shed_gpu_layers,
                          "moved some layers off the graphics card — noticeably slower, but it fits")
_DISABLE_MLOCK = LadderStep("disable_mlock", disable_mlock,
                            "stopped pinning the model in memory — the system can page it out now")
_ENABLE_MMAP = LadderStep("enable_mmap", enable_mmap,
                          "loaded the weights as a memory-mapped file — much lower memory demand")
_BUMP_PORT = LadderStep("bump_port", bump_port, "moved to the next free port")
_CPU_FALLBACK = LadderStep("cpu_fallback", cpu_fallback,
                           "fell back to CPU-only with a modest context — the slowest option, and "
                           "the one that always runs")

#: The ladders, per kind, in the order they are tried. The ordering rule is "cheapest first": batch
#: (throughput on long prompts) < KV quantization (a little quality) < context (capability) < layer
#: offload (an order of magnitude of speed) < CPU-only.
#:
#: The RAM ladder deliberately does NOT contain a step that moves layers ONTO the GPU. That would
#: indeed free system RAM, and it would do it by growing VRAM demand — trading the failure we have
#: for the failure we do not have yet. Recovery shrinks; the planner is the thing that is allowed to
#: make a config bigger.
#:
#: The VRAM ladder's final rung uses no VRAM at all, which is what makes the sequence terminate in
#: something stronger than exhaustion.
LADDERS: Dict[FailureKind, Tuple[LadderStep, ...]] = {
    FailureKind.VRAM_OOM: (_REDUCE_BATCH, _QUANTIZE_KV, _REDUCE_CONTEXT, _SHED_LAYERS,
                           _SHED_LAYERS, _CPU_FALLBACK),
    FailureKind.RAM_OOM: (_DISABLE_MLOCK, _ENABLE_MMAP, _REDUCE_BATCH, _QUANTIZE_KV,
                          _REDUCE_CONTEXT, _REDUCE_CONTEXT),
    # A start-up timeout is usually an over-large allocation thrashing, or mlock paging the machine
    # to death. Shrink the two things that make a load slow, unpin, then stop: past that point a
    # timeout is a machine problem, and shrinking further only makes the failing start slower.
    FailureKind.TIMEOUT: (_REDUCE_CONTEXT, _REDUCE_BATCH, _DISABLE_MLOCK),
    # Three tries to find a free port. If ports N..N+2 are all taken, something systematic is going
    # on (a stuck previous server) and another increment is not the answer.
    FailureKind.PORT_IN_USE: (_BUMP_PORT, _BUMP_PORT, _BUMP_PORT),
    # We do not know what went wrong, so we get exactly one shot at the configuration that asks the
    # machine for the least of everything, and then we stop and show the log.
    FailureKind.UNKNOWN: (_CPU_FALLBACK,),
}

#: Which memory pool each kind is under pressure in — the pool a step may not grow. ``None`` means
#: the invariant does not apply: a port change moves no memory, and the UNKNOWN ladder's CPU
#: fallback knowingly trades VRAM for RAM because reliability, not size, is what it is buying.
PRESSURED_POOL: Dict[FailureKind, Optional[str]] = {
    FailureKind.VRAM_OOM: "vram",
    FailureKind.RAM_OOM: "ram",
    FailureKind.TIMEOUT: "both",
    FailureKind.PORT_IN_USE: None,
    FailureKind.UNKNOWN: None,
}


def pressure(config: InferenceConfig, model: Optional[ModelProfile] = None) -> Tuple[float, float]:
    """A crude ``(vram, ram)`` demand proxy in bytes — for ORDERING configs, not for reporting.

    **This is not a memory estimate and must never be shown to a user or fed into a feasibility
    decision.** ``forgeloop/fleet/memory.py`` owns real estimation, with the runtime overheads,
    allocator slack and CUDA context this ignores entirely. What lives here is the minimum
    arithmetic needed to answer one yes/no question: *did this ladder step make the pressured pool
    smaller?* Its constants (:data:`MMAP_RESIDENT_PRIOR`, the activation-scratch term) are priors,
    named as such, chosen to be monotone in the right variables rather than accurate.

    The terms:

    * weights, split by the offloaded fraction of layers;
    * KV cache = ``context x layers x kv_heads x head_dim x 2 (K and V) x bytes-per-element``,
      split the same way;
    * a small activation term proportional to the micro-batch.

    With an unpopulated :class:`~forgeloop.fleet.types.ModelProfile` every term is zero and both
    numbers are ``0.0`` — honest, and it means the monotonicity guard becomes a no-op rather than
    inventing a comparison it cannot make."""
    profile = model or ModelProfile()
    layers_total = int(config.layers_total) or int(profile.n_layers)
    gpu_layers = max(int(config.gpu_layers), 0)
    if layers_total > 0:
        gpu_fraction = min(gpu_layers, layers_total) / float(layers_total)
    else:
        gpu_fraction = 1.0 if gpu_layers > 0 else 0.0

    weights = float(max(int(profile.weights_bytes), 0))

    kv_heads = int(profile.n_kv_heads) or int(profile.n_heads)
    per_token = 2.0 * max(int(profile.n_layers), 0) * max(kv_heads, 0) * max(profile.kv_head_dim, 0)
    k_bytes = _KV_BITS.get(str(config.cache_type_k).lower(), 16.0) / 8.0
    v_bytes = _KV_BITS.get(str(config.cache_type_v).lower(), 16.0) / 8.0
    kv = float(config.context) * per_token * (k_bytes + v_bytes) / 2.0

    scratch = float(config.ubatch) * float(max(int(profile.n_embd), 0)) * 4.0

    vram = gpu_fraction * (weights + kv) + (scratch if gpu_layers > 0 else 0.0)
    host_weights = (1.0 - gpu_fraction) * weights
    if config.mmap and not config.mlock:
        host_weights *= MMAP_RESIDENT_PRIOR
    if config.mlock:
        host_weights = (1.0 - gpu_fraction) * weights
    ram = host_weights + (1.0 - gpu_fraction) * kv + scratch
    return vram, ram


def _grew(before: InferenceConfig, after: InferenceConfig, model: Optional[ModelProfile],
          pool: Optional[str]) -> bool:
    """Did the step increase demand in the pool we are under pressure in?

    Compared with a relative tolerance, because these are floating-point proxies and an exactly-equal
    step (a port bump) must not read as growth from the last bit of a mantissa."""
    if pool is None:
        return False
    before_vram, before_ram = pressure(before, model)
    after_vram, after_ram = pressure(after, model)
    pairs = {"vram": ((before_vram, after_vram),), "ram": ((before_ram, after_ram),),
             "both": ((before_vram, after_vram), (before_ram, after_ram))}.get(pool, ())
    return any(new > old * (1.0 + 1e-9) + 1.0 for old, new in pairs)


# =============================================================================================
# The ladder
# =============================================================================================
#: A repair hook: ``repair(config, model, hardware) -> InferenceConfig | None``. The real one is
#: ``forgeloop.fleet.feasibility.repair_fn``, which shrinks a config against the actual memory
#: model instead of halving things blindly. The ladder prefers it when it is available and falls
#: back to its own fixed steps when it is not — so this module stays importable and testable on its
#: own, and so a bug in a sibling module downgrades recovery instead of crashing it.
RepairFn = Callable[[InferenceConfig, Optional[ModelProfile], Optional[HardwareProfile]],
                    Optional[InferenceConfig]]

#: Names tried, in order, when resolving the optional repair hook out of ``feasibility``.
#: ``repair_fn`` is the adapter written for exactly this call shape; ``repair`` itself takes a
#: :class:`~forgeloop.fleet.types.Feasibility` verdict we do not have after a REAL failure (we have
#: an OOM, not an estimate), so it is only accepted if its signature happens to fit.
_REPAIR_HOOK_NAMES: Tuple[str, ...] = ("repair_fn", "repair")


def _load_feasibility_repair() -> Optional[RepairFn]:
    """Look up the optional repair hook in ``forgeloop.fleet.feasibility``, or return ``None``.

    Lazy and forgiving on purpose: ``feasibility`` is a sibling stage and recovery must work
    without it. Import errors are swallowed (recorded at debug level) because "the smarter repair
    is unavailable" is a downgrade, not a failure.

    The candidate is accepted only if its signature actually BINDS to ``(config, model,
    hardware)``. Calling a function whose second parameter means something else would silently pass
    a model where a feasibility verdict belongs — the kind of duck-typing accident that produces a
    wrong config rather than an exception."""
    try:
        from forgeloop.fleet import feasibility  # type: ignore[attr-defined]
    except Exception as exc:  # pragma: no cover - depends on sibling module presence
        LOG.debug("recovery: feasibility module unavailable (%s)", exc)
        return None
    for name in _REPAIR_HOOK_NAMES:
        fn = getattr(feasibility, name, None)
        if not callable(fn):
            continue
        try:
            inspect.signature(fn).bind(InferenceConfig(), None, None)
        except (TypeError, ValueError):
            continue
        return fn
    return None


@dataclass
class RecoveryStep:
    """The ladder's answer: the next config to try, and how to describe the change."""

    kind: FailureKind = FailureKind.UNKNOWN
    action: str = ""
    config: InferenceConfig = field(default_factory=InferenceConfig)
    note: str = ""
    source: str = "ladder"
    attempt: int = 0


class RecoveryLadder:
    """Produces the next configuration to try after a failure, and is guaranteed to stop.

    Usage is a loop::

        ladder = RecoveryLadder(model, hardware)
        while True:
            result = launch(config)
            if result.ok:
                break
            step = ladder.next(config, classify_failure(result.stderr))
            if step is None:
                break            # terminal, or out of ideas — show terminal_advice(kind)
            config = step.config

    **Why it terminates**, four independent reasons, any one of which suffices:

    1. Each ladder is a finite list and each rung is consumed at most once per kind (the per-kind
       cursor only moves forward).
    2. Every config it has proposed or been handed is remembered by
       :meth:`~forgeloop.fleet.types.InferenceConfig.key`, and a repeat is never returned — so even
       a transform that becomes a no-op cannot cycle.
    3. Every step must shrink (or leave alone) the pressured pool, so the sequence is monotone in
       the thing that is failing.
    4. ``max_attempts`` caps the whole thing regardless.

    ``repair`` is the optional smarter shrink (``feasibility.repair``). When available it is tried
    FIRST for the two OOM kinds, because it can size the config against the real memory model
    instead of halving things blindly; its answer is still subject to the same never-seen and
    never-grows checks, so a bad suggestion is rejected rather than trusted. Pass
    ``use_feasibility=False`` to keep the ladder purely local (which is what the tests do)."""

    def __init__(self, model: Optional[ModelProfile] = None,
                 hardware: Optional[HardwareProfile] = None,
                 max_attempts: int = MAX_RECOVERY_ATTEMPTS,
                 repair: Optional[RepairFn] = None,
                 use_feasibility: bool = True) -> None:
        self.model = model
        self.hardware = hardware
        self.max_attempts = max(int(max_attempts), 0)
        self.attempts = 0
        self._tried: set[str] = set()
        self._cursor: Dict[FailureKind, int] = {}
        self._repair_used = False
        if repair is not None:
            self._repair: Optional[RepairFn] = repair
        elif use_feasibility:
            self._repair = _load_feasibility_repair()
        else:
            self._repair = None

    # -- helpers -------------------------------------------------------------------------------
    def mark_tried(self, config: InferenceConfig) -> None:
        """Remember a configuration so the ladder never proposes it again.

        Called automatically for every config passed to :meth:`next` and every config returned by
        it. Public because a caller that tried something on its own (a cached config from
        :class:`~forgeloop.fleet.cache.ConfigStore`, say) should be able to tell the ladder.
        Identity is :func:`_identity`, not the tuning key — see there for why port matters here."""
        self._tried.add(_identity(config))

    def exhausted(self) -> bool:
        """True when the attempt budget is spent."""
        return self.attempts >= self.max_attempts

    def _accept(self, kind: FailureKind, base: InferenceConfig,
                candidate: Optional[InferenceConfig], action: str, note: str,
                source: str) -> Optional[RecoveryStep]:
        """Vet a proposed config: it must exist, be new, and not grow the pressured pool."""
        if candidate is None:
            return None
        if _identity(candidate) in self._tried:
            return None
        if _grew(base, candidate, self.model, PRESSURED_POOL.get(kind)):
            LOG.debug("recovery: rejecting %s — it would grow the %s pool",
                      action, PRESSURED_POOL.get(kind))
            return None
        self.attempts += 1
        self.mark_tried(candidate)
        return RecoveryStep(kind=kind, action=action, config=candidate, note=note, source=source,
                            attempt=self.attempts)

    # -- api -----------------------------------------------------------------------------------
    def next(self, config: InferenceConfig, kind: FailureKind) -> Optional[RecoveryStep]:
        """The next configuration to try, or ``None`` when there is nothing sensible left.

        ``None`` covers three different situations, and the caller distinguishes them with
        :func:`terminal_advice` and :meth:`exhausted`: the kind is terminal (no ladder), the budget
        is spent, or every remaining rung is a no-op on this config (already CPU-only at the minimum
        context, for instance)."""
        self.mark_tried(config)
        if self.exhausted():
            return None
        ladder = LADDERS.get(kind)
        if not ladder:
            return None

        if (self._repair is not None and not self._repair_used
                and kind in (FailureKind.VRAM_OOM, FailureKind.RAM_OOM)):
            self._repair_used = True
            try:
                candidate = self._repair(config, self.model, self.hardware)
            except Exception as exc:  # pragma: no cover - depends on sibling module
                LOG.debug("recovery: feasibility.repair raised (%s); using the built-in ladder", exc)
                candidate = None
            if isinstance(candidate, InferenceConfig):
                step = self._accept(kind, config, candidate, "feasibility_repair",
                                    "resized the configuration to fit the memory ForgeLoop measured",
                                    "feasibility.repair")
                if step is not None:
                    return step

        index = self._cursor.get(kind, 0)
        while index < len(ladder):
            rung = ladder[index]
            index += 1
            self._cursor[kind] = index
            step = self._accept(kind, config, rung.apply(config, self.model, self.hardware),
                                rung.action, rung.note, "ladder")
            if step is not None:
                return step
        self._cursor[kind] = len(ladder)
        return None


# =============================================================================================
# User-facing message
# =============================================================================================
#: Friendly labels for the config fields a recovery step can change, and how to render each value.
_FIELD_LABELS: Tuple[Tuple[str, str], ...] = (
    ("gpu_layers", "GPU layers"),
    ("context", "context"),
    ("cache_type_k", "KV cache (keys)"),
    ("cache_type_v", "KV cache (values)"),
    ("batch", "batch size"),
    ("ubatch", "micro-batch"),
    ("threads", "CPU threads"),
    ("flash_attn", "flash attention"),
    ("mmap", "memory-mapped weights"),
    ("mlock", "locked in RAM"),
    ("mode", "execution mode"),
    ("port", "port"),
    ("tensor_split", "GPU split"),
    ("draft_model", "draft model"),
)


def _render(value: object) -> str:
    """Render a config value for the change list: enums by value, bools as on/off."""
    if isinstance(value, Enum):
        return str(value.value)
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, list):
        return "auto" if not value else ", ".join(str(v) for v in value)
    if value is None or value == "":
        return "none"
    return str(value)


def describe_changes(before: InferenceConfig, after: InferenceConfig) -> List[str]:
    """The human-readable diff between two configs, e.g. ``["GPU layers 40 -> 30"]``.

    Field order follows :data:`_FIELD_LABELS`, not dataclass order, so the change the user cares
    about most (where the model lives) is listed first. Empty list when nothing changed, which is
    itself worth printing — "ForgeLoop retried with the same settings" is information."""
    out: List[str] = []
    for name, label in _FIELD_LABELS:
        old = getattr(before, name, None)
        new = getattr(after, name, None)
        if old != new:
            out.append(f"{label} {_render(old)} -> {_render(new)}")
    return out


def format_recovery(before: InferenceConfig, after: InferenceConfig, kind: FailureKind,
                    evidence: str = "", before_estimate: Optional[MemoryEstimate] = None,
                    after_estimate: Optional[MemoryEstimate] = None,
                    result: str = "") -> str:
    """The message a user sees after ForgeLoop recovers from a failed launch.

    Five things, in the order a person needs them:

    1. **What the runtime reported** — the actual line, quoted, so nobody has to trust our
       paraphrase. Passing ``evidence=diagnose(stderr).evidence`` gives exactly the right line.
    2. **What that means** — one sentence of English (:data:`FAILURE_SUMMARY`).
    3. **What ForgeLoop changed** — the config diff, in words, one change per line.
    4. **The old and the new estimate** — when the caller supplies them. Both are labelled
       "estimated", because they are: the honest word for a number that came from a model and not
       from the machine.
    5. **The result** — whatever the caller observed. Left out when it does not know yet, rather
       than asserted optimistically.

    Everything after (3) is optional, so this is usable at the moment of the retry as well as
    afterwards."""
    summary = FAILURE_SUMMARY.get(kind, FAILURE_SUMMARY[FailureKind.UNKNOWN])
    lines = ["The model did not start. ForgeLoop adjusted the configuration and tried again.", ""]
    if evidence:
        lines.append(f"  the runtime said     : {evidence.strip()}")
    lines.append(f"  what that means      : {summary}")

    changes = describe_changes(before, after)
    if changes:
        lines.append(f"  ForgeLoop changed    : {changes[0]}")
        for extra in changes[1:]:
            lines.append(f"                         {extra}")
    else:
        lines.append("  ForgeLoop changed    : nothing — the same configuration was retried")

    if before_estimate is not None and after_estimate is not None:
        lines.append(f"  estimated VRAM       : {fmt_bytes(before_estimate.vram_bytes)} -> "
                     f"{fmt_bytes(after_estimate.vram_bytes)}")
        lines.append(f"  estimated RAM        : {fmt_bytes(before_estimate.ram_bytes)} -> "
                     f"{fmt_bytes(after_estimate.ram_bytes)}")
    if result:
        lines.append(f"  result               : {result.strip()}")

    advice = terminal_advice(kind)
    if advice:
        lines += ["", advice]
    return "\n".join(lines)


def format_terminal(kind: FailureKind, evidence: str = "") -> str:
    """The message for a failure ForgeLoop cannot fix by changing a setting.

    Same shape as :func:`format_recovery` minus the parts that would be a lie — there is no "what
    ForgeLoop changed" line, because it changed nothing and saying so is the point."""
    summary = FAILURE_SUMMARY.get(kind, FAILURE_SUMMARY[FailureKind.UNKNOWN])
    advice = terminal_advice(kind) or (
        "ForgeLoop has run out of adjustments to try. The runtime's own output is above.")
    lines = ["The model could not be started, and this is not something ForgeLoop can fix by "
             "changing a setting.", ""]
    if evidence:
        lines.append(f"  the runtime said     : {evidence.strip()}")
    lines.append(f"  what that means      : {summary}")
    lines += ["", advice]
    return "\n".join(lines)


__all__ = [
    "GPU_LAYER_SHED_FRACTION", "LADDERS", "MAX_RECOVERY_ATTEMPTS", "MIN_BATCH", "MIN_CONTEXT",
    "MMAP_RESIDENT_PRIOR", "PRESSURED_POOL", "FAILURE_SUMMARY",
    "Diagnosis", "FailureKind", "LadderStep", "RecoveryLadder", "RecoveryStep", "RepairFn",
    "Transform",
    "bump_port", "classify_failure", "cpu_fallback", "describe_changes", "diagnose",
    "disable_mlock", "enable_mmap", "format_recovery", "format_terminal", "pressure",
    "quantize_kv", "reduce_batch", "reduce_context", "shed_gpu_layers", "terminal_advice",
]
