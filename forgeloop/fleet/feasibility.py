"""Fleet feasibility — will this configuration actually start, and if not, what is the one change?

:mod:`forgeloop.fleet.memory` answers "how many bytes does this need". This module answers the two
questions the user actually has: **"will it run?"** and **"then what?"**. It is deliberately the
only place in the fleet where a *policy* about safety margins lives, so that every stage —
candidate generation, ranking, autotuning, the CLI's dry-run — reaches the same verdict from the
same numbers instead of each inventing its own fudge factor.

**Why margins exist at all.** ``nvidia-smi`` reporting 8192 MiB does not mean a process may allocate
8192 MiB. The display driver has already taken some; the desktop compositor takes more; the CUDA
allocator fragments; the browser the user forgot about will take 400 MB the moment they alt-tab; and
llama.cpp's own peak is momentarily higher than its steady state during graph reservation. A planner
that fills the card to the last reported byte produces configurations that load and then die on the
first long prompt — the worst possible failure, because it happens *after* the user has already
waited for a 20 GB file. So capacity is shrunk before demand is compared to it, the shrink is a
NAMED CONSTANT with a stated reason, and **the margin is never spent**: an estimate that lands 100
MiB under raw VRAM is infeasible, on purpose, and that is asserted by the test suite rather than
left to good intentions.

**The Windows allowance is not superstition.** Under WDDM the OS — not the application — owns VRAM
residency: the desktop window manager keeps a compositor surface per monitor, the driver reserves
memory for its own paging structures, and on a shared card any browser or Electron app holds
hundreds of MB of GPU memory continuously. A headless Linux box running the same GPU has none of
that. The same card therefore has materially less *usable* VRAM on a Windows desktop than its
specification says, which is why :data:`WINDOWS_VRAM_EXTRA_MARGIN_BYTES` exists.

**The recovery ladder encodes a product judgement, not a physical law.** When a configuration does
not fit, :func:`repair` takes exactly ONE step down an ordered list of degradations. The order is
the opinion this module is willing to defend:

  1. **Context first.** Cutting the window from 32k to 16k costs the user something they will only
     notice on long inputs. It is reversible, obvious, and cheap.
  2. **KV precision second** — but only down to ``q8_0``, and K before V. A q8_0 KV cache is a
     well-tolerated approximation; it buys ~47% of the cache back for a quality cost most users
     cannot detect on code.
  3. **Context again, below the comfort floor.** Between 2048 and 512 tokens the endpoint is
     progressively less useful for a coding agent, so this rung sits below the KV-precision rungs:
     we would rather have a slightly fuzzier cache at 4k than a pristine one at 512.
  4. **GPU layers fourth.** Moving layers to the CPU is the first change that costs an order of
     magnitude of throughput rather than a fraction of quality. It is genuinely worse than
     everything above it, and it is *skipped entirely unless VRAM is the binding constraint*: a
     layer moved off the GPU frees VRAM and nothing else, so against a RAM or disk shortfall it
     makes the situation worse rather than better.
  5. **Mode last.** Falling to mmap streaming is the "it runs, technically" rung.

And one thing :func:`repair` deliberately does NOT do: **switch to a worse weight quantization**.
That changes which file is on disk, may require a download, and trades away model quality in a way
the user should be asked about. It is the caller's decision, and the caller has the catalog.

Honest limitation: everything here is a verdict about an *estimate*. The estimator over-states on
purpose (see :mod:`forgeloop.fleet.memory`), and the margins shrink capacity on purpose, so the
combined effect is a planner that will occasionally refuse a configuration that would have run. That
asymmetry is chosen: a rejected-but-viable config costs the user some context, an accepted-but-fatal
one costs them the whole run. Only the benchmark stage turns any of this into a measurement.

Pure stdlib; no I/O, no detection, no randomness.
"""
from __future__ import annotations

from dataclasses import replace
from typing import List, Optional, Tuple

from forgeloop.fleet import memory
from forgeloop.fleet.memory import (
    CONTEXT_GRANULARITY,
    KV_TYPE_BITS,
    MIN_CONTEXT,
    QUANT_BITS_PER_WEIGHT,
)
from forgeloop.fleet.types import (
    ExecutionMode,
    Feasibility,
    FleetError,
    HardwareProfile,
    InferenceConfig,
    MemoryEstimate,
    ModelProfile,
    RuntimeProfile,
)
from forgeloop.fleet.util import GIB, MIB, fmt_bytes

# =============================================================================================
# Margin policy — named constants, each with the reason it exists
# =============================================================================================

#: Floor on the VRAM margin. Even a tiny card must keep this much unallocated: llama.cpp's graph
#: reservation peaks above its steady state, the CUDA allocator fragments across the load, and a
#: driver-side allocation can appear between detection and launch.
VRAM_MARGIN_MIN_BYTES: int = 512 * MIB

#: Proportional VRAM margin. Fragmentation and the allocator's slack scale with how much of the
#: device is in play, so a 24 GB card needs more absolute headroom than an 8 GB one.
#: Effective margin is ``max(VRAM_MARGIN_MIN_BYTES, VRAM_MARGIN_FRACTION * total_vram)``.
VRAM_MARGIN_FRACTION: float = 0.08

#: Floor on the RAM margin. The OS, the page cache and whatever else the user is running need this
#: much regardless of machine size; swapping a model's working set is indistinguishable from a hang.
RAM_MARGIN_MIN_BYTES: int = 2 * GIB

#: Proportional RAM margin: ``max(RAM_MARGIN_MIN_BYTES, RAM_MARGIN_FRACTION * total_ram)``.
RAM_MARGIN_FRACTION: float = 0.10

#: Extra VRAM held back on Windows. Under WDDM the OS owns VRAM residency: the desktop compositor
#: keeps surfaces per monitor, the driver reserves its own paging structures, and any browser or
#: Electron window holds GPU memory continuously. A headless Linux box with the identical card has
#: none of that, so the same GPU genuinely offers less usable VRAM here.
WINDOWS_VRAM_EXTRA_MARGIN_BYTES: int = 512 * MIB

#: Extra RAM held back on Windows, for the same reason one step up the stack: a desktop session
#: (compositor, shell, indexer, antivirus) has a materially larger resident baseline than a headless
#: Linux server, and the numbers the OS reports as "available" include memory it will fight for.
WINDOWS_RAM_EXTRA_MARGIN_BYTES: int = 1 * GIB

#: Free space never spent on a model. A volume driven to zero free bytes takes the OS down with it,
#: and on the system drive that is not recoverable from a chat prompt.
DISK_MARGIN_BYTES: int = 1 * GIB

#: The context :func:`classify_mode` sizes its trial KV cache at. Mode selection needs *some*
#: window to be concrete about, and 4096 is the smallest one a coding agent is useful at. A model
#: whose native window is smaller is sized at its native window instead. This is a sizing
#: assumption, not a recommendation — the planner picks the real context later.
CLASSIFY_CONTEXT: int = 4096

# =============================================================================================
# Recovery-ladder policy
# =============================================================================================

#: The context below which we stop trading window for fit and start trading KV precision instead.
#: A coding agent below ~2k tokens cannot hold a file plus a diff plus an instruction, so context
#: above this floor is cheap to give up and context below it is expensive.
REPAIR_CONTEXT_FLOOR: int = 2048

#: The KV cache type :func:`repair` degrades to. ``q8_0`` only — it is the one cache quantization
#: that is broadly considered quality-neutral, and going further (q4_0 KV) is a decision that
#: belongs to a user who asked for it, not to an automatic repair.
REPAIR_KV_TYPE: str = "q8_0"

#: Fraction of the model's layers pulled off the GPU per "drop layers" step. A quarter at a time
#: converges in a few rungs without overshooting into a needlessly slow split.
GPU_LAYER_DROP_FRACTION: float = 0.25

#: Cache types that count as "full precision" for the purpose of the repair ladder — anything in
#: this set can still be degraded to :data:`REPAIR_KV_TYPE`.
_FULL_PRECISION_KV = {"f32", "f16", "bf16"}


def _kv_name(value: str) -> str:
    """Canonical lowercase cache-type name (``"-Q8_0"`` -> ``"q8_0"``).

    One spelling rule for every comparison in this module, because these names arrive from YAML,
    from command lines and from other modules, and a check that failed on capitalization would
    reject a configuration that launches fine."""
    return str(value).strip().lstrip("-").lower()

#: The memory pools :func:`binding_pool` can name. Deliberately only the pools a repair step can
#: move bytes between — a runtime or quantization failure is not a "pool" and no rung of the ladder
#: addresses it, so it is reported as ``None`` and the caller stops.
POOL_VRAM = "vram"
POOL_RAM = "ram"
POOL_UNIFIED = "unified"
POOL_DISK = "disk"


# =============================================================================================
# Capacity — what is actually usable, after the margin
# =============================================================================================
def _is_windows(hardware: HardwareProfile) -> bool:
    """True when the profile describes a Windows machine (``os_name`` is free-form)."""
    return str(hardware.os_name or "").strip().lower().startswith("win")


def vram_margin_bytes(hardware: HardwareProfile) -> int:
    """VRAM held back from the planner: ``max(512 MiB, 8% of total)``, plus the Windows allowance.

    Computed from TOTAL VRAM rather than free VRAM, because the margin protects against things
    proportional to the device (allocator fragmentation, driver structures), not against whatever
    happens to be running right now — that is already reflected in ``vram_available_bytes``."""
    total = int(hardware.total_vram_bytes)
    if total <= 0:
        return 0
    margin = max(VRAM_MARGIN_MIN_BYTES, int(total * VRAM_MARGIN_FRACTION))
    if _is_windows(hardware):
        margin += WINDOWS_VRAM_EXTRA_MARGIN_BYTES
    return margin


def ram_margin_bytes(hardware: HardwareProfile) -> int:
    """RAM held back: ``max(2 GiB, 10% of total)``, plus the Windows desktop allowance."""
    total = int(hardware.memory.total_bytes)
    if total <= 0:
        return 0
    margin = max(RAM_MARGIN_MIN_BYTES, int(total * RAM_MARGIN_FRACTION))
    if _is_windows(hardware):
        margin += WINDOWS_RAM_EXTRA_MARGIN_BYTES
    return margin


def usable_vram_bytes(hardware: HardwareProfile) -> int:
    """VRAM the planner may spend: the free snapshot (or total when unknown), minus the margin.

    Prefers ``vram_available_bytes`` when the detector filled it in, because another process's
    allocation is a fact and total VRAM is only an upper bound. Falls back to the total when
    availability was not detected — a locked-down box that reports capacity but not usage should
    still get a plan, just one held to the same margin."""
    total = int(hardware.total_vram_bytes)
    if total <= 0:
        return 0
    available = int(hardware.available_vram_bytes)
    base = min(available, total) if available > 0 else total
    return max(0, base - vram_margin_bytes(hardware))


def usable_ram_bytes(hardware: HardwareProfile) -> int:
    """System RAM the planner may spend: the free snapshot (or total when unknown), minus margin."""
    total = int(hardware.memory.total_bytes)
    if total <= 0:
        return 0
    available = int(hardware.memory.available_bytes)
    base = min(available, total) if available > 0 else total
    return max(0, base - ram_margin_bytes(hardware))


def allocatable_ram_bytes(hardware: HardwareProfile) -> int:
    """RAM an allocation can PHYSICALLY get: the free snapshot minus a thin OS reserve.

    The distinction between this and :func:`usable_ram_bytes` is the difference between two
    questions that this package had been answering with one number, and conflating them was a real
    bug with a measured consequence.

    :func:`usable_ram_bytes` is a RECOMMENDATION budget. Its margin — ``max(2 GiB, 10% of total)``
    plus a Windows allowance — is deliberately generous, because a plan that leaves a machine with
    no free memory is a bad plan even when it runs. Computing that margin from the machine's TOTAL
    while subtracting it from the AVAILABLE snapshot is intentional in that role: it says "leave
    roughly a tenth of this computer free", not "leave a tenth of what is free free".

    This function answers the other question — *is it possible at all*. It is the same shape as
    :func:`forgeloop.fleet.residency.allocatable_bytes`, which owns that question for the mmap
    decision and holds it to a much thinner reserve for exactly this reason; the thin reserve
    itself is imported from there rather than restated, so the two cannot drift apart.

    **The double-count this corrects, precisely.** ``usable_ram_bytes`` computes its margin from
    TOTAL RAM and subtracts it from the AVAILABLE snapshot. When those two are the same number —
    an idle machine, or one that reports no usage at all — that is exactly right and this function
    returns the identical figure. When they differ, the difference is memory *other processes are
    already holding*, and holding it back a second time charges the same bytes twice. The margin
    exists so the machine keeps some memory free; memory that is already somebody else's is
    already free of us, and so it counts toward the same goal.

    So the margin is reduced by what is already withheld, floored at
    :func:`forgeloop.fleet.residency.reserve_bytes` — the thin OS working-set reserve, whose value
    lives in :mod:`forgeloop.fleet.residency` and is not duplicated here. The result is never
    tighter than :func:`usable_ram_bytes` and never looser than the free snapshot minus that
    reserve.

    **The measured consequence.** On the development machine — 31.8 GB of RAM with 16.0 GB free,
    so 15.8 GB already held by other processes — the recommendation budget is 11.8 GB and this
    figure is 15.2 GB. A Qwen3-30B-A3B under expert offload needs ~14.8 GB of host RAM. It runs; it
    has been measured running. But ``check`` gated it on the recommendation budget and reported
    *"ForgeLoop cannot run this model on this machine"* — a possibility claim made on a
    preference's authority, and the single reason the planner reached for a smaller quantization of
    a model whose Q4_K_M fits. ``check`` therefore REFUSES on this ceiling and reports tightness
    against the other."""
    from forgeloop.fleet import residency as _residency

    total = int(hardware.memory.total_bytes)
    if total <= 0:
        return 0
    available = int(hardware.memory.available_bytes)
    base = min(available, total) if available > 0 else total
    try:
        floor = int(_residency.reserve_bytes(hardware))
    except FleetError:  # pragma: no cover - reserve_bytes does not raise today
        floor = 0
    already_withheld = max(0, total - base)
    margin = max(floor, ram_margin_bytes(hardware) - already_withheld)
    return max(0, base - margin)


def usable_disk_bytes(hardware: HardwareProfile) -> int:
    """Free bytes on the roomiest detected volume, minus :data:`DISK_MARGIN_BYTES`."""
    storage = hardware.primary_storage
    if storage is None:
        return 0
    return max(0, int(storage.free_bytes) - DISK_MARGIN_BYTES)


def _storage_path(hardware: HardwareProfile) -> str:
    storage = hardware.primary_storage
    return str(storage.path) if storage is not None and storage.path else "disk"


def _is_unified(hardware: HardwareProfile) -> bool:
    """True when the primary GPU draws from system RAM (Apple Silicon, iGPUs).

    On such a machine VRAM and RAM are not independent pools and must not be checked as if they
    were: a plan that fits "12 GB of VRAM and 10 GB of RAM" on a 16 GB M-series Mac fits neither."""
    gpu = hardware.primary_gpu
    return bool(gpu is not None and gpu.unified_memory)


# =============================================================================================
# The hard rules
# =============================================================================================
def _shortfall_reason(what: str, need: int, usable: int) -> str:
    """The one sentence a non-technical user reads when something does not fit.

    Shape: ``"needs 9.1 GB VRAM, 7.4 GB usable — short by 1.7 GB"``. Three numbers, in the order a
    person asks for them (what it wants, what there is, the gap), with the gap spelled out so
    nobody has to subtract. No jargon, no flag names, no advice — the advice is
    :func:`repair`'s job and the CLI prints it separately."""
    return (
        f"needs {fmt_bytes(need)} {what}, {fmt_bytes(usable)} usable "
        f"— short by {fmt_bytes(need - usable)}"
    )


def _quant_problem(model: ModelProfile, config: InferenceConfig) -> Optional[str]:
    """A configuration/quantization incompatibility that would make the launch fail, or ``None``.

    Three real rules, in the order a launch hits them:

    1. The cache types must be types llama.cpp accepts for ``--cache-type-k/-v``
       (:data:`~forgeloop.fleet.memory.KV_TYPE_BITS`). A k-quant name like ``q4_K_M`` is a *weights*
       recipe and is rejected outright by the server — a mistake that is easy to make because the
       two namespaces look identical.
    2. A quantized **V** cache requires flash attention. This is llama.cpp's own constraint (the
       non-FA path indexes the V cache directly and cannot do so through a block-quantized layout),
       and it is the single most common "why won't ``-ctv q8_0`` work" question there is.
    3. The model's weight quantization must be a format we recognise. This one is a soft signal —
       an unknown name usually means new metadata rather than a real incompatibility — so it is
       reported only when there is no measured file size to fall back on, i.e. only when the unknown
       name would also have made the size estimate impossible.

    This is a COMPATIBILITY table, not a quality claim: nothing here says a format is a good idea,
    only that the runtime will or will not accept it."""
    ctk = _kv_name(config.cache_type_k)
    ctv = _kv_name(config.cache_type_v)
    known = ", ".join(sorted(KV_TYPE_BITS))
    if ctk not in KV_TYPE_BITS:
        return f"{config.cache_type_k!r} is not a KV cache type llama.cpp accepts (it accepts: {known})"
    if ctv not in KV_TYPE_BITS:
        return f"{config.cache_type_v!r} is not a KV cache type llama.cpp accepts (it accepts: {known})"
    if ctv not in _FULL_PRECISION_KV and not config.flash_attn:
        return (
            f"a quantized V cache ({config.cache_type_v}) needs flash attention turned on — "
            "llama.cpp cannot read a block-quantized V cache without it"
        )
    quant = _kv_name(model.quant or "")
    if quant and quant not in QUANT_BITS_PER_WEIGHT and int(model.weights_bytes) <= 0:
        return (
            f"{model.quant!r} is not a quantization this build of ForgeLoop knows how to size, "
            "and the file size is unknown"
        )
    return None


def _runtime_problem(
    config: InferenceConfig,
    hardware: HardwareProfile,
    estimate: MemoryEstimate,
    runtime: Optional[RuntimeProfile],
) -> Optional[str]:
    """A runtime/backend incompatibility, or ``None``. No runtime profile means no verdict.

    Detection here is deliberately timid: :class:`RuntimeProfile` documents that an empty
    ``backends``/``features`` set means "we could not tell", so an empty set never fails a check.
    Blocking a configuration because a ``--help`` scrape came back unparseable would be worse than
    letting the launch report the real error."""
    if runtime is None:
        return None
    if not runtime.available:
        name = runtime.name or "the inference runtime"
        return f"{name} is not available on this machine"
    needs_gpu = int(estimate.vram_bytes) > 0
    if needs_gpu and runtime.backends:
        gpu = hardware.primary_gpu
        backend = str(gpu.backend).strip().lower() if gpu is not None else ""
        have = {str(b).strip().lower() for b in runtime.backends}
        # A banner naming NO accelerator is uninformative — the same class as the empty set this
        # function already refuses to judge on, and NOT evidence the build lacks a GPU backend.
        # Current llama.cpp releases print no backend token at all, so `parse_backends` returns
        # ["cpu"]: non-empty, truthy, and it used to fail this check. Observed on b10588 with a
        # working CUDA install — the binary enumerated `CUDA0: NVIDIA GeForce RTX 2060` while this
        # check refused the plan saying the build "has no cuda backend (it has: cpu)". Refusing a
        # configuration that runs is the mirror of the bug this module exists to prevent, and it is
        # the worse half: an over-estimate is caught by the launch, an over-refusal is never caught
        # at all because nothing is ever launched. So only a banner that positively names a
        # DIFFERENT accelerator (a vulkan build asked to drive cuda) is a denial.
        #
        # The accelerator vocabulary is borrowed from the llama.cpp adapter rather than restated:
        # its `supports()` makes exactly this distinction, and two copies of that set would drift
        # the day a backend is added. Imported inside the function to keep this module free of a
        # module-level dependency on any one runtime.
        from forgeloop.fleet.runtimes.llamacpp import GPU_BACKEND_TOKENS

        names_an_accelerator = any(token in have for token in GPU_BACKEND_TOKENS)
        if backend and names_an_accelerator and backend not in have:
            listed = ", ".join(str(b) for b in runtime.backends)
            return (
                f"this {runtime.name or 'runtime'} build has no {backend} backend "
                f"(it has: {listed}), so it cannot use the {gpu.name or 'GPU'}"
            )
    if runtime.features:
        if config.flash_attn and not runtime.supports("flash_attn"):
            return f"this {runtime.name or 'runtime'} build does not support flash attention"
        quantized_kv = (
            _kv_name(config.cache_type_k) not in _FULL_PRECISION_KV
            or _kv_name(config.cache_type_v) not in _FULL_PRECISION_KV
        )
        if quantized_kv and not runtime.supports("kv_quant"):
            return f"this {runtime.name or 'runtime'} build cannot quantize the KV cache"
    return None


def check(
    model: ModelProfile,
    config: InferenceConfig,
    hardware: HardwareProfile,
    estimate: MemoryEstimate,
    *,
    runtime: Optional[RuntimeProfile] = None,
) -> Feasibility:
    """Does this configuration physically fit on this machine? Human-first ``reason`` either way.

    Applies the hard rules in the order a launch would hit them: VRAM over budget, RAM over budget,
    unified memory over budget (Apple Silicon and iGPUs, where the two are one pool), disk over free
    space, runtime/backend unsupported, quantization unsupported for the configuration. The first
    rule that fails wins and is the only one reported — a user who is 12 GB short on VRAM does not
    need to also hear about a KV cache type.

    ``margin_bytes`` is signed headroom: when feasible it is the *tightest* pool's spare capacity
    (the one that will fail first if anything else on the machine grows), and when infeasible it is
    the negative of the shortfall, so a caller can say "3.2 GB short" without re-parsing the string.

    Capacity always means *usable* capacity — raw totals minus the margin policy at the top of this
    module. The margin is never spent: an estimate that lands just under raw VRAM is infeasible.

    ``runtime`` is optional; without a :class:`RuntimeProfile` the runtime/backend rules are skipped
    rather than guessed."""
    mode = config.mode if isinstance(config.mode, ExecutionMode) else ExecutionMode(config.mode)
    need_vram = int(estimate.vram_bytes)
    need_ram = int(estimate.ram_bytes)
    need_disk = int(estimate.disk_bytes)
    usable_vram = usable_vram_bytes(hardware)
    usable_ram = usable_ram_bytes(hardware)
    usable_disk = usable_disk_bytes(hardware)
    unified = _is_unified(hardware)

    # -- VRAM ----------------------------------------------------------------------------------
    if need_vram > 0 and not hardware.gpus:
        return Feasibility(
            feasible=False,
            reason=(
                f"this configuration puts {fmt_bytes(need_vram)} on a GPU, "
                "but no GPU was detected on this machine"
            ),
            margin_bytes=-need_vram,
        )
    if need_vram > usable_vram:
        return Feasibility(
            feasible=False,
            reason=_shortfall_reason("VRAM", need_vram, usable_vram),
            margin_bytes=usable_vram - need_vram,
        )

    # -- RAM -----------------------------------------------------------------------------------
    # Refused against the PHYSICAL ceiling, reported against the recommendation budget. See
    # `allocatable_ram_bytes`: "this machine cannot run it" and "this would leave the machine with
    # little to spare" are different claims and only the first belongs in a refusal.
    allocatable_ram = allocatable_ram_bytes(hardware)
    if need_ram > allocatable_ram:
        return Feasibility(
            feasible=False,
            reason=_shortfall_reason("RAM", need_ram, allocatable_ram),
            margin_bytes=allocatable_ram - need_ram,
        )

    # -- unified memory: VRAM and RAM are the same physical pool --------------------------------
    if unified and (need_vram + need_ram) > allocatable_ram:
        need_total = need_vram + need_ram
        return Feasibility(
            feasible=False,
            reason=(
                _shortfall_reason("unified memory", need_total, allocatable_ram)
                + " (this machine shares one pool between the GPU and the CPU)"
            ),
            margin_bytes=allocatable_ram - need_total,
        )

    # -- disk ----------------------------------------------------------------------------------
    if need_disk > usable_disk:
        return Feasibility(
            feasible=False,
            reason=(
                f"needs {fmt_bytes(need_disk)} of the model streamed from {_storage_path(hardware)}, "
                f"{fmt_bytes(usable_disk)} free — short by {fmt_bytes(need_disk - usable_disk)}"
            ),
            margin_bytes=usable_disk - need_disk,
        )

    # -- runtime / backend ----------------------------------------------------------------------
    problem = _runtime_problem(config, hardware, estimate, runtime)
    if problem is not None:
        return Feasibility(feasible=False, reason=problem, margin_bytes=0)

    # -- quantization support -------------------------------------------------------------------
    problem = _quant_problem(model, config)
    if problem is not None:
        return Feasibility(feasible=False, reason=problem, margin_bytes=0)

    # -- it fits --------------------------------------------------------------------------------
    # Headroom is reported against the ceilings that were actually gated on, so a feasible verdict
    # can never carry a negative margin — `_closest_first` and the ranker both read the sign.
    headrooms: List[Tuple[str, int]] = []
    if need_vram > 0 or hardware.gpus:
        headrooms.append(("VRAM", usable_vram - need_vram))
    headrooms.append(("RAM", allocatable_ram - need_ram))
    if unified:
        headrooms.append(("unified memory", allocatable_ram - need_vram - need_ram))
    tightest = min(headrooms, key=lambda item: item[1])
    spare = ", ".join(f"{fmt_bytes(v)} {label}" for label, v in headrooms)
    # Between the two ceilings: it runs, but it spends memory the recommendation budget would have
    # kept back. Saying so is the whole value of keeping two numbers.
    tight = " (tight — this leaves the machine little spare system memory)" if (
        need_ram > usable_ram or (unified and need_vram + need_ram > usable_ram)
    ) else ""
    return Feasibility(
        feasible=True,
        reason=f"fits in {mode.value} with {spare} to spare{tight}",
        margin_bytes=tightest[1],
    )


# =============================================================================================
# Mode selection
# =============================================================================================
def classify_mode(
    model: ModelProfile,
    quant_file_size: int,
    hardware: HardwareProfile,
) -> ExecutionMode:
    """The natural execution mode for this model on this machine.

    A cheap, deterministic first pass: it sizes the model at a nominal context
    (:data:`CLASSIFY_CONTEXT`, or the model's native window if that is smaller) and walks the modes
    from fastest to most desperate, returning the first that fits *usable* capacity:

    ``FULL_GPU`` -> ``HYBRID`` -> ``CPU_RAM`` -> ``MOE_STREAM`` -> ``EXTREME_SSD``.

    ``HYBRID`` requires two things at once — the GPU must hold the fixed costs plus at least one
    layer, and the host must be able to hold everything left over. A machine that can offload three
    layers but cannot hold the other twenty-nine in RAM is not a hybrid candidate, it is a streaming
    candidate.

    ``MOE_STREAM`` is offered only to mixture-of-experts models and only ahead of ``EXTREME_SSD``: a
    MoE that fits in RAM should simply run in RAM, but one that does not can still be viable by
    keeping the shared trunk plus the routed experts resident, which is what its ``params_active``
    describes.

    ``EXTREME_SSD`` is the floor — this function always returns *something*, because "nothing works"
    is a judgement for :func:`check` (which can say how far short the machine falls) and for the
    user's ``allow_extreme`` preference, not for mode selection.

    ``quant_file_size`` is the real size of the file that would be launched; pass 0 when it is not
    known yet and the size is derived from the model's parameters and quantization instead."""
    weights = memory.weights_bytes(model, file_size=quant_file_size or None)
    native = int(model.context_native)
    context = min(CLASSIFY_CONTEXT, native) if native > 0 else CLASSIFY_CONTEXT
    context = max(MIN_CONTEXT, context)
    try:
        kv = memory.kv_cache_bytes(model, context)
    except FleetError:
        # A model whose attention metadata we could not read. Sizing it as weights-only is wrong in
        # the optimistic direction, so it is done ONLY here, where the answer is a coarse mode label
        # that check() will re-examine against a real estimate before anything launches.
        kv = 0
    compute = memory.compute_buffer_bytes(model, 512, 512, context, False)
    gpu = hardware.primary_gpu
    backend = gpu.backend if gpu is not None else "cpu"

    usable_vram = usable_vram_bytes(hardware)
    usable_ram = usable_ram_bytes(hardware)
    gpu_fixed = compute + memory.runtime_overhead_bytes(backend)
    host_fixed = compute + memory.CPU_RUNTIME_BYTES + memory.HOST_PROCESS_BYTES

    if usable_vram > 0:
        if weights + kv + gpu_fixed <= usable_vram:
            return ExecutionMode.FULL_GPU
        layers = max(1, int(model.n_layers))
        per_layer = (weights + kv) // layers
        if per_layer > 0 and usable_vram >= gpu_fixed + per_layer:
            offloadable = (usable_vram - gpu_fixed) // per_layer
            remainder = max(0, (weights + kv) - offloadable * per_layer)
            if remainder + host_fixed <= usable_ram:
                return ExecutionMode.HYBRID

    if weights + kv + host_fixed <= usable_ram:
        return ExecutionMode.CPU_RAM
    if model.is_moe and int(model.params_active) > 0 and int(model.params_total) > 0:
        active = weights * int(model.params_active) // int(model.params_total)
        if active + kv + host_fixed <= usable_ram:
            return ExecutionMode.MOE_STREAM
    return ExecutionMode.EXTREME_SSD


# =============================================================================================
# The recovery ladder
# =============================================================================================
def _mode_for(gpu_layers: int, layers_total: int, current: ExecutionMode) -> ExecutionMode:
    """Keep ``mode`` consistent with ``gpu_layers`` after a repair step.

    ``EXTREME_SSD``/``MOE_STREAM`` are sticky — they describe how the *weights are backed*, not how
    many layers are offloaded, so a repair that changes the layer count must not silently promote a
    streaming plan back to a resident one."""
    if current in (ExecutionMode.EXTREME_SSD, ExecutionMode.MOE_STREAM):
        return current
    if gpu_layers <= 0:
        return ExecutionMode.CPU_RAM
    if layers_total > 0 and gpu_layers >= layers_total:
        return ExecutionMode.FULL_GPU
    return ExecutionMode.HYBRID


def _halve_context(context: int, floor: int) -> Optional[int]:
    """Halve ``context``, snapped down to a 256 multiple and never below ``floor``.

    Returns ``None`` when already at or below the floor, which is how the ladder knows this rung is
    exhausted and it should move to the next one."""
    current = int(context)
    if current <= floor:
        return None
    halved = current // 2
    halved -= halved % CONTEXT_GRANULARITY
    return max(floor, halved) if halved < current else None


def binding_pool(
    model: ModelProfile,
    config: InferenceConfig,
    hardware: HardwareProfile,
) -> Optional[str]:
    """Which pool this configuration overruns — ``"vram"``, ``"ram"``, ``"unified"``, ``"disk"``, or
    ``None`` when the memory model says it fits.

    Recomputed from :func:`forgeloop.fleet.memory.estimate` rather than parsed out of a
    :class:`Feasibility` reason string. The reason is user-facing prose and must stay free to be
    rewritten; a repair loop that depended on its wording would break the first time somebody
    improved it. When more than one pool is over, the largest overrun wins — that is the one any
    single repair step has to move."""
    est = memory.estimate(model, config, hardware)
    # The SAME ceilings `check` refuses on, or this function names a different pool than the
    # refusal did. It used to use the recommendation budget for RAM while `check` refused on VRAM,
    # so a card that was 63 MB short was reported to the user as "63.1 MB over this machine's
    # system memory" — with the advice to close other applications, which would not have helped.
    allocatable_ram = allocatable_ram_bytes(hardware)
    overruns = {
        POOL_VRAM: int(est.vram_bytes) - usable_vram_bytes(hardware),
        POOL_RAM: int(est.ram_bytes) - allocatable_ram,
        POOL_DISK: int(est.disk_bytes) - usable_disk_bytes(hardware),
    }
    if _is_unified(hardware):
        overruns[POOL_UNIFIED] = (
            int(est.vram_bytes) + int(est.ram_bytes) - allocatable_ram
        )
    pool, worst = max(overruns.items(), key=lambda item: item[1])
    return pool if worst > 0 else None


def repair(
    config: InferenceConfig,
    feasibility: Feasibility,
    model: ModelProfile,
    hardware: HardwareProfile,
) -> Optional[InferenceConfig]:
    """ONE step down the recovery ladder, or ``None`` when nothing is left to try.

    Deterministic and ordered. The order is a product judgement and is documented at the top of this
    module; restated here as the code reads it:

      0. **Fix an internally-invalid config first.** A quantized V cache without flash attention
         cannot launch at all, and turning flash attention on costs nothing — so that is a repair,
         not a degradation, and it happens before anything is given up.
      1. **Context, down to** :data:`REPAIR_CONTEXT_FLOOR` — halved each step, snapped to 256.
      2. **K cache to** :data:`REPAIR_KV_TYPE` (``q8_0``): ~47% of the K side back.
      3. **V cache to q8_0**, which also turns flash attention on because llama.cpp requires it.
      4. **Context again**, now below the comfort floor, down to :data:`MIN_CONTEXT`.
      5. **Drop GPU layers** by :data:`GPU_LAYER_DROP_FRACTION` of the model. The first rung that
         costs an order of magnitude of speed rather than a slice of quality — and *skipped unless
         VRAM is the binding pool*. Moving a layer off the GPU frees VRAM and nothing else: it adds
         those bytes to the host side, so when RAM (or, in a streaming mode, disk) is what is short
         this rung strictly makes the situation worse.
      6. **Switch mode** to ``EXTREME_SSD`` (mmap streaming) — "it runs, technically".

    What this never does: change the weight quantization. That swaps the file on disk, may require a
    download, and trades away model quality — the caller owns the catalog and owns that call.

    Returns a NEW :class:`InferenceConfig` (the input is never mutated) or ``None`` when the ladder
    is exhausted. ``None`` is also returned when ``feasibility`` says the config already fits
    (nothing to repair) and when the failure is one the ladder cannot address — a missing backend or
    an unsupported quantization does not get better at a shorter context."""
    if feasibility.feasible:
        return None

    layers_total = int(config.layers_total) or int(model.n_layers)
    mode = config.mode if isinstance(config.mode, ExecutionMode) else ExecutionMode(config.mode)
    ctv = _kv_name(config.cache_type_v)
    ctk = _kv_name(config.cache_type_k)

    # 0. An unlaunchable config, repaired rather than degraded.
    if ctv not in _FULL_PRECISION_KV and ctv in KV_TYPE_BITS and not config.flash_attn:
        return replace(config, flash_attn=True)

    try:
        pool = binding_pool(model, config, hardware)
    except FleetError:
        # The model cannot be sized at all (missing metadata) or the config names a cache type the
        # estimator does not recognise. No rung of the ladder fixes either.
        return None
    if pool is None:
        # Nothing overruns a memory pool, so the failure was a runtime/backend/quant rule. Shrinking
        # the context does not install a CUDA backend.
        return None

    # 1. Context, above the comfort floor.
    shrunk = _halve_context(config.context, REPAIR_CONTEXT_FLOOR)
    if shrunk is not None:
        return replace(config, context=shrunk)

    # 2. K cache precision.
    if ctk in _FULL_PRECISION_KV:
        return replace(config, cache_type_k=REPAIR_KV_TYPE)

    # 3. V cache precision (flash attention is a hard requirement for it).
    if ctv in _FULL_PRECISION_KV:
        return replace(config, cache_type_v=REPAIR_KV_TYPE, flash_attn=True)

    # 4. Context, below the comfort floor.
    shrunk = _halve_context(config.context, MIN_CONTEXT)
    if shrunk is not None:
        return replace(config, context=shrunk)

    # 5. Layers off the GPU — only when VRAM is what is short.
    if config.gpu_layers > 0 and pool == POOL_VRAM:
        step = max(1, int(layers_total * GPU_LAYER_DROP_FRACTION))
        dropped = max(0, int(config.gpu_layers) - step)
        return replace(config, gpu_layers=dropped, mode=_mode_for(dropped, layers_total, mode))

    # 6. Mode of last resort.
    if mode != ExecutionMode.EXTREME_SSD:
        return replace(config, mode=ExecutionMode.EXTREME_SSD)

    return None


def repair_fn(
    config: InferenceConfig,
    model: Optional[ModelProfile] = None,
    hardware: Optional[HardwareProfile] = None,
) -> Optional[InferenceConfig]:
    """:func:`repair` in the ``(config, model, hardware)`` shape a failure-recovery loop can call.

    :func:`repair` takes a :class:`Feasibility` because it must never "repair" a configuration that
    already fits. A caller reacting to a *real* failure — an OOM from a launch that actually
    happened — has no verdict object in hand and should not have to build one, so this adapter runs
    the estimate/check pair itself.

    Returns ``None``, rather than guessing, in the three cases where this module has nothing
    principled to offer: the model cannot be sized, the ladder is exhausted, or the memory model
    says the configuration fits (in which case the launch failed for a reason the estimate cannot
    see, and a memory-driven shrink would be superstition — the caller's own recovery ladder is the
    right tool). Never raises."""
    if model is None or hardware is None:
        return None
    try:
        verdict = check(model, config, hardware, memory.estimate(model, config, hardware))
        if verdict.feasible:
            return None
        return repair(config, verdict, model, hardware)
    except FleetError:
        return None


__all__ = [
    "VRAM_MARGIN_MIN_BYTES",
    "VRAM_MARGIN_FRACTION",
    "RAM_MARGIN_MIN_BYTES",
    "RAM_MARGIN_FRACTION",
    "WINDOWS_VRAM_EXTRA_MARGIN_BYTES",
    "WINDOWS_RAM_EXTRA_MARGIN_BYTES",
    "DISK_MARGIN_BYTES",
    "CLASSIFY_CONTEXT",
    "REPAIR_CONTEXT_FLOOR",
    "REPAIR_KV_TYPE",
    "GPU_LAYER_DROP_FRACTION",
    "POOL_VRAM",
    "POOL_RAM",
    "POOL_UNIFIED",
    "POOL_DISK",
    "binding_pool",
    "check",
    "classify_mode",
    "ram_margin_bytes",
    "repair",
    "repair_fn",
    "usable_disk_bytes",
    "allocatable_ram_bytes",
    "usable_ram_bytes",
    "usable_vram_bytes",
    "vram_margin_bytes",
]
