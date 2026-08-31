"""Fleet RAM-ceiling rule — the mmap decision, and why it has to distinguish three states.

Everything else in :mod:`forgeloop.fleet` asks *does this fit*. This module asks a narrower and
more embarrassing question: **given that it fits, will the operating system quietly ruin it?** The
answer turns on one flag, ``--no-mmap``, and on this machine that flag is worth an order of
magnitude.

**The measurement this module exists for.** Qwen3-Coder-30B-A3B-Instruct Q4_K_M is a 17.28 GiB file.
This box (RTX 2060, 6 GB VRAM; 31.8 GiB RAM of which ~16.3 GiB was actually available; NVMe) ran it
under llama.cpp b10588 CUDA with ``--n-cpu-moe 42``, identical flags otherwise, both rates read from
``llama-server``'s own ``timings`` block:

  ==================  ==============  ===============
  flag                decode (tok/s)  prefill (tok/s)
  ==================  ==============  ===============
  mmap (the default)  1.68            11.2
  ``--no-mmap``       2.08            231.6
  ==================  ==============  ===============

Same model, same placement, same context, same build, back to back. **The effect is 1.24x on decode
and 20.7x on prefill** - the flag is worth an order of magnitude, and the order of magnitude is
almost entirely in the phase that reads many weights at once, which is where page-cache thrash
should hurt most. A user who only ever generates short answers to short prompts will barely notice;
an agent resending a large prompt every turn pays it on every turn.

*(An earlier revision of this docstring claimed 0.27 vs 2.78 tok/s and called mmap a "~10x decode
loss". That pair did not survive re-measurement and has been replaced by the table above. The
mechanism and the direction were right; the magnitude and the phase were not.)*

And the failure has no symptom: mmap does not refuse to map a file larger than free memory, it maps
it happily and then services every page fault from the NVMe, so the user sees a server that started
cleanly, answered correctly, and is inexplicably slower than the laptop next to it. There is no
error in the log, no warning from llama.cpp, and nothing in ForgeLoop's estimator that models it.
This module is that model.

**Why three states and not two.** The obvious rule — "if it is tight, pass ``--no-mmap``" — is
wrong, because on the same box ``--cpu-moe`` with ``--no-mmap`` **would not start at all**: llama.cpp
asks for the whole routed-expert set as one 17.7 GB host buffer and the allocator refuses it against
~16.3 GiB available. mmap had been hiding that too, by pretending the file was memory. (The plain
layer-fraction hybrid with ``--no-mmap`` fails identically.) So one number, the resident set, has to
be sorted into three buckets with three different actions:

  * :attr:`Residency.COMFORTABLE` — resident is well under what can be allocated. mmap is fine and
    is mildly *better*: pages are shared with the page cache and the model does not have to be
    copied at load, so a warm second start is nearly instant.
  * :attr:`Residency.TIGHT` — resident approaches what can be allocated. **Pass ``--no-mmap``.**
    The allocator then either succeeds honestly (and the pages are real, private and not evictable
    behind our back) or fails immediately with a message. Either outcome is better than a silent
    20x on prefill.
  * :attr:`Residency.OVER` — resident exceeds what can be allocated even without mmap. This
    configuration cannot run as specified. The caller must shrink something, and
    :meth:`ResidencyVerdict.advice` says what and by how much.

**The thresholds are POLICY, not measurement, and are named as such.** We have exactly ONE pair of
runs (above). Two points do not define a curve, and this module does not pretend otherwise: it
does not model the page cache, the readahead window, the NVMe queue depth, or the kernel's eviction
policy. What it has is a boundary — :data:`COMFORTABLE_FRACTION` — chosen deliberately far below
the only thrash we have observed, plus a reserve — :data:`OS_WORKING_SET_RESERVE_BYTES` and
:data:`WINDOWS_EXTRA_RESERVE_BYTES` — for the working room an OS needs and never reports as "in
use". Both are documented constants with a stated reason, both are asserted by the test suite, and
neither may be presented as an experimental result.

The **cost asymmetry** is what justifies erring toward ``--no-mmap``: choosing ``--no-mmap`` when
mmap would have been fine costs one slower load — seconds, once, at startup. Choosing mmap when it
thrashes costs a ~20x prefill penalty for the entire life of the server, undiagnosably. So the
comfortable band is drawn conservatively and the module is happy to be wrong in the cheap
direction.

**This is NOT the feasibility margin, and the difference is load-bearing.**
:mod:`forgeloop.fleet.feasibility` holds back ``max(2 GiB, 10% of total RAM)`` plus a Windows
allowance, which on this box leaves ~11.9 GiB usable out of 16.3 GiB available — and would
therefore have declared the ~15 GiB ``--n-cpu-moe 42`` configuration infeasible. That configuration
**demonstrably ran, at 2.08 tok/s**. Both modules are right, because they answer different
questions. Feasibility asks "should the planner *recommend* this?", and a fat margin there costs
the user a configuration they can still ask for explicitly. Residency asks "is this physically
impossible?", which is a much stronger claim, so it is measured against a deliberately THIN reserve:
declaring OVER is telling the user something cannot happen, and the one thing we know for certain is
that ~15 GiB resident against ~16.3 GiB available did happen. A reserve big enough to call that
impossible would be a lie about a run we watched.

**Available memory MOVES, and a plan-time decision is not enough.** This is the hard-won caveat.
The plan is computed when the machine is idle and 20 GiB is free; the launch happens ten minutes
later, after the user opened a browser and a build, with 14 GiB free. Nothing in the plan is stale
except the one input that decides mmap. So :meth:`ResidencyVerdict.recheck` exists and the launcher
is expected to call it against a *fresh* :class:`~forgeloop.fleet.types.HardwareProfile` immediately
before spawning the server — the verdict carries its resident-byte figure precisely so it can be
re-judged without redoing the estimate. :meth:`ResidencyVerdict.describe_change` renders the flip in
one sentence so the CLI can tell the user why the launch does not match the plan it printed.

**``--load-mode`` and the deprecation.** On the installed build (llama.cpp b10588) ``--mlock``,
``--mmap``/``--no-mmap`` and ``--direct-io`` are all marked *DEPRECATED in favor of ``--load-mode``*,
whose documented values are ``auto`` (mmap unless a device cannot), ``none``, ``mmap``, ``mlock``,
``mmap+mlock`` and ``dio``. :func:`load_mode_hint` maps this module's decision onto that flag — and
emits nothing at all unless the runtime probe actually reported the flag, because the fleet's rule
for capability detection is that an empty feature set means "we could not tell" and the planner must
avoid the flag rather than assume it. It will never suggest ``mlock`` or ``mmap+mlock``: pinning
pages on a machine where the model nearly fills RAM is the fastest way to make the whole desktop
unresponsive, Windows requires a privilege for it that a normal user process does not hold, and we
have measured neither.

**Honest limits.**

  * One machine, one model, one placement, one sample per configuration. The prefill penalty is
    real and reproducible here; the *threshold* at which thrash begins is not known, and
    :data:`COMFORTABLE_FRACTION` is a guess placed on the safe side of it. Note also that the
    decode penalty is small (1.24x), so a rule sold on "10x decode" would be overselling the flag
    to anyone whose workload is short prompts.
  * ``available_bytes`` is itself a snapshot from the OS, and on Windows it counts memory the system
    would have to fight for. That is one of the reasons for the reserve, and the whole reason for
    :meth:`ResidencyVerdict.recheck`.
  * Nothing here models the *benefit* of mmap beyond load time. A machine with a genuinely idle page
    cache and a model well under available memory gets a faster second start from mmap; that is the
    only upside claimed, and it is not quantified because we did not measure it.
  * ``dio`` (DirectIO) is untested by this repository and is never emitted.
  * The resident figure is only as good as the :class:`~forgeloop.fleet.types.MemoryEstimate` it
    comes from, which over-states on purpose (see :mod:`forgeloop.fleet.memory`). An over-stated
    resident set biases this module toward ``--no-mmap``, which is the cheap direction.

Pure stdlib. No I/O, no clock, no randomness, no detection: the same inputs always produce the same
verdict and the same sentence.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import Optional, Tuple

from forgeloop.fleet.types import (
    ExecutionMode,
    FleetError,
    HardwareProfile,
    InferenceConfig,
    MemoryEstimate,
    RuntimeProfile,
)
from forgeloop.fleet.util import GIB, MIB, fmt_bytes, fmt_tps, pct

# =================================================================================================
# The one measurement
#
# Recorded as data rather than prose so every sentence this module prints cites the SAME numbers,
# and so a future second observation is added here instead of being written into a string somewhere.
# =================================================================================================


@dataclass(frozen=True)
class ThrashObservation:
    """One measured mmap-versus-``--no-mmap`` pair, with everything needed to judge its relevance.

    This is a RECORD OF A MEASUREMENT, not a model. It carries the machine and the build because a
    tokens-per-second figure without them is folklore, and it carries both rates because the ratio
    is the only part that transfers at all: absolute throughput on a different box is a different
    number, but "mmap collapsed when the file exceeded available memory" is a mechanism.

    ``ratio`` is derived, never stored, so it cannot drift from the two rates it summarizes."""

    model: str
    quant: str
    placement: str
    file_bytes: int
    available_bytes: int
    mmap_tps: float
    no_mmap_tps: float
    machine: str
    runtime: str

    @property
    def ratio(self) -> float:
        """How many times faster ``--no-mmap`` was. Raises if the mmap rate is not positive."""
        if self.mmap_tps <= 0.0:
            raise FleetError("ThrashObservation.ratio: mmap_tps must be positive")
        return self.no_mmap_tps / self.mmap_tps

    def cite(self) -> str:
        """The short parenthetical a CLI sentence can carry: rates, model, placement.

        Deliberately includes the placement. The same model at a different placement has a different
        resident set and would not have thrashed, and a citation that hid that would be inviting the
        reader to over-generalize a single point."""
        return (
            f"{fmt_tps(self.mmap_tps, 2)} with mmap vs {fmt_tps(self.no_mmap_tps, 2)} with "
            f"--no-mmap, {self.model} {self.quant} {self.placement}"
        )

    def describe(self) -> str:
        """The full provenance sentence, for ``--explain`` output and for docs."""
        return (
            f"measured on {self.machine} under {self.runtime}: {self.model} {self.quant} "
            f"({fmt_bytes(self.file_bytes)} of weights, ~{fmt_bytes(self.available_bytes)} RAM "
            f"available) ran at {fmt_tps(self.mmap_tps, 2)} with mmap and "
            f"{fmt_tps(self.no_mmap_tps, 2)} with --no-mmap, {self.ratio:.0f}x faster, with no "
            f"error or warning in the mmap case"
        )


#: The observation the RAM-ceiling rule rests on. Real, from this development box, re-measured
#: during the Batch-15 adversarial review from ``llama-server``'s own ``timings`` block.
#:
#: **The DECODE effect is modest and the PREFILL effect is large**, and an earlier revision of this
#: constant had that badly wrong: it carried 0.27 tok/s mapped against 2.78 unmapped and called mmap
#: a "~10x decode loss". Re-measurement does not support that. On the placement ForgeLoop actually
#: plans (``--n-cpu-moe 42``, one binary, one file, back to back) mmap costs **1.24x on decode** —
#: 1.68 vs 2.08 tok/s — and **20.7x on prefill**, 11.2 vs 231.6 tok/s. The mechanism is the same one
#: the module was written for and the direction is the same; the magnitude lives almost entirely in
#: the phase that reads many weights at once, which is exactly where page-cache thrash should hurt
#: most. ``mmap_tps``/``no_mmap_tps`` are therefore the PREFILL pair — the one the rule is really
#: about — and the decode pair is recorded beside them so neither can be quoted without the other.
#:
#: Read it as a mechanism demonstration, not as a calibration curve: it tells us mmap *silently*
#: degrades a placement whose host-resident share approaches available memory, and it tells us that
#: ~15 GiB of honest allocation against ~16.3 GiB available *succeeded*. It does not tell us where
#: between those two the knee is. :data:`COMFORTABLE_FRACTION` is the policy that fills that gap.
MEASURED_THRASH: ThrashObservation = ThrashObservation(
    model="Qwen3-Coder-30B-A3B-Instruct",
    quant="Q4_K_M",
    placement="--n-cpu-moe 42 (prefill; decode was 1.68 mapped vs 2.08 unmapped)",
    file_bytes=int(17.28 * GIB),
    available_bytes=int(16.3 * GIB),
    mmap_tps=11.19,
    no_mmap_tps=231.6,
    machine="RTX 2060 6 GB, 31.8 GiB RAM (~16.3 GiB available), NVMe, Windows",
    runtime="llama.cpp b10588 CUDA",
)

#: Decode rates for the same pair, kept separately so the module cannot quote the prefill ratio as
#: if it were the whole story. ``(mmap, --no-mmap)`` in tokens/second.
MEASURED_THRASH_DECODE_TPS: Tuple[float, float] = (1.68, 2.08)

#: The companion negative result, kept as prose because it produced no rate to record: on the same
#: box, ``--cpu-moe --no-mmap`` **would not start**. llama.cpp asks for the entire routed-expert set
#: as ONE 17.7 GB CPU buffer and the allocator refuses it against ~16.3 GiB of available RAM, which
#: is the honest answer rather than a pretence. (The plain layer-fraction hybrid with ``--no-mmap``
#: fails the same way.) This is the observation that forces a third state: "tight" and "over" want
#: opposite things from the user, and a two-state rule would tell somebody to pass ``--no-mmap`` to
#: a configuration that can only fail.
#:
#: It is also why the partial split is not merely faster than the coarse flag but *necessary*:
#: ``--n-cpu-moe N`` leaves some experts on the device and so asks the host for a smaller buffer,
#: and that is the difference between a server that starts and one that does not.
MEASURED_OVER_CASE: str = (
    "Qwen3-Coder-30B-A3B-Instruct Q4_K_M, --cpu-moe with --no-mmap, on the same machine: would not "
    "start at all -- ggml_backend_cpu_buffer_type_alloc_buffer failed on a single "
    "17,728,192,512-byte host buffer against ~16.3 GiB of available RAM"
)


# =================================================================================================
# Threshold policy — named constants, each with the reason it exists
#
# NONE of these is a measurement. They are the judgement this module is willing to defend, sized so
# that the one configuration we WATCHED RUN is not declared impossible and the one configuration we
# watched THRASH is not declared comfortable.
# =================================================================================================

#: RAM never counted as allocatable, on any OS. The number the OS calls "available" is not a
#: promise: the kernel keeps working room for its own structures, the page cache is holding pages
#: that are cheap-but-not-free to reclaim, and any allocation that drives the machine to literally
#: zero free pages stalls everything else on it. 512 MiB is small on purpose — see the module
#: docstring on why residency's reserve is thin where feasibility's margin is fat.
OS_WORKING_SET_RESERVE_BYTES: int = 512 * MIB

#: Additional RAM held back on Windows. A desktop session (compositor, shell, search indexer,
#: antivirus, whatever the user has open) has a materially larger and *twitchier* resident baseline
#: than a headless Linux box, and Windows' "available" figure includes standby-list memory it will
#: reclaim only under pressure — pressure that, for an mmap'd model, arrives as page faults rather
#: than as an allocation failure. Kept deliberately small (see the calibration note below).
WINDOWS_EXTRA_RESERVE_BYTES: int = 256 * MIB

#: The fraction of allocatable RAM below which mmap is considered safe. At or under this, the
#: verdict is COMFORTABLE and the model is mapped; above it (but still allocatable) the verdict is
#: TIGHT and ``--no-mmap`` is passed.
#:
#: 0.70 is a POLICY, and here is the whole of its justification. The only thrash we have measured
#: was at 107% of available memory. The only honest allocation we have watched succeed was at ~93%
#: of available. We do not know where between "safe" and "thrashing" the boundary sits, and a
#: single point cannot tell us. So the boundary is placed well below the observed failure, on the
#: strength of the cost asymmetry: a wrong ``--no-mmap`` costs one slower load, a wrong mmap costs
#: ~20x on prefill for the life of the server. Anyone with a second data point should move this
#: number and say so here.
COMFORTABLE_FRACTION: float = 0.70

#: Calibration note, kept next to the constants it constrains rather than buried in a commit
#: message. With ``available = 16.3 GiB`` on Windows the reserve is 768 MiB, so allocatable is
#: ~15.55 GiB. The ``--n-cpu-moe 42`` placement whose RAM share is ~15 GiB therefore classifies as
#: TIGHT (it fits, barely -- which is exactly what happened) and the full 17.28 GiB residency
#: classifies as OVER (it did not fit, which is also exactly what happened -- see
#: :data:`MEASURED_OVER_CASE`). If a future edit raises the reserve past ~1.1 GiB, this module
#: starts calling a configuration impossible that we have watched run. The test suite pins both.
RESERVE_CALIBRATION_NOTE: str = (
    "the reserve is bounded above by a real run: ~15 GiB resident succeeded against ~16.3 GiB "
    "available, so a reserve large enough to call that OVER would contradict a measurement"
)

#: The levers that reduce a resident set, cheapest-first. Ordered to match the fleet's own recovery
#: ladder (:mod:`forgeloop.fleet.feasibility`) so a user who follows this advice and a planner that
#: repairs automatically move in the same direction. Text only: this module does not own a config
#: and does not edit one.
SHRINK_LEVERS: Tuple[Tuple[str, str], ...] = (
    ("context", "cut the context window, or quantize the KV cache (-ctk/-ctv q8_0)"),
    ("offload", "move more layers onto the GPU (-ngl), which takes their weights out of RAM"),
    ("experts", "keep only the experts on the CPU (--cpu-moe / --n-cpu-moe) so the trunk and the "
                "attention tensors live in VRAM instead"),
    ("quant", "take a smaller weight quantization -- a different file, so this one needs a "
              "download rather than a flag"),
)

#: ``--load-mode`` values this module will never suggest, and why. ``mlock`` and ``mmap+mlock`` pin
#: pages so the OS cannot evict them, which is precisely the wrong instrument on a machine where the
#: model nearly fills RAM: it converts "the model is slow" into "the machine is unusable", and on
#: Windows it needs a privilege (SeLockMemoryPrivilege) an ordinary user process does not have.
#: ``dio`` (DirectIO) may well help on NVMe and this repository has not measured it once.
NEVER_SUGGESTED_LOAD_MODES: Tuple[str, ...] = ("mlock", "mmap+mlock", "dio")

#: The runtime feature token that means "this build accepts ``--load-mode``". Probed by
#: :mod:`forgeloop.fleet.runtimes`; absent means "we could not tell", never "it is missing".
LOAD_MODE_FEATURE: str = "load_mode"


# =================================================================================================
# States
# =================================================================================================


class Residency(str, Enum):
    """How a configuration's resident set sits against the RAM it can actually get.

    A ``str`` enum, like :class:`~forgeloop.fleet.types.ExecutionMode`, so it serializes as its
    value and compares equal to a plain string in configs and JSON."""

    COMFORTABLE = "comfortable"
    TIGHT = "tight"
    OVER = "over"

    @property
    def explanation(self) -> str:
        """One line naming the state and the action it implies. Used in help output and tables."""
        return _STATE_EXPLANATION[self]

    @property
    def use_mmap(self) -> bool:
        """Whether this state wants the weights memory-mapped. True only for COMFORTABLE.

        TIGHT wants ``--no-mmap`` so the allocator is honest. OVER also wants ``--no-mmap``, and the
        reason is worth stating: the configuration will not run either way, and failing fast at
        startup with an allocation error is strictly better for the user than starting successfully
        and running at a tenth of the speed with nothing in the log."""
        return self is Residency.COMFORTABLE


_STATE_EXPLANATION = {
    Residency.COMFORTABLE: (
        "resident set is well under allocatable RAM; mmap is safe and saves a copy at load time"
    ),
    Residency.TIGHT: (
        "resident set approaches allocatable RAM; mmap would thrash silently, so pass --no-mmap"
    ),
    Residency.OVER: (
        "resident set exceeds allocatable RAM even without mmap; this configuration cannot run and "
        "something must shrink"
    ),
}


# =================================================================================================
# Placement — where the bytes land, in the only terms the RAM ceiling cares about
# =================================================================================================


@dataclass(frozen=True)
class Placement:
    """The share of a model's weight bytes the HOST has to hold.

    The RAM ceiling does not care about layer counts, tensor names or which of the six llama.cpp
    offload flags produced the split. It cares about exactly one derived quantity — how many of the
    model's weight bytes end up in system RAM — because that is what mmap either maps or does not.
    So this record is small on purpose:

    * ``label`` — how the placement is spelled on a command line (``"--cpu-moe"``, ``"-ngl 12"``),
      used verbatim in the printed sentence, since "the model nearly fills memory" is only
      actionable if the user knows *which* configuration is meant.
    * ``mode`` — the :class:`~forgeloop.fleet.types.ExecutionMode` this placement corresponds to.
      Carried for reporting; the arithmetic never branches on it.
    * ``host_weight_fraction`` — the share of ``weights_bytes`` that lands in RAM, in ``[0, 1]``.
      ``1.0`` is full residency (CPU-only); ``0.0`` is full GPU offload, where the file is read once
      and then lives entirely in VRAM.
    * ``host_weight_bytes`` — the exact byte count when it is known, which WINS over the fraction.
      :meth:`from_estimate` sets it, so a placement derived from a real estimate never round-trips
      through a float and never lands a byte off.

    **The important thing this type gets right**: a file size is not a resident set. A 17.28 GiB
    GGUF placed with ``--cpu-moe`` on a 6 GB card puts roughly 15 GiB in RAM and the rest in VRAM,
    and judging the mmap decision on 17.28 GiB would classify a configuration that runs as one that
    cannot. Every constructor here exists to keep that distinction."""

    label: str = "full residency"
    mode: ExecutionMode = ExecutionMode.CPU_RAM
    host_weight_fraction: float = 1.0
    host_weight_bytes: Optional[int] = None

    def __post_init__(self) -> None:
        frac = float(self.host_weight_fraction)
        if not (0.0 <= frac <= 1.0):
            raise FleetError(
                f"Placement: host_weight_fraction must be in [0, 1], got {self.host_weight_fraction!r}"
            )
        if self.host_weight_bytes is not None and int(self.host_weight_bytes) < 0:
            raise FleetError(
                f"Placement: host_weight_bytes must not be negative, got {self.host_weight_bytes!r}"
            )

    # -- constructors -------------------------------------------------------------------------
    @classmethod
    def full_residency(cls, label: str = "full residency (CPU)") -> "Placement":
        """Every weight byte in RAM. The worst case, and the right default for an unknown split."""
        return cls(label=label, mode=ExecutionMode.CPU_RAM, host_weight_fraction=1.0)

    @classmethod
    def gpu_resident(cls, label: str = "full GPU offload") -> "Placement":
        """No weight byte in RAM. The file is read once at load and then lives in VRAM.

        Note what this still does not make free: the KV cache, the compute buffer and the process
        itself are host allocations in some modes, and :func:`resident_bytes` picks those up from
        the estimate rather than from here."""
        return cls(label=label, mode=ExecutionMode.FULL_GPU, host_weight_fraction=0.0)

    @classmethod
    def from_host_weight_bytes(
        cls,
        host_weight_bytes: int,
        weights_total: int = 0,
        *,
        label: str = "",
        mode: ExecutionMode = ExecutionMode.MOE_STREAM,
    ) -> "Placement":
        """Build a placement from an exact host-side WEIGHT figure someone else computed.

        The seam for a solver that already knows the split in bytes — a ``--cpu-moe`` planner that
        reports the CPU-side expert and non-expert weight bytes, for instance. Exact by
        construction: no fraction is applied, so nothing rounds.

        **The trap, stated because it is easy to fall into**: pass the host *weight* bytes, NOT a
        placement's total host footprint. :func:`resident_bytes` adds the KV cache, the compute
        buffer and the runtime from the estimate, so a figure that already includes them counts them
        twice — and on a 16 GiB machine those terms are a gigabyte or more, which is the whole
        distance between TIGHT and OVER."""
        host = max(0, int(host_weight_bytes))
        total = max(0, int(weights_total))
        frac = min(1.0, host / float(total)) if total > 0 else (1.0 if host > 0 else 0.0)
        return cls(
            label=label or _default_label(mode),
            mode=mode,
            host_weight_fraction=frac,
            host_weight_bytes=host,
        )

    @classmethod
    def from_estimate(
        cls,
        estimate: MemoryEstimate,
        *,
        label: str = "",
        mode: Optional[ExecutionMode] = None,
    ) -> "Placement":
        """Derive the host share from a :class:`~forgeloop.fleet.types.MemoryEstimate`.

        **This is where the mmap fiction gets undone, and it is the subtlest thing in the module.**
        :func:`forgeloop.fleet.memory.estimate` models the streaming modes (``EXTREME_SSD``,
        ``MOE_STREAM``) by capping the resident weights at a fraction of RAM and reporting the
        remainder as ``disk_bytes`` / ``weights_mmap_paged``. That split is *only true because mmap
        was assumed*. Those bytes are not on disk in any sense the allocator recognizes — they are
        weights the model needs, which the OS is being trusted to page in and out. The moment the
        decision is "``--no-mmap``", they become an ordinary allocation like any other.

        So this constructor counts ``weights_ram + weights_mmap_paged`` as the host share. The
        resulting number is the honest demand: what the process asks for when it is not allowed to
        lie to itself. That is exactly the number the three-state rule has to be judged against,
        and computing it any other way would make OVER unreachable — every over-sized configuration
        would present as a comfortable one with a large disk term."""
        _require_estimate(estimate, "Placement.from_estimate")
        bd = estimate.breakdown or {}
        total = int(bd.get("weights_total", estimate.weights_bytes) or 0)
        if "weights_ram" in bd or "weights_mmap_paged" in bd:
            host = int(bd.get("weights_ram", 0)) + int(bd.get("weights_mmap_paged", 0))
        elif "weights_vram" in bd:
            # Only the device side was recorded. Everything not on the device is the host's.
            host = max(0, total - int(bd.get("weights_vram", 0)))
        else:
            # A hand-built estimate with no breakdown at all. We cannot tell how the split went, so
            # assume the whole file is resident — the conservative direction, since it can only push
            # the verdict toward --no-mmap, which costs a slower load rather than silent thrash.
            host = total
        if total <= 0:
            frac = 0.0
        else:
            frac = min(1.0, max(0.0, host / float(total)))
        resolved_mode = mode if mode is not None else _mode_of(estimate, host)
        return cls(
            label=label or _default_label(resolved_mode),
            mode=resolved_mode,
            host_weight_fraction=frac,
            host_weight_bytes=max(0, host),
        )

    # -- arithmetic ---------------------------------------------------------------------------
    def host_weight_bytes_for(self, weights_total: int) -> int:
        """Weight bytes this placement puts in RAM, given the model's total weight bytes.

        ``host_weight_bytes`` wins when it is set (exact, from a real estimate); otherwise the
        fraction is applied and rounded to the nearest byte. The rounding is immaterial at GiB
        scale and is stated only so nobody has to reverse-engineer a one-byte difference."""
        if self.host_weight_bytes is not None:
            return int(self.host_weight_bytes)
        total = max(0, int(weights_total))
        return int(round(total * float(self.host_weight_fraction)))

    def describe(self) -> str:
        """``"--cpu-moe (87% of the weights in RAM)"`` — placement plus its host share."""
        return f"{self.label} ({pct(self.host_weight_fraction)} of the weights in RAM)"


def _default_label(mode: ExecutionMode) -> str:
    """A readable placement name for a mode, used when the caller supplies none."""
    return {
        ExecutionMode.FULL_GPU: "full GPU offload",
        ExecutionMode.HYBRID: "hybrid split",
        ExecutionMode.CPU_RAM: "full residency (CPU)",
        ExecutionMode.EXTREME_SSD: "mmap streaming",
        ExecutionMode.MOE_STREAM: "expert offload (--cpu-moe)",
    }.get(mode, str(getattr(mode, "value", mode)))


def _mode_of(estimate: MemoryEstimate, host_weights: int) -> ExecutionMode:
    """Best-effort mode for an estimate that does not carry one.

    :class:`~forgeloop.fleet.types.MemoryEstimate` records bytes, not intent, so the mode is
    inferred from the shape of the split: paged weights mean a streaming plan, no host weights at
    all means full offload, no device weights means CPU, anything else is hybrid. Used only for the
    display label — no arithmetic branches on it.

    It cannot distinguish ``EXTREME_SSD`` from ``MOE_STREAM``, because from the byte columns alone
    they are the same shape, so paged weights report the generic streaming mode and a caller who
    knows better passes ``mode=`` explicitly rather than being silently mislabelled."""
    bd = estimate.breakdown or {}
    if int(bd.get("weights_mmap_paged", 0)) > 0:
        return ExecutionMode.EXTREME_SSD
    device = int(bd.get("weights_vram", 0))
    host = max(0, int(host_weights))
    if device > 0 and host <= 0:
        return ExecutionMode.FULL_GPU
    if device > 0 and host > 0:
        return ExecutionMode.HYBRID
    return ExecutionMode.CPU_RAM


# =================================================================================================
# Resident bytes
# =================================================================================================

#: Breakdown keys :func:`resident_bytes` reads. Named once so a rename in
#: :mod:`forgeloop.fleet.memory` fails loudly in one place instead of silently zeroing a term here.
_HOST_OVERHEAD_KEYS: Tuple[str, ...] = ("kv_ram", "compute_ram", "runtime_ram", "host_process")


def _require_estimate(estimate: object, where: str) -> None:
    if not isinstance(estimate, MemoryEstimate):
        raise FleetError(f"{where}: expected a MemoryEstimate, got {type(estimate).__name__}")


def host_overhead_bytes(estimate: MemoryEstimate) -> int:
    """Everything the host must hold that is NOT model weights: KV cache, compute buffer, runtime.

    These terms are ordinary allocations in every mode — llama.cpp mmaps the *weight file* and
    nothing else — so they are resident whatever the mmap decision is, and they are a large share of
    the total on a small machine (a 32k KV cache plus a compute buffer is gigabytes). Leaving them
    out would under-state the resident set by exactly the amount that decides a marginal case.

    Read from ``breakdown`` when the estimate carries one, which every estimate produced by
    :func:`forgeloop.fleet.memory.estimate` does. For a hand-built estimate the figure is
    reconstructed as ``ram_bytes - weights_ram``, with ``weights_ram`` defaulting to as much of the
    weight total as ``ram_bytes`` can hold; that reconstruction is approximate and is documented
    here rather than being allowed to look exact."""
    _require_estimate(estimate, "host_overhead_bytes")
    bd = estimate.breakdown or {}
    if any(key in bd for key in _HOST_OVERHEAD_KEYS):
        return max(0, sum(int(bd.get(key, 0)) for key in _HOST_OVERHEAD_KEYS))
    weights_ram = int(bd.get("weights_ram", min(int(estimate.weights_bytes), int(estimate.ram_bytes))))
    return max(0, int(estimate.ram_bytes) - weights_ram)


def resident_bytes(estimate: MemoryEstimate, placement: Placement) -> int:
    """Bytes that will actually be resident in RAM for this configuration.

    **Not the file size.** That is the whole reason this function exists. A 17.28 GiB GGUF is not a
    17.28 GiB resident set: with ``--cpu-moe`` on a 6 GB card roughly 15 GiB lands in RAM and the
    rest lands in VRAM; with full GPU offload none of it lands in RAM at all. Judging the mmap
    decision on the file size would condemn configurations that run fine and would be wrong in the
    direction that costs the user a working setup.

    **And not the estimate's ``ram_bytes`` either**, for the streaming modes. ``memory.estimate``
    reports part of the weights as ``disk_bytes`` when it assumes mmap; those bytes are still
    weights the model needs, and the instant the decision is ``--no-mmap`` they are an ordinary
    allocation. :meth:`Placement.from_estimate` folds them back in, and this function trusts the
    placement it is given.

    The arithmetic::

        resident = placement.host_weight_bytes_for(estimate.weights_bytes)
                 + host_overhead_bytes(estimate)          # KV + compute + runtime + process

    Both terms are integers, so the result is exact given its inputs. Its *accuracy* is another
    matter and belongs to :mod:`forgeloop.fleet.memory`, which over-states on purpose — an
    over-stated resident set biases this module toward ``--no-mmap``, which is the cheap direction.

    Raises :class:`~forgeloop.fleet.types.FleetError` if ``estimate`` is not a
    :class:`~forgeloop.fleet.types.MemoryEstimate` or ``placement`` is not a :class:`Placement`;
    "unknown" must never quietly become "zero" in a number that decides this flag."""
    _require_estimate(estimate, "resident_bytes")
    if not isinstance(placement, Placement):
        raise FleetError(f"resident_bytes: expected a Placement, got {type(placement).__name__}")
    weights = placement.host_weight_bytes_for(int(estimate.weights_bytes))
    return max(0, weights + host_overhead_bytes(estimate))


# =================================================================================================
# Capacity — what an honest allocation can actually get
# =================================================================================================


def is_windows(hardware: HardwareProfile) -> bool:
    """True when the profile describes a Windows machine. ``os_name`` is free-form, hence prefix."""
    return str(getattr(hardware, "os_name", "") or "").strip().lower().startswith("win")


def reserve_bytes(hardware: HardwareProfile) -> int:
    """RAM this module refuses to count as allocatable: the base reserve plus the Windows extra.

    Thin by design — see the module docstring and :data:`RESERVE_CALIBRATION_NOTE`. This is not the
    feasibility margin and must never be confused with one: feasibility shrinks capacity to decide
    what to *recommend*, and residency shrinks it to decide what is *possible*. The second is a much
    stronger claim, so it is held to a much smaller reserve."""
    reserve = OS_WORKING_SET_RESERVE_BYTES
    if is_windows(hardware):
        reserve += WINDOWS_EXTRA_RESERVE_BYTES
    return reserve


def available_ram_bytes(hardware: HardwareProfile) -> Tuple[int, bool]:
    """``(bytes, detected)`` — the free-RAM figure to judge against, and whether it was measured.

    Prefers ``memory.available_bytes``, which is what the OS says is free *right now* and is the
    only figure that can decide mmap. Falls back to ``total_bytes`` with ``detected=False`` when
    availability was not detected, because a locked-down box that reports capacity but not usage
    should still get a decision — but the fallback OVERSTATES what an allocation can get (it counts
    memory other processes are already holding), so the caller is told, the verdict says so in its
    reason, and :meth:`ResidencyVerdict.recheck` matters more than ever.

    Raises :class:`~forgeloop.fleet.types.FleetError` when the profile reports no RAM at all. That
    is a detection failure, not a machine with no memory, and the alternative — silently treating
    "unknown" as "comfortable" — is precisely the trap this module exists to close."""
    mem = getattr(hardware, "memory", None)
    total = int(getattr(mem, "total_bytes", 0) or 0)
    available = int(getattr(mem, "available_bytes", 0) or 0)
    if available > 0:
        return min(available, total) if total > 0 else available, True
    if total > 0:
        return total, False
    raise FleetError(
        "residency: the hardware profile reports no system RAM at all (total and available are "
        "both zero), so the mmap decision cannot be made -- this is a detection failure, and "
        "defaulting to mmap here is exactly how a model ends up silently slow with no error"
    )


def allocatable_bytes(hardware: HardwareProfile) -> int:
    """RAM an honest (``--no-mmap``) allocation can expect to get: available minus the reserve.

    The ceiling in "RAM-ceiling rule". Above this a configuration is :attr:`Residency.OVER` — it
    cannot run as specified, and no flag rescues it."""
    available, _detected = available_ram_bytes(hardware)
    return max(0, available - reserve_bytes(hardware))


def comfortable_bytes(hardware: HardwareProfile) -> int:
    """The mmap-is-safe ceiling: :data:`COMFORTABLE_FRACTION` of :func:`allocatable_bytes`.

    Floored, not rounded, so the boundary is inclusive on the safe side: a resident set of exactly
    this many bytes is COMFORTABLE and one byte more is TIGHT."""
    return int(allocatable_bytes(hardware) * COMFORTABLE_FRACTION)


# =================================================================================================
# The verdict
# =================================================================================================


@dataclass(frozen=True)
class ResidencyVerdict:
    """The classification, every number that produced it, and the sentence a CLI can print.

    Frozen and self-contained on purpose. It carries ``resident`` so it can be re-judged against a
    fresh hardware snapshot without redoing the estimate (:meth:`recheck`), and it carries the two
    ceilings so a caller can show its work instead of asserting a verdict — a user who is told "we
    are passing --no-mmap" deserves to see the two numbers that decided it.

    ``detected`` is False when the machine did not report available memory and total RAM was used
    instead; every consumer should treat a verdict with ``detected=False`` as weaker than one
    without, because the fallback over-states capacity."""

    state: Residency
    resident: int
    available: int
    reserve: int
    allocatable: int
    comfortable: int
    placement: str = ""
    windows: bool = False
    detected: bool = True

    # -- derived ------------------------------------------------------------------------------
    @property
    def headroom(self) -> int:
        """Allocatable minus resident. **Negative when OVER**, and deliberately so: the sign is the
        verdict, and a clamped-to-zero headroom would print "0 B free" for a configuration that is
        2 GiB too big."""
        return self.allocatable - self.resident

    @property
    def shortfall(self) -> int:
        """How much must be given back for this configuration to become possible. 0 unless OVER."""
        return max(0, -self.headroom)

    @property
    def use_mmap(self) -> bool:
        """The flag. True means map the file; False means pass ``--no-mmap``."""
        return self.state.use_mmap

    @property
    def fill(self) -> Optional[float]:
        """Resident as a fraction of allocatable, or ``None`` when nothing is allocatable."""
        if self.allocatable <= 0:
            return None
        return self.resident / float(self.allocatable)

    # -- output -------------------------------------------------------------------------------
    @property
    def sentence(self) -> str:
        """One sentence, printable as-is, naming the decision AND the real reason for it.

        The wording is the deliverable, not decoration. "using --no-mmap" alone teaches the user
        nothing and looks like superstition; the sentence has to say that the model nearly fills
        memory, that mmap degrades *silently*, and what that cost when it was measured — otherwise
        the first person to see a slow model will "fix" it by removing the flag."""
        return _sentence_for(self)

    def advice(self) -> str:
        """What to shrink and by how much. Empty string unless the verdict is OVER.

        Concrete about the amount (the shortfall is a real number, not "a bit") and ordered
        cheapest-first, matching the fleet's recovery ladder so manual and automatic repair pull the
        same way."""
        if self.state is not Residency.OVER:
            return ""
        levers = "; ".join(text for _name, text in SHRINK_LEVERS)
        return (
            f"Shrink the resident set by at least {fmt_bytes(self.shortfall)}: {levers}."
        )

    def explain(self) -> str:
        """The full multi-line explanation: the arithmetic, the verdict, the citation.

        For ``--explain``-style output and for bug reports, where the interesting question is never
        "what did it decide" but "against which numbers"."""
        lines = [
            f"placement          {self.placement or '(unspecified)'}",
            f"resident in RAM    {fmt_bytes(self.resident)}",
            f"RAM available      {fmt_bytes(self.available)}"
            + ("" if self.detected else "  (NOT detected -- total RAM used instead; over-states)"),
            f"held back for OS   {fmt_bytes(self.reserve)}"
            + ("  (includes the Windows desktop allowance)" if self.windows else ""),
            f"allocatable        {fmt_bytes(self.allocatable)}",
            f"mmap-safe ceiling  {fmt_bytes(self.comfortable)}"
            f"  ({pct(COMFORTABLE_FRACTION)} of allocatable -- a policy, not a measurement)",
            f"verdict            {self.state.value.upper()} -- {self.state.explanation}",
            f"decision           {'mmap' if self.use_mmap else '--no-mmap'}",
        ]
        if self.state is Residency.OVER:
            lines.append(f"shortfall          {fmt_bytes(self.shortfall)}")
            lines.append(f"advice             {self.advice()}")
        lines.append(f"evidence           {MEASURED_THRASH.describe()}")
        return "\n".join(lines)

    # -- the moving-target problem ------------------------------------------------------------
    def recheck(self, hardware_now: HardwareProfile) -> "ResidencyVerdict":
        """Re-judge the SAME resident set against a FRESH hardware snapshot.

        **Why a plan-time decision is not sufficient.** Every other input to a plan is stable: the
        model file does not change size, the GPU does not grow, the layer count is a property of the
        architecture. Available RAM is different — it is a snapshot of what the rest of the machine
        happens to be doing, and the gap between planning and launching is exactly when a user opens
        a browser, starts a build, or leaves a previous model running. A plan computed with 20 GiB
        free and launched with 14 GiB free is not a stale plan in any respect except the one that
        decides mmap, and mmap is worth ~20x on prefill. So the decision is made twice: once at plan time so
        the user can see it, and once immediately before spawn so it is *true*.

        The re-judgement is cheap by construction — the resident figure is already computed and does
        not depend on free memory, so this is one comparison against three constants and never
        re-runs the estimator.

        The asymmetry is worth knowing when reading the result: a flip from mmap to ``--no-mmap`` is
        always safe to take (it costs a slower load), while a flip the other way merely means the
        machine freed up and the original caution is no longer needed. Neither flip is an error; a
        launcher should adopt the fresh verdict and say why, which is what
        :meth:`describe_change` is for."""
        return classify(self.resident, hardware_now, placement=self.placement)

    def describe_change(self, previous: "ResidencyVerdict") -> str:
        """One sentence contrasting this verdict with an earlier one. Safe when nothing changed.

        Exists so the CLI can explain a launch that does not match the plan it printed two minutes
        ago, instead of silently doing something different."""
        if not isinstance(previous, ResidencyVerdict):
            raise FleetError(
                f"describe_change: expected a ResidencyVerdict, got {type(previous).__name__}"
            )
        moved = (
            f"available RAM moved from {fmt_bytes(previous.available)} to "
            f"{fmt_bytes(self.available)} since the plan was made"
        )
        now_flag = "mmap" if self.use_mmap else "--no-mmap"
        was_flag = "mmap" if previous.use_mmap else "--no-mmap"
        if self.state is previous.state:
            return f"{moved}; the mmap decision is unchanged ({now_flag}, {self.state.value})."
        if now_flag == was_flag:
            # TIGHT -> OVER, or the reverse: the flag is the same and the verdict is not. Saying
            # "changes from --no-mmap to --no-mmap" would be nonsense, and the real news is that a
            # configuration that fit no longer does (or the other way round).
            return (
                f"{moved}; the flag is unchanged ({now_flag}) but the verdict moves "
                f"{previous.state.value} -> {self.state.value}. {self.sentence}"
            )
        return (
            f"{moved}; the mmap decision changes from {was_flag} to {now_flag} "
            f"({previous.state.value} -> {self.state.value}). {self.sentence}"
        )


def _sentence_for(v: ResidencyVerdict) -> str:
    """Compose the printable sentence for a verdict. One place, so the three states stay parallel."""
    where = f" for {v.placement}" if v.placement else ""
    fill = "" if v.fill is None else f", {pct(v.fill)} of it"
    if v.state is Residency.COMFORTABLE:
        return (
            f"using mmap{where}: {fmt_bytes(v.resident)} resident against "
            f"{fmt_bytes(v.allocatable)} allocatable{fill}, which leaves the page cache room to "
            f"work, so mapping the file is safe and skips a full copy at load time."
        )
    if v.state is Residency.TIGHT:
        return (
            f"using --no-mmap{where} because the model nearly fills available memory "
            f"({fmt_bytes(v.resident)} resident against {fmt_bytes(v.allocatable)} allocatable"
            f"{fill}); with mmap this measured {MEASURED_THRASH.ratio:.0f}x slower at READING A "
            f"PROMPT on a comparable configuration ({MEASURED_THRASH.cite()}), and "
            f"{MEASURED_THRASH_DECODE_TPS[1] / MEASURED_THRASH_DECODE_TPS[0]:.2f}x slower at "
            f"generating. It degrades silently -- no error, no warning. Without mmap the "
            f"allocator either succeeds honestly or fails immediately."
        )
    prefix = f"{v.placement}: " if v.placement else ""
    return (
        f"{prefix}this configuration cannot run as specified -- it needs {fmt_bytes(v.resident)} "
        f"resident but only {fmt_bytes(v.allocatable)} can be allocated "
        f"({fmt_bytes(v.available)} available, {fmt_bytes(v.reserve)} held back for the OS), "
        f"{fmt_bytes(v.shortfall)} too much. {v.advice()} --no-mmap is still the right flag while "
        f"you try: it fails fast at startup instead of starting successfully and running at a "
        f"fraction of its speed with nothing in the log ({MEASURED_THRASH.cite()})."
    )


def classify(
    resident_bytes: int,
    hardware: HardwareProfile,
    *,
    placement: str = "",
) -> ResidencyVerdict:
    """Sort a resident set into the three states, and carry the reasoning with the answer.

    The rule, in full::

        allocatable  = max(0, available_ram - reserve)
        comfortable  = floor(allocatable * COMFORTABLE_FRACTION)

        resident >  allocatable  -> OVER          (cannot run; shrink something)
        resident <= comfortable  -> COMFORTABLE   (mmap is fine)
        otherwise                -> TIGHT         (mmap will thrash; pass --no-mmap)

    Boundaries are inclusive on the safe side and are asserted by the test suite: a resident set of
    exactly ``comfortable`` bytes is COMFORTABLE, one byte more is TIGHT; exactly ``allocatable`` is
    TIGHT, one byte more is OVER. **The reserve is never spent** — a resident set that equals
    available RAM exactly is OVER, not TIGHT, for the same reason the feasibility margin is never
    spent: a rule with a documented safety buffer that quietly gives it away under pressure is not a
    safety buffer.

    Returns a :class:`ResidencyVerdict` rather than the bare :class:`Residency` enum, because the
    enum on its own cannot answer the question OVER raises — *by how much, and against what?* The
    enum is available as ``verdict.state`` and compares equal to its own string value.

    ``placement`` is a display label only (``"--cpu-moe"``); it changes no arithmetic and appears in
    the printed sentence so the user knows which configuration is being talked about.

    Raises :class:`~forgeloop.fleet.types.FleetError` on a negative resident set or on a hardware
    profile with no RAM detected at all."""
    n = int(resident_bytes)
    if n < 0:
        raise FleetError(f"classify: resident bytes must not be negative, got {resident_bytes!r}")
    # Both ceilings come from the public helpers rather than being recomputed inline, so a caller
    # that shows its work with ``allocatable_bytes``/``comfortable_bytes`` can never be shown a
    # boundary the classifier did not actually use.
    available, detected = available_ram_bytes(hardware)
    reserve = reserve_bytes(hardware)
    allocatable = allocatable_bytes(hardware)
    comfortable = comfortable_bytes(hardware)

    if n > allocatable:
        state = Residency.OVER
    elif n <= comfortable:
        state = Residency.COMFORTABLE
    else:
        state = Residency.TIGHT

    return ResidencyVerdict(
        state=state,
        resident=n,
        available=available,
        reserve=reserve,
        allocatable=allocatable,
        comfortable=comfortable,
        placement=str(placement or ""),
        windows=is_windows(hardware),
        detected=detected,
    )


def decide(
    estimate: MemoryEstimate,
    placement: Placement,
    hardware: HardwareProfile,
) -> ResidencyVerdict:
    """The whole rule end to end: estimate + placement -> resident bytes -> verdict.

    The convenience entry point for a planner that has all three objects. Equivalent to
    ``classify(resident_bytes(estimate, placement), hardware, placement=placement.label)``, and it
    exists so callers do not have to remember to pass the label — a verdict whose sentence cannot
    name the configuration it is about is a verdict the user cannot act on."""
    n = resident_bytes(estimate, placement)
    return classify(n, hardware, placement=placement.label)


def mmap_decision(
    resident_bytes: int,
    hardware: HardwareProfile,
    *,
    placement: str = "",
) -> Tuple[bool, str]:
    """``(use_mmap, sentence)`` — the flag, plus a sentence the CLI can print verbatim.

    ``use_mmap`` maps straight onto :attr:`forgeloop.fleet.types.InferenceConfig.mmap`: ``True``
    leaves the default (the weights are memory-mapped), ``False`` means the launcher passes
    ``--no-mmap``. It is ``False`` for both TIGHT and OVER, and the OVER case is not a typo — a
    configuration that cannot fit should fail at startup with an allocation error rather than start
    and run at a tenth of its speed with nothing in the log.

    The sentence is the point of the function. "using --no-mmap" on its own reads as superstition
    and invites the next person to delete the flag; the sentence names the resident set, the
    ceiling, the silence of the failure mode, and the measured cost, so the decision survives
    contact with somebody who did not read this module."""
    verdict = classify(resident_bytes, hardware, placement=placement)
    return verdict.use_mmap, verdict.sentence


def apply_to_config(config: InferenceConfig, verdict: ResidencyVerdict) -> InferenceConfig:
    """Return ``config`` with its ``mmap`` flag set to what ``verdict`` decided.

    Two things it deliberately does NOT do. It does not refuse an OVER configuration: feasibility
    owns "will this run", this module owns "how should it be loaded", and a launcher that wants to
    stop should read ``verdict.state`` and stop. And it never sets ``mlock``: pinning pages on a
    machine whose model nearly fills RAM is the one intervention that turns a slow model into an
    unusable desktop. If ``mlock`` was already requested by the user it is left exactly as it was —
    this function changes one field."""
    if not isinstance(config, InferenceConfig):
        raise FleetError(f"apply_to_config: expected an InferenceConfig, got {type(config).__name__}")
    if not isinstance(verdict, ResidencyVerdict):
        raise FleetError(
            f"apply_to_config: expected a ResidencyVerdict, got {type(verdict).__name__}"
        )
    if bool(config.mmap) == bool(verdict.use_mmap):
        return config
    return replace(config, mmap=bool(verdict.use_mmap))


# =================================================================================================
# --load-mode
# =================================================================================================


@dataclass(frozen=True)
class LoadModeHint:
    """What (if anything) to say about ``--load-mode``, and why.

    ``flags`` is empty whenever we are not certain the build accepts the flag. That emptiness is the
    feature: this repository's rule for capability detection is that an unknown build gets the old,
    universally-accepted spelling rather than a guess, and a speculative ``--load-mode`` on a build
    that predates it is a startup failure the user cannot read."""

    mode: Optional[str]
    flags: Tuple[str, ...]
    explanation: str

    @property
    def emits(self) -> bool:
        """True when there is an actual flag to add to a command line."""
        return bool(self.flags)


def load_mode_hint(
    verdict: ResidencyVerdict,
    runtime: Optional[RuntimeProfile] = None,
) -> LoadModeHint:
    """Map the mmap decision onto ``--load-mode``, honestly, and emit nothing when unsure.

    **What the flag actually is.** On the installed build (llama.cpp b10588) ``--help`` says
    ``-lm, --load-mode MODE`` with ``default: auto`` and these values:

      * ``auto`` — mmap, unless a device does not support it. The default, and what you get today.
      * ``none`` — no special loading mode. This is the non-deprecated spelling of ``--no-mmap``.
      * ``mmap`` — memory-map the model.
      * ``mlock`` — force the system to keep the model in RAM rather than swapping or compressing.
      * ``mmap+mlock`` — both.
      * ``dio`` — use DirectIO if available.

    The same ``--help`` marks ``--mlock``, ``--mmap``/``--no-mmap`` and ``--direct-io`` as
    *DEPRECATED in favor of ``--load-mode``*. So the flag is a consolidation, not a new capability:
    ``--load-mode none`` is what ``--no-mmap`` becomes, and there is no behaviour here that the old
    flags did not already have.

    **When it helps.** Only as a spelling. It removes a deprecation warning and it will keep working
    after the old flags are dropped. It buys no throughput, and this function does not claim any:
    the penalty in :data:`MEASURED_THRASH` was measured with the deprecated ``--no-mmap`` spelling, not
    with ``--load-mode none``, and while the help text documents them as the same thing, ForgeLoop
    has not measured the new spelling even once. That distinction is stated in the returned
    ``explanation`` rather than smoothed over.

    **What it never suggests.** :data:`NEVER_SUGGESTED_LOAD_MODES` — ``mlock`` and ``mmap+mlock``
    because pinning pages is the wrong instrument on a machine where the model nearly fills RAM
    (and Windows requires a privilege for it that a normal process lacks), and ``dio`` because
    DirectIO is plausibly useful on NVMe and completely unmeasured here. Speculative flags are how a
    tool acquires a reputation for cargo cult.

    **When it emits nothing.** Whenever ``runtime`` is ``None``, unavailable, or does not advertise
    :data:`LOAD_MODE_FEATURE`. ``RuntimeProfile.features`` is scraped from ``--help`` and an empty
    set means "we could not tell" — so the absence of evidence produces the old spelling, which
    every build in circulation accepts, and the hint says so."""
    if not isinstance(verdict, ResidencyVerdict):
        raise FleetError(f"load_mode_hint: expected a ResidencyVerdict, got {type(verdict).__name__}")

    wanted = "mmap" if verdict.use_mmap else "none"
    equivalent = "the build's default (auto)" if verdict.use_mmap else "--no-mmap"

    supported = bool(
        runtime is not None
        and getattr(runtime, "available", False)
        and runtime.supports(LOAD_MODE_FEATURE)
    )
    if not supported:
        why = (
            "this build was not seen to advertise --load-mode"
            if runtime is not None
            else "no runtime profile was supplied, so the build's flag set is unknown"
        )
        return LoadModeHint(
            mode=None,
            flags=(),
            explanation=(
                f"not emitting --load-mode: {why}, and an unrecognised flag is a startup failure "
                f"the user cannot read. The decision is carried by {equivalent} instead, which "
                f"every build in circulation accepts (newer ones mark it deprecated, not removed)."
            ),
        )

    return LoadModeHint(
        mode=wanted,
        flags=("--load-mode", wanted),
        explanation=(
            f"--load-mode {wanted} is the non-deprecated spelling of {equivalent} on this build "
            f"(--help marks --mmap/--no-mmap/--mlock as deprecated in favour of it). It is a "
            f"spelling change only: it buys no throughput, and the "
            f"{MEASURED_THRASH.ratio:.0f}x we measured was measured with --no-mmap, not with "
            f"--load-mode none -- the help text documents them as equivalent and ForgeLoop has not "
            f"verified that. Never emitted: {', '.join(NEVER_SUGGESTED_LOAD_MODES)}."
        ),
    )


def load_mode_values() -> Tuple[str, ...]:
    """The ``--load-mode`` values this build documents, in ``--help`` order. Reference, not policy."""
    return ("auto", "none", "mmap", "mlock", "mmap+mlock", "dio")


__all__ = [
    "COMFORTABLE_FRACTION",
    "LOAD_MODE_FEATURE",
    "LoadModeHint",
    "MEASURED_OVER_CASE",
    "MEASURED_THRASH",
    "NEVER_SUGGESTED_LOAD_MODES",
    "OS_WORKING_SET_RESERVE_BYTES",
    "Placement",
    "RESERVE_CALIBRATION_NOTE",
    "Residency",
    "ResidencyVerdict",
    "SHRINK_LEVERS",
    "ThrashObservation",
    "WINDOWS_EXTRA_RESERVE_BYTES",
    "allocatable_bytes",
    "apply_to_config",
    "available_ram_bytes",
    "classify",
    "comfortable_bytes",
    "decide",
    "host_overhead_bytes",
    "is_windows",
    "load_mode_hint",
    "load_mode_values",
    "mmap_decision",
    "reserve_bytes",
    "resident_bytes",
]
