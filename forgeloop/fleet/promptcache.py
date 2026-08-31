"""Fleet prompt/prefix cache — the one optimisation an agent workload cannot afford to skip.

Every other knob in :mod:`forgeloop.fleet` makes *decode* faster. This module makes *prefill* not
happen, which on a machine whose prefill is slow is worth more than any of them and on a machine
whose prefill is fast is worth very little. Which of those a user has is a fact about their
hardware, and this module refuses to state a saving until somebody measures it.

**The measurement, and the correction that replaced it.** An earlier revision of this docstring
opened with "Qwen3-Coder-30B-A3B-Instruct Q4_K_M under ``--cpu-moe --no-mmap`` measured 2.78 tok/s
decode and 0.38 tok/s prefill", observed that prefill was therefore *slower than decode*, and
concluded that a 10,000-token agent prompt costs **7 hours and 18 minutes** to prefill. That was the
argument for this whole module and **it was wrong**. Re-measured on the same box (RTX 2060, 6 GB
VRAM; 31.8 GiB RAM, ~16.3 GiB available; NVMe; llama.cpp b10588 CUDA), from ``llama-server``'s own
``timings`` block:

  ============================  ==============  ===============
  placement                     decode (tok/s)  prefill (tok/s)
  ============================  ==============  ===============
  ``--n-cpu-moe 42 --no-mmap``  2.08            **231.6**
  ``--n-cpu-moe 42``, mapped    1.68            11.2
  ``--cpu-moe``, mapped         1.17            39.4
  ``--cpu-moe --no-mmap``       does not load on this machine
  ============================  ==============  ===============

Prefill is **two orders of magnitude faster than decode**, not slower, which is the ordinary
relationship and should have been the expected one: prefill batches hundreds of tokens through the
same weight read, and that is as true of a host-resident expert as of a device-resident one. A
prefill rate of 0.38 tok/s is what you get by dividing a prompt by a time that INCLUDES the model
load (115 s here), and that is the most likely origin of the figure. At the real rate a
10,000-token prefix costs **43 seconds**, not seven hours.

So the honest case for this module is smaller and narrower than it was written to be, and it is
still a case. A coding agent resends a large, nearly identical prompt on every turn: the system
instructions, the tool definitions, the repository context, then the conversation so far. 43 seconds
of dead time before every turn is a bad experience even though it is not seven hours, and it grows
linearly with the prefix while the value of the cache does not. **What this module must not do is
quantify the win**: no cache hit rate has been measured here or anywhere by this repository, and
with prefill this fast the saving is a matter of seconds per turn whose total depends entirely on
how often the prefix genuinely repeats. :func:`explain` therefore states token counts and byte
counts, converts them to seconds ONLY against a real measured prefill rate for that machine, and
otherwise says nothing about time at all.

**Two different mechanisms, and conflating them is the usual mistake.**

1. **In-memory slot reuse (free, automatic, fragile).** ``llama-server`` keeps each slot's KV cache
   between requests. A new request that lands on the same slot and shares a prefix with what is
   already there skips re-prefilling that prefix. This costs nothing extra — the KV was allocated
   anyway — and it is why a second turn is fast. ``--cache-reuse N`` extends it past the *exact*
   common prefix: after the first divergence, chunks of at least ``N`` tokens that match the cached
   tokens at a shifted position are moved into place with a KV shift instead of being recomputed.
   That is what recovers the tail of a prompt when a tool result is inserted in the middle.
2. **On-disk slot persistence (paid for in bytes, survives restarts).** ``--slot-save-path PATH``
   enables the server's slot save/restore endpoints, which write a slot's KV cache to a file. This
   is the only thing that carries a prefix across a server restart, across a slot eviction, or to a
   second process. It is also **large**: on the model above the cache costs ~96 KiB per token at
   f16, so a 10,000-token agent prefix is a ~0.9 GiB file. On a machine with ~28 GB of disk free,
   an unbounded save directory is a disk-full incident with a delay on it, which is why
   :func:`disk_budget` and :func:`prune_slot_cache` exist and why nothing here is optional.

**Slot arithmetic is the trap, and it is worth being pedantic about.** ``--parallel N`` gives the
server N slots. llama.cpp's ``-c`` is the *aggregate* context those slots divide between them, so
there are two readings of "N slots at C tokens" and they cost different amounts of memory:

  * **Isolated slots (the default, and what this module plans for).** Each of the N slots needs its
    own C-token window, so the aggregate context must be ``N * C`` and the KV cache is **N times**
    the single-slot cache. This is the reading an agent needs — a slot whose window silently shrank
    to ``C/N`` cannot hold the prompt the plan promised.
  * **A unified pool (``-kvu``/``--kv-unified``).** One shared buffer of ``C`` cells that all N
    slots draw from. Total bytes stay at one window's worth, but the slots then *contend*: N agents
    each holding a 10,000-token prefix still need ``N * 10,000`` cells, so unified memory does not
    create KV out of nothing. It helps exactly when slots are idle, and when they are not it turns a
    memory problem into an eviction problem. This module reports it as a named alternative
    (:attr:`SlotArithmetic.max_slots_unified`) and never selects it silently.

Because a configuration that OOMs on the second concurrent request is strictly worse than one that
serialises, the slot count is **solved and refused, never assumed** — see :func:`solve_slots`. The
solver does not contain a KV formula. It calls :func:`forgeloop.fleet.memory.estimate` with the
candidate ``parallel`` value and asks whether the answer fits, so it cannot drift from the
estimator; :mod:`forgeloop.fleet.memory` owns ``kv_cache_bytes`` and this module owns none of it.
That duplication has bitten this repository before and it is not repeated here.

**Three workloads, three genuinely different answers.** :func:`cache_config` distinguishes
:attr:`Workload.CHAT`, :attr:`Workload.AGENT` and :attr:`Workload.BATCH`, and the differences are
mechanical rather than cosmetic — see :data:`WORKLOADS`, where each profile carries the sentence
that justifies it. In one line each: a chat has one append-only conversation, so one slot and no
persistence; an agent has a long stable prefix worth hours of prefill, so aggressive reuse,
persistence, and at least a second slot so an interleaved request does not evict it; a batch/eval
run has *independent* prompts with no shared tail to shift, so KV shifting is turned OFF (it also
makes results non-reproducible, which for an eval is the product) and the slots are spent on
throughput instead.

**Honest limits, in one place** (:data:`LIMITS`, rendered by :func:`explain`):

  * Prefix reuse requires a genuine shared **prefix**. Change the system prompt, add a tool, reorder
    the tool list, or re-render repository context at the top of the prompt, and every cached token
    after the change is invalid. The cache does not degrade gracefully there; it goes to zero.
  * ``--cache-reuse`` works by *shifting* cached KV to a new position, which re-applies the
    positional rotation. The recovered tokens are numerically close to, but not bit-identical with,
    a fresh prefill, and llama.cpp will fall back to recomputation for model classes where shifting
    is not valid at all. It is a throughput optimisation, not a semantics-preserving one, which is
    why :attr:`Workload.BATCH` disables it.
  * A saved slot file is tied to the exact model, quantization, KV cache types, per-slot window and
    cache layout that produced it. :class:`SlotSignature` makes that a *check* rather than a
    warning: the files live under a directory named by the signature digest, and
    :func:`stale_signature_dirs` names the ones a changed configuration has orphaned.
  * ``--slot-save-path`` only makes persistence *possible*. The server does not save or restore on
    its own; a client must call the endpoints. ForgeLoop configuring the path is a precondition, not
    the feature.
  * A saved slot file is derived from a real conversation. It is not encrypted and it lives in the
    fleet cache; treat it exactly as sensitively as the prompt that produced it.
  * Every token count this module assumes about a prompt (:data:`AGENT_PREFIX_TOKENS_PRIOR` and its
    siblings) is a **named prior**, not a measurement, and :func:`explain` labels it as one. The
    prefill *rate* is labelled the same way: measured when a :class:`~forgeloop.fleet.types.
    BenchmarkResult` supplied it, estimated when only a prediction did, and omitted entirely when
    neither exists. ForgeLoop has measured no cache hit rate on any machine and this module invents
    none.

Pure stdlib. No I/O at import (the slot directory is a path computation until
:func:`ensure_slot_dir` is called), no subprocess, no network, and deterministic: the same inputs
produce byte-identical output, including the pruning order.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from forgeloop.fleet import memory as _memory
from forgeloop.fleet.cache import cache_root
from forgeloop.fleet.feasibility import (
    allocatable_ram_bytes,
    usable_vram_bytes,
)
from forgeloop.fleet.types import (
    BenchmarkResult,
    FleetError,
    HardwareProfile,
    InferenceConfig,
    ModelProfile,
    PerfPrediction,
)
from forgeloop.fleet.util import GIB, MIB, fmt_bytes, fmt_tps, human_duration, short_hash

EnvMap = Mapping[str, str]

# =============================================================================================
# Where persisted slots live
# =============================================================================================

#: Directory name under the fleet cache root that holds persisted slot KV.
#:
#: Deliberately NOT a member of :data:`forgeloop.fleet.cache.SUBDIRS`. That tuple is created in full
#: by ``cache.ensure_layout`` on every run, and a machine that never enables persistence should not
#: grow an empty ``slots`` tree it will one day wonder about. This module creates the directory only
#: when a configuration actually asks for persistence (:func:`ensure_slot_dir`).
SLOTS_DIRNAME: str = "slots"

#: Stamp file written beside a signature's slot files, recording exactly what produced them.
#:
#: It exists so an invalidation can be *explained*: the digest alone says "these are for a different
#: configuration", the stamp says "the KV cache type changed from f16 to q8_0".
SIGNATURE_FILENAME: str = "forgeloop-slots.json"

# =============================================================================================
# Disk-budget policy
#
# Every constant in this block is POLICY, chosen and defended here. None of them is a measurement:
# ForgeLoop has not measured a slot-cache hit rate, a restore latency, or an optimal budget on this
# machine or any other. What IS measured is the cost side — the KV cache row arithmetic in
# `memory.kv_cache_bytes` is exact — so the budget is expressed against real byte counts.
# =============================================================================================

#: Free space never spent on persisted KV, on top of whatever else wants the volume.
#:
#: The development box has ~28 GB free on the system drive. That is not much: Windows wants room for
#: the page file, for updates and for temporary files, and a volume driven to zero takes the desktop
#: with it. 10 GiB is a deliberately fat reserve for a cache whose entire benefit is a latency
#: optimisation — the failure mode of being too conservative is "some prefills are re-run", and the
#: failure mode of being too aggressive is "the machine stops".
DISK_RESERVE_BYTES: int = 10 * GIB

#: Fraction of what remains after the reserve that the slot cache may claim. A quarter, because the
#: fleet also downloads models onto the same volume and a cache that quietly ate the space for the
#: next 17 GiB GGUF would be trading a big win for a small one.
DISK_BUDGET_FRACTION: float = 0.25

#: Absolute ceiling regardless of how roomy the volume is. Without it a 4 TB workstation would
#: accumulate hundreds of gigabytes of KV that nothing will ever restore, because nothing in this
#: design ever proves a saved slot will be wanted again.
DISK_BUDGET_CAP_BYTES: int = 16 * GIB

#: Below this the budget is reported as zero and persistence is refused outright. A cache too small
#: to hold one entry is not a small cache, it is a directory that thrashes: every save immediately
#: evicts the previous save, so the disk is written continuously and no restore ever hits.
DISK_BUDGET_FLOOR_BYTES: int = 256 * MIB

#: Bytes added to a slot file's modelled size for its header and token list.
#:
#: llama.cpp writes the sequence's KV cells in their native buffer type — so ``kv_cache_bytes`` is
#: the right and dominant term — plus a small header and the token ids. A megabyte covers that with
#: room to spare and biases the budget toward *fewer* entries, which is the direction where being
#: wrong costs a re-prefill rather than a full disk.
SLOT_FILE_OVERHEAD_BYTES: int = 1 * MIB

# =============================================================================================
# Prompt-shape priors
#
# NAMED PRIORS. ForgeLoop has not tokenized a real agent prompt to obtain any of these; they are
# round order-of-magnitude figures for a workload class, used only to quantify a saving in
# `explain()` and to size a slot-cache entry. Pass a real count to `cache_config(prefix_tokens=...)`
# and the output flips to "measured".
# =============================================================================================

#: Stable prefix of a coding agent's prompt: system instructions + tool definitions + repository
#: context, before the conversation starts. A round 10,000 tokens — the figure this module's
#: motivating arithmetic uses, and an order of magnitude, not a measurement.
AGENT_PREFIX_TOKENS_PRIOR: int = 10_000

#: Stable prefix of an interactive chat: a system prompt and a little scaffolding. Much smaller than
#: an agent's because there are no tool schemas and no repository context.
CHAT_PREFIX_TOKENS_PRIOR: int = 512

#: Shared prefix of a batch/eval prompt set: whatever fixed instruction header the harness prepends.
#: Small on purpose — the whole point of :attr:`Workload.BATCH` is that the prompts differ.
BATCH_PREFIX_TOKENS_PRIOR: int = 512

# =============================================================================================
# --cache-reuse policy
#
# `--cache-reuse N` is the minimum chunk of tokens the server will attempt to recover by KV shifting
# after a prompt diverges from the cached one. Small N = recover more, at the cost of more shift
# operations and more re-rotated (hence not bit-identical) KV. Large N = recover only substantial
# runs. Zero = off, exact-prefix reuse only.
#
# The economics: a recovered token is worth `1 / prefill_tps` seconds. On the development box under
# the placement ForgeLoop plans that is 1/231.6 = ~4.3 MILLISECONDS per token, so a 64-token chunk
# is worth about a quarter of a second. (An earlier revision of this comment used 0.38 tok/s and
# concluded the same chunk was worth "nearly three minutes"; that prefill figure did not survive
# re-measurement — see the module docstring.) The values below remain policy, they are unchanged,
# and no sweep over N has been run on this machine; what has changed is that the module no longer
# claims a large saving it cannot demonstrate.
# =============================================================================================

#: Agent profile. Aggressive: an agent's prompt diverges in the middle (a tool result is appended, an
#: old turn is trimmed) leaving a long shiftable tail, and on a slow-prefill box every chunk
#: recovered is worth minutes.
CACHE_REUSE_AGENT: int = 64

#: Chat profile. A chat's prompt grows append-only, so the ordinary exact-prefix cache already covers
#: the common case and shifting only fires when the client trims or re-renders history. A larger
#: minimum chunk avoids paying shift bookkeeping for fragments that will not repay it.
CACHE_REUSE_CHAT: int = 256

#: Batch/eval profile. **Off.** Independent prompts share a header, not a tail, and the header is
#: already handled by exact-prefix reuse for free. Worse, shifting re-applies the positional rotation
#: to recovered KV, so a shifted run is not bit-identical to a fresh prefill — and reproducibility is
#: precisely what an eval run is for.
CACHE_REUSE_BATCH: int = 0

#: Largest slot count the batch profile will ask for before the memory solver even looks.
#:
#: Policy, and a modest one: past a handful of slots the per-slot window shrinks, the scheduler does
#: more work per token, and on a single consumer GPU the KV budget has usually bound the answer long
#: before this does. It exists so that a machine with an enormous KV budget does not get asked for
#: sixty slots on the strength of arithmetic alone.
BATCH_MAX_SLOTS: int = 8

#: Slots the agent profile asks for. Two, and the second one is the point: with a single slot ANY
#: interleaved request — a summarizer, a second agent, a retry — evicts the cached prefix, and
#: re-earning it costs a full prefill of the prefix (~43 s for 10,000 tokens at the rate measured
#: here). Two is the smallest number that makes the cache survive interleaving; more is better and
#: is what the solver grants when the memory is there.
AGENT_SLOTS: int = 2

#: ``--keep`` for the chat profile: ``-1``, i.e. retain the entire initial prompt when the context
#: fills and the server shifts old tokens out. A chat that loses its system prompt mid-conversation
#: changes behaviour for reasons the user cannot see.
KEEP_ALL: int = -1

#: Prefill rate below which this module calls a machine "slow-prefill" in its output. Not a
#: threshold that changes any decision — it only changes a sentence — but it is named rather than
#: inlined so the wording cannot drift. Chosen at 5 tok/s: two orders of magnitude below a
#: GPU-resident prefill, and below every prefill rate measured on the development machine, so on
#: THIS box the word is never used. It exists for hardware slower than any we have run on.
SLOW_PREFILL_TPS: float = 5.0


# =============================================================================================
# Workloads
# =============================================================================================
class Workload(str, Enum):
    """What the endpoint is actually going to be asked to do.

    A ``str`` enum so it round-trips through JSON and can be compared against a raw string from a
    CLI flag without a conversion dance.

    The three members are not three flavours of the same thing; they want opposite behaviour from
    the same flags, which is the entire reason this module takes the parameter:

    * :attr:`CHAT` — one human, one conversation, one slot. The prompt grows append-only.
    * :attr:`AGENT` — a long stable prefix (instructions + tool schemas + repository context)
      resent every turn, many turns, possibly several agents at once. The cache is the workload.
    * :attr:`BATCH` — many independent prompts (an eval, a sweep, a dataset pass). Latency does not
      matter, aggregate throughput and reproducibility do."""

    CHAT = "chat"
    AGENT = "agent"
    BATCH = "batch"

    @classmethod
    def parse(cls, value: "Workload | str") -> "Workload":
        """Accept the member, its value, or one of the obvious synonyms a user will type.

        Synonyms are spelled out rather than fuzzy-matched: ``interactive`` is a chat, ``coding``
        and ``tools`` are agents, ``eval``/``sweep``/``bench`` are batches. An unrecognised string
        raises :class:`FleetError` listing what is accepted, because silently defaulting to CHAT
        would hand an agent workload the one profile that turns persistence off."""
        if isinstance(value, cls):
            return value
        name = str(value or "").strip().lower().replace("-", "_")
        direct = {m.value: m for m in cls}
        if name in direct:
            return direct[name]
        synonyms = {
            "interactive": cls.CHAT,
            "conversation": cls.CHAT,
            "single": cls.CHAT,
            "coding_agent": cls.AGENT,
            "coding": cls.AGENT,
            "tools": cls.AGENT,
            "tool_use": cls.AGENT,
            "assistant": cls.AGENT,
            "eval": cls.BATCH,
            "evaluation": cls.BATCH,
            "sweep": cls.BATCH,
            "bench": cls.BATCH,
            "benchmark": cls.BATCH,
            "offline": cls.BATCH,
        }
        if name in synonyms:
            return synonyms[name]
        raise FleetError(
            f"promptcache: unknown workload {value!r} "
            f"(known: {', '.join(m.value for m in cls)})"
        )


@dataclass(frozen=True)
class WorkloadProfile:
    """The policy table entry for one :class:`Workload`, with the sentence that justifies it.

    ``why`` is not documentation garnish. It is rendered verbatim by :func:`explain`, so a user who
    disagrees with a decision can see the reasoning that produced it and override the specific
    input rather than abandoning the feature.

    ``slots`` is what the profile *asks* for. What it *gets* is solved against real memory by
    :func:`solve_slots` and may be smaller — a profile never overrides arithmetic."""

    workload: Workload
    slots: int
    cache_reuse: int
    slot_save: bool
    keep: int
    cont_batching: bool
    prefix_tokens: int
    why: str


#: The three profiles, each justified in its own ``why``.
#:
#: Read down the columns rather than across the rows: every field differs somewhere, and the places
#: where two profiles agree (chat and agent both want ``--keep`` to protect the head of the prompt)
#: are as deliberate as the places where all three differ (``cache_reuse``).
WORKLOADS: Dict[Workload, WorkloadProfile] = {
    Workload.CHAT: WorkloadProfile(
        workload=Workload.CHAT,
        slots=1,
        cache_reuse=CACHE_REUSE_CHAT,
        slot_save=False,
        keep=KEEP_ALL,
        cont_batching=False,
        prefix_tokens=CHAT_PREFIX_TOKENS_PRIOR,
        why=(
            "one interactive conversation: one slot, because a second slot either halves the "
            "window (llama.cpp divides -c between slots) or contends for it, and there is no "
            "second request to serve. Prefix reuse happens for free in the resident slot, so "
            "--cache-reuse is set conservatively (it only fires when the client trims or "
            "re-renders history). Slot persistence is OFF: the only thing it buys a single chat is "
            "surviving a server restart, and at ~96 KiB per token on a 30B model that is a "
            "gigabyte of disk to save one cold start"
        ),
    ),
    Workload.AGENT: WorkloadProfile(
        workload=Workload.AGENT,
        slots=AGENT_SLOTS,
        cache_reuse=CACHE_REUSE_AGENT,
        slot_save=True,
        keep=0,  # replaced with the real prefix length by cache_config()
        cont_batching=True,
        prefix_tokens=AGENT_PREFIX_TOKENS_PRIOR,
        why=(
            "a long stable prefix (instructions + tool schemas + repository context) resent on "
            "every turn: this is the workload the module exists for. --cache-reuse is aggressive "
            "because an agent's prompt diverges in the MIDDLE (a tool result is appended, an old "
            "turn is trimmed) and the shiftable tail is long. Slot persistence is ON because the "
            "prefix costs a full prefill to re-earn, which a restart or an eviction would "
            "otherwise force. A second slot is requested so that an "
            "interleaved request does not evict the prefix the first slot is holding, and --keep "
            "is set to the prefix length so context shifting drops old turns rather than the "
            "instructions"
        ),
    ),
    Workload.BATCH: WorkloadProfile(
        workload=Workload.BATCH,
        slots=BATCH_MAX_SLOTS,
        cache_reuse=CACHE_REUSE_BATCH,
        slot_save=False,
        keep=0,
        cont_batching=True,
        prefix_tokens=BATCH_PREFIX_TOKENS_PRIOR,
        why=(
            "many independent prompts, where aggregate throughput and reproducibility matter and "
            "per-request latency does not. KV shifting is turned OFF: independent prompts share a "
            "header, not a tail, so there is nothing to shift, and shifting re-applies the "
            "positional rotation so a recovered chunk is not bit-identical to a fresh prefill — "
            "which is exactly the property an eval run is measuring. Slot persistence is OFF "
            "because a sweep is the worst case for it: each prompt is saved once and never "
            "restored, and a sweep that varies the context size or the KV cache type invalidates "
            "every file it just wrote. The slots are spent on continuous batching instead"
        ),
    ),
}


# =============================================================================================
# Config helpers — kept tiny and shared, so no two functions disagree about a flag's spelling
# =============================================================================================
#: The slot-count vocabulary, owned by :mod:`forgeloop.fleet.memory`. Not re-listed here: if the
#: two disagreed about how a slot count is spelled, this module would plan for a different server
#: than the estimator sized.
_PARALLEL_KEYS: Tuple[str, ...] = _memory.PARALLEL_KEYS

#: Slot count already declared in ``config.extra``, or ``None``. ``None`` rather than 1 for "not
#: declared" is load-bearing here: a caller that did not ask for slots must get the workload's
#: default, not a silent 1 — which is why :mod:`forgeloop.fleet.memory` exposes both this and the
#: minimum-1 view the estimator uses.
_requested_parallel = _memory.parallel_slots


def _with_parallel(config: InferenceConfig, slots: int) -> InferenceConfig:
    """``config`` with ``extra["parallel"]`` set to ``slots`` and no competing spelling left behind.

    "Competing spelling" is matched through :func:`forgeloop.fleet.memory.normalize_extra_key`, so a
    key written as ``--n-parallel`` is removed just like one written ``n_parallel``. Dropping only
    the exact spellings left a second slot count in ``extra`` for the launcher to find.

    ``context`` is untouched and is treated throughout this module as the **per-slot** window, which
    is exactly :func:`forgeloop.fleet.memory.kv_cache_bytes`'s documented convention when
    ``parallel`` is passed alongside it."""
    drop = {_memory.normalize_extra_key(k) for k in _PARALLEL_KEYS}
    extra = {k: v for k, v in config.extra.items()
             if _memory.normalize_extra_key(k) not in drop}
    extra["parallel"] = str(int(slots))
    return replace(config, extra=extra)


def _flag_available(flag: str, available: Optional[Sequence[str]]) -> bool:
    """Does this llama.cpp build accept ``flag``?

    ``None`` means "we could not read the build's ``--help``", and the answer is then True with a
    note recorded by the caller. That is the opposite of the fleet's usual capability rule, and on
    purpose: every flag this module emits is either a no-op or an accepted spelling on the build it
    was written against (b10588), and :func:`forgeloop.fleet.runtimes.llamacpp.build_argv` gates the
    whole ``extra`` dict against the real ``--help`` before anything reaches a command line. The
    conservative branch belongs there, once, not twice."""
    if available is None:
        return True
    return flag in set(available)


def _model_label(model: ModelProfile) -> str:
    """Best human name for a model: display name, else repo id, else ``"model"``."""
    return str(model.name or model.repo_id or "model")


# =============================================================================================
# Slot arithmetic
# =============================================================================================
@dataclass(frozen=True)
class SlotArithmetic:
    """How many slots fit, how many were asked for, and every number behind the answer.

    The fields exist so a refusal is *auditable*. "3 slots requested, 2 granted" is an assertion;
    "3 requested, 2 granted, because each slot's KV is 384.0 MB and the estimate leaves 4.5 GB of
    VRAM against a 4.1 GB non-KV demand" is something a user can act on.

    ``kv_bytes_per_slot`` and ``kv_bytes_total`` come straight from
    :func:`forgeloop.fleet.memory.kv_cache_bytes` — this dataclass carries no KV formula of its own,
    and the test suite asserts the identity rather than trusting it.

    ``single_slot_fits`` is the one field a caller must not ignore. False means the configuration
    does not fit **even serialised**, so the answer is not "fewer slots", it is "a different
    configuration" — shorter context, a quantized cache, fewer offloaded layers — and that repair is
    :mod:`forgeloop.fleet.feasibility`'s job, not this module's."""

    requested: int
    granted: int
    single_slot_fits: bool
    kv_bytes_per_slot: int
    kv_bytes_total: int
    per_slot_context: int
    aggregate_context: int
    vram_bytes: int
    ram_bytes: int
    usable_vram_bytes: int
    usable_ram_bytes: int
    unified_memory: bool
    max_slots_unified: int
    reason: str = ""
    notes: Tuple[str, ...] = ()

    @property
    def refused(self) -> int:
        """How many of the requested slots the arithmetic took away. 0 when the request was met."""
        return max(0, int(self.requested) - int(self.granted))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _fits(
    model: ModelProfile,
    config: InferenceConfig,
    hardware: HardwareProfile,
    slots: int,
    vram_budget: int,
    ram_budget: int,
) -> Tuple[bool, int, int]:
    """Does ``slots`` slots of this configuration fit? ``(fits, vram_bytes, ram_bytes)``.

    **This is the only place the fit question is answered, and it does not do arithmetic.** It hands
    :func:`forgeloop.fleet.memory.estimate` a config carrying ``parallel=slots`` and compares the
    estimate against the budgets. Consequences worth stating: the KV cache is sized by
    ``memory.kv_cache_bytes`` with the grouped-query-attention and block-scale corrections that
    module owns; the split between VRAM and host RAM follows llama.cpp's per-layer cache placement
    exactly as the estimator models it; and if the estimator's opinion of this configuration ever
    changes, this function changes with it instead of drifting.

    Unified-memory devices (Apple Silicon, iGPUs) are handled by summing the two demands against the
    single pool, because on those machines ``vram`` and ``ram`` name the same bytes and checking them
    independently would allow twice the memory that exists."""
    est = _memory.estimate(model, _with_parallel(config, slots), hardware)
    unified = bool(est.breakdown.get("unified_memory", 0))
    if unified:
        return (est.vram_bytes + est.ram_bytes) <= ram_budget, est.vram_bytes, est.ram_bytes
    return (est.vram_bytes <= vram_budget and est.ram_bytes <= ram_budget), est.vram_bytes, est.ram_bytes


def solve_slots(
    model: ModelProfile,
    config: InferenceConfig,
    hardware: HardwareProfile,
    requested: int,
    *,
    vram_budget: Optional[int] = None,
    ram_budget: Optional[int] = None,
    prefix_tokens: int = 0,
) -> SlotArithmetic:
    """Largest slot count ``<= requested`` that actually fits, plus the arithmetic behind it.

    **Why this is solved and not assumed.** ``--parallel N`` does not merely permit N concurrent
    requests, it *allocates* for them: each isolated slot needs its own window, so the KV cache is N
    times the single-slot cache and the aggregate ``-c`` must be ``N * context``. A planner that
    picks N from the core count, or from a config file, or from "4 is a nice number", produces a
    server that starts cleanly, answers the first request, and dies on the second — which is a worse
    outcome than one that serialises, because it fails after the user has already committed to it.

    **The method.** An analytic seed (budget headroom divided by the per-slot KV cost) followed by a
    bounded descent that re-checks each candidate with :func:`_fits`, i.e. with
    :func:`forgeloop.fleet.memory.estimate` itself. The seed can be optimistic — the compute buffer
    and backend context are fixed costs it does not subtract — and the descent is what makes the
    answer correct; the seed only makes it fast. The result therefore agrees with the estimator by
    construction rather than by coincidence.

    ``requested`` is clamped to at least 1. When even one slot does not fit, the granted count stays
    1 and ``single_slot_fits`` is False: refusing to hand back 0 is deliberate, because 0 slots is
    not a runnable server and the honest report is "this configuration does not fit at all".

    ``vram_budget`` / ``ram_budget`` default to :func:`forgeloop.fleet.feasibility.usable_vram_bytes`
    and :func:`~forgeloop.fleet.feasibility.allocatable_ram_bytes` — the pools *after* that module's
    margins, which is the right default because a slot count decided against raw capacity is a slot
    count decided against memory the driver and the desktop have already spent.

    **The RAM default is the ALLOCATABLE ceiling, not the recommendation budget, and the difference
    decides whether this module does anything at all on the machine it was written for.**
    :func:`~forgeloop.fleet.feasibility.usable_ram_bytes` computes a generous margin from TOTAL RAM
    and subtracts it from the AVAILABLE snapshot, which charges memory other processes already hold
    twice; :func:`~forgeloop.fleet.feasibility.allocatable_ram_bytes` exists precisely to undo that
    double-count, and :func:`forgeloop.fleet.feasibility.check` REFUSES against it. On the
    development machine the two are 11.9 GB and 15.6 GB, and the expert-offload placement needs
    15.1 GB of host RAM: against the recommendation budget ``solve_slots`` reported "even ONE slot
    does not fit" for a configuration the gate had just passed and the benchmark has watched run.
    Two modules disagreeing about whether the same configuration fits is the bug; using the same
    ceiling the gate uses is the fix.

    ``prefix_tokens`` is used only to compute :attr:`SlotArithmetic.max_slots_unified`, the honest
    bound on the ``--kv-unified`` alternative: a shared pool of ``context`` cells can hold at most
    ``context // prefix_tokens`` simultaneously-cached prefixes no matter how many slots exist.
    Unified memory removes the per-slot partition; it does not create cells."""
    ctx = int(config.context)
    if ctx <= 0:
        raise FleetError(f"promptcache: context must be >= 1 (got {config.context})")
    want = max(1, int(requested))

    vram_cap = usable_vram_bytes(hardware) if vram_budget is None else max(0, int(vram_budget))
    ram_cap = allocatable_ram_bytes(hardware) if ram_budget is None else max(0, int(ram_budget))

    per_slot_kv = _memory.kv_cache_bytes(
        model, ctx, kv_bits_k=config.cache_type_k, kv_bits_v=config.cache_type_v, parallel=1
    )
    # The single-slot reference estimate. `_with_parallel` strips every competing spelling of the
    # slot count out of `extra` first, so a caller that already set `-np 4` does not silently make
    # this "one slot" probe a four-slot one.
    one = _memory.estimate(model, _with_parallel(config, 1), hardware)
    unified = bool(one.breakdown.get("unified_memory", 0))

    notes: List[str] = []
    if unified:
        notes.append(
            "this machine has unified memory, so VRAM and RAM are the same bytes; the slot solver "
            "checks the summed demand against the single pool rather than checking two budgets "
            "that would together permit twice the memory the machine has"
        )

    # -- analytic seed ------------------------------------------------------------------------
    # Headroom = budget minus the demand that does NOT scale with slot count. Everything except the
    # KV cache is per-process, so it is subtracted once and the remainder divides by the per-slot
    # cache. Optimistic where the estimator rounds, which is why the descent below exists.
    kv_vram_1 = int(one.breakdown.get("kv_vram", 0))
    kv_ram_1 = int(one.breakdown.get("kv_ram", 0))
    seed = want
    if unified:
        pool_fixed = (one.vram_bytes + one.ram_bytes) - (kv_vram_1 + kv_ram_1)
        room = max(0, ram_cap - pool_fixed)
        if per_slot_kv > 0:
            seed = min(seed, room // per_slot_kv)
    else:
        if kv_vram_1 > 0:
            room = max(0, vram_cap - (one.vram_bytes - kv_vram_1))
            seed = min(seed, room // kv_vram_1)
        if kv_ram_1 > 0:
            room = max(0, ram_cap - (one.ram_bytes - kv_ram_1))
            seed = min(seed, room // kv_ram_1)
    n = max(1, min(want, int(seed)))

    # -- bounded descent against the estimator -------------------------------------------------
    fits, vram, ram = _fits(model, config, hardware, n, vram_cap, ram_cap)
    while n > 1 and not fits:
        n -= 1
        fits, vram, ram = _fits(model, config, hardware, n, vram_cap, ram_cap)

    granted = n
    # The descent exits either because the candidate fits or because it ran out of slots to give
    # up, so `fits` after the loop IS the answer for a single slot when n == 1 and is True
    # otherwise. No separate re-check is needed and a second one could only disagree.
    single_ok = fits

    total_kv = _memory.kv_cache_bytes(
        model, ctx, kv_bits_k=config.cache_type_k, kv_bits_v=config.cache_type_v, parallel=granted
    )

    # -- the --kv-unified alternative, bounded honestly ----------------------------------------
    prefix = max(0, int(prefix_tokens))
    max_unified = max(1, ctx // prefix) if prefix > 0 else granted
    if prefix > 0:
        notes.append(
            f"--kv-unified is an alternative, never a default: its slots would share one "
            f"{ctx}-token pool instead of each owning {ctx} tokens. That is not free memory — a "
            f"shared pool holds the same number of cells, so at most {max_unified} prefix(es) of "
            f"{prefix} tokens can be resident at once and the slots contend for the rest. It saves "
            f"memory only while slots are idle, and turns a memory problem into an eviction "
            f"problem when they are not"
        )

    if not single_ok:
        reason = (
            f"even ONE slot does not fit: this configuration needs {fmt_bytes(vram)} of VRAM and "
            f"{fmt_bytes(ram)} of RAM against budgets of {fmt_bytes(vram_cap)} and "
            f"{fmt_bytes(ram_cap)}. The problem is not the slot count — shorten the context, "
            f"quantize the KV cache, or move layers off the device"
        )
    elif granted < want:
        reason = (
            f"{want} slots were requested and {granted} fit: each slot costs "
            f"{fmt_bytes(per_slot_kv)} of KV cache at {ctx} tokens, and llama.cpp allocates that "
            f"per slot. Granting {want} would have OOMed as soon as slot {granted + 1} was "
            f"allocated, which is a worse outcome than serialising"
        )
    else:
        reason = (
            f"{granted} slot(s) fit: {fmt_bytes(total_kv)} of KV cache in total at {ctx} tokens "
            f"per slot"
        )

    return SlotArithmetic(
        requested=want,
        granted=granted,
        single_slot_fits=bool(single_ok),
        kv_bytes_per_slot=int(per_slot_kv),
        kv_bytes_total=int(total_kv),
        per_slot_context=ctx,
        aggregate_context=ctx * granted,
        vram_bytes=int(vram),
        ram_bytes=int(ram),
        usable_vram_bytes=int(vram_cap),
        usable_ram_bytes=int(ram_cap),
        unified_memory=unified,
        max_slots_unified=int(max_unified),
        reason=reason,
        notes=tuple(notes),
    )


# =============================================================================================
# Disk budget and pruning
# =============================================================================================
def free_disk_bytes(hardware: HardwareProfile) -> int:
    """Free bytes on the volume the slot cache will land on, as the profiler reported it.

    Uses :attr:`HardwareProfile.primary_storage` — the roomiest detected volume — which is an
    approximation with a named failure mode: the fleet cache lives under ``%LOCALAPPDATA%`` (or
    ``$XDG_CACHE_HOME``), and on a machine with a small system drive and a large data drive the
    roomiest volume is not the one that will fill up. A caller that knows better should pass a
    hardware profile whose storage list leads with the cache volume. Returns 0 when no storage was
    detected at all, which propagates to a zero budget and a refusal — the conservative direction."""
    storage = hardware.primary_storage
    if storage is None:
        return 0
    return max(0, int(storage.free_bytes))


def disk_budget(hardware: HardwareProfile) -> int:
    """Bytes the persisted-slot directory may occupy on this machine.

    ``max(0, free - DISK_RESERVE_BYTES) * DISK_BUDGET_FRACTION``, capped at
    :data:`DISK_BUDGET_CAP_BYTES` and floored to zero below :data:`DISK_BUDGET_FLOOR_BYTES`.

    Worked through on the development box, because the numbers are the argument: ~28 GB free, minus
    a 10 GiB reserve, leaves ~18 GB; a quarter of that is ~4.5 GB of budget. At the ~96 KiB per token
    a 30B model's f16 cache costs, that is roughly four 10,000-token agent prefixes — enough for the
    prefix to survive a restart and an eviction, and nowhere near enough to fill the disk.

    The floor is not a rounding convenience. A budget too small to hold a single entry produces a
    directory that thrashes: every save evicts the previous one, the disk is written continuously
    and no restore ever hits. Returning 0 makes :func:`cache_config` refuse persistence outright and
    say why, which is a better outcome than a cache that costs writes and returns nothing.

    Deliberately NOT proportional to the model or the context — those size an *entry*, and the
    entry-versus-budget comparison belongs to :func:`cache_config`, which has both numbers."""
    free = free_disk_bytes(hardware)
    spendable = max(0, free - DISK_RESERVE_BYTES)
    budget = int(spendable * DISK_BUDGET_FRACTION)
    budget = min(budget, DISK_BUDGET_CAP_BYTES)
    if budget < DISK_BUDGET_FLOOR_BYTES:
        return 0
    return budget


def slot_entry_bytes(
    model: ModelProfile,
    config: InferenceConfig,
    prefix_tokens: int,
) -> int:
    """Disk cost of persisting one slot holding ``prefix_tokens`` tokens.

    The KV cells written are the same bytes the cache occupies in memory, in the same type — so this
    delegates to :func:`forgeloop.fleet.memory.kv_cache_bytes` at ``parallel=1`` and adds
    :data:`SLOT_FILE_OVERHEAD_BYTES` for the header and the token list. There is no second KV
    formula here, which matters: a saved-slot size that disagreed with the in-memory size would make
    the disk budget quietly wrong in whichever direction the duplicate drifted.

    Note what this makes visible. On a model with 48 layers, 4 KV heads and a head dim of 128, one
    token costs 96 KiB of f16 cache, so persistence is measured in gigabytes per conversation and
    ``-ctk q8_0 -ctv q8_0`` nearly halves it. That trade is the caller's to make; this function only
    prices it."""
    tokens = max(0, int(prefix_tokens))
    if tokens <= 0:
        return 0
    kv = _memory.kv_cache_bytes(
        model, tokens, kv_bits_k=config.cache_type_k, kv_bits_v=config.cache_type_v, parallel=1
    )
    return int(kv) + SLOT_FILE_OVERHEAD_BYTES


@dataclass(frozen=True)
class SlotFile:
    """One persisted slot file: where it is, how big, and when it was last touched.

    ``mtime_ns`` is the eviction key and ``name`` breaks its ties, which is what makes pruning
    deterministic on a filesystem whose timestamp resolution is coarser than the rate at which a
    test writes files — a real hazard on Windows, where several files written in the same
    millisecond share an mtime."""

    path: str
    name: str
    size_bytes: int
    mtime_ns: int


@dataclass(frozen=True)
class PruneResult:
    """What a prune did, in enough detail to explain a deletion after the fact.

    ``removed`` is ordered exactly as the deletions happened (oldest first), so a log of this
    reproduces the decision. ``errors`` records files that could not be deleted — a slot file held
    open by a running server is the normal case on Windows, and a prune that raised there would take
    down a launch over a cache tidy-up."""

    directory: str
    budget_bytes: int
    bytes_before: int
    bytes_after: int
    kept: Tuple[SlotFile, ...]
    removed: Tuple[SlotFile, ...]
    errors: Tuple[str, ...] = ()

    @property
    def freed_bytes(self) -> int:
        return max(0, int(self.bytes_before) - int(self.bytes_after))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def scan_slot_cache(directory: Path) -> Tuple[SlotFile, ...]:
    """Every persisted slot file in ``directory``, sorted oldest-first, deterministically.

    Skips :data:`SIGNATURE_FILENAME` (the stamp is metadata, not payload, and evicting it would
    destroy the very record that explains the directory) and skips subdirectories. A missing
    directory returns an empty tuple rather than raising: "no cache yet" is the normal first-run
    state, not an error.

    Sorted by ``(mtime_ns, name)``. The name tiebreak is load-bearing — see :class:`SlotFile`."""
    root = Path(directory)
    out: List[SlotFile] = []
    try:
        entries = list(os.scandir(root))
    except FileNotFoundError:
        return ()
    except NotADirectoryError:
        return ()
    for entry in entries:
        if entry.name == SIGNATURE_FILENAME:
            continue
        try:
            if not entry.is_file():
                continue
            stat = entry.stat()
        except OSError:
            continue
        out.append(
            SlotFile(
                path=str(root / entry.name),
                name=entry.name,
                size_bytes=int(stat.st_size),
                mtime_ns=int(stat.st_mtime_ns),
            )
        )
    out.sort(key=lambda f: (f.mtime_ns, f.name))
    return tuple(out)


def plan_prune(files: Sequence[SlotFile], budget_bytes: int) -> Tuple[Tuple[SlotFile, ...], Tuple[SlotFile, ...]]:
    """``(keep, remove)`` for ``files`` under ``budget_bytes``. Pure: nothing is deleted here.

    **Oldest first**, by ``(mtime_ns, name)``, until the remaining total fits. Least-recently-*saved*
    rather than least-recently-*used*, and the difference is worth admitting: a slot restored a
    hundred times but saved once looks old to this function. Tracking use would require the server
    to report restores, which it does not, so the policy is the one the available data supports and
    the docstring says so rather than implying an LRU that is not implemented.

    A budget of 0 removes everything — that is what a refused cache means, and leaving orphaned
    gigabytes behind after deciding not to have a cache would be the worst of both.

    A single file larger than the whole budget is removed too. It cannot be kept without breaking
    the bound, and the bound is the promise."""
    budget = max(0, int(budget_bytes))
    ordered = sorted(files, key=lambda f: (int(f.mtime_ns), f.name))
    total = sum(int(f.size_bytes) for f in ordered)
    remove: List[SlotFile] = []
    for f in ordered:
        if total <= budget:
            break
        remove.append(f)
        total -= int(f.size_bytes)
    removed_names = {f.name for f in remove}
    keep = [f for f in ordered if f.name not in removed_names]
    return tuple(keep), tuple(remove)


def prune_slot_cache(
    directory: Path,
    budget_bytes: int,
    *,
    remover: Optional[Callable[[Path], None]] = None,
) -> PruneResult:
    """Bring ``directory`` under ``budget_bytes`` by deleting the oldest slot files first.

    Scans with :func:`scan_slot_cache`, decides with :func:`plan_prune`, and deletes. The split is
    deliberate: the decision is a pure function over a list of records and is tested as one, while
    this wrapper owns only the filesystem contact.

    ``remover`` is injectable so a caller can dry-run the policy or route deletions through their own
    audit trail; it defaults to :meth:`Path.unlink`.

    A file that will not delete is recorded in :attr:`PruneResult.errors` and counted as kept. That
    is the common case on Windows when the running server still holds the file open, and a prune that
    raised there would abort a launch over cache housekeeping. The bound is therefore best-effort
    under contention, and :attr:`PruneResult.bytes_after` reports what was really achieved rather
    than what was intended."""
    root = Path(directory)
    files = scan_slot_cache(root)
    before = sum(int(f.size_bytes) for f in files)
    keep, remove = plan_prune(files, budget_bytes)
    unlink = remover if remover is not None else (lambda p: Path(p).unlink())

    removed: List[SlotFile] = []
    errors: List[str] = []
    kept = list(keep)
    for f in remove:
        try:
            unlink(Path(f.path))
        except OSError as exc:
            errors.append(f"{f.name}: {exc}")
            kept.append(f)
            continue
        removed.append(f)
    kept.sort(key=lambda f: (int(f.mtime_ns), f.name))
    after = sum(int(f.size_bytes) for f in kept)
    return PruneResult(
        directory=str(root),
        budget_bytes=max(0, int(budget_bytes)),
        bytes_before=int(before),
        bytes_after=int(after),
        kept=tuple(kept),
        removed=tuple(removed),
        errors=tuple(errors),
    )


# =============================================================================================
# Invalidation — a saved slot belongs to exactly one configuration
# =============================================================================================
@dataclass(frozen=True)
class SlotSignature:
    """Everything a persisted slot file depends on, so a change can be *detected* and not just feared.

    A saved slot is a raw dump of KV cells. It is meaningful only under the model that produced them,
    at the quantization that shaped them, in the cache types they were stored as, within a window at
    least as large as the token count they cover, and under the same cache layout. Change any of
    those and the file is at best rejected by the server and at worst restored into a configuration
    it does not describe.

    The fields, and why each one is here:

    * ``model`` / ``quant`` — different weights produce different K and V for the same tokens. This
      is the obvious one and it is still the one most often left to a comment.
    * ``kv_layout`` — ``layers x kv_heads x head_dim``, the row geometry
      :func:`forgeloop.fleet.memory.kv_cache_bytes` sizes against. Two different models can share a
      name and differ here; two builds of the same model cannot differ here without the file being
      garbage.
    * ``cache_type_k`` / ``cache_type_v`` — the element type the cells were written in. ``q8_0``
      cells restored as ``f16`` are not slightly wrong, they are noise.
    * ``context`` — the per-slot window. A file covering more tokens than the destination slot can
      hold cannot be restored, so a shrunken window invalidates.
    * ``kv_unified`` — a shared pool and per-slot streams are different cache implementations.
    * ``swa_full`` — on a sliding-window model this decides whether out-of-window cells exist at all.
    * ``runtime`` — the llama.cpp build. The state-file format is a versioned internal format and a
      version bump is entitled to change it.

    ``digest`` is the directory name, so an invalidated configuration simply does not find its files
    rather than finding the wrong ones. :meth:`differences` turns a mismatch into English, which is
    what a user needs when their cache "stopped working"."""

    model: str = ""
    quant: str = ""
    kv_layout: str = ""
    context: int = 0
    cache_type_k: str = ""
    cache_type_v: str = ""
    kv_unified: bool = False
    swa_full: bool = False
    runtime: str = ""

    @property
    def digest(self) -> str:
        """Stable 12-char id over every field, via the package's one hashing convention.

        JSON with sorted keys is hashed rather than the dataclass's ``str()``, because a dict's
        ``str()`` is insertion-ordered and would make the id depend on how the object was built."""
        return short_hash(json.dumps(self.to_dict(), sort_keys=True))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SlotSignature":
        """Rebuild from a stamp file, ignoring keys a future version added.

        Unknown keys are dropped rather than raising: a stamp written by a newer ForgeLoop must
        still be *readable* enough to be compared and invalidated by an older one, and refusing to
        parse it would leave its gigabytes orphaned forever."""
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        kwargs: Dict[str, Any] = {}
        for key, value in dict(data).items():
            if key not in known:
                continue
            if key == "context":
                kwargs[key] = int(value or 0)
            elif key in ("kv_unified", "swa_full"):
                kwargs[key] = bool(value)
            else:
                kwargs[key] = str(value or "")
        return cls(**kwargs)

    def matches(self, other: "SlotSignature") -> bool:
        """Exact equality on every field. Deliberately not a subset or a fuzzy match."""
        return self.to_dict() == other.to_dict()

    def differences(self, other: "SlotSignature") -> Tuple[str, ...]:
        """Human sentences naming every field that differs, in a fixed order.

        Empty when the two match, so ``if sig.differences(old):`` reads as "is this stale?" and the
        same call produces the explanation. The fixed field order makes the output deterministic,
        which matters because these strings end up in logs that get diffed."""
        labels = {
            "model": "model",
            "quant": "quantization",
            "kv_layout": "KV geometry (layers x kv_heads x head_dim)",
            "context": "per-slot context",
            "cache_type_k": "K cache type",
            "cache_type_v": "V cache type",
            "kv_unified": "--kv-unified",
            "swa_full": "--swa-full",
            "runtime": "llama.cpp build",
        }
        mine = self.to_dict()
        theirs = other.to_dict()
        out: List[str] = []
        for key, label in labels.items():
            if mine.get(key) != theirs.get(key):
                out.append(f"{label} changed: {theirs.get(key)!r} -> {mine.get(key)!r}")
        return tuple(out)


def slot_signature(
    model: ModelProfile,
    config: InferenceConfig,
    *,
    kv_unified: bool = False,
    swa_full: bool = False,
    runtime_version: str = "",
) -> SlotSignature:
    """Build the signature for the slot files this configuration would produce.

    ``model`` identity is ``repo_id`` when there is one and the display name otherwise — the path is
    deliberately excluded, because moving a GGUF between directories does not change its bytes and
    invalidating a multi-gigabyte cache over a move would be a self-inflicted wound. The
    quantization and the KV geometry are what actually pin the file to the weights.

    ``config.context`` is read as the **per-slot** window, matching this module's convention
    throughout."""
    layout = f"{int(model.n_layers)}x{int(model.n_kv_heads) or int(model.n_heads)}x{int(model.kv_head_dim)}"
    return SlotSignature(
        model=str(model.repo_id or model.name or ""),
        quant=str(model.quant or ""),
        kv_layout=layout,
        context=int(config.context),
        cache_type_k=str(config.cache_type_k or "").lower(),
        cache_type_v=str(config.cache_type_v or "").lower(),
        kv_unified=bool(kv_unified),
        swa_full=bool(swa_full),
        runtime=str(runtime_version or ""),
    )


def slots_root(root: Optional[Path] = None, env: Optional[EnvMap] = None) -> Path:
    """``<cache_root>/slots`` as a pure path computation. Nothing is created."""
    base = Path(root) if root is not None else cache_root(env)
    return base / SLOTS_DIRNAME


def slot_dir(
    signature: SlotSignature,
    root: Optional[Path] = None,
    env: Optional[EnvMap] = None,
) -> Path:
    """``<cache_root>/slots/<digest>`` for this signature. Pure; nothing is created.

    Naming the directory by the digest is the invalidation mechanism, not a filing convenience: a
    configuration that changed its KV cache type looks in a different directory and therefore finds
    nothing, instead of finding files it would have to be trusted to reject."""
    return slots_root(root, env) / signature.digest


def ensure_slot_dir(
    signature: SlotSignature,
    root: Optional[Path] = None,
    env: Optional[EnvMap] = None,
) -> Path:
    """Create the signature's slot directory and write its stamp file; return the directory.

    The only function in this module with a filesystem side effect, and it is explicit for the same
    reason ``cache.ensure_layout`` is: a function that answers "where would this live?" must not
    make it live there. Idempotent — an existing directory keeps its files, and the stamp is
    rewritten so a hand-edited or truncated stamp repairs itself."""
    path = slot_dir(signature, root, env)
    path.mkdir(parents=True, exist_ok=True)
    write_signature(path, signature)
    return path


def signature_path(directory: Path) -> Path:
    """Where the stamp file lives inside a slot directory."""
    return Path(directory) / SIGNATURE_FILENAME


def write_signature(directory: Path, signature: SlotSignature) -> Path:
    """Write the stamp file for ``signature`` into ``directory`` and return its path.

    A plain UTF-8 JSON write rather than ``util.write_json``'s atomic replace: this file is
    regenerated from the signature on every launch, is never read for correctness (the directory
    name is the authority), and a torn write self-repairs on the next call. Reserving the atomic
    path for data that cannot be reconstructed keeps the distinction meaningful."""
    path = signature_path(directory)
    path.write_text(json.dumps(signature.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    return path


def read_signature(directory: Path) -> Optional[SlotSignature]:
    """The stamp in ``directory``, or ``None`` if it is missing or unreadable.

    Unreadable is treated as missing on purpose. The stamp is an explanation, not a source of truth;
    a corrupt one must not stop a launch, and the directory digest still identifies the
    configuration correctly without it."""
    path = signature_path(directory)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    return SlotSignature.from_dict(data)


def is_valid_for(directory: Path, signature: SlotSignature) -> bool:
    """Do the slot files in ``directory`` belong to ``signature``?

    Two independent checks, and both must pass: the directory name must be the signature's digest,
    and the stamp — when present — must match field for field. The digest alone would be enough in
    normal operation; the stamp check catches the case that actually happens, which is a directory
    copied or renamed by a human tidying a cache.

    A missing stamp is accepted when the digest matches, because the digest is the authority and a
    cache that refused itself after a stamp was deleted would throw away gigabytes for nothing."""
    path = Path(directory)
    if path.name != signature.digest:
        return False
    stamp = read_signature(path)
    if stamp is None:
        return True
    return stamp.matches(signature)


def stale_signature_dirs(
    signature: SlotSignature,
    root: Optional[Path] = None,
    env: Optional[EnvMap] = None,
) -> Tuple[Tuple[Path, Tuple[str, ...]], ...]:
    """Every slot directory that is NOT this signature's, with the reason each one is stale.

    This is the "implement that check, do not just mention it" half of the invalidation story. It
    returns ``(directory, reasons)`` pairs sorted by directory name so the output is deterministic,
    where ``reasons`` comes from :meth:`SlotSignature.differences` when the directory carries a
    readable stamp and is a single generic sentence when it does not.

    It **deletes nothing**. Removing a sibling directory is a decision with a cost — another model's
    cache is somebody's saved hours too — so the caller decides, and :func:`prune_slot_cache` is
    what enforces the budget within a directory the caller has chosen to keep."""
    base = slots_root(root, env)
    out: List[Tuple[Path, Tuple[str, ...]]] = []
    try:
        entries = sorted(os.scandir(base), key=lambda e: e.name)
    except (FileNotFoundError, NotADirectoryError):
        return ()
    for entry in entries:
        try:
            if not entry.is_dir():
                continue
        except OSError:
            continue
        if entry.name == signature.digest:
            continue
        path = base / entry.name
        stamp = read_signature(path)
        if stamp is None:
            reasons: Tuple[str, ...] = (
                "no readable stamp: this directory was written by a different configuration (its "
                "name is not the current signature digest) and cannot say which",
            )
        else:
            reasons = signature.differences(stamp)
            if not reasons:
                reasons = (
                    "the stamp matches the current configuration but the directory name does not, "
                    "so it was copied or renamed by hand",
                )
        out.append((path, reasons))
    return tuple(out)


# =============================================================================================
# The configuration
# =============================================================================================

#: The limits section, spelled once and rendered by :func:`explain`.
#:
#: These are not caveats added to be safe. Each one is a way the cache silently returns less than
#: the arithmetic promises, and a user who does not know them will conclude the feature does not
#: work rather than that their prompt changed.
LIMITS: Tuple[str, ...] = (
    "Reuse needs a genuine shared PREFIX. Editing the system prompt, adding or reordering a tool "
    "definition, or re-rendering repository context at the top of the prompt invalidates every "
    "cached token after the change — the cache does not degrade there, it goes to zero.",
    "--cache-reuse recovers tokens by SHIFTING cached KV to a new position, which re-applies the "
    "positional rotation. Recovered tokens are numerically close to, but not bit-identical with, a "
    "fresh prefill, and llama.cpp falls back to recomputation for model classes where shifting is "
    "not valid. It is a throughput optimisation, not a semantics-preserving one.",
    "--slot-save-path only ENABLES persistence: it exposes the save/restore endpoints. The server "
    "does not save or restore on its own — a client has to call them. ForgeLoop configuring the "
    "path is a precondition, not the feature.",
    "A saved slot is tied to the exact model, quantization, KV cache types, per-slot window and "
    "cache layout that produced it. ForgeLoop enforces that by NAMING the directory after a "
    "signature digest, so a changed configuration finds nothing rather than finding the wrong "
    "thing; stale_signature_dirs() reports what a change orphaned.",
    "Saved slot files are derived from real conversations, are not encrypted, and live in the fleet "
    "cache. Treat them exactly as sensitively as the prompts that produced them.",
    "No cache HIT RATE has been measured, here or anywhere, by this repository. Every saving this "
    "module quantifies is 'what one avoided prefill is worth', multiplied by nothing.",
)


@dataclass(frozen=True)
class PromptCacheConfig:
    """The prompt-cache decision for one (model, config, machine, workload), with its arithmetic.

    Everything a caller needs is a field, and everything a user needs is in :func:`explain`. The
    separation matters: :meth:`extra_flags` must be droppable into
    :attr:`~forgeloop.fleet.types.InferenceConfig.extra` without any prose attached, and the prose
    must exist without being parsed back out of a command line.

    ``prefill_basis`` is the provenance discipline this package runs on, applied to the one number
    that turns byte counts into a claim about time:

    * ``"measured"`` — a :class:`~forgeloop.fleet.types.BenchmarkResult` from this machine and this
      model supplied it. :func:`explain` states the saving as a fact.
    * ``"estimated"`` — an analytic or learned :class:`~forgeloop.fleet.types.PerfPrediction`
      supplied it. :func:`explain` says ESTIMATE, in those words, and points at ``fleet bench``.
    * ``"unknown"`` — nothing supplied it. :func:`explain` reports token counts and bytes and
      **states no time at all**, because a made-up rate is exactly the thing this repository will
      not ship."""

    workload: Workload
    model: str
    cache_reuse: int
    slot_save: bool
    slot_save_path: str
    slot_dir_budget_bytes: int
    slot_entry_bytes: int
    max_slot_entries: int
    disk_free_bytes: int
    parallel: int
    requested_parallel: int
    cont_batching: bool
    keep: int
    kv_unified: bool
    swa_full: bool
    prefix_tokens: int
    prefix_tokens_measured: bool
    prefill_tps: Optional[float]
    prefill_basis: str
    slots: SlotArithmetic
    signature: SlotSignature
    reasons: Tuple[str, ...] = ()
    notes: Tuple[str, ...] = ()
    limits: Tuple[str, ...] = LIMITS

    @property
    def aggregate_context(self) -> int:
        """The ``-c`` value a launcher must pass: ``granted slots * per-slot context``.

        Spelled out because it is the single most common way a multi-slot llama.cpp configuration
        goes wrong. ``-c`` is the aggregate; the slots divide it. Launching with the per-slot number
        gives every slot ``context / parallel`` tokens, which is a silently truncated window, not an
        error."""
        return int(self.slots.aggregate_context)

    def extra_flags(self) -> Dict[str, str]:
        """This decision as ``InferenceConfig.extra`` entries, ready for ``build_argv``.

        Literal llama.cpp spellings, with one exception that is not one:
        :func:`forgeloop.fleet.runtimes.llamacpp.build_argv` reserves the bare key ``"parallel"`` and
        emits ``--parallel``/``-np`` from it after checking which spelling the build knows, so the
        slot count is stored under that key rather than as a dashed flag. Everything else goes
        through the dashed passthrough, which gates each flag against the build's own ``--help`` —
        so a build without ``--cache-reuse`` drops it with a message instead of failing to start.

        Boolean switches are stored with an empty value, the convention ``extra`` already uses."""
        flags: Dict[str, str] = {"parallel": str(int(self.parallel))}
        if self.cache_reuse > 0:
            flags["--cache-reuse"] = str(int(self.cache_reuse))
        if self.slot_save and self.slot_save_path:
            flags["--slot-save-path"] = str(self.slot_save_path)
        if self.cont_batching:
            flags["--cont-batching"] = ""
        if self.keep != 0:
            flags["--keep"] = str(int(self.keep))
        if self.kv_unified:
            flags["--kv-unified"] = ""
        if self.swa_full:
            flags["--swa-full"] = ""
        return flags

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _prefill_provenance(
    bench: Optional[BenchmarkResult],
    prediction: Optional[PerfPrediction],
) -> Tuple[Optional[float], str]:
    """``(prefill_tps, basis)`` from whatever evidence exists, best evidence first.

    A benchmark wins over a prediction, and only a benchmark that actually ran (``ok``), produced
    sane output (``sane``) and reported a positive rate counts — a failed run's zero is not a
    measurement of anything. A prediction contributes its own ``basis``, so a future learned
    predictor is reported as ``"estimated"`` rather than being quietly promoted to fact; only
    ``basis == "measured"`` on the prediction itself is treated as measured, because that is what
    the field means in :class:`~forgeloop.fleet.types.PerfPrediction`.

    Returns ``(None, "unknown")`` when there is no evidence. That is a real state and the output
    must show it rather than substituting a plausible number."""
    if bench is not None and bench.ok and bench.sane and float(bench.prefill_tps) > 0.0:
        return float(bench.prefill_tps), "measured"
    if prediction is not None and float(prediction.prefill_tps) > 0.0:
        basis = "measured" if str(prediction.basis) == "measured" else "estimated"
        return float(prediction.prefill_tps), basis
    return None, "unknown"


def cache_config(
    model: ModelProfile,
    config: InferenceConfig,
    hardware: HardwareProfile,
    workload: "Workload | str" = Workload.AGENT,
    *,
    prefix_tokens: Optional[int] = None,
    slots: Optional[int] = None,
    bench: Optional[BenchmarkResult] = None,
    prediction: Optional[PerfPrediction] = None,
    sliding_window: bool = False,
    runtime_version: str = "",
    available_flags: Optional[Sequence[str]] = None,
    root: Optional[Path] = None,
    env: Optional[EnvMap] = None,
) -> PromptCacheConfig:
    """Decide the prompt-cache configuration: reuse chunk, persistence, slot count, and why.

    **The order of operations, because each step constrains the next.**

    1. **Resolve the workload profile** (:data:`WORKLOADS`). This fixes the *intent* — how many
       slots to ask for, whether persistence is wanted, whether KV shifting is appropriate at all —
       and nothing later may override the intent silently; it may only refuse it loudly.
    2. **Solve the slot count** against real memory (:func:`solve_slots`), which calls
       :func:`forgeloop.fleet.memory.estimate` per candidate and therefore cannot disagree with the
       estimator. A request for more slots than fit is *reduced*, with the arithmetic recorded on
       :attr:`PromptCacheConfig.slots`. This is the step that prevents the failure this module was
       written to prevent: a server that OOMs on its second concurrent request.
    3. **Price persistence.** One entry costs :func:`slot_entry_bytes` (the KV of the prefix, from
       ``memory.kv_cache_bytes``, plus a header). The directory may occupy :func:`disk_budget`. If
       the budget cannot hold a single entry, persistence is REFUSED with that reason rather than
       enabled into a directory that would thrash.
    4. **Compute the signature** (:class:`SlotSignature`) and put the save path under
       ``<cache_root>/slots/<digest>``, which is what makes invalidation automatic.

    **Parameters that change the honesty of the output.** ``prefix_tokens`` overrides the workload's
    named prior with a real count and flips ``prefix_tokens_measured`` to True. ``bench`` and
    ``prediction`` supply the prefill rate and its provenance; with neither, :func:`explain` reports
    no time saving at all rather than inventing one.

    ``sliding_window`` must be passed by a caller that knows the model uses sliding-window attention,
    because :class:`~forgeloop.fleet.types.ModelProfile` does not currently record it. When True,
    ``--swa-full`` is recommended, and a note explains the consequence in both directions: without
    it, out-of-window KV is not retained and a long cached prefix cannot be restored; with it, the
    cache is sized at the full window — which is what
    :func:`forgeloop.fleet.memory.kv_cache_bytes` assumes anyway, so the memory figures here are
    already the full-cache figures and enabling the flag costs nothing *relative to this plan*.

    ``config.context`` is read as the **per-slot** window throughout. The launcher's ``-c`` is
    :attr:`PromptCacheConfig.aggregate_context`; :func:`apply_to_config` sets it.

    Raises :class:`FleetError` for an unknown workload name or a non-positive context. It does not
    raise for a configuration that does not fit — that is an answer, and it comes back as
    ``slots.single_slot_fits == False`` with a reason."""
    wl = Workload.parse(workload)
    profile = WORKLOADS[wl]
    reasons: List[str] = [f"workload {wl.value}: {profile.why}"]
    notes: List[str] = []

    if int(config.context) <= 0:
        raise FleetError(f"promptcache: context must be >= 1 (got {config.context})")

    # -- prompt shape --------------------------------------------------------------------------
    window = int(config.context)
    measured_prefix = prefix_tokens is not None and int(prefix_tokens) > 0
    prefix_raw = int(prefix_tokens) if measured_prefix else int(profile.prefix_tokens)
    prefix_raw = max(0, prefix_raw)
    prefix = min(prefix_raw, window)
    if not measured_prefix:
        notes.append(
            f"the {prefix_raw}-token stable prefix is a NAMED PRIOR for the {wl.value} workload, "
            f"not a measurement; pass prefix_tokens= with a real tokenized count to replace it"
        )
    if prefix_raw > window:
        reasons.append(
            f"the {'measured' if measured_prefix else 'assumed'} prefix of {prefix_raw} tokens "
            f"does not fit the {window}-token per-slot window: at most the first {window} tokens "
            f"could ever be cached, and the window — not the cache — is the thing to change"
        )
    elif prefix > 0 and prefix >= window:
        reasons.append(
            f"the prefix fills the entire {window}-token window, leaving no room for a "
            f"conversation: context shifting will have nothing it is allowed to discard"
        )

    # -- slots ---------------------------------------------------------------------------------
    requested = slots if slots is not None else _requested_parallel(config)
    if requested is None:
        requested = profile.slots
    arithmetic = solve_slots(
        model, config, hardware, int(requested), prefix_tokens=prefix
    )
    reasons.append(arithmetic.reason)
    notes.extend(arithmetic.notes)

    # -- reuse ---------------------------------------------------------------------------------
    cache_reuse = int(profile.cache_reuse)
    if cache_reuse > 0 and not _flag_available("--cache-reuse", available_flags):
        cache_reuse = 0
        notes.append(
            "this llama.cpp build does not list --cache-reuse, so KV shifting is off; exact-prefix "
            "reuse within a slot still happens and costs nothing"
        )
    elif cache_reuse == 0 and wl == Workload.BATCH:
        reasons.append(
            "--cache-reuse is 0 (off) for this workload by design, not by omission: see the "
            "workload rationale above"
        )

    # -- persistence ---------------------------------------------------------------------------
    signature = slot_signature(
        model,
        config,
        kv_unified=False,
        swa_full=bool(sliding_window),
        runtime_version=runtime_version,
    )
    directory = slot_dir(signature, root, env)
    budget = disk_budget(hardware)
    entry = slot_entry_bytes(model, config, prefix)
    max_entries = (budget // entry) if entry > 0 else 0

    slot_save = bool(profile.slot_save)
    save_path = ""
    if slot_save and not _flag_available("--slot-save-path", available_flags):
        slot_save = False
        reasons.append(
            "slot persistence is off: this llama.cpp build does not list --slot-save-path"
        )
    elif slot_save and budget <= 0:
        slot_save = False
        reasons.append(
            f"slot persistence is off: after a {fmt_bytes(DISK_RESERVE_BYTES)} reserve there is no "
            f"room for a bounded cache on a volume with {fmt_bytes(free_disk_bytes(hardware))} "
            f"free. A cache that cannot be bounded is a disk-full incident with a delay on it"
        )
    elif slot_save and max_entries < 1:
        slot_save = False
        reasons.append(
            f"slot persistence is off: one saved slot of {prefix} tokens costs "
            f"{fmt_bytes(entry)} and the whole budget is {fmt_bytes(budget)}. A cache too small "
            f"for one entry does not store less, it thrashes — every save evicts the previous one "
            f"and no restore ever hits. Shorten the context or quantize the KV cache "
            f"(-ctk q8_0 -ctv q8_0 nearly halves this) to make it fit"
        )
    elif slot_save:
        save_path = str(directory)
        reasons.append(
            f"slot persistence is on at {directory}: one saved slot of {prefix} tokens costs "
            f"{fmt_bytes(entry)}, the budget is {fmt_bytes(budget)}, so at most {max_entries} "
            f"entries are kept and the oldest are pruned first"
        )
        notes.append(
            "--slot-save-path only exposes the save/restore endpoints; a client still has to call "
            "them. ForgeLoop bounds the directory, it does not populate it"
        )

    # -- sliding window ------------------------------------------------------------------------
    swa_full = False
    if sliding_window:
        if _flag_available("--swa-full", available_flags):
            swa_full = True
            reasons.append(
                "--swa-full: on a sliding-window model llama.cpp keeps only the window's KV by "
                "default, which caps how much of a prefix can be reused or restored. The flag "
                "keeps the full cache. It costs nothing relative to the figures above because "
                "memory.kv_cache_bytes already sizes every layer at the full context — the saving "
                "it forgoes is one this planner never counted"
            )
        else:
            notes.append(
                "this model uses sliding-window attention and this build does not list --swa-full, "
                "so cached prefixes longer than the attention window cannot be reused or restored"
            )

    # -- continuous batching --------------------------------------------------------------------
    cont_batching = bool(profile.cont_batching) and arithmetic.granted > 1
    if cont_batching and not _flag_available("--cont-batching", available_flags):
        cont_batching = False
        notes.append("this build does not list --cont-batching; slots will be served in turn")
    elif cont_batching:
        notes.append(
            "--cont-batching is emitted explicitly even though recent llama-server builds enable "
            "it by default: a configuration that depends on a default which has changed once "
            "already is a configuration that will change under the user without a diff"
        )

    # -- keep ------------------------------------------------------------------------------------
    keep = int(profile.keep)
    if wl == Workload.AGENT:
        keep = prefix
        reasons.append(
            f"--keep {keep}: when the window fills, context shifting must discard old conversation "
            f"turns and never the instructions and tool definitions at the head of the prompt — "
            f"which would both break the agent and destroy the cached prefix in the same step"
        )
    if keep != 0 and not _flag_available("--keep", available_flags):
        keep = 0
        notes.append("this build does not list --keep; the head of the prompt is not protected")

    prefill_tps, basis = _prefill_provenance(bench, prediction)
    if basis == "estimated":
        notes.append(
            "the prefill rate below is an ESTIMATE from the analytic predictor, not a measurement; "
            "run `forgeloop fleet bench` to replace it with this machine's real number"
        )
    elif basis == "unknown":
        notes.append(
            "no prefill rate is available for this model on this machine, so no time saving is "
            "stated: this module reports bytes and tokens it can compute and refuses to convert "
            "them into seconds it cannot"
        )

    return PromptCacheConfig(
        workload=wl,
        model=_model_label(model),
        cache_reuse=cache_reuse,
        slot_save=slot_save,
        slot_save_path=save_path,
        slot_dir_budget_bytes=int(budget),
        slot_entry_bytes=int(entry),
        max_slot_entries=int(max_entries),
        disk_free_bytes=free_disk_bytes(hardware),
        parallel=int(arithmetic.granted),
        requested_parallel=int(arithmetic.requested),
        cont_batching=cont_batching,
        keep=int(keep),
        kv_unified=False,
        swa_full=swa_full,
        prefix_tokens=int(prefix),
        prefix_tokens_measured=bool(measured_prefix),
        prefill_tps=prefill_tps,
        prefill_basis=basis,
        slots=arithmetic,
        signature=signature,
        reasons=tuple(reasons),
        notes=tuple(notes),
        limits=LIMITS,
    )


def apply_to_config(config: InferenceConfig, plan: PromptCacheConfig) -> InferenceConfig:
    """``config`` with the plan's flags merged in and ``context`` set to the AGGREGATE window.

    **Read this before re-estimating the result.** llama.cpp's ``-c`` is the aggregate context that
    the ``--parallel`` slots divide between them, so a launcher that wants N slots of C tokens must
    pass ``-c N*C``. That is what this function produces, and it is therefore a **launch** config,
    not a planning one: feeding it back to :func:`forgeloop.fleet.memory.estimate` together with
    ``parallel=N`` would multiply the cache by N a second time. The planning form is the original
    config (per-slot ``context``) plus ``parallel``, which is exactly what :func:`solve_slots` used
    and what :attr:`SlotArithmetic.kv_bytes_total` reports.

    Existing ``extra`` keys are overwritten by the plan's, because the plan was solved against real
    memory and a stale hand-set ``parallel`` is the thing it was solving. Everything else in the
    config — model path, offload, cache types, flash attention — is left exactly as it was."""
    extra = dict(config.extra)
    extra.update(plan.extra_flags())
    return replace(config, context=int(plan.aggregate_context), extra=extra)


# =============================================================================================
# explain()
# =============================================================================================
def _int_str(n: int) -> str:
    """Thousands-separated integer, so a five-figure token count reads as one."""
    return f"{int(n):,}"


def explain(config: PromptCacheConfig) -> str:
    """The whole decision as user-facing text: what is cached, what it saves, what it costs.

    **The saving is quantified against the prefill rate, and the rate's provenance decides the
    wording.** With a measurement from this machine and this model the text states the time as a
    fact. With only a prediction the same sentence is prefixed ``ESTIMATE`` and points at
    ``fleet bench``. With neither, **no time is stated at all** — token counts and byte counts are
    reported and the conversion is refused, because a fabricated rate here would be a fabricated
    benchmark, which is the one thing this repository does not forgive.

    That last rule is why the correction described in the module docstring cost a paragraph of prose
    and not a single wrong number in the CLI: on a machine with no measured prefill rate this
    function has always refused to state a time, so the bad 0.38 tok/s figure lived in docstrings
    and never in output a user could act on.

    Deterministic and side-effect free: the same config always renders the same string, so it can be
    snapshot-tested and diffed between runs."""
    plan = config
    lines: List[str] = []
    lines.append(f"Prompt cache — {plan.workload.value} workload, {plan.model}")
    lines.append("")

    # -- what is cached -------------------------------------------------------------------------
    prefix_label = "measured" if plan.prefix_tokens_measured else "PRIOR, not measured"
    lines.append(
        f"  stable prefix     {_int_str(plan.prefix_tokens)} tokens ({prefix_label})"
    )
    if plan.cache_reuse > 0:
        lines.append(
            f"  --cache-reuse     {plan.cache_reuse}  (minimum chunk recovered by KV shifting "
            f"after the prompt diverges)"
        )
    else:
        lines.append("  --cache-reuse     0  (off — exact-prefix reuse only)")
    lines.append(
        f"  --parallel        {plan.parallel} of {plan.requested_parallel} requested"
        + ("" if plan.parallel == plan.requested_parallel else "  [REDUCED]")
    )
    lines.append(
        f"  KV cache          {fmt_bytes(plan.slots.kv_bytes_per_slot)} per slot x "
        f"{plan.parallel} = {fmt_bytes(plan.slots.kv_bytes_total)} at "
        f"{_int_str(plan.slots.per_slot_context)} tokens per slot"
    )
    lines.append(
        f"  launcher -c       {_int_str(plan.aggregate_context)}  (AGGREGATE: llama.cpp divides it "
        f"between the {plan.parallel} slot(s))"
    )
    if plan.keep != 0:
        keep_text = "all of the initial prompt" if plan.keep < 0 else f"{_int_str(plan.keep)} tokens"
        lines.append(f"  --keep            {plan.keep}  (retain {keep_text} when the window fills)")
    if plan.cont_batching:
        lines.append("  --cont-batching   on")
    if plan.swa_full:
        lines.append("  --swa-full        on  (sliding-window model: keep the full KV cache)")

    # -- persistence ----------------------------------------------------------------------------
    lines.append("")
    if plan.slot_save:
        lines.append(f"  --slot-save-path  {plan.slot_save_path}")
        lines.append(
            f"  disk budget       {fmt_bytes(plan.slot_dir_budget_bytes)} of "
            f"{fmt_bytes(plan.disk_free_bytes)} free; one saved slot is "
            f"{fmt_bytes(plan.slot_entry_bytes)}, so {plan.max_slot_entries} are kept and the "
            f"oldest are pruned first"
        )
    else:
        lines.append("  --slot-save-path  (persistence off)")

    # -- the saving, labelled by provenance -----------------------------------------------------
    lines.append("")
    if plan.prefill_tps is not None and plan.prefill_tps > 0.0 and plan.prefix_tokens > 0:
        seconds = plan.prefix_tokens / plan.prefill_tps
        rate = fmt_tps(plan.prefill_tps, 2)
        if plan.prefill_basis == "measured":
            lines.append(
                f"  At the MEASURED prefill rate of {rate} for this model on this machine, "
                f"re-prefilling {_int_str(plan.prefix_tokens)} tokens costs "
                f"{human_duration(seconds)} — on every turn that does not hit the cache."
            )
            if plan.prefill_tps < SLOW_PREFILL_TPS:
                lines.append(
                    "  Prefill this slow is why the cache dominates every decode optimisation "
                    "here: the prompt costs more than the answer."
                )
        else:
            lines.append(
                f"  ESTIMATE (not measured): at a predicted prefill rate of {rate}, re-prefilling "
                f"{_int_str(plan.prefix_tokens)} tokens would cost {human_duration(seconds)} per "
                f"uncached turn. Run `forgeloop fleet bench` to replace this with a real number."
            )
        if plan.cache_reuse > 0:
            chunk_seconds = plan.cache_reuse / plan.prefill_tps
            lines.append(
                f"  One recovered {plan.cache_reuse}-token chunk is worth "
                f"{human_duration(chunk_seconds)} at that rate, which is why the minimum chunk is "
                f"set where it is."
            )
    else:
        lines.append(
            f"  No prefill rate is available for this model on this machine, so no time saving is "
            f"stated. What is known: {_int_str(plan.prefix_tokens)} tokens of prefix and "
            f"{fmt_bytes(plan.slots.kv_bytes_per_slot)} of cache per slot."
        )

    # -- reasoning, notes, limits ----------------------------------------------------------------
    if plan.reasons:
        lines.append("")
        lines.append("Why:")
        for reason in plan.reasons:
            lines.append(f"  * {reason}")
    if plan.notes:
        lines.append("")
        lines.append("Notes:")
        for note in plan.notes:
            lines.append(f"  * {note}")
    if plan.limits:
        lines.append("")
        lines.append("Limits:")
        for limit in plan.limits:
            lines.append(f"  * {limit}")

    lines.append("")
    lines.append(
        f"  cache signature   {plan.signature.digest} "
        f"(model, quant, KV geometry, cache types, window, layout, build — a change to any of "
        f"these invalidates every saved slot)"
    )
    return "\n".join(lines)


__all__ = [
    "AGENT_PREFIX_TOKENS_PRIOR",
    "AGENT_SLOTS",
    "BATCH_MAX_SLOTS",
    "BATCH_PREFIX_TOKENS_PRIOR",
    "CACHE_REUSE_AGENT",
    "CACHE_REUSE_BATCH",
    "CACHE_REUSE_CHAT",
    "CHAT_PREFIX_TOKENS_PRIOR",
    "DISK_BUDGET_CAP_BYTES",
    "DISK_BUDGET_FLOOR_BYTES",
    "DISK_BUDGET_FRACTION",
    "DISK_RESERVE_BYTES",
    "KEEP_ALL",
    "LIMITS",
    "SIGNATURE_FILENAME",
    "SLOTS_DIRNAME",
    "SLOT_FILE_OVERHEAD_BYTES",
    "SLOW_PREFILL_TPS",
    "WORKLOADS",
    "PromptCacheConfig",
    "PruneResult",
    "SlotArithmetic",
    "SlotFile",
    "SlotSignature",
    "Workload",
    "WorkloadProfile",
    "apply_to_config",
    "cache_config",
    "disk_budget",
    "ensure_slot_dir",
    "explain",
    "free_disk_bytes",
    "is_valid_for",
    "plan_prune",
    "prune_slot_cache",
    "read_signature",
    "scan_slot_cache",
    "signature_path",
    "slot_dir",
    "slot_entry_bytes",
    "slot_signature",
    "slots_root",
    "solve_slots",
    "stale_signature_dirs",
    "write_signature",
]
