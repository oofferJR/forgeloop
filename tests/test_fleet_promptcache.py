"""Batch-15: prefix / prompt caching (``forgeloop/fleet/promptcache.py``).

Hermetic and fast by construction: no GPU, no llama.cpp binary, no model file, no network. The only
filesystem contact is ``tmp_path``, and the two functions that touch it (:func:`~forgeloop.fleet.
promptcache.scan_slot_cache`, :func:`~forgeloop.fleet.promptcache.prune_slot_cache`) are split from
the pure decision they wrap so the policy itself is tested as a function over records.

The invariants asserted here are the ones whose failure is SILENT on a real machine:

  * **Slot arithmetic.** ``--parallel N`` allocates N KV caches, so a slot count picked from
    anything other than the memory estimate produces a server that starts cleanly, answers the first
    request, and dies on the second — after the user has committed to it. The tests pin the solver's
    answer against the RTX-2060 fixture in both directions: the granted count fits and one more does
    not, and every byte count it reports is asserted to be *the same number*
    :func:`forgeloop.fleet.memory.kv_cache_bytes` produces. That last assertion is the point of the
    file. This repository has been bitten by a duplicated KV formula before, and a test that merely
    checked "the number looks plausible" is what let that happen.
  * **Three workloads, three different answers.** A profile table is only worth having if the rows
    differ, so the suite asserts they differ on the axes that matter (reuse chunk, persistence, slot
    count, ``--keep``) rather than asserting each row's literal value — which would be a change
    detector, not a test. It also asserts every row carries the justification the module promises,
    because ``explain()`` renders those strings verbatim to a user.
  * **The disk budget is a bound, not a suggestion.** A slot cache is measured in gigabytes per
    conversation on a 30B model and this machine has ~28 GB free. The tests cover the ordinary case,
    the cap, the almost-full disk, and the pathological one — a budget too small for a single entry,
    which must be refused rather than enabled into a directory that thrashes.
  * **Invalidation is implemented, not merely documented.** Each field of the signature is changed in
    isolation and the digest must move; a directory whose name no longer matches must be rejected;
    and the orphan reporter must name what changed without deleting anything.
  * **Provenance in the user-facing text.** ``explain()`` must say MEASURED only when a real
    benchmark supplied the rate, must say ESTIMATE when only a prediction did, and must state **no
    time at all** when neither exists. Fabricating a benchmark is the one failure this repository
    does not forgive, and this is where that promise is enforced.

The model fixtures carry published architecture numbers and the real on-disk file sizes of the two
GGUFs this machine actually holds. Nothing in this file is a performance claim: the one throughput
figure that appears (0.38 tok/s prefill) is a SYNTHETIC slow rate fed in to exercise the "hours"
formatting branch — see ``SYNTHETIC_SLOW_PREFILL_TPS`` for why it is no longer described as a
measurement — and it is used only as an input, never asserted as an output.
"""
from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from forgeloop.fleet import memory as fm
from forgeloop.fleet import promptcache as pc
from forgeloop.fleet.runtimes.llamacpp import HelpCapabilities, build_argv
from forgeloop.fleet.types import (
    BenchmarkResult,
    CpuInfo,
    ExecutionMode,
    FleetError,
    GpuInfo,
    HardwareProfile,
    InferenceConfig,
    MemoryInfo,
    ModelProfile,
    PerfPrediction,
    StorageInfo,
)
from forgeloop.fleet.util import GIB, MIB


# =============================================================================================
# The machine this batch exists for
# =============================================================================================
def rtx2060(free_disk: int = 28 * GIB) -> HardwareProfile:
    """The ForgeLoop development box, to the numbers the profiler reports for it.

    RTX 2060 with 6 GB of VRAM, 31.8 GiB of RAM of which ~16 GiB is available, NVMe, and — the
    figure that drives every disk assertion below — roughly 28 GB free on the system volume. That is
    not a roomy machine, and a slot cache measured in gigabytes per conversation has to be bounded
    against it rather than against a workstation somebody else owns."""
    return HardwareProfile(
        cpu=CpuInfo(vendor="GenuineIntel", model="Intel Core i7", arch="x86_64",
                    physical_cores=6, logical_cores=12, flags={"avx2"}),
        memory=MemoryInfo(total_bytes=int(31.8 * GIB), available_bytes=16 * GIB, kind="ddr4"),
        gpus=[GpuInfo(index=0, vendor="NVIDIA", name="NVIDIA GeForce RTX 2060", backend="cuda",
                      vram_total_bytes=6 * GIB, vram_available_bytes=int(5.5 * GIB),
                      bandwidth_gbps=336.0, compute_capability="7.5")],
        storage=[StorageInfo(path="C:/", kind="nvme", free_bytes=int(free_disk),
                             total_bytes=476 * GIB)],
        os_name="Windows", os_version="10",
    )


def qwen3_4b() -> ModelProfile:
    """Qwen3-4B Q4_K_M — the small model actually on this machine's disk (2.3 GB).

    Published architecture numbers for the family; the file size is the real one. It fits entirely
    on a 6 GB card, which is what makes it the right fixture for slot arithmetic: the interesting
    behaviour lives in the window between "one slot fits comfortably" and "three do not"."""
    return ModelProfile(
        repo_id="Qwen/Qwen3-4B",
        name="Qwen3-4B",
        architecture="qwen3",
        kind="dense",
        params_total=4_022_000_000,
        n_layers=36,
        n_embd=2560,
        n_heads=32,
        n_kv_heads=8,
        head_dim=128,
        context_native=32768,
        vocab_size=151936,
        quant="q4_k_m",
        weights_bytes=int(2.3 * GIB),
        source="gguf",
    )


def qwen3_30b_a3b() -> ModelProfile:
    """Qwen3-Coder-30B-A3B-Instruct Q4_K_M — 17.28 GiB, the model this batch is really about.

    On a 6 GB card it cannot be fully resident, which makes it the fixture for the "even one slot
    does not fit" branch. Its KV geometry (48 layers, 4 KV heads, head dim 128) is also what makes
    the cache expensive per token, and that is the arithmetic the disk budget has to survive."""
    return ModelProfile(
        repo_id="Qwen/Qwen3-Coder-30B-A3B-Instruct",
        name="Qwen3-Coder-30B-A3B-Instruct",
        architecture="qwen3moe",
        kind="moe",
        params_total=30_532_000_000,
        params_active=3_300_000_000,
        n_layers=48,
        n_embd=2048,
        n_heads=32,
        n_kv_heads=4,
        head_dim=128,
        context_native=262144,
        vocab_size=151936,
        n_expert=128,
        n_expert_used=8,
        quant="q4_k_m",
        weights_bytes=int(17.28 * GIB),
        source="gguf",
    )


def cfg(**overrides) -> InferenceConfig:
    """A full-GPU config for the 4B: everything on the card, flash attention on, no mmap."""
    fields = dict(
        model_path="qwen3-4b.gguf",
        context=8192,
        gpu_layers=37,
        layers_total=36,
        batch=512,
        ubatch=512,
        flash_attn=True,
        mmap=False,
        mode=ExecutionMode.FULL_GPU,
    )
    fields.update(overrides)
    return InferenceConfig(**fields)


#: A SYNTHETIC slow prefill rate, fed to ``explain()`` as if a benchmark had produced it. Used ONLY
#: as an input; nothing in this suite asserts a throughput, and this number is not a claim about any
#: machine.
#:
#: It was 0.38 tok/s and was described here as "the real prefill rate measured on this box for the
#: 30B under ``--cpu-moe --no-mmap``". It was neither: re-measurement puts that placement's prefill
#: at 231.6 tok/s, and the configuration the figure was attributed to does not load on this machine
#: at all. The VALUE is kept because a slow rate is what exercises the "hours" formatting branch and
#: the hours branch is worth a test; the LABEL is corrected, which is the whole point.
SYNTHETIC_SLOW_PREFILL_TPS = 0.38
MEASURED_PREFILL_TPS = SYNTHETIC_SLOW_PREFILL_TPS  # legacy name, kept for readers of old diffs


def measured_bench(tps: float = SYNTHETIC_SLOW_PREFILL_TPS) -> BenchmarkResult:
    return BenchmarkResult(prefill_tps=tps, decode_tps=2.08, ok=True, sane=True, samples=3)


def analytic_prediction(tps: float = 12.0) -> PerfPrediction:
    return PerfPrediction(prefill_tps=tps, decode_tps=20.0, basis="analytic", confidence=0.4)


def _fits(model, config, hardware, slots) -> bool:
    """Would ``slots`` slots of this configuration fit, per the estimator and the fleet margins?

    Written out here rather than imported from the module under test on purpose: if the solver and
    this helper ever disagree, the disagreement is the bug, and a test that reused the solver's own
    private predicate could not see it."""
    from forgeloop.fleet.feasibility import usable_ram_bytes, usable_vram_bytes

    extra = {k: v for k, v in config.extra.items() if k not in ("parallel", "np", "n_parallel")}
    extra["parallel"] = str(slots)
    est = fm.estimate(model, replace(config, extra=extra), hardware)
    if est.breakdown.get("unified_memory", 0):
        return est.vram_bytes + est.ram_bytes <= usable_ram_bytes(hardware)
    return (est.vram_bytes <= usable_vram_bytes(hardware)
            and est.ram_bytes <= usable_ram_bytes(hardware))


# =============================================================================================
# Slot arithmetic — the trap this module exists to not fall into
# =============================================================================================
class TestSlotArithmetic:
    """``--parallel N`` allocates N caches. Refusing N is better than OOMing at request N."""

    def test_kv_per_slot_is_memory_kv_cache_bytes_not_a_second_formula(self):
        """The reported per-slot cache must be the SAME number ``memory.kv_cache_bytes`` produces.

        Not "close to", not "within a percent". A duplicated KV formula has already cost this
        repository once; the fix was to have exactly one, and this assertion is what keeps it."""
        model, config, hardware = qwen3_4b(), cfg(), rtx2060()
        plan = pc.solve_slots(model, config, hardware, 1)
        assert plan.kv_bytes_per_slot == fm.kv_cache_bytes(
            model, config.context,
            kv_bits_k=config.cache_type_k, kv_bits_v=config.cache_type_v, parallel=1,
        )

    def test_kv_total_is_memory_kv_cache_bytes_at_the_granted_slot_count(self):
        """And the total is the same function at ``parallel=granted`` — not per-slot times N.

        The distinction is real: ``kv_cache_bytes`` rounds a partial byte up once over the whole
        allocation, so multiplying a rounded per-slot figure is not guaranteed to agree with it."""
        model, config, hardware = qwen3_4b(), cfg(context=4096), rtx2060()
        plan = pc.solve_slots(model, config, hardware, 4)
        assert plan.granted >= 1
        assert plan.kv_bytes_total == fm.kv_cache_bytes(
            model, config.context,
            kv_bits_k=config.cache_type_k, kv_bits_v=config.cache_type_v,
            parallel=plan.granted,
        )

    def test_the_granted_count_fits_and_one_more_does_not(self):
        """The solver's answer is maximal, checked against the estimator in BOTH directions.

        A solver that only guaranteed "fits" could return 1 forever and pass; a solver that only
        guaranteed "maximal" could return a count that OOMs. Both halves are asserted."""
        model, config, hardware = qwen3_4b(), cfg(context=8192), rtx2060()
        plan = pc.solve_slots(model, config, hardware, 8)
        assert _fits(model, config, hardware, plan.granted)
        if plan.granted < plan.requested:
            assert not _fits(model, config, hardware, plan.granted + 1)

    def test_slots_are_refused_rather_than_granted_into_an_oom(self):
        """Eight slots of an 8192-token window do not fit a 6 GB card, and the answer says so."""
        model, config, hardware = qwen3_4b(), cfg(context=8192), rtx2060()
        plan = pc.solve_slots(model, config, hardware, 8)
        assert plan.requested == 8
        assert plan.granted < 8
        assert plan.refused == 8 - plan.granted
        assert "OOM" in plan.reason

    def test_a_generous_budget_grants_every_requested_slot(self):
        """With the memory constraint removed the request is met exactly — no hidden policy cap.

        This is the control for the test above: it proves the refusal came from arithmetic and not
        from a clamp somewhere in the solver."""
        model, config, hardware = qwen3_4b(), cfg(context=4096), rtx2060()
        plan = pc.solve_slots(
            model, config, hardware, 6, vram_budget=64 * GIB, ram_budget=256 * GIB
        )
        assert plan.granted == 6
        assert plan.refused == 0
        assert plan.single_slot_fits

    def test_more_budget_never_grants_fewer_slots(self):
        """Monotonicity. A property of the algorithm, so it is swept rather than spot-checked."""
        model, config, hardware = qwen3_4b(), cfg(context=4096), rtx2060()
        previous = 0
        for gib in (4, 6, 8, 12, 16, 24, 32):
            plan = pc.solve_slots(
                model, config, hardware, 8, vram_budget=gib * GIB, ram_budget=256 * GIB
            )
            assert plan.granted >= previous, f"{gib} GiB granted fewer slots than the step before"
            previous = plan.granted

    def test_a_configuration_that_does_not_fit_at_all_is_reported_not_rounded(self):
        """A 17.28 GiB model fully offloaded to a 6 GB card fails at ONE slot, and says which.

        The granted count stays 1 rather than dropping to 0, because 0 slots is not a runnable
        server: the honest report is "this configuration does not fit", and the repair belongs to
        feasibility, not to the slot solver."""
        model, config, hardware = qwen3_30b_a3b(), cfg(
            model_path="qwen3-30b.gguf", layers_total=48, gpu_layers=49, context=8192
        ), rtx2060()
        plan = pc.solve_slots(model, config, hardware, 2)
        assert plan.granted == 1
        assert plan.single_slot_fits is False
        assert "even ONE slot does not fit" in plan.reason
        assert "shorten the context" in plan.reason

    def test_the_aggregate_context_is_the_launcher_number(self):
        """``-c`` is aggregate: N slots of C tokens need ``-c N*C``, and the plan carries it."""
        model, config, hardware = qwen3_4b(), cfg(context=4096), rtx2060()
        plan = pc.solve_slots(
            model, config, hardware, 3, vram_budget=64 * GIB, ram_budget=256 * GIB
        )
        assert plan.granted == 3
        assert plan.per_slot_context == 4096
        assert plan.aggregate_context == 3 * 4096

    def test_the_unified_alternative_is_bounded_by_the_prefix_not_by_optimism(self):
        """``--kv-unified`` shares cells; it does not create them.

        A pool of 32768 cells holds four 8192-token prefixes and no more, however many slots are
        declared. Asserting that bound is how the module avoids selling unified memory as free
        capacity."""
        model, config, hardware = qwen3_4b(), cfg(context=32768), rtx2060()
        plan = pc.solve_slots(
            model, config, hardware, 8,
            vram_budget=64 * GIB, ram_budget=256 * GIB, prefix_tokens=8192,
        )
        assert plan.max_slots_unified == 4
        assert any("contend" in n for n in plan.notes)

    def test_a_zero_context_is_refused_rather_than_sized(self):
        with pytest.raises(FleetError, match="context must be"):
            pc.solve_slots(qwen3_4b(), cfg(context=0), rtx2060(), 1)

    def test_the_slot_count_declared_in_extra_is_what_gets_solved(self):
        """A config that already asks for slots has that request solved, not the profile's default."""
        model, hardware = qwen3_4b(), rtx2060()
        config = cfg(context=4096, extra={"parallel": "5"})
        plan = pc.cache_config(model, config, hardware, "chat")
        assert plan.requested_parallel == 5


# =============================================================================================
# The three workload profiles
# =============================================================================================
class TestWorkloadProfiles:
    """Three workloads that want opposite things from the same flags."""

    def test_every_profile_carries_the_justification_explain_renders(self):
        """``why`` is user-facing text, not a comment. An empty one is a silent regression."""
        for workload, profile in pc.WORKLOADS.items():
            assert profile.workload == workload
            assert len(profile.why) > 120, f"{workload.value} has no real justification"
            assert profile.slots >= 1

    def test_the_three_workloads_produce_genuinely_different_configurations(self):
        """Different on the axes that matter, asserted as differences rather than as literals.

        Pinning each row's exact value would make this a change detector. What must hold is that the
        table is not three names for one policy."""
        model, config, hardware = qwen3_4b(), cfg(context=32768), rtx2060()
        plans = {
            w: pc.cache_config(model, config, hardware, w)
            for w in (pc.Workload.CHAT, pc.Workload.AGENT, pc.Workload.BATCH)
        }
        reuse = {w: p.cache_reuse for w, p in plans.items()}
        assert len(set(reuse.values())) == 3, f"reuse chunks are not distinct: {reuse}"
        assert plans[pc.Workload.AGENT].slot_save is True
        assert plans[pc.Workload.CHAT].slot_save is False
        assert plans[pc.Workload.BATCH].slot_save is False
        assert plans[pc.Workload.CHAT].requested_parallel == 1
        assert plans[pc.Workload.AGENT].requested_parallel > 1
        assert plans[pc.Workload.BATCH].requested_parallel >= plans[pc.Workload.AGENT].requested_parallel

    def test_batch_turns_kv_shifting_off_by_design_and_says_so(self):
        """Zero is a decision here, not an omission, and the output has to distinguish those."""
        plan = pc.cache_config(qwen3_4b(), cfg(), rtx2060(), "batch")
        assert plan.cache_reuse == 0
        assert "--cache-reuse" not in plan.extra_flags()
        assert any("by design, not by omission" in r for r in plan.reasons)
        assert any("reproducib" in r.lower() for r in plan.reasons)

    def test_agent_persists_slots_and_protects_the_head_of_the_prompt(self):
        model, config, hardware = qwen3_4b(), cfg(context=32768), rtx2060()
        plan = pc.cache_config(model, config, hardware, "agent", prefix_tokens=10_000)
        assert plan.slot_save is True
        assert plan.slot_save_path
        assert plan.keep == 10_000
        assert plan.cache_reuse == pc.CACHE_REUSE_AGENT

    def test_chat_asks_for_one_slot_and_declines_persistence(self):
        plan = pc.cache_config(qwen3_4b(), cfg(), rtx2060(), "chat")
        assert plan.requested_parallel == 1
        assert plan.parallel == 1
        assert plan.slot_save is False
        assert plan.keep == pc.KEEP_ALL

    def test_workload_parse_accepts_synonyms_and_refuses_nonsense(self):
        assert pc.Workload.parse("interactive") is pc.Workload.CHAT
        assert pc.Workload.parse("coding-agent") is pc.Workload.AGENT
        assert pc.Workload.parse("eval") is pc.Workload.BATCH
        assert pc.Workload.parse(pc.Workload.AGENT) is pc.Workload.AGENT
        with pytest.raises(FleetError, match="unknown workload"):
            pc.Workload.parse("whatever")

    def test_a_build_without_a_flag_never_gets_it(self):
        """Capability gating: an old build gets no ``--cache-reuse`` and no persistence."""
        plan = pc.cache_config(
            qwen3_4b(), cfg(context=32768), rtx2060(), "agent",
            available_flags=("--ctx-size", "--parallel"),
        )
        assert plan.cache_reuse == 0
        assert plan.slot_save is False
        assert "--cache-reuse" not in plan.extra_flags()
        assert "--slot-save-path" not in plan.extra_flags()

    def test_the_flags_survive_the_real_command_builder(self):
        """The end-to-end promise: these ``extra`` entries become a real llama-server argv.

        ``build_argv`` gates every flag against a build's own ``--help``, so a spelling this module
        invented would be silently dropped there and nowhere else. Running the real builder is the
        only way to see that."""
        model, hardware = qwen3_4b(), rtx2060()
        config = cfg(context=32768)
        plan = pc.cache_config(model, config, hardware, "agent", prefix_tokens=4096)
        launch = pc.apply_to_config(config, plan)
        caps = HelpCapabilities.declared(
            ["--model", "-m", "--ctx-size", "-c", "--n-gpu-layers", "-ngl", "--parallel",
             "--cache-reuse", "--slot-save-path", "--cont-batching", "--keep", "--flash-attn"],
            valued=["--model", "-m", "--ctx-size", "-c", "--n-gpu-layers", "-ngl", "--parallel",
                    "--cache-reuse", "--slot-save-path", "--keep"],
            version="b10588",
        )
        result = build_argv(launch, caps)
        argv = result.argv
        assert "--cache-reuse" in argv
        assert argv[argv.index("--cache-reuse") + 1] == str(plan.cache_reuse)
        assert "--slot-save-path" in argv
        assert argv[argv.index("--slot-save-path") + 1] == plan.slot_save_path
        assert "--parallel" in argv
        assert argv[argv.index("--parallel") + 1] == str(plan.parallel)
        assert "--keep" in argv
        # Nothing this module emitted was rejected as unbuildable.
        assert not [d for d in result.dropped if "cache-reuse" in d or "slot-save-path" in d]

    def test_apply_to_config_sets_the_aggregate_context(self):
        """The launch config carries ``N * per-slot``, which is what ``-c`` means to llama.cpp."""
        model, hardware = qwen3_4b(), rtx2060()
        config = cfg(context=4096)
        plan = pc.cache_config(model, config, hardware, "batch")
        launch = pc.apply_to_config(config, plan)
        assert launch.context == plan.parallel * 4096
        assert launch.extra["parallel"] == str(plan.parallel)
        # The original is untouched: planning and launching are different objects.
        assert config.context == 4096
        assert "parallel" not in config.extra


# =============================================================================================
# Disk budget and pruning
# =============================================================================================
class TestDiskBudget:
    """A slot cache is gigabytes per conversation on a 30B. The bound is the whole feature."""

    def test_the_budget_on_this_machine_is_the_documented_arithmetic(self):
        """~28 GB free, minus a 10 GiB reserve, a quarter of the rest. Pinned as arithmetic."""
        hardware = rtx2060(free_disk=28 * GIB)
        expected = int((28 * GIB - pc.DISK_RESERVE_BYTES) * pc.DISK_BUDGET_FRACTION)
        assert pc.disk_budget(hardware) == expected
        assert pc.disk_budget(hardware) < pc.DISK_BUDGET_CAP_BYTES

    def test_a_roomy_workstation_is_capped(self):
        """Without the cap a 4 TB box accumulates hundreds of gigabytes nothing will restore."""
        assert pc.disk_budget(rtx2060(free_disk=4000 * GIB)) == pc.DISK_BUDGET_CAP_BYTES

    def test_an_almost_full_disk_gets_no_cache_at_all(self):
        """Below the floor the answer is zero, not "a very small cache".

        A budget of a few hundred megabytes against a cache whose entries are measured in gigabytes
        is not a small cache, it is a directory that writes continuously and never serves a hit."""
        assert pc.disk_budget(rtx2060(free_disk=10 * GIB + 512 * MIB)) == 0
        assert pc.disk_budget(rtx2060(free_disk=2 * GIB)) == 0
        assert pc.disk_budget(rtx2060(free_disk=pc.DISK_RESERVE_BYTES)) == 0

    def test_the_floor_is_inclusive_at_exactly_one_floor_of_budget(self):
        """The boundary is pinned so a later tweak to the fraction cannot move it unnoticed."""
        free = pc.DISK_RESERVE_BYTES + int(pc.DISK_BUDGET_FLOOR_BYTES / pc.DISK_BUDGET_FRACTION)
        assert pc.disk_budget(rtx2060(free_disk=free)) == pc.DISK_BUDGET_FLOOR_BYTES

    def test_no_detected_storage_means_no_budget(self):
        hardware = replace(rtx2060(), storage=[])
        assert pc.free_disk_bytes(hardware) == 0
        assert pc.disk_budget(hardware) == 0

    def test_an_entry_is_priced_with_the_estimator_not_a_guess(self):
        """One saved slot is the KV of the prefix plus a named header allowance."""
        model, config = qwen3_30b_a3b(), cfg(context=32768)
        entry = pc.slot_entry_bytes(model, config, 10_000)
        kv = fm.kv_cache_bytes(model, 10_000, kv_bits_k=config.cache_type_k,
                               kv_bits_v=config.cache_type_v, parallel=1)
        assert entry == kv + pc.SLOT_FILE_OVERHEAD_BYTES

    def test_quantizing_the_cache_shrinks_the_entry(self):
        """The trade the module prices rather than makes: q8_0 nearly halves the disk cost."""
        model = qwen3_30b_a3b()
        f16 = pc.slot_entry_bytes(model, cfg(context=32768), 10_000)
        q8 = pc.slot_entry_bytes(
            model, cfg(context=32768, cache_type_k="q8_0", cache_type_v="q8_0"), 10_000
        )
        assert q8 < f16
        assert q8 > f16 // 2

    def test_persistence_is_refused_when_the_budget_cannot_hold_one_entry(self, tmp_path):
        """A cache too small for one entry thrashes: every save evicts the previous one.

        The 30B's cache costs ~96 KiB per token, so a 10,000-token prefix on a nearly-full disk is
        the real version of this case, not a contrived one."""
        model = qwen3_30b_a3b()
        config = cfg(model_path="qwen3-30b.gguf", layers_total=48, gpu_layers=12,
                     context=32768, mode=ExecutionMode.HYBRID)
        hardware = rtx2060(free_disk=11 * GIB + pc.DISK_BUDGET_FLOOR_BYTES * 4)
        plan = pc.cache_config(model, config, hardware, "agent",
                               prefix_tokens=32768, root=tmp_path)
        assert plan.slot_save is False
        assert plan.slot_save_path == ""
        assert any("thrash" in r for r in plan.reasons)

    def test_persistence_is_refused_on_a_full_disk_with_the_reserve_named(self, tmp_path):
        plan = pc.cache_config(qwen3_4b(), cfg(context=32768), rtx2060(free_disk=6 * GIB),
                               "agent", root=tmp_path)
        assert plan.slot_save is False
        assert any("reserve" in r for r in plan.reasons)


class TestPruning:
    """Oldest-first, bounded, deterministic, and it never takes down a launch."""

    @staticmethod
    def _files(*sizes_and_times) -> list:
        return [
            pc.SlotFile(path=f"/slots/{name}", name=name, size_bytes=size, mtime_ns=mtime)
            for name, size, mtime in sizes_and_times
        ]

    def test_oldest_files_go_first_until_the_bound_holds(self):
        files = self._files(("c.bin", 100, 300), ("a.bin", 100, 100), ("b.bin", 100, 200))
        keep, remove = pc.plan_prune(files, 250)
        assert [f.name for f in remove] == ["a.bin"]
        assert [f.name for f in keep] == ["b.bin", "c.bin"]
        assert sum(f.size_bytes for f in keep) <= 250

    def test_a_cache_already_under_budget_is_left_alone(self):
        files = self._files(("a.bin", 10, 1), ("b.bin", 10, 2))
        keep, remove = pc.plan_prune(files, 1000)
        assert remove == ()
        assert len(keep) == 2

    def test_a_zero_budget_removes_everything(self):
        """A refused cache must not leave orphaned gigabytes behind."""
        files = self._files(("a.bin", 10, 1), ("b.bin", 10, 2))
        keep, remove = pc.plan_prune(files, 0)
        assert keep == ()
        assert len(remove) == 2

    def test_a_single_file_larger_than_the_budget_is_removed(self):
        """It cannot be kept without breaking the bound, and the bound is the promise."""
        files = self._files(("huge.bin", 10_000, 1))
        keep, remove = pc.plan_prune(files, 500)
        assert keep == ()
        assert [f.name for f in remove] == ["huge.bin"]

    def test_ties_in_mtime_break_on_name_so_the_order_is_deterministic(self):
        """Windows writes several files in one millisecond; without the tiebreak the order wobbles."""
        files = self._files(("b.bin", 100, 5), ("a.bin", 100, 5), ("c.bin", 100, 5))
        first = pc.plan_prune(files, 150)[1]
        second = pc.plan_prune(list(reversed(files)), 150)[1]
        assert [f.name for f in first] == [f.name for f in second] == ["a.bin", "b.bin"]

    def test_scan_skips_the_stamp_file_and_subdirectories(self, tmp_path):
        (tmp_path / "slot-0.bin").write_bytes(b"x" * 32)
        (tmp_path / pc.SIGNATURE_FILENAME).write_text("{}", encoding="utf-8")
        (tmp_path / "nested").mkdir()
        found = pc.scan_slot_cache(tmp_path)
        assert [f.name for f in found] == ["slot-0.bin"]

    def test_scan_of_a_missing_directory_is_empty_not_an_error(self, tmp_path):
        assert pc.scan_slot_cache(tmp_path / "nope") == ()

    def test_prune_deletes_from_the_real_filesystem_oldest_first(self, tmp_path):
        for index, name in enumerate(("old.bin", "mid.bin", "new.bin")):
            path = tmp_path / name
            path.write_bytes(b"x" * 1000)
            stamp = 1_000_000 + index * 10
            os.utime(path, ns=(stamp * 1_000_000_000, stamp * 1_000_000_000))
        result = pc.prune_slot_cache(tmp_path, 2500)
        assert [f.name for f in result.removed] == ["old.bin"]
        assert not (tmp_path / "old.bin").exists()
        assert (tmp_path / "new.bin").exists()
        assert result.bytes_after <= 2500
        assert result.freed_bytes == 1000

    def test_an_undeletable_file_is_reported_and_kept_not_raised(self, tmp_path):
        """A running server holds its slot file open on Windows. Housekeeping must not kill a launch."""
        (tmp_path / "locked.bin").write_bytes(b"x" * 4096)

        def refuse(path: Path) -> None:
            raise OSError(13, "in use by another process")

        result = pc.prune_slot_cache(tmp_path, 0, remover=refuse)
        assert result.removed == ()
        assert len(result.errors) == 1
        assert "locked.bin" in result.errors[0]
        assert result.bytes_after == 4096  # honest about what was really achieved
        assert (tmp_path / "locked.bin").exists()


# =============================================================================================
# Invalidation
# =============================================================================================
class TestInvalidation:
    """A saved slot belongs to exactly one configuration, and the check is code, not a comment."""

    @pytest.mark.parametrize(
        "what, model_kw, config_kw, sig_kw",
        [
            ("model", {"repo_id": "Qwen/Qwen3-8B"}, {}, {}),
            ("quant", {"quant": "q5_k_m"}, {}, {}),
            ("layers", {"n_layers": 40}, {}, {}),
            ("kv heads", {"n_kv_heads": 4}, {}, {}),
            ("head dim", {"head_dim": 64}, {}, {}),
            ("context", {}, {"context": 4096}, {}),
            ("K cache type", {}, {"cache_type_k": "q8_0"}, {}),
            ("V cache type", {}, {"cache_type_v": "q8_0"}, {}),
            ("kv-unified", {}, {}, {"kv_unified": True}),
            ("swa-full", {}, {}, {"swa_full": True}),
            ("runtime build", {}, {}, {"runtime_version": "b10999"}),
        ],
    )
    def test_every_signature_input_moves_the_digest(self, what, model_kw, config_kw, sig_kw):
        """Change any one of them in isolation and the saved slots must stop being found.

        Parametrized one field at a time on purpose: a signature that happened to hash the whole
        config would pass a bulk test while leaving one field genuinely uncovered."""
        base_model, base_config = qwen3_4b(), cfg()
        base = pc.slot_signature(base_model, base_config, runtime_version="b10588")
        other = pc.slot_signature(
            replace(base_model, **model_kw),
            replace(base_config, **config_kw),
            runtime_version=sig_kw.get("runtime_version", "b10588"),
            kv_unified=sig_kw.get("kv_unified", False),
            swa_full=sig_kw.get("swa_full", False),
        )
        assert other.digest != base.digest, f"{what} did not invalidate the cache"
        assert not other.matches(base)
        assert other.differences(base), f"{what} changed silently"

    def test_differences_names_the_field_in_english(self):
        model, config = qwen3_4b(), cfg()
        base = pc.slot_signature(model, config)
        moved = pc.slot_signature(model, replace(config, cache_type_k="q8_0"))
        diffs = moved.differences(base)
        assert len(diffs) == 1
        assert "K cache type" in diffs[0]
        assert "'f16' -> 'q8_0'" in diffs[0]

    def test_an_identical_configuration_is_stable_across_calls(self):
        """The digest is the directory name; a wobbling one would orphan the cache every launch."""
        model, config = qwen3_4b(), cfg()
        first = pc.slot_signature(model, config, runtime_version="b10588")
        second = pc.slot_signature(model, config, runtime_version="b10588")
        assert first.digest == second.digest
        assert first.matches(second)

    def test_moving_the_gguf_does_not_invalidate_gigabytes_of_cache(self):
        """Model identity is the repo id, not the path: a moved file has the same bytes."""
        model, config = qwen3_4b(), cfg()
        moved = replace(config, model_path="D:/elsewhere/qwen3-4b.gguf")
        assert pc.slot_signature(model, config).digest == pc.slot_signature(model, moved).digest

    def test_the_slot_directory_is_named_by_the_digest(self, tmp_path):
        signature = pc.slot_signature(qwen3_4b(), cfg())
        directory = pc.slot_dir(signature, root=tmp_path)
        assert directory.name == signature.digest
        assert directory.parent == tmp_path / pc.SLOTS_DIRNAME
        assert not directory.exists(), "path computation must not create anything"

    def test_ensure_slot_dir_creates_the_directory_and_stamps_it(self, tmp_path):
        signature = pc.slot_signature(qwen3_4b(), cfg(), runtime_version="b10588")
        directory = pc.ensure_slot_dir(signature, root=tmp_path)
        assert directory.is_dir()
        stamp = pc.read_signature(directory)
        assert stamp is not None and stamp.matches(signature)
        assert pc.is_valid_for(directory, signature)

    def test_a_renamed_directory_is_rejected(self, tmp_path):
        """The digest is the authority; a hand-copied directory must not be trusted."""
        signature = pc.slot_signature(qwen3_4b(), cfg())
        directory = pc.ensure_slot_dir(signature, root=tmp_path)
        renamed = directory.parent / "hand-copied"
        directory.rename(renamed)
        assert not pc.is_valid_for(renamed, signature)

    def test_a_stamp_from_another_configuration_is_rejected(self, tmp_path):
        signature = pc.slot_signature(qwen3_4b(), cfg())
        directory = pc.ensure_slot_dir(signature, root=tmp_path)
        other = pc.slot_signature(qwen3_4b(), cfg(cache_type_k="q8_0"))
        pc.write_signature(directory, other)
        assert not pc.is_valid_for(directory, signature)

    def test_a_missing_stamp_is_tolerated_when_the_digest_matches(self, tmp_path):
        """Losing an explanation must not throw away the gigabytes it explained."""
        signature = pc.slot_signature(qwen3_4b(), cfg())
        directory = pc.ensure_slot_dir(signature, root=tmp_path)
        pc.signature_path(directory).unlink()
        assert pc.read_signature(directory) is None
        assert pc.is_valid_for(directory, signature)

    def test_a_corrupt_stamp_reads_as_missing_rather_than_raising(self, tmp_path):
        signature = pc.slot_signature(qwen3_4b(), cfg())
        directory = pc.ensure_slot_dir(signature, root=tmp_path)
        pc.signature_path(directory).write_text("{not json", encoding="utf-8")
        assert pc.read_signature(directory) is None

    def test_from_dict_ignores_keys_a_newer_forgeloop_added(self, tmp_path):
        """A stamp must stay readable enough to be invalidated by an older build."""
        data = pc.slot_signature(qwen3_4b(), cfg()).to_dict()
        data["some_future_field"] = "value"
        restored = pc.SlotSignature.from_dict(data)
        assert restored.matches(pc.slot_signature(qwen3_4b(), cfg()))

    def test_stale_directories_are_named_with_reasons_and_nothing_is_deleted(self, tmp_path):
        """The orphan report explains; deleting another model's saved hours is not its call."""
        model, config = qwen3_4b(), cfg()
        old = pc.slot_signature(model, config, runtime_version="b10588")
        old_dir = pc.ensure_slot_dir(old, root=tmp_path)
        (old_dir / "slot-0.bin").write_bytes(b"x" * 16)

        new = pc.slot_signature(model, replace(config, cache_type_k="q8_0"),
                                runtime_version="b10588")
        pc.ensure_slot_dir(new, root=tmp_path)

        stale = pc.stale_signature_dirs(new, root=tmp_path)
        assert len(stale) == 1
        path, reasons = stale[0]
        assert path == old_dir
        assert any("K cache type" in r for r in reasons)
        assert old_dir.exists() and (old_dir / "slot-0.bin").exists()

    def test_stale_report_on_a_cold_cache_is_empty(self, tmp_path):
        signature = pc.slot_signature(qwen3_4b(), cfg())
        assert pc.stale_signature_dirs(signature, root=tmp_path) == ()

    def test_the_configured_save_path_is_the_signature_directory(self, tmp_path):
        model, config, hardware = qwen3_4b(), cfg(context=32768), rtx2060()
        plan = pc.cache_config(model, config, hardware, "agent", root=tmp_path)
        assert plan.slot_save is True
        assert Path(plan.slot_save_path) == pc.slot_dir(plan.signature, root=tmp_path)
        assert plan.signature.digest in plan.slot_save_path

    def test_changing_the_cache_type_moves_the_save_path(self, tmp_path):
        """The end-to-end invalidation: a different config looks somewhere else and finds nothing."""
        model, hardware = qwen3_4b(), rtx2060()
        a = pc.cache_config(model, cfg(context=32768), hardware, "agent", root=tmp_path)
        b = pc.cache_config(model, cfg(context=32768, cache_type_k="q8_0"), hardware, "agent",
                            root=tmp_path)
        assert a.slot_save_path != b.slot_save_path


# =============================================================================================
# explain() — provenance is the product
# =============================================================================================
class TestExplain:
    """Say MEASURED only when it was measured. Say nothing when nothing was."""

    def _plan(self, tmp_path, **kwargs):
        return pc.cache_config(
            qwen3_4b(), cfg(context=32768), rtx2060(), "agent",
            prefix_tokens=10_000, root=tmp_path, **kwargs
        )

    def test_a_real_benchmark_is_reported_as_measured(self, tmp_path):
        """A slow prefill rate over 10,000 tokens is hours, and with a benchmark behind it
        ``explain()`` is entitled to state that as a fact rather than as an estimate. The rate is
        synthetic; what is under test is the label and the conversion, not the number."""
        plan = self._plan(tmp_path, bench=measured_bench())
        assert plan.prefill_basis == "measured"
        text = pc.explain(plan)
        assert "MEASURED prefill rate of 0.38 tok/s" in text
        assert "ESTIMATE" not in text.split("Limits:")[0]
        assert "7h 18m" in text  # 10000 / 0.38 seconds

    def test_a_prediction_is_reported_as_an_estimate_and_points_at_bench(self, tmp_path):
        plan = self._plan(tmp_path, prediction=analytic_prediction())
        assert plan.prefill_basis == "estimated"
        text = pc.explain(plan)
        assert "ESTIMATE (not measured)" in text
        assert "forgeloop fleet bench" in text
        assert "MEASURED prefill rate" not in text

    def test_no_evidence_means_no_time_is_stated_at_all(self, tmp_path):
        """The refusal that matters. An invented rate here would be an invented benchmark."""
        plan = self._plan(tmp_path)
        assert plan.prefill_basis == "unknown"
        assert plan.prefill_tps is None
        text = pc.explain(plan)
        assert "No prefill rate is available" in text
        assert "tok/s" not in text
        assert "MEASURED prefill rate" not in text

    def test_a_failed_benchmark_is_not_a_measurement(self, tmp_path):
        """``ok=False`` is a run that did not happen. Its zero is not evidence of anything."""
        failed = BenchmarkResult(prefill_tps=0.0, decode_tps=0.0, ok=False, sane=False,
                                 error="server exited")
        plan = self._plan(tmp_path, bench=failed)
        assert plan.prefill_basis == "unknown"

    def test_an_insane_benchmark_is_not_a_measurement(self, tmp_path):
        """``sane=False`` means the server produced output the harness would not vouch for."""
        insane = BenchmarkResult(prefill_tps=9999.0, decode_tps=9999.0, ok=True, sane=False)
        plan = self._plan(tmp_path, bench=insane)
        assert plan.prefill_basis == "unknown"

    def test_a_learned_prediction_is_still_an_estimate(self, tmp_path):
        """Only ``basis == "measured"`` is a measurement; a fitted model is not promoted to fact."""
        learned = PerfPrediction(prefill_tps=30.0, decode_tps=25.0, basis="learned", confidence=0.8)
        plan = self._plan(tmp_path, prediction=learned)
        assert plan.prefill_basis == "estimated"

    def test_an_assumed_prefix_is_labelled_a_prior_and_a_real_one_is_not(self, tmp_path):
        assumed = pc.cache_config(qwen3_4b(), cfg(context=32768), rtx2060(), "agent",
                                  root=tmp_path)
        assert assumed.prefix_tokens_measured is False
        assert "PRIOR, not measured" in pc.explain(assumed)
        assert any("NAMED PRIOR" in n for n in assumed.notes)

        real = pc.cache_config(qwen3_4b(), cfg(context=32768), rtx2060(), "agent",
                               prefix_tokens=6_500, root=tmp_path)
        assert real.prefix_tokens_measured is True
        assert real.prefix_tokens == 6_500
        text = pc.explain(real)
        assert "6,500 tokens (measured)" in text
        assert "PRIOR, not measured" not in text

    def test_a_prefix_longer_than_the_window_is_called_out(self, tmp_path):
        """A 10,000-token prefix does not fit an 8192-token slot, and the window is the fix."""
        plan = pc.cache_config(qwen3_4b(), cfg(context=8192), rtx2060(), "agent",
                               prefix_tokens=10_000, root=tmp_path)
        assert plan.prefix_tokens == 8192
        assert any("does not fit the 8192-token per-slot window" in r for r in plan.reasons)

    def test_explain_quantifies_what_one_recovered_chunk_is_worth(self, tmp_path):
        """The economics of ``--cache-reuse``: at the synthetic slow rate a 64-token chunk is
        minutes. At the rate actually measured on this box (231.6 tok/s prefill) the same chunk is
        0.28 s — the arithmetic under test is the same either way, which is the point of feeding the
        rate in rather than baking one into the module."""
        plan = self._plan(tmp_path, bench=measured_bench())
        text = pc.explain(plan)
        assert f"One recovered {plan.cache_reuse}-token chunk is worth" in text
        assert "2m 48s" in text  # 64 / 0.38 seconds

    def test_explain_reports_the_refusal_when_slots_were_reduced(self, tmp_path):
        plan = pc.cache_config(qwen3_4b(), cfg(context=32768), rtx2060(), "batch", root=tmp_path)
        text = pc.explain(plan)
        if plan.parallel < plan.requested_parallel:
            assert "[REDUCED]" in text

    def test_explain_always_carries_the_limits_and_the_signature(self, tmp_path):
        text = pc.explain(self._plan(tmp_path, bench=measured_bench()))
        assert "Limits:" in text
        for limit in pc.LIMITS:
            assert limit in text
        assert "shared PREFIX" in text
        assert "cache signature" in text

    def test_explain_names_the_aggregate_context_trap(self, tmp_path):
        text = pc.explain(self._plan(tmp_path))
        assert "AGGREGATE" in text

    def test_explain_is_deterministic(self, tmp_path):
        plan = self._plan(tmp_path, bench=measured_bench())
        assert pc.explain(plan) == pc.explain(plan)
        again = self._plan(tmp_path, bench=measured_bench())
        assert pc.explain(plan) == pc.explain(again)

    def test_the_plan_round_trips_through_json(self, tmp_path):
        """``to_dict`` is what a CLI ``--json`` mode and the config store would consume."""
        plan = self._plan(tmp_path, bench=measured_bench())
        blob = json.dumps(plan.to_dict(), default=str, sort_keys=True)
        data = json.loads(blob)
        assert data["parallel"] == plan.parallel
        assert data["slots"]["kv_bytes_total"] == plan.slots.kv_bytes_total
        assert data["signature"]["cache_type_k"] == "f16"
