"""Batch-15: the RAM-ceiling rule (forgeloop/fleet/residency.py) — the mmap decision.

This suite exists because of one measurement taken on the development box, and every test here is
ultimately about protecting it. Qwen3-Coder-30B-A3B-Instruct Q4_K_M (17.28 GiB) with ~16.1 GiB of
RAM available, identical flags otherwise, on ``--n-cpu-moe 42``: **11.2 tok/s prefill with mmap,
231.6 without** (and 1.68 against 2.08 on decode).
mmap does not fail when the file exceeds available memory. It maps it, pages it from NVMe forever,
and reports nothing — so the user sees a slow model, no error, and no way to find out why.

The same box also produced the negative result that forces a *third* state: the plain hybrid
placement with ``--no-mmap`` **would not start at all**, because it genuinely needed more RAM than
existed. "Tight" and "over" want opposite things from the user, so a two-state rule would tell
somebody to add a flag to a configuration that can only fail.

What is asserted here, in order of how much it would hurt to regress:

  1. The three states are produced at the right sizes, including the exact real case.
  2. The resident set is **not** the file size — GPU offload and expert placement mean most of a
     17.28 GiB file may never land in RAM, and judging on the file size would condemn a
     configuration that demonstrably runs.
  3. The thresholds are never silently consumed: the boundaries are exact, the reserve is never
     spent, and the named policy constants are really the things being consulted.
  4. ``recheck`` flips the decision when available memory moves, because it does move — between the
     plan and the launch, which is the only window that matters.
  5. The printed sentence names the real reason and cites only numbers this repository measured. A
     fabricated benchmark is the one thing this codebase does not forgive, so the tok/s figures that
     can appear in output are enumerated and pinned.

Hermetic and fast: no GPU, no model file, no subprocess, no network, no clock."""
from __future__ import annotations

import ast
import inspect
import re
from dataclasses import replace

import pytest

from forgeloop.fleet import memory as fm
from forgeloop.fleet import residency as fr
from forgeloop.fleet.types import (
    CpuInfo,
    ExecutionMode,
    FleetError,
    GpuInfo,
    HardwareProfile,
    InferenceConfig,
    MemoryEstimate,
    MemoryInfo,
    ModelProfile,
    RuntimeProfile,
    StorageInfo,
)
from forgeloop.fleet.util import GIB, MIB


# =============================================================================================
# Fixtures — this machine, and the model that produced the measurement
# =============================================================================================
def rtx2060(available: float = 16.1, total: float = 31.8, os_name: str = "Windows") -> HardwareProfile:
    """The development box: RTX 2060 6 GB, 31.8 GiB RAM of which ~16.1 GiB is available, NVMe.

    ``available`` is a parameter and not a constant on purpose — it is the one input to this module
    that moves between the plan and the launch, and half of this suite is about that."""
    return HardwareProfile(
        cpu=CpuInfo(vendor="GenuineIntel", physical_cores=6, logical_cores=12, flags={"avx2"}),
        memory=MemoryInfo(total_bytes=int(total * GIB), available_bytes=int(available * GIB),
                          kind="ddr4"),
        gpus=[GpuInfo(index=0, vendor="NVIDIA", name="NVIDIA GeForce RTX 2060", backend="cuda",
                      vram_total_bytes=6 * GIB, vram_available_bytes=5 * GIB)],
        storage=[StorageInfo(path="C:/", kind="nvme", free_bytes=200 * GIB, total_bytes=900 * GIB)],
        os_name=os_name,
    )


def qwen3_coder_30b() -> ModelProfile:
    """Qwen3-Coder-30B-A3B-Instruct Q4_K_M — the 17.28 GiB file that is actually on this disk."""
    return ModelProfile(
        name="qwen3-coder-30b-a3b-instruct", repo_id="Qwen/Qwen3-Coder-30B-A3B-Instruct-GGUF",
        kind="moe", n_layers=48, n_heads=32, n_kv_heads=4, head_dim=128, n_embd=2048,
        vocab_size=151936, params_total=30_500_000_000, params_active=3_300_000_000,
        n_expert=128, n_expert_used=8, quant="q4_k_m", context_native=262144,
        weights_bytes=int(17.28 * GIB), source="gguf",
    )


#: The resident share of the ``--cpu-moe`` placement on this box: experts in RAM, trunk and
#: attention tensors in VRAM. ~15 GiB is the figure this batch was handed; it is stated here as an
#: input to the rule, not derived, because ForgeLoop's estimator does not yet model tensor overrides.
CPU_MOE_RAM_SHARE = 15 * GIB

#: The full-residency demand for the same file: the whole thing in RAM.
FULL_RESIDENCY = int(17.28 * GIB)


def estimate_with(*, weights: int, ram: int, breakdown: dict | None = None) -> MemoryEstimate:
    """A hand-built estimate with just the fields this module reads."""
    return MemoryEstimate(
        weights_bytes=weights, ram_bytes=ram, total_bytes=ram, breakdown=dict(breakdown or {}),
    )


# =============================================================================================
# The three states
# =============================================================================================
def test_the_measured_case_lands_exactly_where_the_measurement_says_it_should():
    """17.28 GiB fully resident is OVER; the ~15 GiB --cpu-moe share is TIGHT. Both are facts.

    The full-residency configuration with ``--no-mmap`` *would not start* on this box, and the
    ``--n-cpu-moe 42`` configuration with ``--no-mmap`` *ran at 2.08 tok/s*. Any policy that classified
    the first as merely tight would send the user chasing a flag that cannot help, and any policy
    that classified the second as over would declare impossible a run we watched happen."""
    hw = rtx2060()

    over = fr.classify(FULL_RESIDENCY, hw, placement="full residency")
    assert over.state is fr.Residency.OVER
    assert over.use_mmap is False
    assert over.shortfall > 0

    tight = fr.classify(CPU_MOE_RAM_SHARE, hw, placement="--cpu-moe")
    assert tight.state is fr.Residency.TIGHT
    assert tight.use_mmap is False
    assert tight.shortfall == 0, "it fits -- barely, which is exactly what happened"
    assert tight.headroom > 0


def test_the_over_verdict_says_what_to_shrink_and_by_how_much():
    """OVER without a number is a shrug. The shortfall is arithmetic and must be printed."""
    hw = rtx2060()
    verdict = fr.classify(FULL_RESIDENCY, hw, placement="full residency")

    expected = FULL_RESIDENCY - fr.allocatable_bytes(hw)
    assert verdict.shortfall == expected
    assert expected > 1 * GIB, "the fixture must actually exercise a real shortfall"

    advice = verdict.advice()
    assert "Shrink" in advice
    # Every lever the fleet's own recovery ladder would pull is offered, in the same order.
    for _name, text in fr.SHRINK_LEVERS:
        assert text in advice
    assert advice in verdict.sentence, "the advice belongs in the sentence, not only in an API"


def test_a_state_is_produced_for_the_whole_range_and_the_order_never_inverts():
    """Sweep the resident set from nothing to twice the machine; states must be monotone.

    Monotonicity is the property that makes the rule explicable: growing the resident set can only
    ever move the verdict in one direction. A non-monotone classifier would be impossible to reason
    about and would make ``recheck`` unpredictable."""
    hw = rtx2060()
    order = {fr.Residency.COMFORTABLE: 0, fr.Residency.TIGHT: 1, fr.Residency.OVER: 2}
    seen = [order[fr.classify(int(n * GIB), hw).state] for n in
            (0, 1, 4, 8, 10, 10.7, 11, 13, 15, 15.3, 16, 17.28, 24, 32)]

    assert seen == sorted(seen), "growing the resident set must never make the verdict friendlier"
    assert set(seen) == {0, 1, 2}, "the sweep must actually exercise all three states"


@pytest.mark.parametrize(
    "gib, expected",
    [
        (0.2, fr.Residency.COMFORTABLE),   # Qwen3-4B fully on the GPU: host holds almost nothing
        (2.3, fr.Residency.COMFORTABLE),   # Qwen3-4B Q4_K_M entirely in RAM
        (10.0, fr.Residency.COMFORTABLE),
        (12.0, fr.Residency.TIGHT),
        (14.2, fr.Residency.TIGHT),        # the plain hybrid split's RAM share, as estimated
        (15.0, fr.Residency.TIGHT),        # the expert-offload share that measured 2.08 tok/s
        (16.1, fr.Residency.OVER),         # exactly all of available memory: the reserve is real
        (17.28, fr.Residency.OVER),        # the whole file resident
        (32.0, fr.Residency.OVER),
    ],
)
def test_the_three_states_across_real_sizes(gib, expected):
    assert fr.classify(int(gib * GIB), rtx2060()).state is expected


# =============================================================================================
# Resident bytes are not the file size
# =============================================================================================
def test_resident_bytes_is_not_the_file_size():
    """The same 17.28 GiB file is a 17.28 GiB problem or a non-problem, depending on placement.

    This is the distinction the whole module is built on. A rule that judged the mmap decision on
    the file listing would pass ``--no-mmap`` to a model living entirely in VRAM (harmless but
    wrong) and, worse, would call a working ``--cpu-moe`` configuration impossible."""
    est = estimate_with(weights=FULL_RESIDENCY, ram=FULL_RESIDENCY + 512 * MIB,
                        breakdown={"weights_ram": FULL_RESIDENCY, "kv_ram": 384 * MIB,
                                   "compute_ram": 96 * MIB, "runtime_ram": 32 * MIB})

    on_cpu = fr.resident_bytes(est, fr.Placement.full_residency())
    on_gpu = fr.resident_bytes(est, fr.Placement.gpu_resident())

    assert on_cpu == FULL_RESIDENCY + 512 * MIB
    assert on_gpu == 512 * MIB, "with the weights in VRAM only the host overhead is resident"
    assert on_gpu < FULL_RESIDENCY / 10

    hw = rtx2060()
    assert fr.classify(on_cpu, hw).state is fr.Residency.OVER
    assert fr.classify(on_gpu, hw).state is fr.Residency.COMFORTABLE


def test_a_partial_host_share_is_taken_from_the_placement_not_from_the_pool_totals():
    """An 85% host share of a 17.28 GiB file is ~14.7 GiB resident, plus overhead."""
    est = estimate_with(weights=FULL_RESIDENCY, ram=FULL_RESIDENCY,
                        breakdown={"weights_ram": FULL_RESIDENCY, "kv_ram": 256 * MIB,
                                   "compute_ram": 0, "runtime_ram": 0, "host_process": 0})
    placement = fr.Placement(label="--cpu-moe", mode=ExecutionMode.MOE_STREAM,
                             host_weight_fraction=0.85)

    resident = fr.resident_bytes(est, placement)
    assert resident == int(round(FULL_RESIDENCY * 0.85)) + 256 * MIB
    assert fr.classify(resident, rtx2060()).state is fr.Residency.TIGHT


def test_the_mmap_paged_bytes_are_folded_back_into_the_resident_set():
    """memory.estimate's ``disk_bytes`` for a streaming plan is a fiction that assumes mmap.

    Those bytes are weights the model needs; calling them "disk" is only true while the OS is
    allowed to page them. The instant the decision is ``--no-mmap`` they are an ordinary allocation,
    and a rule that believed the disk column would find OVER unreachable — every over-sized
    configuration would present as a comfortable one with a big disk term."""
    resident_share = 10 * GIB
    paged = FULL_RESIDENCY - resident_share
    est = estimate_with(
        weights=FULL_RESIDENCY,
        ram=resident_share + 512 * MIB,
        breakdown={
            "weights_total": FULL_RESIDENCY,
            "weights_ram": resident_share,
            "weights_mmap_paged": paged,
            "weights_vram": 0,
            "kv_ram": 384 * MIB, "compute_ram": 96 * MIB, "runtime_ram": 32 * MIB,
        },
    )

    placement = fr.Placement.from_estimate(est)
    assert placement.host_weight_bytes == FULL_RESIDENCY, "paged weights are still weights"
    assert placement.host_weight_fraction == pytest.approx(1.0)

    resident = fr.resident_bytes(est, placement)
    assert resident > est.ram_bytes, "the honest demand exceeds what the mmap plan admitted to"
    assert fr.classify(resident, rtx2060()).state is fr.Residency.OVER


def test_from_estimate_reads_the_real_estimator_end_to_end():
    """Against forgeloop.fleet.memory itself: full offload is comfortable, all-CPU is over.

    Loose on purpose — it asserts the two ends of the range and not byte counts, because the byte
    counts belong to the estimator's own suite and pinning them here would make this file fail for
    somebody else's (correct) change."""
    hw = rtx2060()
    model = qwen3_coder_30b()

    def verdict_for(mode: ExecutionMode, gpu_layers: int) -> fr.ResidencyVerdict:
        cfg = InferenceConfig(model_path="qwen3-coder-30b.gguf", context=8192,
                              gpu_layers=gpu_layers, layers_total=48, mode=mode, flash_attn=True)
        est = fm.estimate(model, cfg, hw)
        return fr.decide(est, fr.Placement.from_estimate(est), hw)

    cpu_only = verdict_for(ExecutionMode.CPU_RAM, 0)
    assert cpu_only.state is fr.Residency.OVER
    assert cpu_only.placement, "the verdict must know which configuration it is talking about"

    full_gpu = verdict_for(ExecutionMode.FULL_GPU, 49)
    assert full_gpu.state is fr.Residency.COMFORTABLE
    assert full_gpu.use_mmap is True


def test_host_overhead_is_counted_because_it_is_never_memory_mapped():
    """llama.cpp mmaps the weight FILE and nothing else.

    The KV cache, the compute buffer and the process are ordinary allocations in every mode, they
    are resident whatever the mmap decision is, and on a 16 GiB machine they are a large enough
    share of the total to decide a marginal case on their own."""
    est = estimate_with(weights=8 * GIB, ram=8 * GIB,
                        breakdown={"weights_ram": 8 * GIB, "kv_ram": 3 * GIB,
                                   "compute_ram": 1 * GIB, "runtime_ram": 256 * MIB,
                                   "host_process": 256 * MIB})
    assert fr.host_overhead_bytes(est) == 3 * GIB + 1 * GIB + 512 * MIB

    weights_only = fr.classify(8 * GIB, rtx2060()).state
    with_overhead = fr.classify(fr.resident_bytes(est, fr.Placement.full_residency()),
                                rtx2060()).state
    assert weights_only is fr.Residency.COMFORTABLE
    assert with_overhead is fr.Residency.TIGHT, "the overhead alone moves this configuration"


def test_an_external_solver_can_hand_over_an_exact_host_weight_figure():
    """The seam for a --cpu-moe solver that already knows the split in bytes.

    Exact, and — the trap worth pinning — it is the host WEIGHT figure, not a total host footprint.
    ``resident_bytes`` supplies the KV cache and the compute buffer from the estimate, so a caller
    who passed a figure that already included them would count a gigabyte twice, which on this
    machine is the entire distance between TIGHT and OVER."""
    est = estimate_with(weights=FULL_RESIDENCY, ram=FULL_RESIDENCY,
                        breakdown={"weights_ram": FULL_RESIDENCY, "kv_ram": 1 * GIB,
                                   "compute_ram": 0, "runtime_ram": 0, "host_process": 0})
    solved = fr.Placement.from_host_weight_bytes(14 * GIB, FULL_RESIDENCY, label="--cpu-moe")

    assert solved.host_weight_bytes == 14 * GIB
    assert solved.host_weight_fraction == pytest.approx(14 * GIB / FULL_RESIDENCY)
    assert fr.resident_bytes(est, solved) == 15 * GIB, "weights plus the overhead, counted once"
    assert fr.classify(fr.resident_bytes(est, solved), rtx2060()).state is fr.Residency.TIGHT


def test_an_estimate_that_recorded_only_the_device_side_gives_the_rest_to_the_host():
    """Everything not on the device is the host's — the one reading that cannot under-count."""
    est = estimate_with(weights=FULL_RESIDENCY, ram=4 * GIB,
                        breakdown={"weights_total": FULL_RESIDENCY, "weights_vram": 5 * GIB})
    placement = fr.Placement.from_estimate(est)

    assert placement.host_weight_bytes == FULL_RESIDENCY - 5 * GIB
    assert placement.mode is ExecutionMode.HYBRID
    assert placement.label, "a placement always names itself, even when nobody supplied a label"


def test_an_estimate_without_a_breakdown_is_reconstructed_conservatively():
    """Hand-built estimates still get an answer, and the answer errs toward --no-mmap."""
    est = estimate_with(weights=6 * GIB, ram=7 * GIB)
    assert fr.host_overhead_bytes(est) == 1 * GIB
    assert fr.resident_bytes(est, fr.Placement.full_residency()) == 7 * GIB
    assert fr.Placement.from_estimate(est).host_weight_fraction == pytest.approx(1.0)


# =============================================================================================
# The thresholds are policy, and they are never silently consumed
# =============================================================================================
def test_the_boundaries_are_exact_and_inclusive_on_the_safe_side():
    """One byte either side of each threshold, so nobody has to guess at the comparison."""
    hw = rtx2060()
    comfortable = fr.comfortable_bytes(hw)
    allocatable = fr.allocatable_bytes(hw)
    assert 0 < comfortable < allocatable

    assert fr.classify(comfortable, hw).state is fr.Residency.COMFORTABLE
    assert fr.classify(comfortable + 1, hw).state is fr.Residency.TIGHT
    assert fr.classify(allocatable, hw).state is fr.Residency.TIGHT
    assert fr.classify(allocatable + 1, hw).state is fr.Residency.OVER


def test_the_reserve_is_never_spent():
    """A resident set equal to every byte the OS calls available is OVER, not TIGHT.

    The same invariant the feasibility margin holds, for the same reason: a documented safety buffer
    that quietly gives itself away under pressure is not a safety buffer. Driving a machine to zero
    free pages does not produce a slightly slower model, it produces a stalled desktop."""
    hw = rtx2060()
    available = hw.memory.available_bytes

    assert fr.reserve_bytes(hw) > 0
    assert fr.allocatable_bytes(hw) == available - fr.reserve_bytes(hw)
    assert fr.classify(available, hw).state is fr.Residency.OVER
    assert fr.classify(available - fr.reserve_bytes(hw), hw).state is fr.Residency.TIGHT


def test_the_reserve_is_small_enough_to_admit_the_run_we_watched():
    """Calibration, pinned: ~15 GiB resident against ~16.1 GiB available really did run.

    This is the upper bound on :data:`OS_WORKING_SET_RESERVE_BYTES`. A larger reserve would make
    this module declare impossible a configuration that produced 2.08 tok/s on this desk, which is
    the one kind of error the repo treats as unforgivable — contradicting a measurement."""
    hw = rtx2060()
    assert fr.allocatable_bytes(hw) >= CPU_MOE_RAM_SHARE
    assert fr.reserve_bytes(hw) < int(1.1 * GIB), fr.RESERVE_CALIBRATION_NOTE


def test_the_comfortable_fraction_is_actually_consulted(monkeypatch):
    """Move the constant, and the boundary moves with it — the policy is not dead code.

    Written this way deliberately: asserting "0.70" would only prove that a literal exists. This
    proves the classifier reads it, which is what makes the constant an honest place to record a
    future second data point."""
    hw = rtx2060()
    at_half = int(fr.allocatable_bytes(hw) * 0.5)
    assert fr.classify(at_half, hw).state is fr.Residency.COMFORTABLE

    monkeypatch.setattr(fr, "COMFORTABLE_FRACTION", 0.25)
    assert fr.classify(at_half, hw).state is fr.Residency.TIGHT
    assert fr.comfortable_bytes(hw) == int(fr.allocatable_bytes(hw) * 0.25)


def test_the_reserve_constants_are_actually_consulted(monkeypatch):
    hw = rtx2060()
    base = fr.allocatable_bytes(hw)

    monkeypatch.setattr(fr, "OS_WORKING_SET_RESERVE_BYTES", fr.OS_WORKING_SET_RESERVE_BYTES + GIB)
    assert fr.allocatable_bytes(hw) == base - GIB


def test_windows_holds_back_more_than_linux_on_the_same_machine():
    """Not superstition: a desktop session's resident baseline is larger and twitchier, and the
    "available" figure includes standby memory Windows reclaims only under pressure — pressure that
    arrives as page faults for an mmap'd model rather than as an allocation failure."""
    win = rtx2060(os_name="Windows")
    lin = rtx2060(os_name="Linux")

    assert fr.reserve_bytes(win) > fr.reserve_bytes(lin)
    assert fr.reserve_bytes(win) - fr.reserve_bytes(lin) == fr.WINDOWS_EXTRA_RESERVE_BYTES
    assert fr.allocatable_bytes(win) < fr.allocatable_bytes(lin)
    assert fr.classify(1 * GIB, win).windows is True
    assert fr.classify(1 * GIB, lin).windows is False


def test_undetected_available_memory_falls_back_to_total_and_says_so():
    """A locked-down box that reports capacity but not usage still gets a decision — a weaker one.

    The fallback OVER-states what an allocation can get, because total RAM counts memory other
    processes already hold. So the verdict is marked and the explanation says it out loud, rather
    than presenting a guess with the same confidence as a reading."""
    hw = rtx2060()
    hw.memory.available_bytes = 0

    verdict = fr.classify(8 * GIB, hw)
    assert verdict.detected is False
    assert verdict.available == hw.memory.total_bytes
    assert "NOT detected" in verdict.explain()

    assert fr.classify(8 * GIB, rtx2060()).detected is True


def test_a_machine_with_no_detected_ram_at_all_is_an_error_not_a_default():
    """Unknown must never silently become comfortable — that IS the 10x trap."""
    blind = HardwareProfile(memory=MemoryInfo(total_bytes=0, available_bytes=0), os_name="Linux")
    with pytest.raises(FleetError) as exc:
        fr.classify(4 * GIB, blind)
    assert "detection failure" in str(exc.value)


def test_bad_inputs_raise_rather_than_guess():
    hw = rtx2060()
    with pytest.raises(FleetError):
        fr.classify(-1, hw)
    with pytest.raises(FleetError):
        fr.resident_bytes("not an estimate", fr.Placement.full_residency())  # type: ignore[arg-type]
    with pytest.raises(FleetError):
        fr.resident_bytes(estimate_with(weights=0, ram=0), "not a placement")  # type: ignore[arg-type]
    with pytest.raises(FleetError):
        fr.Placement(label="x", host_weight_fraction=1.5)
    with pytest.raises(FleetError):
        fr.Placement(label="x", host_weight_fraction=-0.1)
    with pytest.raises(FleetError):
        fr.Placement(label="x", host_weight_bytes=-1)


# =============================================================================================
# Available memory moves — recheck at launch
# =============================================================================================
def test_recheck_flips_the_decision_when_memory_is_taken_between_plan_and_launch():
    """The hard-won caveat, in one test. A plan made with 24 GiB free is launched with 16.1.

    Every other input to a plan is stable — the file does not change size, the GPU does not grow.
    Available RAM is a snapshot of what the rest of the machine happens to be doing, and the gap
    between planning and launching is exactly when a browser or a build shows up. A plan-time-only
    decision is not stale in any respect except the one worth ~10x."""
    plan_time = rtx2060(available=24.0)
    launch_time = rtx2060(available=16.1)

    planned = fr.classify(CPU_MOE_RAM_SHARE, plan_time, placement="--cpu-moe")
    assert planned.state is fr.Residency.COMFORTABLE
    assert planned.use_mmap is True

    now = planned.recheck(launch_time)
    assert now.state is fr.Residency.TIGHT
    assert now.use_mmap is False
    assert now.resident == planned.resident, "recheck re-judges; it does not re-estimate"
    assert now.placement == planned.placement


def test_recheck_flips_back_when_memory_is_freed():
    """The other direction is a real outcome too: the user closed the browser."""
    tight = fr.classify(CPU_MOE_RAM_SHARE, rtx2060(available=16.1))
    assert tight.state is fr.Residency.TIGHT

    roomy = tight.recheck(rtx2060(available=31.0))
    assert roomy.state is fr.Residency.COMFORTABLE
    assert roomy.use_mmap is True


def test_recheck_can_turn_a_plan_into_a_refusal():
    """A configuration that fit at plan time can be impossible by launch time, and must say so."""
    planned = fr.classify(int(14.0 * GIB), rtx2060(available=20.0), placement="--cpu-moe")
    assert planned.state is fr.Residency.TIGHT

    now = planned.recheck(rtx2060(available=12.0))
    assert now.state is fr.Residency.OVER
    assert now.shortfall > 0
    assert "cannot run" in now.sentence

    # TIGHT -> OVER keeps the same flag, so the change is described as a change of VERDICT.
    # "changes from --no-mmap to --no-mmap" would be nonsense, and the real news is the refusal.
    change = now.describe_change(planned)
    assert "the flag is unchanged (--no-mmap)" in change
    assert "tight -> over" in change


def test_describe_change_names_both_numbers_and_the_flip():
    """So the CLI can explain a launch that does not match the plan it printed two minutes ago."""
    planned = fr.classify(CPU_MOE_RAM_SHARE, rtx2060(available=24.0), placement="--cpu-moe")
    now = planned.recheck(rtx2060(available=16.1))

    text = now.describe_change(planned)
    assert "available RAM moved" in text
    assert "24.0 GB" in text and "16.1 GB" in text
    assert "changes from mmap to --no-mmap" in text
    assert "comfortable -> tight" in text

    unchanged = planned.recheck(rtx2060(available=23.5))
    assert "unchanged" in unchanged.describe_change(planned)

    with pytest.raises(FleetError):
        now.describe_change("not a verdict")  # type: ignore[arg-type]


# =============================================================================================
# The sentence — it is the deliverable, not decoration
# =============================================================================================
def test_the_tight_sentence_names_the_real_reason():
    """"using --no-mmap" alone reads as superstition and invites the next person to delete it.

    The sentence has to carry four things: the flag, that the model nearly fills memory, that the
    failure is SILENT, and what it cost when it was measured."""
    use_mmap, sentence = fr.mmap_decision(CPU_MOE_RAM_SHARE, rtx2060(), placement="--cpu-moe")

    assert use_mmap is False
    assert "--no-mmap" in sentence
    assert "nearly fills available memory" in sentence
    assert "21x slower at READING A PROMPT" in sentence
    assert "1.24x slower at generating" in sentence
    assert "11.19 tok/s" in sentence and "231.60 tok/s" in sentence
    assert "silently" in sentence
    assert "no error, no warning" in sentence
    assert "--cpu-moe" in sentence, "the user must know which configuration this is about"


def test_the_comfortable_sentence_claims_only_what_mmap_actually_buys():
    """Load time and page-cache sharing. No throughput claim, because we measured none."""
    use_mmap, sentence = fr.mmap_decision(2 * GIB, rtx2060(), placement="Qwen3-4B Q4_K_M")

    assert use_mmap is True
    assert "using mmap" in sentence
    assert "load time" in sentence
    assert "tok/s" not in sentence, "mmap's upside was never benchmarked; do not imply one"


def test_the_over_sentence_refuses_the_configuration_rather_than_prescribing_a_flag():
    hw = rtx2060()
    use_mmap, sentence = fr.mmap_decision(FULL_RESIDENCY, hw, placement="plain hybrid -ngl 12")

    assert use_mmap is False, "fail fast beats starting successfully at a tenth of the speed"
    assert "cannot run as specified" in sentence
    assert "plain hybrid -ngl 12" in sentence
    assert "held back for the OS" in sentence
    assert "too much" in sentence


def test_mmap_decision_and_classify_never_disagree():
    hw = rtx2060()
    for gib in (1, 8, 12, 15, 18):
        flag, sentence = fr.mmap_decision(gib * GIB, hw, placement="p")
        verdict = fr.classify(gib * GIB, hw, placement="p")
        assert flag is verdict.use_mmap
        assert sentence == verdict.sentence


def test_the_only_token_rates_this_module_can_print_are_the_ones_we_measured():
    """The rule the repo will not forgive breaking: no fabricated benchmark, anywhere.

    Every sentence and every explanation the module can emit is rendered, and every ``N tok/s`` in
    the output is collected. The set must be exactly the rates measured on this box.

    The expected set changed once, and the reason is recorded here rather than in a commit message:
    the original pair (0.27 / 2.78 tok/s, quoted as a "10x decode loss") did not survive
    re-measurement. ``--cpu-moe --no-mmap``, the configuration those numbers were attributed to,
    does not load on this machine at all. The pair below is ``--n-cpu-moe 42`` mapped against
    unmapped, read from ``llama-server``'s own ``timings`` block; the effect is 1.24x on decode and
    20.7x on prefill."""
    hw = rtx2060()
    rendered = []
    for n in (1 * GIB, CPU_MOE_RAM_SHARE, FULL_RESIDENCY):
        verdict = fr.classify(n, hw, placement="--cpu-moe")
        rendered.extend([verdict.sentence, verdict.explain(), verdict.advice(),
                         fr.load_mode_hint(verdict).explanation,
                         fr.MEASURED_THRASH.describe(), fr.MEASURED_THRASH.cite()])

    rates = set(re.findall(r"\d+\.\d+ tok/s", "\n".join(rendered)))
    assert rates == {"11.19 tok/s", "231.60 tok/s"}, (
        "every rate the module prints must be one it measured, and only those")


def test_the_ratio_is_derived_from_the_two_rates_and_not_written_down(monkeypatch):
    """If the ratio were a literal it could drift away from the rates it claims to summarize."""
    assert fr.MEASURED_THRASH.ratio == pytest.approx(231.6 / 11.19)
    assert "21x slower" in fr.classify(CPU_MOE_RAM_SHARE, rtx2060()).sentence

    monkeypatch.setattr(fr, "MEASURED_THRASH",
                        replace(fr.MEASURED_THRASH, mmap_tps=0.20, no_mmap_tps=4.0))
    assert "20x slower" in fr.classify(CPU_MOE_RAM_SHARE, rtx2060()).sentence

    with pytest.raises(FleetError):
        replace(fr.MEASURED_THRASH, mmap_tps=0.0).ratio


def test_the_measurement_record_carries_its_own_provenance():
    """A tokens-per-second figure without the machine and the build is folklore."""
    described = fr.MEASURED_THRASH.describe()
    assert "RTX 2060" in described
    assert "llama.cpp b10588" in described
    assert "no error or warning" in described

    cited = fr.MEASURED_THRASH.cite()
    assert "--n-cpu-moe 42" in cited, "the placement transfers the claim; hiding it invites over-reach"
    assert "prefill" in cited and "decode" in cited, (
        "the pair is a PREFILL pair and the decode effect is 17x smaller; citing the ratio without "
        "saying which phase it belongs to is how a 1.24x became a '10x' in the first place")

    assert fr.MEASURED_THRASH.file_bytes == int(17.28 * GIB)
    assert fr.MEASURED_THRASH.available_bytes == int(16.3 * GIB)
    assert "would not start at all" in fr.MEASURED_OVER_CASE
    assert "--cpu-moe" in fr.MEASURED_OVER_CASE, (
        "the negative result is about a specific placement and is what forces a third state")


def test_the_explanation_labels_the_threshold_as_policy():
    """Nobody reading the output should mistake 70% for something that was measured."""
    text = fr.classify(CPU_MOE_RAM_SHARE, rtx2060(), placement="--cpu-moe").explain()
    assert "a policy, not a measurement" in text
    assert "70%" in text
    assert "TIGHT" in text
    assert "--no-mmap" in text


def test_the_verdict_is_deterministic():
    """Same inputs, byte-identical output. A planner that changes its mind is unfalsifiable."""
    a = fr.classify(CPU_MOE_RAM_SHARE, rtx2060(), placement="--cpu-moe")
    b = fr.classify(CPU_MOE_RAM_SHARE, rtx2060(), placement="--cpu-moe")
    assert a == b
    assert a.sentence == b.sentence
    assert a.explain() == b.explain()


# =============================================================================================
# --load-mode
# =============================================================================================
def test_load_mode_is_not_emitted_speculatively():
    """No runtime profile, or a build that never advertised the flag, means no flag.

    ``RuntimeProfile.features`` is scraped from ``--help``; an empty set means "we could not tell".
    An unrecognised flag is a startup failure the user cannot read, so absence of evidence produces
    the old spelling, which every build in circulation still accepts."""
    verdict = fr.classify(CPU_MOE_RAM_SHARE, rtx2060(), placement="--cpu-moe")

    blind = fr.load_mode_hint(verdict)
    assert blind.emits is False
    assert blind.flags == ()
    assert blind.mode is None
    assert "--no-mmap" in blind.explanation

    old_build = RuntimeProfile(name="llama.cpp", version="b4000", available=True,
                               features={"no_mmap", "mlock"})
    assert fr.load_mode_hint(verdict, old_build).emits is False

    unavailable = RuntimeProfile(name="llama.cpp", available=False, features={fr.LOAD_MODE_FEATURE})
    assert fr.load_mode_hint(verdict, unavailable).emits is False


def test_load_mode_maps_the_decision_when_the_build_really_has_the_flag():
    """``--load-mode none`` is the non-deprecated spelling of ``--no-mmap`` on b10588.

    Straight from that build's ``--help``: ``--mmap``/``--no-mmap``, ``--mlock`` and ``--direct-io``
    are all marked DEPRECATED in favour of ``-lm, --load-mode MODE`` (default ``auto``)."""
    build = RuntimeProfile(name="llama.cpp", version="b10588", available=True,
                           features={fr.LOAD_MODE_FEATURE, "no_mmap"})

    tight = fr.load_mode_hint(fr.classify(CPU_MOE_RAM_SHARE, rtx2060()), build)
    assert tight.emits is True
    assert tight.mode == "none"
    assert tight.flags == ("--load-mode", "none")

    comfortable = fr.load_mode_hint(fr.classify(2 * GIB, rtx2060()), build)
    assert comfortable.mode == "mmap"
    assert comfortable.flags == ("--load-mode", "mmap")

    assert set(fr.load_mode_values()) >= {"auto", "none", "mmap", "mlock", "mmap+mlock", "dio"}


def test_load_mode_is_honest_that_it_buys_nothing_and_was_not_the_spelling_we_measured():
    """The 10x was measured with ``--no-mmap``. The help text says the two are equivalent; this
    repository has not verified that, and the difference between "documented" and "measured" is the
    entire editorial standard of this package."""
    build = RuntimeProfile(name="llama.cpp", version="b10588", available=True,
                           features={fr.LOAD_MODE_FEATURE})
    hint = fr.load_mode_hint(fr.classify(CPU_MOE_RAM_SHARE, rtx2060()), build)

    assert "spelling change only" in hint.explanation
    assert "buys no throughput" in hint.explanation
    assert "not verified" in hint.explanation or "has not verified" in hint.explanation


def test_mlock_and_dio_are_never_suggested_by_any_path():
    """Pinning pages on a machine where the model nearly fills RAM converts "slow model" into
    "unusable desktop", Windows needs a privilege for it a normal process lacks, and DirectIO is
    completely unmeasured here. Speculative flags are how a tool earns a cargo-cult reputation."""
    build = RuntimeProfile(name="llama.cpp", version="b10588", available=True,
                           features={fr.LOAD_MODE_FEATURE})
    for n in (1 * GIB, CPU_MOE_RAM_SHARE, FULL_RESIDENCY):
        for runtime in (None, build):
            hint = fr.load_mode_hint(fr.classify(n, rtx2060()), runtime)
            assert hint.mode not in fr.NEVER_SUGGESTED_LOAD_MODES
            assert "mlock" not in hint.flags
            assert "dio" not in hint.flags

    assert set(fr.NEVER_SUGGESTED_LOAD_MODES) == {"mlock", "mmap+mlock", "dio"}

    with pytest.raises(FleetError):
        fr.load_mode_hint("not a verdict")  # type: ignore[arg-type]


# =============================================================================================
# Applying the decision
# =============================================================================================
def test_apply_to_config_sets_the_flag_and_touches_nothing_else():
    cfg = InferenceConfig(model_path="m.gguf", context=8192, gpu_layers=12, layers_total=48,
                          mmap=True, mlock=False)
    tight = fr.classify(CPU_MOE_RAM_SHARE, rtx2060(), placement="--cpu-moe")

    out = fr.apply_to_config(cfg, tight)
    assert out.mmap is False
    assert out.mlock is False
    assert replace(out, mmap=True) == cfg, "exactly one field moved"

    comfortable = fr.classify(2 * GIB, rtx2060())
    assert fr.apply_to_config(cfg, comfortable) is cfg, "no change means the same object back"

    with pytest.raises(FleetError):
        fr.apply_to_config("not a config", tight)  # type: ignore[arg-type]
    with pytest.raises(FleetError):
        fr.apply_to_config(cfg, "not a verdict")  # type: ignore[arg-type]


def test_apply_to_config_never_turns_mlock_on_and_never_turns_a_users_mlock_off():
    """This module owns one field. Pinning pages is not its call to make in either direction."""
    tight = fr.classify(CPU_MOE_RAM_SHARE, rtx2060())

    plain = InferenceConfig(model_path="m.gguf", mmap=True, mlock=False)
    assert fr.apply_to_config(plain, tight).mlock is False

    pinned = InferenceConfig(model_path="m.gguf", mmap=True, mlock=True)
    assert fr.apply_to_config(pinned, tight).mlock is True


# =============================================================================================
# House rules
# =============================================================================================
def test_the_module_is_pure_stdlib():
    """A third-party import would break exactly the machines this package exists to profile.

    ``tests/test_fleet_imports.py`` enforces this across the package from a sabotaged subprocess;
    this is the cheap local version, parsed rather than grepped so a string containing the word
    "import" cannot fool it."""
    allowed = {"__future__", "dataclasses", "enum", "typing", "forgeloop"}
    tree = ast.parse(inspect.getsource(fr))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            roots.add((node.module or "").split(".")[0])
    assert roots, "the parse must actually have found the imports"
    assert roots <= allowed, f"non-stdlib import in residency.py: {sorted(roots - allowed)}"


def test_every_state_explains_itself_and_names_its_action():
    """The enum is printed in tables and help output; a bare label teaches nobody anything."""
    for state in fr.Residency:
        assert len(state.explanation) > 40, f"{state} must explain itself"
    assert "--no-mmap" in fr.Residency.TIGHT.explanation
    assert "mmap is safe" in fr.Residency.COMFORTABLE.explanation
    assert "cannot run" in fr.Residency.OVER.explanation


def test_everything_this_module_prints_is_ascii():
    """Windows is the dev box and the target, and its console is not UTF-8 by default.

    Docstrings may use whatever typography they like; a sentence that reaches a cp1252 console may
    not. An em dash in the one line explaining a 10x slowdown is how that line becomes mojibake on
    exactly the machine the measurement came from."""
    hw = rtx2060()
    build = RuntimeProfile(name="llama.cpp", available=True, features={fr.LOAD_MODE_FEATURE})
    strings = [fr.MEASURED_OVER_CASE, fr.RESERVE_CALIBRATION_NOTE,
               fr.MEASURED_THRASH.describe(), fr.MEASURED_THRASH.cite(),
               fr.Placement.full_residency().describe()]
    strings.extend(state.explanation for state in fr.Residency)
    strings.extend(text for _name, text in fr.SHRINK_LEVERS)
    for n in (1 * GIB, CPU_MOE_RAM_SHARE, FULL_RESIDENCY):
        verdict = fr.classify(n, hw, placement="--cpu-moe")
        strings.extend([verdict.sentence, verdict.explain(), verdict.advice(),
                        verdict.describe_change(verdict),
                        fr.load_mode_hint(verdict).explanation,
                        fr.load_mode_hint(verdict, build).explanation])

    offenders = [s for s in strings if any(ord(ch) > 126 for ch in s)]
    assert offenders == [], f"non-ASCII in printable output: {offenders[:2]}"


def test_residency_serializes_as_a_plain_string():
    """A str enum, like ExecutionMode, so a verdict survives a round-trip through JSON."""
    assert fr.Residency.TIGHT == "tight"
    assert fr.Residency("over") is fr.Residency.OVER
    assert [s.value for s in fr.Residency] == ["comfortable", "tight", "over"]


def test_only_comfortable_uses_mmap():
    """Stated once, here, so a future edit cannot quietly make OVER map the file "since it fails
    anyway" — a fast failure is the feature."""
    assert fr.Residency.COMFORTABLE.use_mmap is True
    assert fr.Residency.TIGHT.use_mmap is False
    assert fr.Residency.OVER.use_mmap is False
