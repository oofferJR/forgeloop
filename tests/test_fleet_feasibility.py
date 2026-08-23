"""Batch-12: the fleet feasibility solver (forgeloop/fleet/feasibility.py).

Hermetic and fast: no network, no GPU, no model files, no subprocesses. Hardware comes from
``tests/fixtures/hardware/*.json`` when that directory exists and from equivalent hand-built
profiles otherwise, so the suite proves something either way.

The invariants here are the ones a user feels directly: a 70B model must not be promised on an 8 GB
card, a model that fits must be allowed to run, the failure message must be readable by somebody who
has never heard of a KV cache, and — the one that is easiest to regress and most expensive to get
wrong — **the safety margin is never spent**."""
from __future__ import annotations

import json
from dataclasses import fields, replace
from pathlib import Path
from typing import Dict

import pytest

from forgeloop.fleet import feasibility as ff
from forgeloop.fleet import memory as fm
from forgeloop.fleet.types import (
    CpuInfo,
    ExecutionMode,
    Feasibility,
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

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "hardware"


# ---------------------------------------------------------------------------------------------
# Hardware: built-in profiles, plus the JSON fixtures when they are present
# ---------------------------------------------------------------------------------------------
def _machine(
    *,
    name: str = "GPU",
    backend: str = "cuda",
    vram: int = 0,
    vram_free: int = 0,
    ram: int = 32 * GIB,
    ram_free: int = 0,
    os_name: str = "Linux",
    unified: bool = False,
    free_disk: int = 500 * GIB,
) -> HardwareProfile:
    gpus = []
    if vram > 0:
        gpus.append(
            GpuInfo(index=0, vendor="test", name=name, backend=backend, vram_total_bytes=vram,
                    vram_available_bytes=vram_free or vram, unified_memory=unified)
        )
    return HardwareProfile(
        cpu=CpuInfo(vendor="test", model="Test CPU", arch="x86_64", physical_cores=8,
                    logical_cores=16, flags={"avx2"}),
        memory=MemoryInfo(total_bytes=ram, available_bytes=ram_free or ram, kind="ddr5"),
        gpus=gpus,
        storage=[StorageInfo(path="/models", kind="nvme", free_bytes=free_disk,
                             total_bytes=1000 * GIB)],
        os_name=os_name,
        os_version="test",
    )


def builtin_profiles() -> Dict[str, HardwareProfile]:
    """Stand-ins for ``tests/fixtures/hardware`` so this suite never silently collects nothing."""
    return {
        "builtin_rtx4090_linux": _machine(name="RTX 4090", vram=24 * GIB, ram=64 * GIB),
        "builtin_rtx3070_windows": _machine(name="RTX 3070", vram=8 * GIB, ram=16 * GIB,
                                            os_name="Windows"),
        "builtin_macbook_m3": _machine(name="Apple M3 Pro", backend="metal", vram=18 * GIB,
                                       ram=24 * GIB, os_name="Darwin", unified=True),
        "builtin_cpu_only": _machine(ram=16 * GIB),
        "builtin_tiny_laptop": _machine(name="Iris Xe", backend="vulkan", vram=2 * GIB,
                                        ram=8 * GIB, os_name="Windows", unified=True,
                                        free_disk=40 * GIB),
    }


def fixture_profiles() -> Dict[str, HardwareProfile]:
    """Load ``tests/fixtures/hardware/*.json`` when present; tolerant of files it cannot decode."""
    out: Dict[str, HardwareProfile] = {}
    if not FIXTURE_DIR.is_dir():
        return out
    known = {f.name for f in fields(HardwareProfile)}
    for path in sorted(FIXTURE_DIR.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        try:
            out[path.stem] = HardwareProfile.from_dict(data)
        except FleetError:
            try:
                out[path.stem] = HardwareProfile.from_dict(
                    {k: v for k, v in data.items() if k in known}
                )
            except FleetError:
                continue
    return out


ALL_PROFILES: Dict[str, HardwareProfile] = {**builtin_profiles(), **fixture_profiles()}


# ---------------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------------
def model_7b(**over) -> ModelProfile:
    base = dict(repo_id="test/mistral-7b", architecture="llama", params_total=7_240_000_000,
                params_active=7_240_000_000, n_layers=32, n_embd=4096, n_heads=32, n_kv_heads=8,
                head_dim=128, context_native=32768, vocab_size=32000, quant="q4_k_m",
                source="gguf", name="Mistral 7B")
    base.update(over)
    return ModelProfile(**base)


def model_70b_q8() -> ModelProfile:
    return ModelProfile(repo_id="test/llama-3-70b", architecture="llama",
                        params_total=70_600_000_000, params_active=70_600_000_000, n_layers=80,
                        n_embd=8192, n_heads=64, n_kv_heads=8, head_dim=128, context_native=8192,
                        vocab_size=128256, quant="q8_0", source="gguf", name="Llama 3 70B")


def model_1_5b() -> ModelProfile:
    return ModelProfile(repo_id="test/qwen-1.5b", architecture="qwen2", params_total=1_540_000_000,
                        params_active=1_540_000_000, n_layers=28, n_embd=1536, n_heads=12,
                        n_kv_heads=2, head_dim=128, context_native=32768, vocab_size=151936,
                        quant="q4_k_m", source="gguf", name="Qwen2.5 1.5B")


def config(**over) -> InferenceConfig:
    base = dict(context=4096, gpu_layers=32, layers_total=32, mode=ExecutionMode.FULL_GPU,
                batch=512, ubatch=512, flash_attn=True, model_path="/models/m.gguf")
    base.update(over)
    return InferenceConfig(**base)


def verdict(model: ModelProfile, cfg: InferenceConfig, hw: HardwareProfile, **kw) -> Feasibility:
    """Estimate then check — the pairing every caller uses."""
    return ff.check(model, cfg, hw, fm.estimate(model, cfg, hw), **kw)


# =============================================================================================
# The headline invariants
# =============================================================================================
def test_a_70b_q8_on_an_8gb_card_is_never_full_gpu():
    """The invariant a user would notice immediately: 69 GB of weights are not going on an 8 GB card.

    Asserted three ways — the mode classifier must not pick FULL_GPU, an explicitly-requested
    FULL_GPU config must be reported infeasible with a real shortfall, and the offload inversion
    must not claim all 80 layers fit."""
    m = model_70b_q8()
    hw = _machine(name="RTX 3070", vram=8 * GIB, ram=16 * GIB, os_name="Windows")
    assert ff.classify_mode(m, 0, hw) is not ExecutionMode.FULL_GPU

    cfg = config(gpu_layers=80, layers_total=80, mode=ExecutionMode.FULL_GPU)
    result = verdict(m, cfg, hw)
    assert result.feasible is False
    assert "VRAM" in result.reason and "short by" in result.reason
    assert result.margin_bytes < 0
    assert -result.margin_bytes > 50 * GIB  # tens of GB short, not a rounding error

    assert fm.max_gpu_layers_for(m, replace(cfg, mode=ExecutionMode.HYBRID), 8 * GIB) < 80


def test_a_70b_q8_on_an_8gb_card_is_not_cpu_ram_either():
    """16 GB of RAM does not hold 69 GB of weights: the honest answer is streaming, not CPU."""
    m = model_70b_q8()
    hw = _machine(vram=8 * GIB, ram=16 * GIB, os_name="Windows")
    assert ff.classify_mode(m, 0, hw) is ExecutionMode.EXTREME_SSD
    result = verdict(m, config(gpu_layers=0, layers_total=80, mode=ExecutionMode.CPU_RAM), hw)
    assert result.feasible is False
    assert "RAM" in result.reason


def test_a_model_that_fits_vram_entirely_is_feasible_in_full_gpu():
    m = model_7b()
    hw = _machine(name="RTX 4090", vram=24 * GIB, ram=64 * GIB)
    assert ff.classify_mode(m, 0, hw) is ExecutionMode.FULL_GPU
    result = verdict(m, config(), hw)
    assert result.feasible is True
    assert result.margin_bytes > 0
    assert "fits" in result.reason and "full_gpu" in result.reason


def test_fits_at_4k_but_not_at_64k_is_reported_exactly_that_way():
    """The same model, the same machine, the same quant — only the window differs."""
    m = model_7b()
    hw = _machine(name="RTX 3070", vram=8 * GIB, ram=32 * GIB)

    small = verdict(m, config(context=4096), hw)
    assert small.feasible is True

    large = verdict(m, config(context=65536), hw)
    assert large.feasible is False
    assert "VRAM" in large.reason
    assert "short by" in large.reason
    assert large.margin_bytes < 0

    # And the estimator can say where the boundary is: somewhere between the two. max_context_for
    # inverts the KV term ONLY — the compute buffer grows with context too — so the caller budgets
    # for that, here by pricing the compute buffer at the largest context under consideration.
    budget = (
        ff.usable_vram_bytes(hw)
        - fm.weights_bytes(m)
        - fm.runtime_overhead_bytes("cuda")
        - fm.compute_buffer_bytes(m, 512, 512, 65536, True)
    )
    biggest = fm.max_context_for(m, config(), budget, cap=m.context_native)
    assert 4096 <= biggest < 65536
    assert verdict(m, config(context=biggest), hw).feasible is True


def test_margins_are_never_consumed():
    """An estimate landing 100 MiB under RAW VRAM is still infeasible. On purpose.

    This is the whole point of the margin policy: ``nvidia-smi`` reporting N free bytes does not
    mean a process may allocate N bytes. If this test ever passes as "feasible", the fleet has gone
    back to filling cards to the last byte and producing configs that die on the first long prompt."""
    hw = _machine(vram=24 * GIB, ram=64 * GIB)
    raw = hw.available_vram_bytes
    near_the_edge = MemoryEstimate(vram_bytes=raw - 100 * MIB, ram_bytes=1 * GIB)
    assert near_the_edge.vram_bytes < raw  # genuinely under the raw number...
    result = ff.check(model_7b(), config(), hw, near_the_edge)
    assert result.feasible is False  # ...and still refused
    assert result.margin_bytes < 0
    assert ff.usable_vram_bytes(hw) < raw
    # The margin is at least the documented floor and at least the documented fraction.
    assert raw - ff.usable_vram_bytes(hw) >= ff.VRAM_MARGIN_MIN_BYTES
    assert raw - ff.usable_vram_bytes(hw) >= int(raw * ff.VRAM_MARGIN_FRACTION)


def test_the_same_estimate_just_inside_the_margin_is_feasible():
    """The complement of the test above: the policy is a line, not a blanket refusal."""
    hw = _machine(vram=24 * GIB, ram=64 * GIB)
    inside = MemoryEstimate(vram_bytes=ff.usable_vram_bytes(hw) - 1 * MIB, ram_bytes=1 * GIB)
    assert ff.check(model_7b(), config(), hw, inside).feasible is True


# =============================================================================================
# Margin policy
# =============================================================================================
def test_vram_margin_is_the_max_of_the_floor_and_the_fraction():
    small = _machine(vram=4 * GIB, ram=16 * GIB)
    large = _machine(vram=48 * GIB, ram=128 * GIB)
    assert ff.vram_margin_bytes(small) == ff.VRAM_MARGIN_MIN_BYTES  # 8% of 4 GiB < 512 MiB
    assert ff.vram_margin_bytes(large) == int(48 * GIB * ff.VRAM_MARGIN_FRACTION)


def test_ram_margin_is_the_max_of_the_floor_and_the_fraction():
    small = _machine(ram=8 * GIB)
    large = _machine(ram=128 * GIB)
    assert ff.ram_margin_bytes(small) == ff.RAM_MARGIN_MIN_BYTES  # 10% of 8 GiB < 2 GiB
    assert ff.ram_margin_bytes(large) == int(128 * GIB * ff.RAM_MARGIN_FRACTION)


def test_windows_holds_back_more_than_linux_on_identical_hardware():
    """WDDM reserves VRAM and the desktop compositor holds more than a headless Linux box."""
    linux = _machine(vram=12 * GIB, ram=32 * GIB, os_name="Linux")
    windows = _machine(vram=12 * GIB, ram=32 * GIB, os_name="Windows")
    assert ff.vram_margin_bytes(windows) - ff.vram_margin_bytes(linux) == (
        ff.WINDOWS_VRAM_EXTRA_MARGIN_BYTES
    )
    assert ff.ram_margin_bytes(windows) - ff.ram_margin_bytes(linux) == (
        ff.WINDOWS_RAM_EXTRA_MARGIN_BYTES
    )
    assert ff.usable_vram_bytes(windows) < ff.usable_vram_bytes(linux)


def test_usable_capacity_prefers_the_free_snapshot_over_the_total():
    busy = _machine(vram=24 * GIB, vram_free=10 * GIB, ram=64 * GIB, ram_free=8 * GIB)
    idle = _machine(vram=24 * GIB, ram=64 * GIB)
    assert ff.usable_vram_bytes(busy) < ff.usable_vram_bytes(idle)
    assert ff.usable_vram_bytes(busy) == 10 * GIB - ff.vram_margin_bytes(busy)
    assert ff.usable_ram_bytes(busy) == 8 * GIB - ff.ram_margin_bytes(busy)


def test_undetected_availability_falls_back_to_the_total_not_to_zero():
    """A locked-down box that reports capacity but not usage still gets a plan."""
    hw = _machine(vram=16 * GIB, ram=32 * GIB)
    hw.gpus[0].vram_available_bytes = 0
    hw.memory.available_bytes = 0
    assert ff.usable_vram_bytes(hw) == 16 * GIB - ff.vram_margin_bytes(hw)
    assert ff.usable_ram_bytes(hw) == 32 * GIB - ff.ram_margin_bytes(hw)


def test_a_machine_with_no_gpu_has_no_usable_vram_and_no_margin():
    hw = _machine(ram=16 * GIB)
    assert ff.usable_vram_bytes(hw) == 0
    assert ff.vram_margin_bytes(hw) == 0


def test_usable_disk_keeps_a_margin_and_survives_an_unknown_volume():
    hw = _machine(ram=16 * GIB, free_disk=100 * GIB)
    assert ff.usable_disk_bytes(hw) == 100 * GIB - ff.DISK_MARGIN_BYTES
    hw.storage.clear()
    assert ff.usable_disk_bytes(hw) == 0


# =============================================================================================
# check() — the hard rules and the human-first reason
# =============================================================================================
def test_the_shortfall_reason_is_readable_by_a_non_technical_user():
    """Shape: "needs 9.1 GB VRAM, 7.4 GB usable — short by 1.7 GB". Three numbers, no jargon."""
    hw = _machine(vram=8 * GIB, ram=16 * GIB)
    est = MemoryEstimate(vram_bytes=12 * GIB, ram_bytes=1 * GIB)
    reason = ff.check(model_7b(), config(), hw, est).reason
    assert reason.startswith("needs ")
    assert " VRAM, " in reason
    assert " usable " in reason
    assert "short by" in reason
    assert "GB" in reason
    for jargon in ("vram_bytes", "gpu_layers", "--", "kv_cache", "Traceback"):
        assert jargon not in reason


def test_ram_over_budget_is_reported_against_ram():
    hw = _machine(ram=16 * GIB)
    est = MemoryEstimate(ram_bytes=40 * GIB)
    result = ff.check(model_7b(), config(mode=ExecutionMode.CPU_RAM, gpu_layers=0), hw, est)
    assert result.feasible is False
    assert " RAM, " in result.reason and "short by" in result.reason
    assert result.margin_bytes == ff.usable_ram_bytes(hw) - 40 * GIB


def test_vram_is_checked_before_ram():
    """One reason, the first one a launch would hit — not a list of everything wrong."""
    hw = _machine(vram=8 * GIB, ram=16 * GIB)
    est = MemoryEstimate(vram_bytes=40 * GIB, ram_bytes=40 * GIB)
    assert "VRAM" in ff.check(model_7b(), config(), hw, est).reason


def test_asking_for_a_gpu_that_is_not_there_says_so_plainly():
    hw = _machine(ram=32 * GIB)
    est = MemoryEstimate(vram_bytes=4 * GIB, ram_bytes=1 * GIB)
    result = ff.check(model_7b(), config(), hw, est)
    assert result.feasible is False
    assert "no GPU was detected" in result.reason


def test_disk_over_free_space_is_infeasible():
    hw = _machine(ram=32 * GIB, free_disk=10 * GIB)
    est = MemoryEstimate(ram_bytes=1 * GIB, disk_bytes=40 * GIB)
    result = ff.check(model_7b(), config(mode=ExecutionMode.EXTREME_SSD, gpu_layers=0), hw, est)
    assert result.feasible is False
    assert "/models" in result.reason and "short by" in result.reason
    assert result.margin_bytes < 0


def test_unified_memory_is_not_two_independent_pools():
    """On Apple Silicon, "fits in 12 GB of VRAM and 10 GB of RAM" on a 16 GB machine fits neither."""
    mac = _machine(name="Apple M2", backend="metal", vram=16 * GIB, ram=16 * GIB,
                   os_name="Darwin", unified=True)
    est = MemoryEstimate(vram_bytes=10 * GIB, ram_bytes=5 * GIB)
    result = ff.check(model_7b(), config(), mac, est)
    assert result.feasible is False
    assert "unified memory" in result.reason
    assert "one pool" in result.reason
    # Neither half is over on its own — only their sum is.
    assert est.vram_bytes <= ff.usable_vram_bytes(mac)
    assert est.ram_bytes <= ff.usable_ram_bytes(mac)
    # The same estimate on a discrete card with the same capacities is fine.
    discrete = _machine(vram=16 * GIB, ram=16 * GIB)
    assert ff.check(model_7b(), config(), discrete, est).feasible is True


def test_unsupported_kv_cache_type_is_rejected_with_the_types_that_do_work():
    hw = _machine(vram=24 * GIB, ram=64 * GIB)
    est = MemoryEstimate(vram_bytes=1 * GIB, ram_bytes=1 * GIB)
    result = ff.check(model_7b(), config(cache_type_k="q4_K_M"), hw, est)
    assert result.feasible is False
    assert "not a KV cache type" in result.reason
    assert "q8_0" in result.reason  # tells the user what does work


def test_quantized_v_cache_without_flash_attention_is_rejected():
    """A real llama.cpp constraint, and the most common "why won't -ctv q8_0 work" question."""
    hw = _machine(vram=24 * GIB, ram=64 * GIB)
    est = MemoryEstimate(vram_bytes=1 * GIB, ram_bytes=1 * GIB)
    bad = config(cache_type_v="q8_0", flash_attn=False)
    result = ff.check(model_7b(), bad, hw, est)
    assert result.feasible is False
    assert "flash attention" in result.reason
    # ...and turning it on is enough.
    assert ff.check(model_7b(), replace(bad, flash_attn=True), hw, est).feasible is True


def test_a_quantized_k_cache_alone_does_not_need_flash_attention():
    hw = _machine(vram=24 * GIB, ram=64 * GIB)
    est = MemoryEstimate(vram_bytes=1 * GIB, ram_bytes=1 * GIB)
    cfg = config(cache_type_k="q8_0", cache_type_v="f16", flash_attn=False)
    assert ff.check(model_7b(), cfg, hw, est).feasible is True


def test_a_missing_runtime_is_infeasible_and_a_missing_backend_says_which():
    hw = _machine(vram=24 * GIB, ram=64 * GIB)
    est = MemoryEstimate(vram_bytes=4 * GIB, ram_bytes=1 * GIB)
    absent = RuntimeProfile(name="llama.cpp", available=False)
    result = ff.check(model_7b(), config(), hw, est, runtime=absent)
    assert result.feasible is False
    assert "llama.cpp" in result.reason and "not available" in result.reason

    cpu_only = RuntimeProfile(name="llama.cpp", available=True, backends=["cpu", "vulkan"])
    result = ff.check(model_7b(), config(), hw, est, runtime=cpu_only)
    assert result.feasible is False
    assert "cuda" in result.reason and "vulkan" in result.reason


def test_an_unprobed_runtime_never_blocks_a_configuration():
    """Empty backends/features mean "we could not tell" — that must not become "no"."""
    hw = _machine(vram=24 * GIB, ram=64 * GIB)
    est = MemoryEstimate(vram_bytes=4 * GIB, ram_bytes=1 * GIB)
    unknown = RuntimeProfile(name="llama.cpp", available=True)
    assert ff.check(model_7b(), config(), hw, est, runtime=unknown).feasible is True
    assert ff.check(model_7b(), config(), hw, est, runtime=None).feasible is True


def test_a_banner_naming_no_accelerator_is_not_evidence_the_build_lacks_one():
    """The b10588 regression: a WORKING cuda build whose banner prints no backend token.

    `parse_backends` returns ["cpu"] for such a build — non-empty and truthy, so it used to reach
    the mismatch branch and refuse. Observed on this machine with a repaired CUDA install that had
    just enumerated `CUDA0: NVIDIA GeForce RTX 2060`: `fleet plan` answered "this llama.cpp build
    has no cuda backend (it has: cpu)". An over-refusal is the worse direction, because an
    over-estimate is caught by the launch and this is caught by nothing — the launch never happens.
    """
    hw = _machine(vram=24 * GIB, ram=64 * GIB)
    est = MemoryEstimate(vram_bytes=4 * GIB, ram_bytes=1 * GIB)
    silent = RuntimeProfile(name="llama.cpp", available=True, backends=["cpu"])
    assert ff.check(model_7b(), config(), hw, est, runtime=silent).feasible is True

    # But a banner that positively names a DIFFERENT accelerator is still a denial: that build
    # really cannot drive this card, and saying so early beats a failed launch.
    wrong = RuntimeProfile(name="llama.cpp", available=True, backends=["cpu", "vulkan"])
    verdict = ff.check(model_7b(), config(), hw, est, runtime=wrong)
    assert verdict.feasible is False and "cuda" in verdict.reason


def test_a_build_without_the_requested_feature_is_infeasible():
    hw = _machine(vram=24 * GIB, ram=64 * GIB)
    est = MemoryEstimate(vram_bytes=4 * GIB, ram_bytes=1 * GIB)
    plain = RuntimeProfile(name="llama.cpp", available=True, backends=["cuda"],
                           features={"tensor_split"})
    assert "flash attention" in ff.check(model_7b(), config(flash_attn=True), hw, est,
                                         runtime=plain).reason
    quantized_kv = config(cache_type_k="q8_0", flash_attn=False)
    assert "KV cache" in ff.check(model_7b(), quantized_kv, hw, est, runtime=plain).reason


def test_check_is_deterministic():
    m, hw = model_7b(), _machine(vram=8 * GIB, ram=16 * GIB, os_name="Windows")
    cfg = config(context=32768)
    assert verdict(m, cfg, hw) == verdict(m, cfg, hw)


# =============================================================================================
# classify_mode
# =============================================================================================
def test_classify_mode_walks_from_fastest_to_most_desperate():
    m = model_7b()
    assert ff.classify_mode(m, 0, _machine(vram=24 * GIB, ram=64 * GIB)) is ExecutionMode.FULL_GPU
    assert ff.classify_mode(m, 0, _machine(vram=4 * GIB, ram=32 * GIB)) is ExecutionMode.HYBRID
    assert ff.classify_mode(m, 0, _machine(ram=32 * GIB)) is ExecutionMode.CPU_RAM
    assert ff.classify_mode(m, 0, _machine(ram=4 * GIB)) is ExecutionMode.EXTREME_SSD


def test_classify_mode_uses_the_real_file_size_when_it_is_given():
    """A file three times bigger than the parameter estimate must change the answer."""
    m = model_7b()
    hw = _machine(vram=8 * GIB, ram=32 * GIB)
    assert ff.classify_mode(m, 0, hw) is ExecutionMode.FULL_GPU
    assert ff.classify_mode(m, 14 * GIB, hw) is not ExecutionMode.FULL_GPU


def test_classify_mode_offers_moe_streaming_only_ahead_of_the_ssd_floor():
    moe = ModelProfile(repo_id="test/mixtral", kind="moe", params_total=46_700_000_000,
                       params_active=12_900_000_000, n_layers=32, n_embd=4096, n_heads=32,
                       n_kv_heads=8, head_dim=128, vocab_size=32000, n_expert=8, n_expert_used=2,
                       quant="q4_k_m", context_native=32768)
    # Enough RAM for the active fraction, nowhere near enough for all eight experts.
    assert ff.classify_mode(moe, 0, _machine(ram=16 * GIB)) is ExecutionMode.MOE_STREAM
    # A dense model of the same size gets no such offer.
    dense = replace(moe, kind="dense", n_expert=0, n_expert_used=0,
                    params_active=46_700_000_000)
    assert ff.classify_mode(dense, 0, _machine(ram=16 * GIB)) is ExecutionMode.EXTREME_SSD


def test_classify_mode_always_returns_something():
    """Even on hardware that can run nothing: "no" is check()'s verdict, not the classifier's."""
    hopeless = _machine(ram=1 * GIB, free_disk=1 * GIB)
    assert isinstance(ff.classify_mode(model_70b_q8(), 0, hopeless), ExecutionMode)


@pytest.mark.parametrize("profile_name", sorted(ALL_PROFILES))
def test_classify_mode_agrees_with_check_on_every_profile(profile_name):
    """Whatever mode the classifier picks, a config built for it must not be refused for a reason
    the classifier was supposed to have ruled out."""
    hw = ALL_PROFILES[profile_name]
    m = model_1_5b()
    mode = ff.classify_mode(m, 0, hw)
    assert isinstance(mode, ExecutionMode)
    layers = m.n_layers if mode in (ExecutionMode.FULL_GPU, ExecutionMode.HYBRID) else 0
    cfg = config(context=2048, gpu_layers=layers, layers_total=m.n_layers, mode=mode)
    result = verdict(m, cfg, hw)
    assert isinstance(result.feasible, bool)
    if not result.feasible:
        assert "short by" in result.reason or "no GPU" in result.reason


# =============================================================================================
# repair — one ordered step at a time
# =============================================================================================
def test_repair_returns_none_when_there_is_nothing_to_repair():
    m, hw = model_7b(), _machine(vram=24 * GIB, ram=64 * GIB)
    cfg = config()
    assert ff.repair(cfg, verdict(m, cfg, hw), m, hw) is None


def test_repair_shrinks_context_first_and_one_step_at_a_time():
    m, hw = model_7b(), _machine(vram=8 * GIB, ram=16 * GIB)
    cfg = config(context=65536)
    bad = verdict(m, cfg, hw)
    assert bad.feasible is False
    step = ff.repair(cfg, bad, m, hw)
    assert step is not None
    assert step.context == 32768
    # Nothing else moved.
    assert step.cache_type_k == cfg.cache_type_k and step.cache_type_v == cfg.cache_type_v
    assert step.gpu_layers == cfg.gpu_layers and step.mode == cfg.mode
    # And the original is untouched.
    assert cfg.context == 65536


def test_repair_quantizes_k_before_v_and_never_below_q8_0():
    m, hw = model_70b_q8(), _machine(vram=8 * GIB, ram=16 * GIB)
    bad = Feasibility(feasible=False, reason="forced")
    at_floor = config(context=ff.REPAIR_CONTEXT_FLOOR, gpu_layers=80, layers_total=80)
    k_step = ff.repair(at_floor, bad, m, hw)
    assert k_step is not None and k_step.cache_type_k == ff.REPAIR_KV_TYPE
    assert k_step.cache_type_v == "f16"
    v_step = ff.repair(k_step, bad, m, hw)
    assert v_step is not None and v_step.cache_type_v == ff.REPAIR_KV_TYPE
    assert v_step.flash_attn is True  # llama.cpp requires it for a quantized V cache
    # Both quantized: the ladder moves on rather than degrading the cache further.
    nxt = ff.repair(v_step, bad, m, hw)
    assert nxt is not None
    assert nxt.cache_type_k == ff.REPAIR_KV_TYPE and nxt.cache_type_v == ff.REPAIR_KV_TYPE


def test_repair_turns_flash_attention_on_before_giving_anything_up():
    """A quantized V cache without flash attention cannot launch; fixing that costs nothing."""
    m, hw = model_7b(), _machine(vram=8 * GIB, ram=16 * GIB)
    broken = config(context=65536, cache_type_v="q8_0", flash_attn=False)
    step = ff.repair(broken, Feasibility(feasible=False, reason="forced"), m, hw)
    assert step is not None
    assert step.flash_attn is True
    assert step.context == broken.context  # nothing was traded away to do it


def test_repair_walks_the_documented_ladder_and_then_gives_up():
    m = model_70b_q8()
    hw = _machine(vram=8 * GIB, ram=16 * GIB, free_disk=20 * GIB)
    bad = Feasibility(feasible=False, reason="forced")
    cfg = config(context=65536, gpu_layers=80, layers_total=80, mode=ExecutionMode.FULL_GPU)

    states = [cfg]
    for _ in range(80):
        nxt = ff.repair(states[-1], bad, m, hw)
        if nxt is None:
            break
        states.append(nxt)
    else:  # pragma: no cover - a ladder that never terminates is the bug this guards
        pytest.fail("repair did not terminate")

    contexts = [s.context for s in states]
    assert contexts == sorted(contexts, reverse=True)  # context never grows
    assert min(contexts) >= fm.MIN_CONTEXT

    def first(predicate) -> int:
        return next(i for i, s in enumerate(states) if predicate(s))

    i_floor = first(lambda s: s.context <= ff.REPAIR_CONTEXT_FLOOR)
    i_k = first(lambda s: s.cache_type_k != "f16")
    i_v = first(lambda s: s.cache_type_v != "f16")
    i_min_ctx = first(lambda s: s.context <= fm.MIN_CONTEXT)
    i_drop = first(lambda s: s.gpu_layers < 80)
    i_ssd = first(lambda s: s.mode is ExecutionMode.EXTREME_SSD)

    # Context before quality; K before V; both before dropping to the absolute context floor;
    # everything before moving layers off the GPU; the mode switch last.
    assert i_floor < i_k < i_v < i_min_ctx < i_drop < i_ssd
    # Layers are shed gradually, and the mode follows them.
    assert states[i_drop].mode is ExecutionMode.HYBRID
    layer_counts = [s.gpu_layers for s in states]
    assert layer_counts == sorted(layer_counts, reverse=True)
    assert len({c for c in layer_counts}) > 2  # gradual, not a single jump to zero
    # A layer is only ever moved off the GPU while VRAM is the pool that is short.
    for before, after in zip(states, states[1:]):
        if after.gpu_layers < before.gpu_layers:
            assert ff.binding_pool(m, before, hw) == ff.POOL_VRAM
    # The weight quantization and the file on disk are never touched — that is the caller's call.
    assert all(s.model_path == cfg.model_path for s in states)
    assert all(s.extra == cfg.extra for s in states)
    # And the last state is the end of the ladder.
    assert states[-1].mode is ExecutionMode.EXTREME_SSD


def test_dropping_the_last_gpu_layers_turns_the_config_into_cpu_ram():
    """The mode must follow the layer count, or the next estimate sizes a split that is not there."""
    m = model_70b_q8()
    hw = _machine(vram=1 * GIB, ram=256 * GIB)  # VRAM-bound, RAM to spare
    cfg = config(context=fm.MIN_CONTEXT, gpu_layers=4, layers_total=80,
                 mode=ExecutionMode.HYBRID, cache_type_k="q8_0", cache_type_v="q8_0")
    assert ff.binding_pool(m, cfg, hw) == ff.POOL_VRAM
    step = ff.repair(cfg, Feasibility(feasible=False, reason="forced"), m, hw)
    assert step is not None
    assert step.gpu_layers == 0
    assert step.mode is ExecutionMode.CPU_RAM


def test_repair_is_deterministic():
    m, hw = model_70b_q8(), _machine(vram=8 * GIB, ram=16 * GIB)
    cfg = config(context=32768, gpu_layers=80, layers_total=80)
    bad = Feasibility(feasible=False, reason="forced")
    assert ff.repair(cfg, bad, m, hw) == ff.repair(cfg, bad, m, hw)


def test_repair_does_not_drop_gpu_layers_when_ram_is_what_is_short():
    """Moving layers off the GPU ADDS to RAM demand — it is the wrong repair for a RAM shortfall."""
    m = model_70b_q8()
    hw = _machine(vram=24 * GIB, ram=16 * GIB, free_disk=500 * GIB)
    cfg = config(context=fm.MIN_CONTEXT, gpu_layers=40, layers_total=80,
                 mode=ExecutionMode.HYBRID, cache_type_k="q8_0", cache_type_v="q8_0")
    assert ff.binding_pool(m, cfg, hw) == ff.POOL_RAM
    step = ff.repair(cfg, Feasibility(feasible=False, reason="forced"), m, hw)
    assert step is not None
    assert step.gpu_layers == cfg.gpu_layers  # layers untouched
    assert step.mode is ExecutionMode.EXTREME_SSD  # straight to the streaming rung


def test_repair_gives_up_on_a_failure_no_rung_can_fix():
    """A missing backend does not get better at a shorter context.

    The runtime here names vulkan, not bare ["cpu"]: a banner listing no accelerator at all is
    "we could not tell" rather than a denial (see
    test_a_banner_naming_no_accelerator_is_not_evidence_the_build_lacks_one), so it no longer
    produces the infeasibility this test needs to hand to repair(). A vulkan build asked to drive
    a cuda card is the real, unfixable mismatch the test is about."""
    m, hw = model_7b(), _machine(vram=24 * GIB, ram=64 * GIB)
    cfg = config()
    runtime = RuntimeProfile(name="llama.cpp", available=True, backends=["cpu", "vulkan"])
    result = verdict(m, cfg, hw, runtime=runtime)
    assert result.feasible is False
    assert ff.repair(cfg, result, m, hw) is None


def test_repair_gives_up_on_a_model_it_cannot_size():
    m, hw = model_7b(n_layers=0), _machine(vram=8 * GIB, ram=16 * GIB)
    assert ff.repair(config(), Feasibility(feasible=False, reason="forced"), m, hw) is None


def test_repair_fn_is_the_three_argument_shape_a_recovery_loop_can_call():
    """A caller holding a real OOM has no Feasibility object; it should not have to build one."""
    m, hw = model_7b(), _machine(vram=8 * GIB, ram=16 * GIB)
    too_big = config(context=65536)
    step = ff.repair_fn(too_big, m, hw)
    assert step is not None and step.context == 32768
    # A configuration the memory model says fits gets no memory-driven guess.
    assert ff.repair_fn(config(context=4096), m, hw) is None
    # Missing information is never guessed around, and nothing raises.
    assert ff.repair_fn(too_big) is None
    assert ff.repair_fn(too_big, model_7b(n_layers=0), hw) is None
    assert ff.repair_fn(config(cache_type_k="not-a-type"), m, hw) is None


def test_binding_pool_names_the_pool_that_overruns():
    m = model_70b_q8()
    vram_bound = _machine(vram=8 * GIB, ram=256 * GIB)
    ram_bound = _machine(vram=8 * GIB, ram=8 * GIB)
    roomy = _machine(vram=96 * GIB, ram=256 * GIB)
    cfg = config(gpu_layers=80, layers_total=80, mode=ExecutionMode.FULL_GPU, context=2048)
    assert ff.binding_pool(m, cfg, vram_bound) == ff.POOL_VRAM
    assert ff.binding_pool(m, replace(cfg, mode=ExecutionMode.CPU_RAM, gpu_layers=0),
                           ram_bound) == ff.POOL_RAM
    assert ff.binding_pool(m, cfg, roomy) is None


# =============================================================================================
# Repair converges: the ladder is not just ordered, it terminates somewhere useful
# =============================================================================================
@pytest.mark.parametrize("profile_name", sorted(ALL_PROFILES))
def test_repairing_a_1_5b_model_reaches_a_feasible_config_on_every_profile(profile_name):
    """A 1.5B q4 model should end up runnable on anything, given enough rungs of the ladder."""
    hw = ALL_PROFILES[profile_name]
    m = model_1_5b()
    cfg = config(context=32768, gpu_layers=m.n_layers, layers_total=m.n_layers,
                 mode=ff.classify_mode(m, 0, hw))
    for _ in range(40):
        result = verdict(m, cfg, hw)
        if result.feasible:
            break
        nxt = ff.repair(cfg, result, m, hw)
        if nxt is None:
            pytest.fail(f"{profile_name}: ladder exhausted with {result.reason}")
        cfg = nxt
    else:  # pragma: no cover
        pytest.fail(f"{profile_name}: repair did not converge")
    assert verdict(m, cfg, hw).feasible is True
    assert cfg.context >= fm.MIN_CONTEXT


# =============================================================================================
# Hardware fixtures
# =============================================================================================
def test_every_hardware_fixture_decodes_strictly():
    if not FIXTURE_DIR.is_dir():
        pytest.skip("no tests/fixtures/hardware directory")
    paths = sorted(FIXTURE_DIR.glob("*.json"))
    if not paths:
        pytest.skip("tests/fixtures/hardware is empty")
    for path in paths:
        HardwareProfile.from_dict(json.loads(path.read_text(encoding="utf-8")))
    assert sorted(fixture_profiles()) == [p.stem for p in paths]


@pytest.mark.parametrize("profile_name", sorted(ALL_PROFILES))
def test_a_70b_q8_is_only_full_gpu_where_69gb_of_weights_actually_fit(profile_name):
    """The headline invariant, swept across every machine this suite knows about."""
    hw = ALL_PROFILES[profile_name]
    m = model_70b_q8()
    mode = ff.classify_mode(m, 0, hw)
    if mode is ExecutionMode.FULL_GPU:
        assert ff.usable_vram_bytes(hw) >= fm.weights_bytes(m)
    else:
        assert ff.usable_vram_bytes(hw) < fm.weights_bytes(m)


@pytest.mark.parametrize("profile_name", sorted(ALL_PROFILES))
def test_capacity_helpers_are_sane_on_every_profile(profile_name):
    hw = ALL_PROFILES[profile_name]
    assert 0 <= ff.usable_vram_bytes(hw) <= max(1, hw.total_vram_bytes)
    assert 0 <= ff.usable_ram_bytes(hw) <= max(1, hw.memory.total_bytes)
    assert ff.usable_disk_bytes(hw) >= 0
