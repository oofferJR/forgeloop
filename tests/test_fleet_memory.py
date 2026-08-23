"""Batch-12: the fleet memory estimator (forgeloop/fleet/memory.py).

Hermetic and fast by construction: no network, no GPU, no model files, no subprocesses, no sleeps.
Every model here is a hand-built :class:`ModelProfile` with the real architectural numbers of the
family it names, and every hardware profile is either hand-built or loaded from
``tests/fixtures/hardware/*.json`` when that directory exists.

The invariants asserted here are the ones that, if they broke, would produce a plan that OOMs on a
real machine — the GQA head ratio, the block-scale overhead in quantized cache types, the K/V
asymmetry, and the round-trip between :func:`max_context_for` and :func:`kv_cache_bytes`."""
from __future__ import annotations

import json
from dataclasses import fields, replace
from pathlib import Path
from typing import Dict

import pytest

from forgeloop.fleet import memory as fm
from forgeloop.fleet.types import (
    CpuInfo,
    ExecutionMode,
    FleetError,
    GpuInfo,
    HardwareProfile,
    InferenceConfig,
    MemoryInfo,
    ModelProfile,
    QuantProfile,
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
    """A deterministic HardwareProfile. Zero VRAM means a machine with no accelerator at all."""
    gpus = []
    if vram > 0:
        gpus.append(
            GpuInfo(
                index=0,
                vendor="test",
                name=name,
                backend=backend,
                vram_total_bytes=vram,
                vram_available_bytes=vram_free or vram,
                unified_memory=unified,
            )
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
    """Equivalent hardware to what ``tests/fixtures/hardware`` is expected to hold.

    These exist so this suite is self-sufficient: the fixture directory is authored separately, and
    a test file that silently collects zero cases when it is missing is a test file that proves
    nothing."""
    return {
        "builtin_rtx4090_linux": _machine(name="RTX 4090", vram=24 * GIB, ram=64 * GIB),
        "builtin_rtx3070_windows": _machine(name="RTX 3070", vram=8 * GIB, ram=16 * GIB,
                                            os_name="Windows"),
        "builtin_macbook_m3": _machine(name="Apple M3 Pro", backend="metal", vram=18 * GIB,
                                       ram=24 * GIB, os_name="Darwin", unified=True),
        "builtin_cpu_only": _machine(ram=16 * GIB, os_name="Linux"),
        "builtin_tiny_laptop": _machine(name="Iris Xe", backend="vulkan", vram=2 * GIB,
                                        ram=8 * GIB, os_name="Windows", unified=True,
                                        free_disk=40 * GIB),
    }


def fixture_profiles() -> Dict[str, HardwareProfile]:
    """Load ``tests/fixtures/hardware/*.json`` if the directory exists; otherwise return ``{}``.

    Tolerant on purpose: the fixtures are authored by a different part of the batch, and a file this
    suite cannot decode is reported by :func:`test_every_hardware_fixture_decodes` rather than
    crashing every parametrized case in the module."""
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


def all_profiles() -> Dict[str, HardwareProfile]:
    """Built-ins plus whatever fixtures exist. Fixtures win on a name collision."""
    merged = dict(builtin_profiles())
    merged.update(fixture_profiles())
    return merged


ALL_PROFILES = all_profiles()


# ---------------------------------------------------------------------------------------------
# Models — real architectural numbers for the families they name
# ---------------------------------------------------------------------------------------------
def model_7b_gqa(**over) -> ModelProfile:
    """A Mistral-7B-shaped model: 32 layers, 32 query heads, 8 KV heads (a 4:1 GQA group)."""
    base = dict(repo_id="test/mistral-7b", architecture="llama", params_total=7_240_000_000,
                params_active=7_240_000_000, n_layers=32, n_embd=4096, n_heads=32, n_kv_heads=8,
                head_dim=128, context_native=32768, vocab_size=32000, quant="q4_k_m",
                source="gguf", name="Mistral 7B")
    base.update(over)
    return ModelProfile(**base)


def model_7b_mha(**over) -> ModelProfile:
    """The same model with multi-head attention: n_kv_heads == n_heads. The GQA control."""
    return model_7b_gqa(n_kv_heads=32, repo_id="test/llama-7b", name="Llama 7B", **over)


def model_70b_q8() -> ModelProfile:
    """Llama-3-70B at q8_0: 80 layers, 64 query heads, 8 KV heads, 128k vocabulary."""
    return ModelProfile(repo_id="test/llama-3-70b", architecture="llama",
                        params_total=70_600_000_000, params_active=70_600_000_000, n_layers=80,
                        n_embd=8192, n_heads=64, n_kv_heads=8, head_dim=128, context_native=8192,
                        vocab_size=128256, quant="q8_0", source="gguf", name="Llama 3 70B")


def model_moe() -> ModelProfile:
    """A Mixtral-shaped MoE: 46.7B total parameters, 12.9B active per token."""
    return ModelProfile(repo_id="test/mixtral-8x7b", architecture="llama", kind="moe",
                        params_total=46_700_000_000, params_active=12_900_000_000, n_layers=32,
                        n_embd=4096, n_heads=32, n_kv_heads=8, head_dim=128, context_native=32768,
                        vocab_size=32000, n_expert=8, n_expert_used=2, quant="q4_k_m",
                        source="gguf", name="Mixtral 8x7B")


def config(**over) -> InferenceConfig:
    """A launchable baseline config; override what a test is about."""
    base = dict(context=4096, gpu_layers=32, layers_total=32, mode=ExecutionMode.FULL_GPU,
                batch=512, ubatch=512, flash_attn=True, model_path="/models/m.gguf")
    base.update(over)
    return InferenceConfig(**base)


# =============================================================================================
# kv_cache_bytes — the exact formula
# =============================================================================================
def test_kv_cache_matches_the_formula_exactly():
    m = model_7b_gqa()
    # n_layers * context * n_kv_heads * kv_head_dim * bytes * parallel, per side, K + V.
    per_side = 32 * 4096 * 8 * 128 * 2
    assert fm.kv_cache_bytes(m, 4096) == 2 * per_side
    assert fm.kv_cache_bytes(m, 4096) == 512 * MIB


def test_gqa_and_mha_differ_by_exactly_the_head_ratio():
    """The invariant that matters most: KV sizing uses n_kv_heads, never n_heads.

    Using n_heads for a 4:1 GQA model inflates the cache exactly 4x, and for Llama-3-70B (64 query
    heads, 8 KV heads) exactly 8x — the difference between "needs 2.5 GB of cache" and "needs 20 GB
    of cache", i.e. between a plan that runs and a plan the planner refuses to make."""
    gqa, mha = model_7b_gqa(), model_7b_mha()
    ratio = mha.n_heads // gqa.n_kv_heads  # 32 / 8
    assert ratio == 4
    for ctx in (512, 4096, 32768):
        assert fm.kv_cache_bytes(mha, ctx) == ratio * fm.kv_cache_bytes(gqa, ctx)

    big = model_70b_q8()
    naive = replace(big, n_kv_heads=big.n_heads)
    assert fm.kv_cache_bytes(naive, 8192) == 8 * fm.kv_cache_bytes(big, 8192)


def test_kv_scales_linearly_in_context_layers_and_parallel():
    m = model_7b_gqa()
    assert fm.kv_cache_bytes(m, 8192) == 2 * fm.kv_cache_bytes(m, 4096)
    assert fm.kv_cache_bytes(m, 4096, parallel=4) == 4 * fm.kv_cache_bytes(m, 4096)
    assert fm.kv_cache_bytes(replace(m, n_layers=64), 4096) == 2 * fm.kv_cache_bytes(m, 4096)


def test_q8_kv_is_about_half_of_f16_and_carries_the_block_scale():
    """q8_0 is 8.5 bits per element, not 8: each 32-value block also stores an f16 scale.

    So the ratio is 8.5/16 = 0.53125 — "about half", and measurably MORE than half. Treating it as
    exactly half under-estimates the cache by 6%, in the direction that OOMs."""
    m = model_7b_gqa()
    f16 = fm.kv_cache_bytes(m, 4096)
    q8 = fm.kv_cache_bytes(m, 4096, kv_bits_k="q8_0", kv_bits_v="q8_0")
    assert q8 == pytest.approx(f16 * 0.53125)
    assert 0.5 < q8 / f16 < 0.55
    assert q8 > f16 // 2  # strictly more than half — the scales are real bytes


@pytest.mark.parametrize("kind,bits", sorted(fm.KV_TYPE_BITS.items()))
def test_every_kv_type_is_priced_at_its_true_block_cost(kind, bits):
    m = model_7b_gqa()
    elements = 32 * 4096 * 8 * 128
    assert fm.kv_cache_bytes(m, 4096, kv_bits_k=kind, kv_bits_v=kind) == 2 * int(
        elements * bits / 8
    )


def test_k_and_v_are_sized_independently_so_asymmetric_quant_works():
    """There is no blanket factor of 2: -ctk q8_0 -ctv f16 is a real, recommended configuration."""
    m = model_7b_gqa()
    k, v = fm.kv_cache_sides(m, 4096, kv_bits_k="q8_0", kv_bits_v="f16")
    assert v == 2 * 32 * 4096 * 8 * 128
    assert k == pytest.approx(v * 0.53125)
    assert fm.kv_cache_bytes(m, 4096, kv_bits_k="q8_0", kv_bits_v="f16") == k + v
    # ...and it lands strictly between the two symmetric configurations.
    both_f16 = fm.kv_cache_bytes(m, 4096)
    both_q8 = fm.kv_cache_bytes(m, 4096, kv_bits_k="q8_0", kv_bits_v="q8_0")
    assert both_q8 < k + v < both_f16


def test_kv_uses_explicit_head_dim_when_it_is_not_n_embd_over_n_heads():
    # Several architectures set a head dim that is NOT n_embd/n_heads; assuming otherwise
    # under-sizes the cache.
    odd = model_7b_gqa(head_dim=256)
    assert odd.kv_head_dim == 256
    assert fm.kv_cache_bytes(odd, 4096) == 2 * fm.kv_cache_bytes(model_7b_gqa(), 4096)


def test_missing_kv_heads_falls_back_to_n_heads_which_over_estimates():
    """An unknown group size must be treated as MHA (conservative), never as free."""
    m = model_7b_gqa(n_kv_heads=0)
    assert fm.kv_cache_bytes(m, 4096) == fm.kv_cache_bytes(model_7b_mha(), 4096)


def test_unsizable_model_raises_rather_than_returning_zero():
    for broken in (model_7b_gqa(n_layers=0),
                   model_7b_gqa(n_heads=0, n_kv_heads=0),
                   model_7b_gqa(head_dim=0, n_embd=0)):
        with pytest.raises(FleetError):
            fm.kv_cache_bytes(broken, 4096)


def test_bad_context_parallel_and_cache_type_raise():
    m = model_7b_gqa()
    with pytest.raises(FleetError):
        fm.kv_cache_bytes(m, 0)
    with pytest.raises(FleetError):
        fm.kv_cache_bytes(m, 4096, parallel=0)
    with pytest.raises(FleetError):
        fm.kv_cache_bytes(m, 4096, kv_bits_k="q4_k_m")  # a weights recipe, not a cache type


def test_kv_bits_accepts_names_numbers_and_quant_profiles():
    assert fm.kv_bits("q8_0") == 8.5
    assert fm.kv_bits("F16") == 16.0
    assert fm.kv_bits(16) == 16.0
    assert fm.kv_bits(QuantProfile(name="custom", bits_per_weight=5.5)) == 5.5


# =============================================================================================
# weights_bytes — prefer reality, record which
# =============================================================================================
def test_weights_prefers_the_real_file_size_over_the_prior():
    m = model_7b_gqa()
    real = 4_368_439_296
    detailed = fm.weights_bytes_detailed(m, file_size=real)
    assert detailed.bytes == real
    assert detailed.measured is True
    assert detailed.basis == "file_size"
    # ...and the computed fallback is close but not identical, which is exactly why it is a prior.
    computed = fm.weights_bytes_detailed(m)
    assert computed.measured is False
    assert computed.basis == "params_x_bits_per_weight"
    assert computed.bytes != real
    assert 0.9 < computed.bytes / real < 1.1


def test_weights_uses_the_size_recorded_on_the_model_before_computing_one():
    m = model_7b_gqa(weights_bytes=1234567890)
    detailed = fm.weights_bytes_detailed(m)
    assert detailed.bytes == 1234567890
    assert detailed.measured is True
    # An explicitly passed file size still wins over the recorded one.
    assert fm.weights_bytes(m, file_size=42) == 42


def test_weights_from_params_and_bits_per_weight():
    m = model_7b_gqa(quant="q8_0")
    assert fm.weights_bytes(m) == int(7_240_000_000 * 8.5 / 8)
    assert fm.weights_bytes(m, quant="f16") == 7_240_000_000 * 2


def test_moe_weights_count_every_expert_not_just_the_active_ones():
    moe = model_moe()
    assert fm.weights_bytes(moe) > fm.weights_bytes(replace(moe, params_total=moe.params_active))


def test_unknown_quant_and_unsizable_model_raise():
    with pytest.raises(FleetError):
        fm.weights_bytes(model_7b_gqa(quant="q3_ultra"))
    with pytest.raises(FleetError):
        fm.weights_bytes(model_7b_gqa(params_total=0, quant="q8_0"))
    with pytest.raises(FleetError):
        fm.weights_bytes(model_7b_gqa(quant=""))


def test_k_quant_recipe_bits_are_between_their_neighbours():
    # Sanity on the prior table: the recipes must be ordered the way their names claim.
    bpw = fm.QUANT_BITS_PER_WEIGHT
    assert bpw["q2_k"] < bpw["q3_k_m"] < bpw["q4_k_s"] < bpw["q4_k_m"] < bpw["q5_k_m"]
    assert bpw["q5_k_m"] < bpw["q6_k"] < bpw["q8_0"] < bpw["f16"] < bpw["f32"]
    assert bpw["q4_0"] == 4.5 and bpw["q8_0"] == 8.5  # block scales, not round numbers


# =============================================================================================
# compute_buffer_bytes — an approximation, calibrated high
# =============================================================================================
def test_flash_attention_collapses_the_attention_term():
    """A large reduction, not an infinite one: the f16 mask survives flash attention."""
    m = model_7b_gqa()
    off = fm.compute_buffer_terms(m, 512, 512, 32768, False)
    on = fm.compute_buffer_terms(m, 512, 512, 32768, True)
    ratio = off["compute_attention"] / on["compute_attention"]
    assert 20 < ratio < 100  # ~1/(2*n_heads) plus the accumulator, on a 32-head model
    assert on["compute_attention"] < off["compute_attention"] / 20
    # Everything else is untouched by the flag.
    for key in ("compute_logits", "compute_activations", "compute_input", "compute_graph"):
        assert on[key] == off[key]


def test_attention_scratch_grows_with_context_on_both_paths():
    """Slowly with flash attention (the f16 mask survives), steeply without it."""
    m = model_7b_gqa()
    for fa in (False, True):
        small = fm.compute_buffer_terms(m, 512, 512, 4096, fa)["compute_attention"]
        large = fm.compute_buffer_terms(m, 512, 512, 65536, fa)["compute_attention"]
        assert large > small
    no_fa = fm.compute_buffer_terms(m, 512, 512, 65536, False)["compute_attention"]
    assert no_fa == 512 * 65536 * 32 * 4  # the real, brutal number


def test_logits_term_is_ubatch_times_vocab_times_four():
    m = model_7b_gqa(vocab_size=128256)
    assert fm.compute_buffer_terms(m, 512, 256, 4096, True)["compute_logits"] == 256 * 128256 * 4


def test_compute_buffer_is_the_sum_of_its_named_terms_with_a_floor():
    m = model_7b_gqa()
    terms = fm.compute_buffer_terms(m, 512, 512, 4096, True)
    assert fm.compute_buffer_bytes(m, 512, 512, 4096, True) == max(
        fm.COMPUTE_BUFFER_FLOOR_BYTES, sum(terms.values())
    )
    tiny = ModelProfile(n_layers=1, n_embd=64, n_heads=1, n_kv_heads=1, head_dim=64, vocab_size=8,
                        params_total=1000, quant="f16")
    assert fm.compute_buffer_bytes(tiny, 1, 1, 128, True) == fm.COMPUTE_BUFFER_FLOOR_BYTES


def test_compute_buffer_does_not_scale_with_depth():
    # llama.cpp reuses one graph scratch arena across layers; a buffer that scaled with n_layers
    # would refuse configurations that run fine.
    m = model_7b_gqa()
    assert fm.compute_buffer_bytes(m, 512, 512, 4096, True) == fm.compute_buffer_bytes(
        replace(m, n_layers=80), 512, 512, 4096, True
    )


# =============================================================================================
# runtime_overhead_bytes
# =============================================================================================
def test_backend_overheads_are_ordered_and_never_free():
    assert fm.runtime_overhead_bytes("cuda") == fm.CUDA_CONTEXT_BYTES
    assert fm.runtime_overhead_bytes("ROCm") == fm.ROCM_CONTEXT_BYTES
    assert fm.runtime_overhead_bytes("metal") == fm.METAL_CONTEXT_BYTES
    assert fm.runtime_overhead_bytes("vulkan") == fm.VULKAN_CONTEXT_BYTES
    assert fm.runtime_overhead_bytes("cpu") == fm.CPU_RUNTIME_BYTES
    assert fm.CPU_RUNTIME_BYTES < fm.METAL_CONTEXT_BYTES < fm.CUDA_CONTEXT_BYTES
    assert fm.CUDA_CONTEXT_BYTES < fm.ROCM_CONTEXT_BYTES
    assert fm.CUDA_CONTEXT_BYTES >= 256 * MIB  # a few hundred MiB before a single weight lands


def test_unknown_backend_is_charged_at_the_accelerator_level():
    assert fm.runtime_overhead_bytes("some-new-npu") == fm.UNKNOWN_BACKEND_BYTES
    assert fm.runtime_overhead_bytes("some-new-npu") > fm.CPU_RUNTIME_BYTES


# =============================================================================================
# estimate — placement by mode
# =============================================================================================
def test_full_gpu_puts_everything_in_vram():
    m, hw = model_7b_gqa(), _machine(vram=24 * GIB, ram=64 * GIB)
    est = fm.estimate(m, config(), hw)
    assert est.vram_bytes == est.weights_bytes + est.kv_bytes + est.compute_bytes + est.runtime_bytes
    assert est.ram_bytes == fm.HOST_PROCESS_BYTES
    assert est.disk_bytes == 0
    assert est.total_bytes == est.vram_bytes + est.ram_bytes + est.disk_bytes


def test_cpu_ram_puts_everything_in_ram_and_no_vram():
    m, hw = model_7b_gqa(), _machine(vram=24 * GIB, ram=64 * GIB)
    est = fm.estimate(m, config(mode=ExecutionMode.CPU_RAM, gpu_layers=0), hw)
    assert est.vram_bytes == 0
    assert est.ram_bytes > est.weights_bytes + est.kv_bytes
    assert est.runtime_bytes == fm.CPU_RUNTIME_BYTES


def test_hybrid_splits_weights_by_layer_fraction():
    m, hw = model_7b_gqa(), _machine(vram=8 * GIB, ram=32 * GIB)
    half = fm.estimate(m, config(mode=ExecutionMode.HYBRID, gpu_layers=16), hw)
    none = fm.estimate(m, config(mode=ExecutionMode.HYBRID, gpu_layers=0), hw)
    full = fm.estimate(m, config(mode=ExecutionMode.HYBRID, gpu_layers=32), hw)
    assert none.breakdown["weights_vram"] == 0
    assert half.breakdown["weights_vram"] == pytest.approx(full.breakdown["weights_vram"] / 2,
                                                           rel=0.01)
    assert half.breakdown["weights_vram"] + half.breakdown["weights_ram"] == half.weights_bytes
    # The embedding/output tensors stay on the host until llama.cpp's "+1" is asked for.
    assert full.breakdown["weights_ram"] >= full.breakdown["weights_non_layer"] > 0
    plus_one = fm.estimate(m, config(mode=ExecutionMode.HYBRID, gpu_layers=33), hw)
    assert plus_one.breakdown["weights_ram"] == 0
    assert plus_one.breakdown["weights_vram"] == plus_one.weights_bytes


def test_hybrid_kv_follows_the_layers_that_live_on_the_gpu():
    """The documented convention: llama.cpp allocates each layer's cache on that layer's device."""
    m, hw = model_7b_gqa(), _machine(vram=8 * GIB, ram=32 * GIB)
    est = fm.estimate(m, config(mode=ExecutionMode.HYBRID, gpu_layers=8), hw)
    assert est.breakdown["kv_vram"] == est.kv_bytes * 8 // 32
    assert est.breakdown["kv_vram"] + est.breakdown["kv_ram"] == est.kv_bytes
    quarter = est.breakdown["kv_vram"]
    three = fm.estimate(m, config(mode=ExecutionMode.HYBRID, gpu_layers=24), hw)
    assert three.breakdown["kv_vram"] == 3 * quarter


def test_no_kv_offload_flag_keeps_the_whole_cache_in_host_ram():
    m, hw = model_7b_gqa(), _machine(vram=8 * GIB, ram=32 * GIB)
    cfg = config(mode=ExecutionMode.HYBRID, gpu_layers=16, extra={"no-kv-offload": ""})
    est = fm.estimate(m, cfg, hw)
    assert est.breakdown["kv_vram"] == 0
    assert est.breakdown["kv_ram"] == est.kv_bytes


def test_parallel_slots_multiply_the_cache_in_the_estimate():
    m, hw = model_7b_gqa(), _machine(vram=24 * GIB, ram=64 * GIB)
    one = fm.estimate(m, config(), hw)
    four = fm.estimate(m, config(extra={"parallel": "4"}), hw)
    assert four.kv_bytes == 4 * one.kv_bytes


def test_extreme_ssd_caps_the_resident_set_and_reports_the_rest_as_disk():
    m = model_70b_q8()
    hw = _machine(ram=16 * GIB, free_disk=500 * GIB)
    cfg = config(mode=ExecutionMode.EXTREME_SSD, gpu_layers=0, layers_total=80, context=2048)
    est = fm.estimate(m, cfg, hw)
    assert est.disk_bytes > 0
    assert est.ram_bytes < hw.memory.total_bytes
    assert est.breakdown["weights_mmap_resident"] + est.breakdown["weights_mmap_paged"] == (
        est.weights_bytes
    )
    assert est.total_bytes == est.vram_bytes + est.ram_bytes + est.disk_bytes


def test_moe_stream_keeps_the_active_fraction_resident():
    moe = model_moe()
    hw = _machine(ram=16 * GIB)
    cfg = config(mode=ExecutionMode.MOE_STREAM, gpu_layers=0, layers_total=32, context=2048)
    est = fm.estimate(moe, cfg, hw)
    active_share = est.weights_bytes * moe.params_active // moe.params_total
    assert est.breakdown["weights_mmap_resident"] >= active_share
    assert est.disk_bytes == est.weights_bytes - est.breakdown["weights_mmap_resident"]


def test_breakdown_names_every_term_so_the_cli_can_print_the_arithmetic():
    m, hw = model_7b_gqa(), _machine(vram=8 * GIB, ram=32 * GIB)
    est = fm.estimate(m, config(mode=ExecutionMode.HYBRID, gpu_layers=16), hw)
    for key in ("weights_total", "weights_per_layer", "weights_non_layer", "weights_vram",
                "weights_ram", "kv_total", "kv_k", "kv_v", "kv_vram", "kv_ram", "compute_logits",
                "compute_attention", "compute_activations", "compute_input", "compute_graph",
                "compute_total", "compute_vram", "compute_ram", "runtime_vram", "runtime_ram",
                "host_process", "vram_total", "ram_total", "disk_total"):
        assert key in est.breakdown, key
    assert est.breakdown["vram_total"] == est.vram_bytes
    assert est.breakdown["ram_total"] == est.ram_bytes


def test_breakdown_records_whether_the_weight_figure_was_measured():
    hw = _machine(vram=24 * GIB, ram=64 * GIB)
    estimated = fm.estimate(model_7b_gqa(), config(), hw)
    measured = fm.estimate(model_7b_gqa(weights_bytes=4_368_439_296), config(), hw)
    assert estimated.breakdown["weights_from_file_size"] == 0
    assert measured.breakdown["weights_from_file_size"] == 1
    assert measured.weights_bytes == 4_368_439_296


def test_estimate_is_deterministic():
    m, hw = model_7b_gqa(), _machine(vram=24 * GIB, ram=64 * GIB)
    cfg = config()
    first, second = fm.estimate(m, cfg, hw), fm.estimate(m, cfg, hw)
    assert first == second


def test_estimate_raises_when_the_model_cannot_be_sized():
    hw = _machine(vram=24 * GIB, ram=64 * GIB)
    with pytest.raises(FleetError):
        fm.estimate(model_7b_gqa(n_layers=0), config(), hw)
    with pytest.raises(FleetError):
        fm.estimate(model_7b_gqa(params_total=0, quant=""), config(), hw)


@pytest.mark.parametrize("profile_name", sorted(ALL_PROFILES))
@pytest.mark.parametrize("mode", list(ExecutionMode))
def test_every_mode_on_every_profile_produces_a_coherent_estimate(profile_name, mode):
    """Whatever the machine and whatever the mode, the estimate must be internally consistent."""
    hw = ALL_PROFILES[profile_name]
    m = model_7b_gqa()
    est = fm.estimate(m, config(mode=mode, gpu_layers=16, context=2048), hw)
    assert est.vram_bytes >= 0 and est.ram_bytes >= 0 and est.disk_bytes >= 0
    assert est.total_bytes == est.vram_bytes + est.ram_bytes + est.disk_bytes
    assert est.weights_bytes > 0 and est.kv_bytes > 0
    assert est.compute_bytes >= fm.COMPUTE_BUFFER_FLOOR_BYTES
    assert est.breakdown["weights_vram"] + est.breakdown["weights_ram"] + est.breakdown.get(
        "weights_disk", 0
    ) == est.weights_bytes


# =============================================================================================
# max_context_for — the inversion, and its round trip
# =============================================================================================
@pytest.mark.parametrize("budget_gib", [1, 2, 3, 5, 8, 13])
@pytest.mark.parametrize("types", [("f16", "f16"), ("q8_0", "q8_0"), ("q8_0", "f16"), ("q4_0", "q4_0")])
def test_max_context_round_trips_against_kv_cache_bytes(budget_gib, types):
    """Fits at N, does not fit at N+256. The property the automatic context sizer depends on."""
    m = model_7b_gqa()
    cfg = config(cache_type_k=types[0], cache_type_v=types[1], flash_attn=True)
    budget = budget_gib * GIB
    n = fm.max_context_for(m, cfg, budget)
    assert n >= fm.MIN_CONTEXT
    assert n % fm.CONTEXT_GRANULARITY == 0
    used = fm.kv_cache_bytes(m, n, kv_bits_k=types[0], kv_bits_v=types[1])
    assert used <= budget
    over = fm.kv_cache_bytes(m, n + fm.CONTEXT_GRANULARITY, kv_bits_k=types[0], kv_bits_v=types[1])
    assert over > budget


def test_max_context_returns_zero_when_not_even_the_minimum_fits():
    m = model_70b_q8()
    assert fm.max_context_for(m, config(), 1 * MIB) == 0
    assert fm.max_context_for(m, config(), 0) == 0
    assert fm.max_context_for(m, config(), -1) == 0


def test_max_context_honours_a_cap_and_stays_on_the_grid():
    m = model_7b_gqa()
    capped = fm.max_context_for(m, config(), 64 * GIB, cap=m.context_native)
    assert capped == m.context_native
    assert fm.max_context_for(m, config(), 64 * GIB, cap=5000) == 4864  # floored to 256


def test_quantized_kv_buys_more_context_for_the_same_budget():
    m = model_7b_gqa()
    f16 = fm.max_context_for(m, config(), 4 * GIB)
    q8 = fm.max_context_for(m, config(cache_type_k="q8_0", cache_type_v="q8_0", flash_attn=True),
                            4 * GIB)
    assert q8 > f16
    assert 1.8 < q8 / f16 < 1.9  # 16/8.5


def test_parallel_slots_shrink_the_context_that_fits():
    m = model_7b_gqa()
    one = fm.max_context_for(m, config(), 8 * GIB)
    four = fm.max_context_for(m, config(extra={"parallel": "4"}), 8 * GIB)
    assert four == pytest.approx(one / 4, rel=0.01)


# =============================================================================================
# max_gpu_layers_for — the same inversion for offload
# =============================================================================================
def test_max_gpu_layers_is_self_consistent_with_estimate():
    m = model_7b_gqa()
    hw = _machine(vram=8 * GIB, ram=32 * GIB)
    cfg = config(mode=ExecutionMode.HYBRID, gpu_layers=0, context=8192)
    for budget in (1 * GIB, 2 * GIB, 4 * GIB, 6 * GIB):
        n = fm.max_gpu_layers_for(m, cfg, budget)
        assert 0 <= n <= cfg.layers_total
        if n:
            assert fm.estimate(m, replace(cfg, gpu_layers=n), hw).vram_bytes <= budget
        if n < cfg.layers_total:
            assert fm.estimate(m, replace(cfg, gpu_layers=n + 1), hw).vram_bytes > budget


def test_max_gpu_layers_is_monotone_in_the_budget():
    m = model_7b_gqa()
    cfg = config(mode=ExecutionMode.HYBRID, gpu_layers=0)
    counts = [fm.max_gpu_layers_for(m, cfg, b * GIB) for b in (1, 2, 3, 4, 6, 8, 16)]
    assert counts == sorted(counts)
    assert counts[-1] == cfg.layers_total


def test_no_budget_means_no_layers():
    m = model_7b_gqa()
    cfg = config(mode=ExecutionMode.HYBRID, gpu_layers=0)
    assert fm.max_gpu_layers_for(m, cfg, 0) == 0
    assert fm.max_gpu_layers_for(m, cfg, 100 * MIB) == 0  # the CUDA context alone eats that


def test_longer_context_costs_offloaded_layers():
    """Because the KV cache follows the layers, a longer window makes each layer more expensive."""
    m = model_7b_gqa()
    short = fm.max_gpu_layers_for(m, config(mode=ExecutionMode.HYBRID, context=2048), 5 * GIB)
    long = fm.max_gpu_layers_for(m, config(mode=ExecutionMode.HYBRID, context=32768), 5 * GIB)
    assert long < short


def test_a_70b_q8_does_not_fit_an_8gb_card_at_any_layer_count():
    m = model_70b_q8()
    cfg = config(mode=ExecutionMode.HYBRID, gpu_layers=0, layers_total=80, context=4096)
    n = fm.max_gpu_layers_for(m, cfg, 8 * GIB)
    assert 0 <= n < 10  # a handful of layers at most, nowhere near all 80


# =============================================================================================
# Hardware fixtures
# =============================================================================================
def test_every_hardware_fixture_decodes_strictly():
    """Every JSON file in ``tests/fixtures/hardware`` must decode through the STRICT decoder.

    Strict, not tolerant: :func:`HardwareProfile.from_dict` raises on unknown keys precisely so a
    fixture that drifts from the contract is loud instead of silently half-loaded. The tolerant
    loader above exists to keep the rest of this module running while that gets fixed."""
    if not FIXTURE_DIR.is_dir():
        pytest.skip("no tests/fixtures/hardware directory")
    paths = sorted(FIXTURE_DIR.glob("*.json"))
    if not paths:
        pytest.skip("tests/fixtures/hardware is empty")
    for path in paths:
        profile = HardwareProfile.from_dict(json.loads(path.read_text(encoding="utf-8")))
        assert profile.memory.total_bytes > 0, path.name
        assert profile.fingerprint()
    assert sorted(fixture_profiles()) == [p.stem for p in paths]


def test_the_builtin_profiles_stand_in_when_fixtures_are_absent():
    assert len(ALL_PROFILES) >= len(builtin_profiles())
    for hw in ALL_PROFILES.values():
        assert isinstance(hw, HardwareProfile)
