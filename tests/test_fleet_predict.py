"""Batch-12: the fleet analytic performance model (forgeloop/fleet/predict.py).

Hermetic: no GPU, no network, no timing of anything. Every machine and model is hand-built, which is
what lets these tests assert the model's SHAPE — that decode scales with bandwidth, that a hybrid
split combines harmonically, that a MoE's active parameters dominate, that EXTREME_SSD routes
through storage — rather than asserting particular tokens-per-second numbers, which would only be
testing the efficiency priors against themselves.

The one thing these tests do assert about magnitude is the honesty of the label: ``basis`` is always
``"analytic"``, ``confidence`` falls when inputs are unknown, and ``notes`` names every assumption."""
from __future__ import annotations

from dataclasses import replace

import pytest

from forgeloop.fleet import candidates as C
from forgeloop.fleet import predict as P
from forgeloop.fleet.types import (
    CpuInfo,
    ExecutionMode,
    GpuInfo,
    HardwareProfile,
    InferenceConfig,
    InterconnectInfo,
    MemoryInfo,
    MemoryEstimate,
    ModelProfile,
    StorageInfo,
)
from forgeloop.fleet.util import GIB


# ---------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------
def machine(vram_gb: float = 24, ram_gb: float = 64, ram_bw: float | None = 41.2,
            gpu_bw: float | None = 1008.0, gpu_name: str = "NVIDIA GeForce RTX 4090",
            storage_kind: str = "nvme", storage_bw: float | None = 6.1,
            cores: int = 16) -> HardwareProfile:
    gpus = []
    if vram_gb:
        gpus = [GpuInfo(index=0, vendor="NVIDIA", name=gpu_name, backend="cuda",
                        vram_total_bytes=int(vram_gb * GIB), vram_available_bytes=int(vram_gb * GIB),
                        bandwidth_gbps=gpu_bw, pcie_gen=4, pcie_width=16)]
    return HardwareProfile(
        cpu=CpuInfo(vendor="AuthenticAMD", model="AMD Ryzen 9 5950X", arch="x86_64",
                    physical_cores=cores, logical_cores=cores * 2, base_mhz=3400.0, max_mhz=4900.0,
                    flags={"avx", "avx2", "fma"}),
        memory=MemoryInfo(total_bytes=int(ram_gb * GIB), available_bytes=int(ram_gb * GIB),
                          kind="ddr4", measured_read_gbps=ram_bw),
        gpus=gpus,
        storage=[StorageInfo(path="/models", kind=storage_kind, free_bytes=900 * GIB,
                             total_bytes=2000 * GIB, measured_seq_read_gbps=storage_bw)],
        interconnect=InterconnectInfo(h2d_gbps=24.1),
        os_name="Linux",
    )


MODEL_7B = ModelProfile(repo_id="q/7b", architecture="qwen2", kind="dense",
                        params_total=7_620_000_000, params_active=7_620_000_000, n_layers=28,
                        n_embd=3584, n_heads=28, n_kv_heads=4, head_dim=128, context_native=32768,
                        source="gguf", quant="q4_k_m", weights_bytes=int(4.68 * GIB))

#: The two 671B models the MoE test turns on: same total parameters, same file size, same geometry.
MOE_671B = ModelProfile(repo_id="d/moe", architecture="deepseek2", kind="moe",
                        params_total=671_000_000_000, params_active=37_000_000_000, n_layers=61,
                        n_embd=7168, n_heads=128, n_kv_heads=128, head_dim=64, context_native=65536,
                        n_expert=256, n_expert_used=8, source="gguf", quant="q4_k_m",
                        weights_bytes=int(404 * GIB))
DENSE_671B = replace(MOE_671B, repo_id="d/dense", kind="dense", architecture="llama",
                     params_active=671_000_000_000, n_expert=0, n_expert_used=0)


def config(gpu_layers: int = 28, layers_total: int = 28, context: int = 4096,
           mode: ExecutionMode = ExecutionMode.FULL_GPU, **kw) -> InferenceConfig:
    return InferenceConfig(model_path="m-q4_k_m.gguf", context=context, gpu_layers=gpu_layers,
                           layers_total=layers_total, threads=16, mode=mode, **kw)


def estimate_for(model: ModelProfile, cfg: InferenceConfig) -> MemoryEstimate:
    return C.screen_footprint(cfg, model, model.weights_bytes)


def predict(model: ModelProfile, cfg: InferenceConfig, hw: HardwareProfile, **kw):
    return P.predict(model, cfg, hw, estimate_for(model, cfg), **kw)


# ---------------------------------------------------------------------------------------------
# Labelling — the point of the module
# ---------------------------------------------------------------------------------------------
def test_basis_is_always_analytic_and_notes_are_never_empty():
    pred = predict(MODEL_7B, config(), machine())
    assert pred.basis == "analytic"
    assert pred.notes, "an analytic number with no stated assumptions is a number pretending to be a fact"
    assert any("analytic" in n for n in pred.notes)
    assert 0.0 < pred.confidence <= P.BASE_CONFIDENCE


def test_prediction_is_deterministic():
    hw, cfg = machine(), config()
    assert predict(MODEL_7B, cfg, hw) == predict(MODEL_7B, cfg, hw)


def test_notes_distinguish_measured_bandwidth_from_a_prior():
    measured = predict(MODEL_7B, config(), machine(ram_bw=41.2))
    assert any("measured" in n for n in measured.notes)
    guessed = predict(MODEL_7B, config(gpu_layers=0, mode=ExecutionMode.CPU_RAM),
                      machine(vram_gb=0, ram_bw=None))
    assert any("PRIOR" in n for n in guessed.notes)


def test_unknown_model_size_produces_zero_and_zero_confidence():
    empty = ModelProfile(repo_id="x/y", n_layers=32)
    pred = P.predict(empty, config(), machine(), MemoryEstimate())
    assert pred.decode_tps == 0.0 and pred.confidence == 0.0
    assert any("unknown" in n for n in pred.notes)


# ---------------------------------------------------------------------------------------------
# Decode: bandwidth over bytes
# ---------------------------------------------------------------------------------------------
def test_decode_scales_with_bandwidth():
    slow = predict(MODEL_7B, config(), machine(gpu_bw=500.0))
    fast = predict(MODEL_7B, config(), machine(gpu_bw=1000.0))
    assert fast.decode_tps == pytest.approx(2 * slow.decode_tps, rel=0.01)


def test_decode_falls_as_the_kv_cache_grows():
    short = predict(MODEL_7B, config(context=4096), machine())
    long = predict(MODEL_7B, config(context=32768), machine())
    assert long.decode_tps < short.decode_tps
    # ... and the cache is a real term in the byte budget, not a rounding error.
    b_short, kv_short, _ = P.bytes_per_token(MODEL_7B, config(context=4096),
                                             estimate_for(MODEL_7B, config(context=4096)))
    b_long, kv_long, _ = P.bytes_per_token(MODEL_7B, config(context=32768),
                                           estimate_for(MODEL_7B, config(context=32768)))
    assert kv_long > kv_short > 0 and b_long > b_short


def test_quantized_kv_reduces_the_bytes_read_per_token():
    f16 = config(context=32768)
    q8 = config(context=32768, cache_type_k="q8_0", cache_type_v="q8_0")
    b_f16, _, _ = P.bytes_per_token(MODEL_7B, f16, estimate_for(MODEL_7B, f16))
    b_q8, _, _ = P.bytes_per_token(MODEL_7B, q8, estimate_for(MODEL_7B, q8))
    assert b_q8 < b_f16


def test_moe_active_parameters_dominate_decode():
    """A 671B/37B MoE must predict FAR faster than a dense 671B on the same box.

    Same total parameters, same file size, same layer geometry, same machine — the only difference is
    that a MoE token routes through ~5.5% of the weights. If the model used ``params_total`` this
    ratio would be 1.0 and the planner would reject the only architecture that makes a 671B model
    thinkable on a workstation."""
    hw = machine(vram_gb=0, ram_gb=768)
    cfg = config(gpu_layers=0, layers_total=61, mode=ExecutionMode.CPU_RAM)
    moe = predict(MOE_671B, cfg, hw)
    dense = predict(DENSE_671B, cfg, hw)
    assert moe.decode_tps > 10 * dense.decode_tps
    ratio = MOE_671B.params_active / MOE_671B.params_total
    b_moe, _, active = P.bytes_per_token(MOE_671B, cfg, estimate_for(MOE_671B, cfg))
    assert active == pytest.approx(ratio, rel=1e-6)
    assert any("MoE" in n for n in moe.notes)
    # The dense model has no MoE note to make: the same code path must not fabricate one.
    assert not any("MoE" in n for n in dense.notes)


def test_moe_also_dominates_prefill():
    hw = machine(vram_gb=0, ram_gb=768)
    cfg = config(gpu_layers=0, layers_total=61, mode=ExecutionMode.CPU_RAM)
    assert predict(MOE_671B, cfg, hw).prefill_tps > 10 * predict(DENSE_671B, cfg, hw).prefill_tps


# ---------------------------------------------------------------------------------------------
# Hybrid: the harmonic combination
# ---------------------------------------------------------------------------------------------
def test_hybrid_is_the_harmonic_combination_not_the_average():
    """Half the layers on a 1000 GB/s GPU and half on a 40 GB/s CPU is nowhere near 520 GB/s."""
    hw = machine(gpu_bw=1000.0, ram_bw=40.0)
    full = predict(MODEL_7B, config(gpu_layers=28, mode=ExecutionMode.FULL_GPU), hw)
    half = predict(MODEL_7B, config(gpu_layers=14, mode=ExecutionMode.HYBRID), hw)
    cpu = predict(MODEL_7B, config(gpu_layers=0, mode=ExecutionMode.CPU_RAM), hw)

    assert cpu.decode_tps < half.decode_tps < full.decode_tps
    arithmetic_mean_rate = 0.5 * full.decode_tps + 0.5 * cpu.decode_tps
    assert half.decode_tps < 0.25 * arithmetic_mean_rate, "a mean would flatter partial offload"
    # The exact identity: 1/t = 1/(f/bw_gpu + (1-f)/bw_cpu) over the same byte budget.
    expected = 1.0 / (0.5 / full.decode_tps + 0.5 / cpu.decode_tps)
    assert half.decode_tps == pytest.approx(expected, rel=0.02)


def test_hybrid_notes_explain_the_split_and_cost_confidence():
    hw = machine()
    half = predict(MODEL_7B, config(gpu_layers=14, mode=ExecutionMode.HYBRID), hw)
    full = predict(MODEL_7B, config(gpu_layers=28, mode=ExecutionMode.FULL_GPU), hw)
    assert any("HARMONIC" in n for n in half.notes)
    assert any("PCIe" in n for n in half.notes)
    assert half.confidence < full.confidence


def test_offloading_one_more_layer_never_makes_it_slower():
    hw = machine(gpu_bw=1008.0, ram_bw=41.2)
    rates = [predict(MODEL_7B, config(gpu_layers=n, mode=ExecutionMode.HYBRID), hw).decode_tps
             for n in range(0, 29, 4)]
    assert rates == sorted(rates)


# ---------------------------------------------------------------------------------------------
# EXTREME_SSD and MOE_STREAM
# ---------------------------------------------------------------------------------------------
def test_extreme_ssd_routes_through_storage_and_is_honestly_terrible():
    hw = machine(vram_gb=0, ram_gb=32, storage_bw=3.0)
    cfg = config(gpu_layers=0, layers_total=61, mode=ExecutionMode.EXTREME_SSD)
    pred = predict(DENSE_671B, cfg, hw)
    assert pred.decode_tps < 1.0, "this is the number the CLI must be able to warn with"
    assert any("EXTREME_SSD" in n for n in pred.notes)
    assert pred.confidence <= P.BASE_CONFIDENCE * P.CONFIDENCE_PENALTIES["extreme_mode"]


def test_extreme_ssd_tracks_the_storage_device_while_cpu_ram_does_not():
    nvme = machine(vram_gb=0, ram_gb=32, storage_bw=3.0)
    sata = machine(vram_gb=0, ram_gb=32, storage_bw=0.5)
    extreme = config(gpu_layers=0, layers_total=61, mode=ExecutionMode.EXTREME_SSD)
    assert predict(DENSE_671B, extreme, nvme).decode_tps > \
        3 * predict(DENSE_671B, extreme, sata).decode_tps

    # A resident model's DECODE rate must not depend on the drive it was loaded from...
    resident = config(gpu_layers=0, layers_total=28, mode=ExecutionMode.CPU_RAM)
    assert predict(MODEL_7B, resident, nvme).decode_tps == \
        pytest.approx(predict(MODEL_7B, resident, sata).decode_tps)
    # ... but its time-to-first-token does, because the file still has to be read once.
    assert predict(MODEL_7B, resident, sata).ttft_s > predict(MODEL_7B, resident, nvme).ttft_s


def test_moe_stream_charges_the_pcie_transfer():
    hw = machine(vram_gb=24, ram_gb=256)
    cfg = config(gpu_layers=61, layers_total=61, mode=ExecutionMode.MOE_STREAM)
    streamed = predict(MOE_671B, cfg, hw)
    resident = predict(MOE_671B, replace(cfg, mode=ExecutionMode.FULL_GPU), hw)
    assert streamed.decode_tps < resident.decode_tps
    assert any("PCIe" in n for n in streamed.notes)
    assert streamed.confidence < resident.confidence


# ---------------------------------------------------------------------------------------------
# Prefill and TTFT
# ---------------------------------------------------------------------------------------------
def test_known_gpu_uses_the_spec_table_and_unknown_falls_back_to_bandwidth():
    known = machine().primary_gpu
    tflops, source = P.gpu_fp16_tflops(known)
    assert source == "spec_table" and tflops == P.GPU_FP16_TFLOPS["rtx 4090"]

    unknown = machine(gpu_name="Some Vendor Accelerator X1").primary_gpu
    tflops, source = P.gpu_fp16_tflops(unknown)
    assert source == "bandwidth_derived" and tflops > 0

    blind = machine(gpu_name="Some Vendor Accelerator X1", gpu_bw=None).primary_gpu
    assert P.gpu_fp16_tflops(blind) == (None, "unknown")


def test_unknown_gpu_costs_confidence_but_still_predicts():
    known = predict(MODEL_7B, config(), machine())
    unknown = predict(MODEL_7B, config(), machine(gpu_name="Mystery Card", gpu_bw=None))
    assert unknown.decode_tps > 0 and unknown.prefill_tps > 0
    assert unknown.confidence < known.confidence
    assert any("PRIOR" in n for n in unknown.notes)


def test_cpu_prefill_uses_cores_isa_and_clock():
    slow = machine(vram_gb=0, cores=4)
    fast = machine(vram_gb=0, cores=16)
    cfg = config(gpu_layers=0, mode=ExecutionMode.CPU_RAM)
    assert predict(MODEL_7B, cfg, fast).prefill_tps == \
        pytest.approx(4 * predict(MODEL_7B, cfg, slow).prefill_tps, rel=0.01)

    avx512 = machine(vram_gb=0)
    avx512.cpu.flags = {"avx", "avx2", "avx512f"}
    assert P.cpu_flops(avx512)[0] == 2 * P.cpu_flops(machine(vram_gb=0))[0]
    # An unreported clock is an assumption, and it is announced as one.
    blind = machine(vram_gb=0)
    blind.cpu.base_mhz = 0.0
    blind.cpu.max_mhz = 0.0
    assert P.cpu_flops(blind)[1] is False
    assert any("ASSUMED" in n for n in predict(MODEL_7B, cfg, blind).notes)


def test_prefill_is_far_faster_than_decode_on_a_gpu():
    """Prefill is compute bound and batched; decode is memory bound and serial. Orders of magnitude."""
    pred = predict(MODEL_7B, config(), machine())
    assert pred.prefill_tps > 10 * pred.decode_tps


def test_ttft_is_prompt_over_prefill_plus_amortized_load():
    hw, cfg = machine(), config()
    pred = predict(MODEL_7B, cfg, hw, prompt_tokens=1024)
    load_s = MODEL_7B.weights_bytes / (6.1 * P.GBPS_TO_BYTES)
    expected = 1024 / pred.prefill_tps + load_s / P.LOAD_AMORTIZATION_REQUESTS
    assert pred.ttft_s == pytest.approx(expected, rel=1e-3)
    # A longer prompt costs more time to the first token; that is the whole point of the number.
    assert predict(MODEL_7B, cfg, hw, prompt_tokens=4096).ttft_s > pred.ttft_s


# ---------------------------------------------------------------------------------------------
# Confidence
# ---------------------------------------------------------------------------------------------
def test_confidence_falls_for_every_documented_unknown():
    best = predict(MODEL_7B, config(), machine())

    unmeasured_ram = predict(MODEL_7B, config(), machine(ram_bw=None))
    assert unmeasured_ram.confidence < best.confidence

    heuristic = predict(replace(MODEL_7B, source="heuristic"), config(), machine())
    assert heuristic.confidence < best.confidence

    quantized_kv = predict(MODEL_7B, config(cache_type_k="q8_0", cache_type_v="q8_0"), machine())
    assert quantized_kv.confidence < best.confidence

    extreme = predict(DENSE_671B, config(gpu_layers=0, layers_total=61,
                                         mode=ExecutionMode.EXTREME_SSD),
                      machine(vram_gb=0, ram_gb=32))
    assert extreme.confidence < 0.3

    # Confidence never reaches 1.0: an analytic model is an upper bound even when fully informed.
    assert best.confidence <= P.BASE_CONFIDENCE < 1.0


def test_confidence_compounds_when_everything_is_unknown():
    blind = HardwareProfile(cpu=CpuInfo(physical_cores=4, logical_cores=8),
                            memory=MemoryInfo(total_bytes=16 * GIB, available_bytes=8 * GIB),
                            gpus=[GpuInfo(index=0, name="", backend="cuda",
                                          vram_total_bytes=8 * GIB, vram_available_bytes=8 * GIB)],
                            os_name="Linux")
    pred = predict(replace(MODEL_7B, source="heuristic"),
                   config(gpu_layers=14, mode=ExecutionMode.HYBRID), blind)
    assert pred.confidence < 0.2
    assert pred.decode_tps > 0, "low confidence is not the same as no answer"


# ---------------------------------------------------------------------------------------------
# The learned seam
# ---------------------------------------------------------------------------------------------
def test_predict_learned_returns_none_today():
    """The seam exists; the model does not. Returning None is the honest state, not a stub bug."""
    features = P.feature_vector(MODEL_7B, config(), machine())
    assert P.predict_learned(features) is None
    assert P.predict_learned({}) is None


def test_feature_vector_is_deterministic_and_names_what_matters():
    hw, cfg = machine(), config()
    first = P.feature_vector(MODEL_7B, cfg, hw)
    assert first == P.feature_vector(MODEL_7B, cfg, hw)
    assert {"weights_bytes", "active_ratio", "kv_bytes", "gpu_fraction", "gpu_bandwidth_bytes",
            "ram_bandwidth_bytes", "context"} <= set(first)
    assert all(isinstance(v, float) for v in first.values())
    assert first["gpu_fraction"] == pytest.approx(1.0)
    assert P.feature_vector(MOE_671B, cfg, hw)["active_ratio"] < 0.1
