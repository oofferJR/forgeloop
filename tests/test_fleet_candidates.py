"""Batch-12: the fleet candidate generator (forgeloop/fleet/candidates.py).

Hermetic and fast by construction: no network, no GPU, no model files, no subprocesses. Every
machine here is hand-built so the search rules can be tested against the shapes that actually occur
— a big discrete GPU, a small one, no GPU at all, a machine with undetected RAM — rather than
against whatever happens to be under the test runner.

The properties under test are the ones the rest of the pipeline relies on: the emitted list is
DEDUPLICATED, CAPPED, FEASIBLE, DETERMINISTIC, and never silently drops the best configuration of an
available quantization."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from forgeloop.fleet import candidates as C
from forgeloop.fleet.types import (
    CpuInfo,
    ExecutionMode,
    GpuInfo,
    HardwareProfile,
    InferenceConfig,
    InterconnectInfo,
    MemoryInfo,
    ModelFile,
    ModelProfile,
    Profile,
    RuntimeProfile,
    StorageInfo,
    UserPreference,
)
from forgeloop.fleet.util import GIB


# ---------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------
def machine(vram_gb: float = 24, ram_gb: float = 64, cores: int = 16, unified: bool = False,
            storage_kind: str = "nvme") -> HardwareProfile:
    """A deterministic machine. ``vram_gb=0`` means no GPU at all."""
    gpus = []
    if vram_gb:
        gpus = [GpuInfo(index=0, vendor="NVIDIA", name="NVIDIA GeForce RTX 4090", backend="cuda",
                        vram_total_bytes=int(vram_gb * GIB), vram_available_bytes=int(vram_gb * GIB),
                        bandwidth_gbps=1008.0, pcie_gen=4, pcie_width=16, unified_memory=unified)]
    return HardwareProfile(
        cpu=CpuInfo(vendor="AuthenticAMD", model="AMD Ryzen 9 5950X", arch="x86_64",
                    physical_cores=cores, logical_cores=cores * 2, base_mhz=3400.0, max_mhz=4900.0,
                    flags={"avx", "avx2", "fma"}),
        memory=MemoryInfo(total_bytes=int(ram_gb * GIB), available_bytes=int(ram_gb * GIB), kind="ddr4",
                          speed_mhz=3600, channels=2, measured_read_gbps=41.2),
        gpus=gpus,
        storage=[StorageInfo(path="/models", kind=storage_kind, free_bytes=900 * GIB,
                             total_bytes=2000 * GIB, measured_seq_read_gbps=6.1)],
        interconnect=InterconnectInfo(h2d_gbps=24.1),
        os_name="Linux",
    )


MODEL_7B = ModelProfile(
    repo_id="Qwen/Qwen2.5-Coder-7B-Instruct-GGUF", architecture="qwen2", kind="dense",
    params_total=7_620_000_000, params_active=7_620_000_000, n_layers=28, n_embd=3584,
    n_heads=28, n_kv_heads=4, head_dim=128, context_native=32768, vocab_size=152064,
    source="gguf", name="Qwen2.5-Coder-7B-Instruct")

MODEL_32B = ModelProfile(
    repo_id="Qwen/Qwen2.5-Coder-32B-Instruct-GGUF", architecture="qwen2", kind="dense",
    params_total=32_760_000_000, params_active=32_760_000_000, n_layers=64, n_embd=5120,
    n_heads=40, n_kv_heads=8, head_dim=128, context_native=32768, vocab_size=152064,
    source="gguf", name="Qwen2.5-Coder-32B-Instruct")

#: (quant, GB on disk) as a repo would list them.
QUANTS_7B = (("Q8_0", 8.1), ("Q6_K", 6.25), ("Q5_K_M", 5.44), ("Q4_K_M", 4.68),
             ("Q3_K_M", 3.81), ("IQ2_M", 2.78))
QUANTS_32B = (("Q8_0", 34.8), ("Q6_K", 26.9), ("Q5_K_M", 23.3), ("Q4_K_M", 19.9),
              ("Q3_K_M", 15.9), ("IQ2_M", 11.3))


def files_for(model: ModelProfile, quants=QUANTS_7B):
    stem = (model.name or "model").lower()
    return [ModelFile(repo_id=model.repo_id, filename=f"{stem}-{q.lower()}.gguf",
                      size_bytes=int(gb * GIB), quant=q) for q, gb in quants]


FULL_RUNTIME = RuntimeProfile(name="llama.cpp", version="b4321", available=True,
                              backends=["cuda"], features={"flash_attn", "kv_quant", "tensor_split"},
                              binary="llama-server")
BARE_RUNTIME = RuntimeProfile(name="llama.cpp", version="b1", available=True, backends=["cpu"])


def keys(configs):
    return [c.key() for c in configs]


def screen(config: InferenceConfig, model: ModelProfile, files):
    quant = C.normalize_quant(config.model_path.rsplit("-", 1)[-1].replace(".gguf", ""))
    weights, _ = C.weights_bytes_for_quant(files, model, quant)
    return C.screen_footprint(config, model, weights)


# ---------------------------------------------------------------------------------------------
# Quantization parsing and sizing
# ---------------------------------------------------------------------------------------------
def test_quant_names_normalize_and_look_up():
    assert C.normalize_quant("Q4_K_M") == "q4_k_m"
    assert C.normalize_quant("IQ3-XXS") == "iq3_xxs"
    assert C.quant_profile("Q4_K_M").bits_per_weight == pytest.approx(4.83)
    # A quality prior is a PRIOR: the contract's provenance flag must stay False.
    assert C.quant_profile("Q4_K_M").measured is False


def test_unknown_quant_is_inferred_and_says_so():
    qp = C.quant_profile("Q4_K_XL")
    assert qp.bits_per_weight == pytest.approx(4.5)
    assert "INFERRED" in qp.notes
    assert qp.measured is False
    # Nothing parseable at all still returns a usable profile rather than raising.
    assert C.quant_profile("banana").bits_per_weight > 0


def test_quant_extracted_from_filename_including_shards():
    assert C._quant_from_filename("Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf") == "q4_k_m"
    assert C._quant_from_filename("model-IQ3_XXS-00001-of-00003.gguf") == "iq3_xxs"
    assert C._quant_from_filename("llama-3.1-8b-f16.gguf") == "f16"
    assert C._quant_from_filename("model.gguf") == ""


def test_available_quants_orders_by_size_and_dedups_shards():
    files = [
        ModelFile(filename="m-Q4_K_M-00001-of-00002.gguf", size_bytes=2 * GIB),
        ModelFile(filename="m-Q4_K_M-00002-of-00002.gguf", size_bytes=2 * GIB),
        ModelFile(filename="m-Q8_0.gguf", size_bytes=8 * GIB, quant="Q8_0"),
    ]
    assert C.available_quants(files) == ["q8_0", "q4_k_m"]
    # Shards sum, and the number is real (from the listing), not derived from bits-per-weight.
    total, from_listing = C.weights_bytes_for_quant(files, MODEL_7B, "q4_k_m")
    assert total == 4 * GIB and from_listing is True


def test_weights_fall_back_to_arithmetic_when_no_sizes():
    files = [ModelFile(filename="m-Q4_K_M.gguf", size_bytes=0, quant="Q4_K_M")]
    total, from_listing = C.weights_bytes_for_quant(files, MODEL_7B, "q4_k_m")
    assert from_listing is False
    assert total == int(MODEL_7B.params_total * 4.83 / 8)


def test_kv_bytes_uses_kv_heads_not_attention_heads():
    # 28 layers x 4096 tokens x 4 kv heads x 128 dim x 2 (K and V) x 2 bytes
    expected = 28 * 4096 * 4 * 128 * 2 * 2
    assert C.kv_bytes(MODEL_7B, 4096, "f16", "f16") == expected
    # q8_0 is 8.5 bits = 1.0625 bytes per element, so the cache shrinks by exactly that ratio.
    assert C.kv_bytes(MODEL_7B, 4096, "q8_0", "q8_0") == pytest.approx(expected * 1.0625 / 2, rel=1e-6)
    # Unknown geometry is unknown, never free.
    assert C.kv_bytes(ModelProfile(), 4096, "f16", "f16") == 0


# ---------------------------------------------------------------------------------------------
# The cap, the dedup, the determinism
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("profile", list(Profile))
def test_output_is_deduplicated_and_capped(profile):
    pref = UserPreference(profile=profile, use_cases={"code": 1.0}, allow_extreme=True)
    out = C.generate(files_for(MODEL_7B), MODEL_7B, machine(), pref, FULL_RUNTIME)
    assert out, "a 7B on a 24 GB card must produce candidates"
    assert len(out) <= C.MAX_CANDIDATES
    assert len(set(keys(out))) == len(out), "two configurations shared a benchmark cache key"


@pytest.mark.parametrize("profile", list(Profile))
def test_generation_is_deterministic(profile):
    pref = UserPreference(profile=profile, use_cases={"code": 0.7, "chat": 0.3})
    files, hw = files_for(MODEL_32B, QUANTS_32B), machine(vram_gb=16)
    first = C.generate(files, MODEL_32B, hw, pref, FULL_RUNTIME)
    second = C.generate(files, MODEL_32B, hw, pref, FULL_RUNTIME)
    assert keys(first) == keys(second)
    # ... and byte-identical field by field, not merely hash-equal.
    assert [c.to_dict() for c in first] == [c.to_dict() for c in second]


def test_every_emitted_config_actually_fits():
    pref = UserPreference(profile=Profile.BALANCED, use_cases={"code": 1.0})
    hw, files = machine(vram_gb=12, ram_gb=32), files_for(MODEL_32B, QUANTS_32B)
    out = C.generate(files, MODEL_32B, hw, pref, FULL_RUNTIME)
    assert out
    for cfg in out:
        est = screen(cfg, MODEL_32B, files)
        assert est.vram_bytes <= C.vram_budget_bytes(hw)
        assert est.ram_bytes <= C.ram_budget_bytes(hw)


def test_the_cap_never_drops_a_quants_full_offload_configuration():
    """Regression: an earlier ordering ranked context above offload, so a quant whose full-offload
    configuration only existed at a shorter context lost it to the cap — the cap silently discarding
    that quant's best plan, which is precisely what the preference ordering exists to prevent."""
    pref = UserPreference(profile=Profile.BALANCED, use_cases={"code": 1.0})
    hw, files = machine(vram_gb=24), files_for(MODEL_32B, QUANTS_32B)
    out = C.generate(files, MODEL_32B, hw, pref, FULL_RUNTIME)
    contexts = C._context_points(MODEL_32B, pref)
    for quant in C.available_quants(files):
        weights, _ = C.weights_bytes_for_quant(files, MODEL_32B, quant)
        fits_fully = any(
            C.max_gpu_layers(MODEL_32B, weights, ctx, "f16", "f16", 512, hw) >= MODEL_32B.n_layers
            for ctx in contexts)
        if not fits_fully:
            continue
        emitted = [c for c in out if C._quant_from_filename(c.model_path) == quant]
        assert any(c.gpu_layers == MODEL_32B.n_layers for c in emitted), (
            f"{quant} can run entirely on the GPU but no full-offload config survived the cap")


def test_spine_keeps_one_config_per_quant_even_under_the_cap():
    """The cap must never be the reason a whole quantization disappears."""
    pref = UserPreference(profile=Profile.BALANCED, use_cases={"code": 1.0})
    files = files_for(MODEL_7B)
    out = C.generate(files, MODEL_7B, machine(), pref, FULL_RUNTIME)
    emitted = {C._quant_from_filename(c.model_path) for c in out}
    assert emitted == set(C.available_quants(files))


HUGE = ModelProfile(repo_id="x/huge", architecture="llama", params_total=671_000_000_000,
                    params_active=671_000_000_000, n_layers=61, n_embd=7168, n_heads=128,
                    n_kv_heads=128, head_dim=64, context_native=8192, source="gguf")
HUGE_FILES = [ModelFile(filename="huge-q4_k_m.gguf", size_bytes=int(404 * GIB), quant="Q4_K_M")]


def test_empty_list_when_nothing_can_possibly_fit():
    """An empty list is a real answer: 'nothing here runs this model'. Not an exception, not a lie."""
    box = machine(vram_gb=0, ram_gb=16)
    assert C.generate(HUGE_FILES, HUGE, box, UserPreference(profile=Profile.BALANCED),
                      FULL_RUNTIME) == []
    # ... unless the user explicitly accepted the pain, in which case EXTREME_SSD appears.
    extreme = C.generate(HUGE_FILES, HUGE, box, UserPreference(profile=Profile.MAKE_IT_RUN,
                                                               allow_extreme=True), FULL_RUNTIME)
    assert extreme and all(c.mode == ExecutionMode.EXTREME_SSD for c in extreme)


def test_streaming_does_not_make_the_kv_cache_free():
    """A machine too small for the CACHE gets nothing, even in the escape-hatch profile."""
    no_room_for_cache = machine(vram_gb=0, ram_gb=4)  # 8 GB of KV at 4K context on this model
    pref = UserPreference(profile=Profile.MAKE_IT_RUN, allow_extreme=True)
    assert C.generate(HUGE_FILES, HUGE, no_room_for_cache, pref, FULL_RUNTIME) == []


def test_extreme_is_never_offered_on_a_spinning_disk():
    hdd = machine(vram_gb=0, ram_gb=16, storage_kind="hdd")
    pref = UserPreference(profile=Profile.MAKE_IT_RUN, allow_extreme=True)
    assert C.generate(HUGE_FILES, HUGE, hdd, pref, FULL_RUNTIME) == []


# ---------------------------------------------------------------------------------------------
# The pruning rules, each tested as a rule
# ---------------------------------------------------------------------------------------------
def test_no_gpu_means_no_offload_and_cpu_mode():
    pref = UserPreference(profile=Profile.BALANCED)
    out = C.generate(files_for(MODEL_7B), MODEL_7B, machine(vram_gb=0), pref, FULL_RUNTIME)
    assert out
    assert all(c.gpu_layers == 0 for c in out)
    assert all(c.mode == ExecutionMode.CPU_RAM for c in out)
    assert all(c.flash_attn is False for c in out), "flash attention needs something offloaded"


def test_partial_offload_is_pruned_when_everything_fits():
    """Rule 3: a hybrid split is dominated by the full offload it is a subset of."""
    pref = UserPreference(profile=Profile.BALANCED)
    out = C.generate(files_for(MODEL_7B), MODEL_7B, machine(vram_gb=24), pref, FULL_RUNTIME)
    for cfg in out:
        assert cfg.gpu_layers == MODEL_7B.n_layers
        assert cfg.mode == ExecutionMode.FULL_GPU


def test_hybrid_points_appear_when_the_model_is_too_big_for_vram():
    pref = UserPreference(profile=Profile.BALANCED, use_cases={"chat": 1.0})
    out = C.generate(files_for(MODEL_32B, QUANTS_32B), MODEL_32B, machine(vram_gb=12), pref,
                     FULL_RUNTIME)
    assert out
    modes = {c.mode for c in out}
    assert ExecutionMode.HYBRID in modes
    offloads = sorted({c.gpu_layers for c in out})
    assert len(offloads) > 1, "the ladder must offer fallbacks below the computed maximum"
    assert max(offloads) < MODEL_32B.n_layers


def test_threads_leave_a_core_for_the_driver_only_on_hybrid_gpu_machines():
    pref = UserPreference(profile=Profile.BALANCED, use_cases={"chat": 1.0})
    hybrid = C.generate(files_for(MODEL_32B, QUANTS_32B), MODEL_32B, machine(vram_gb=12), pref,
                        FULL_RUNTIME)
    assert {16, 15} <= {c.threads for c in hybrid}
    # Under full offload the CPU only samples: searching thread counts there measures noise.
    full = C.generate(files_for(MODEL_7B), MODEL_7B, machine(vram_gb=24), pref, FULL_RUNTIME)
    assert {c.threads for c in full} == {16}
    # No GPU: nobody to leave a core for.
    cpu = C.generate(files_for(MODEL_7B), MODEL_7B, machine(vram_gb=0), pref, FULL_RUNTIME)
    assert {c.threads for c in cpu} == {16}


def test_kv_quantization_is_gated_on_the_runtime_and_on_make_it_run():
    files, hw = files_for(MODEL_7B), machine()
    balanced = C.generate(files, MODEL_7B, hw, UserPreference(profile=Profile.BALANCED), FULL_RUNTIME)
    assert {c.cache_type_k for c in balanced} == {"f16", "q8_0"}
    assert "q4_0" not in {c.cache_type_k for c in balanced}

    rescue = C.generate(files, MODEL_7B, hw, UserPreference(profile=Profile.MAKE_IT_RUN), FULL_RUNTIME)
    assert "q4_0" in {c.cache_type_k for c in rescue}

    # A build that never told us it supports kv_quant does not get the flag.
    bare = C.generate(files, MODEL_7B, hw, UserPreference(profile=Profile.MAKE_IT_RUN), BARE_RUNTIME)
    assert {c.cache_type_k for c in bare} == {"f16"}


def test_flash_attention_follows_the_build_not_the_search():
    files, hw = files_for(MODEL_7B), machine()
    with_fa = C.generate(files, MODEL_7B, hw, UserPreference(), FULL_RUNTIME)
    assert all(c.flash_attn for c in with_fa)
    without = C.generate(files, MODEL_7B, hw, UserPreference(), BARE_RUNTIME)
    assert not any(c.flash_attn for c in without)


def test_quantized_v_cache_never_escapes_without_flash_attention():
    """llama.cpp requires flash attention for a quantized V cache; an illegal pair must not ship."""
    kv_only = RuntimeProfile(name="llama.cpp", available=True, features={"kv_quant"})
    out = C.generate(files_for(MODEL_7B), MODEL_7B, machine(), UserPreference(), kv_only)
    for cfg in out:
        if not cfg.flash_attn:
            assert cfg.cache_type_v in ("f16", "bf16", "f32")


def test_mlock_is_a_variant_and_only_where_the_ram_supports_it():
    pref = UserPreference(profile=Profile.BALANCED)
    roomy = C.generate(files_for(MODEL_7B), MODEL_7B, machine(vram_gb=0, ram_gb=64), pref, FULL_RUNTIME)
    assert any(c.mlock for c in roomy) and any(not c.mlock for c in roomy)
    assert all(c.mmap for c in roomy), "mmap is not a search axis"
    # Every mlock variant must clear its FULL resident footprint plus the margin, not just weights.
    files = files_for(MODEL_7B)
    for hw in (machine(vram_gb=0, ram_gb=64), machine(vram_gb=0, ram_gb=6)):
        budget = C.ram_budget_bytes(hw)
        for cfg in C.generate(files, MODEL_7B, hw, pref, FULL_RUNTIME):
            if cfg.mlock:
                est = screen(cfg, MODEL_7B, files)
                assert est.ram_bytes * (1.0 + C.MLOCK_MARGIN_FRACTION) <= budget

    # A machine where the only surviving config fits but has no room to spare is never told to pin.
    tight = C.generate(files, MODEL_7B, machine(vram_gb=0, ram_gb=4.5), pref, FULL_RUNTIME)
    assert tight and not any(c.mlock for c in tight)


def test_context_ladder_respects_the_native_window_and_the_use_cases():
    files = files_for(MODEL_7B)
    code = C.generate(files, MODEL_7B, machine(), UserPreference(use_cases={"code": 1.0}), FULL_RUNTIME)
    chat = C.generate(files, MODEL_7B, machine(), UserPreference(use_cases={"chat": 1.0}), FULL_RUNTIME)
    assert max(c.context for c in code) == 32768, "code work centres on the long rungs"
    assert max(c.context for c in chat) <= 16384, "a chat mix should not pay for 32K by default"
    assert all(c.context <= MODEL_7B.context_native for c in code + chat)


def test_explicit_context_target_is_obeyed_not_negotiated():
    files = files_for(MODEL_7B)
    out = C.generate(files, MODEL_7B, machine(), UserPreference(context_target=8192), FULL_RUNTIME)
    assert {c.context for c in out} == {8192}
    # ... and is still clamped to what the model can actually do.
    out = C.generate(files, MODEL_7B, machine(), UserPreference(context_target=1_000_000), FULL_RUNTIME)
    assert {c.context for c in out} == {MODEL_7B.context_native}


def test_unknown_native_context_falls_back_to_the_floor():
    model = ModelProfile(repo_id="x/y", architecture="llama", params_total=7_000_000_000,
                         params_active=7_000_000_000, n_layers=32, n_embd=4096, n_heads=32,
                         n_kv_heads=8, head_dim=128, context_native=0, source="heuristic")
    files = [ModelFile(filename="y-q4_k_m.gguf", size_bytes=4 * GIB, quant="Q4_K_M")]
    out = C.generate(files, model, machine(), UserPreference(), FULL_RUNTIME)
    assert out and {c.context for c in out} == {C.CONTEXT_FALLBACK}


def test_quality_and_speed_profiles_lead_with_different_quants():
    files, hw = files_for(MODEL_7B), machine()
    quality = C.generate(files, MODEL_7B, hw, UserPreference(profile=Profile.QUALITY), FULL_RUNTIME)
    speed = C.generate(files, MODEL_7B, hw, UserPreference(profile=Profile.SPEED), FULL_RUNTIME)
    q_first = C.quant_profile(C._quant_from_filename(quality[0].model_path)).bits_per_weight
    s_first = C.quant_profile(C._quant_from_filename(speed[0].model_path)).bits_per_weight
    assert q_first > s_first
    # SPEED prefers small, but not "the model stopped being the model" small.
    assert C.quant_profile(C._quant_from_filename(speed[0].model_path)).quality_prior >= C.SPEED_QUALITY_FLOOR


# ---------------------------------------------------------------------------------------------
# Budgets
# ---------------------------------------------------------------------------------------------
def test_max_gpu_layers_is_monotone_in_vram():
    files = files_for(MODEL_32B, QUANTS_32B)
    w, _ = C.weights_bytes_for_quant(files, MODEL_32B, "q4_k_m")
    seen = [C.max_gpu_layers(MODEL_32B, w, 8192, "f16", "f16", 512, machine(vram_gb=v))
            for v in (8, 12, 16, 24, 48)]
    assert seen == sorted(seen)
    assert seen[0] < MODEL_32B.n_layers and seen[-1] == MODEL_32B.n_layers


def test_unified_memory_is_not_double_counted():
    """On Apple Silicon 'VRAM' is a window onto RAM: summing the two invents a machine."""
    hw = machine(vram_gb=64, ram_gb=64, unified=True)
    assert C.vram_budget_bytes(hw) <= C.ram_budget_bytes(hw)


def test_undetected_ram_produces_a_cautious_answer_not_a_crash():
    blind = HardwareProfile(cpu=CpuInfo(physical_cores=4, logical_cores=8), os_name="Linux")
    assert C.ram_budget_bytes(blind) == int(C.RAM_UNKNOWN_PRIOR_BYTES * C.RAM_USABLE_FRACTION)
    out = C.generate(files_for(MODEL_7B), MODEL_7B, blind, UserPreference(), FULL_RUNTIME)
    assert all(c.gpu_layers == 0 for c in out)


# ---------------------------------------------------------------------------------------------
# expand_around — the autotuner neighbourhood
# ---------------------------------------------------------------------------------------------
def _centre(gpu_layers: int = 40) -> InferenceConfig:
    return InferenceConfig(model_path="qwen2.5-coder-32b-instruct-q4_k_m.gguf", context=8192,
                           gpu_layers=gpu_layers, layers_total=MODEL_32B.n_layers, batch=2048,
                           ubatch=512, threads=16, mode=ExecutionMode.HYBRID, flash_attn=True)


def _model_32b_sized() -> ModelProfile:
    from dataclasses import replace
    return replace(MODEL_32B, quant="q4_k_m", weights_bytes=int(19.9 * GIB))


def test_expand_around_is_single_axis_deduped_and_excludes_the_centre():
    model, hw = _model_32b_sized(), machine(vram_gb=24)
    centre = _centre()
    out = C.expand_around(centre, model, hw)
    assert out
    assert centre.key() not in keys(out)
    assert len(set(keys(out))) == len(out)
    for cfg in out:
        differing = sum([cfg.gpu_layers != centre.gpu_layers,
                         cfg.threads != centre.threads,
                         (cfg.batch, cfg.ubatch) != (centre.batch, centre.ubatch)])
        assert differing == 1, "coordinate descent: exactly one axis moves at a time"


def test_expand_around_visits_the_documented_deltas():
    model, hw = _model_32b_sized(), machine(vram_gb=48)
    centre = _centre(gpu_layers=32)
    out = C.expand_around(centre, model, hw)
    offloads = [c.gpu_layers for c in out if c.threads == centre.threads
                and (c.batch, c.ubatch) == (centre.batch, centre.ubatch)]
    assert offloads == [30, 34, 28, 36], "closest first, then wider — and deterministic"
    threads = [c.threads for c in out if c.gpu_layers == centre.gpu_layers
               and (c.batch, c.ubatch) == (centre.batch, centre.ubatch)]
    assert threads == [14, 18]
    batches = [(c.batch, c.ubatch) for c in out if c.gpu_layers == centre.gpu_layers
               and c.threads == centre.threads]
    assert batches == [(1024, 256), (4096, 1024)]


def test_expand_around_snaps_a_config_that_sits_between_batch_rungs():
    from dataclasses import replace as dc_replace
    model, hw = _model_32b_sized(), machine(vram_gb=48)
    odd = dc_replace(_centre(gpu_layers=32), batch=1500, ubatch=400)
    batches = [(c.batch, c.ubatch) for c in C.expand_around(odd, model, hw)
               if c.gpu_layers == odd.gpu_layers and c.threads == odd.threads]
    # Nearest rung first (the snap), then one step each way from it.
    assert batches == [(2048, 512), (1024, 256), (4096, 1024)]


def test_expand_around_is_deterministic_and_feasible():
    model, hw = _model_32b_sized(), machine(vram_gb=12, ram_gb=32)
    centre = _centre(gpu_layers=20)
    first, second = C.expand_around(centre, model, hw), C.expand_around(centre, model, hw)
    assert keys(first) == keys(second)
    for cfg in first:
        est = C.screen_footprint(cfg, model, model.weights_bytes)
        assert est.vram_bytes <= C.vram_budget_bytes(hw)
        assert est.ram_bytes <= C.ram_budget_bytes(hw)


def test_expand_around_recomputes_mode_but_preserves_the_streaming_modes():
    from dataclasses import replace
    model, hw = _model_32b_sized(), machine(vram_gb=48)
    dropping = C.expand_around(_centre(gpu_layers=2), model, hw)
    zero = [c for c in dropping if c.gpu_layers == 0]
    assert zero and zero[0].mode == ExecutionMode.CPU_RAM
    reaching = C.expand_around(_centre(gpu_layers=62), model, hw)
    full = [c for c in reaching if c.gpu_layers == MODEL_32B.n_layers]
    assert full and full[0].mode == ExecutionMode.FULL_GPU
    extreme = replace(_centre(gpu_layers=10), mode=ExecutionMode.EXTREME_SSD)
    assert all(c.mode == ExecutionMode.EXTREME_SSD for c in C.expand_around(extreme, model, hw))


def test_expand_around_never_climbs_above_what_fits():
    model, hw = _model_32b_sized(), machine(vram_gb=12, ram_gb=32)
    fits = C.max_gpu_layers(model, model.weights_bytes, 8192, "f16", "f16", 512, hw)
    out = C.expand_around(_centre(gpu_layers=fits), model, hw)
    assert all(c.gpu_layers <= fits for c in out)


# ---------------------------------------------------------------------------------------------
# Optional shared fixtures (present only once another stage contributes them)
# ---------------------------------------------------------------------------------------------
_FIXTURE_DIR = Path(__file__).parent / "fixtures" / "hardware"
_FIXTURES = sorted(_FIXTURE_DIR.glob("*.json")) if _FIXTURE_DIR.is_dir() else []


@pytest.mark.skipif(not _FIXTURES, reason="no tests/fixtures/hardware/*.json in this tree yet")
@pytest.mark.parametrize("path", _FIXTURES, ids=lambda p: p.stem)
def test_generator_survives_every_shared_hardware_fixture(path):
    hw = HardwareProfile.from_dict(json.loads(path.read_text(encoding="utf-8")))
    out = C.generate(files_for(MODEL_7B), MODEL_7B, hw, UserPreference(), FULL_RUNTIME)
    assert len(out) <= C.MAX_CANDIDATES
    assert len(set(keys(out))) == len(out)
