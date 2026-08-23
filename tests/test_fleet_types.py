"""Batch-12: the fleet contract (forgeloop/fleet/types.py) + shared helpers (util.py).

Hermetic and fast by construction: this suite never touches the network, a GPU, a model file or a
subprocess. Every hardware profile here is hand-built, which is the point — the contract must hold
for the PARTIAL profiles real detection produces on locked-down machines just as well as for
complete ones."""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from forgeloop.fleet import types as ft
from forgeloop.fleet import util as fu
from forgeloop.fleet.types import (
    CpuInfo,
    ExecutionMode,
    Feasibility,
    FleetError,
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


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------
def _profile() -> HardwareProfile:
    """A complete, deterministic machine used as the baseline for the fingerprint tests."""
    return HardwareProfile(
        cpu=CpuInfo(vendor="AuthenticAMD", model="AMD Ryzen 9 5950X", arch="x86_64",
                    physical_cores=16, logical_cores=32, base_mhz=3400.0, max_mhz=4900.0,
                    l2_bytes=8 * fu.MIB, l3_bytes=64 * fu.MIB,
                    flags={"avx", "avx2", "fma"}, numa_nodes=1),
        memory=MemoryInfo(total_bytes=64 * fu.GIB, available_bytes=40 * fu.GIB, kind="ddr4",
                          speed_mhz=3600, channels=2, measured_read_gbps=41.2,
                          measured_copy_gbps=33.0, latency_ns=78.0),
        gpus=[GpuInfo(index=0, vendor="NVIDIA", name="GeForce RTX 4090", backend="cuda",
                      vram_total_bytes=24 * fu.GIB, vram_available_bytes=22 * fu.GIB,
                      bandwidth_gbps=1008.0, compute_capability="8.9", driver_version="551.86",
                      pcie_gen=4, pcie_width=16, unified_memory=False)],
        storage=[StorageInfo(path="C:/models", kind="nvme", filesystem="NTFS",
                             free_bytes=900 * fu.GIB, total_bytes=2 * 1024 * fu.GIB,
                             measured_seq_read_gbps=6.1, measured_rand_read_gbps=1.4)],
        interconnect=InterconnectInfo(h2d_gbps=24.1, d2h_gbps=23.4, p2p_gbps=None),
        os_name="Windows", os_version="10.0.19045", detected_at="2026-08-21T12:00:00Z",
    )


# ---------------------------------------------------------------------------------------------
# CpuInfo.isa_tier — the capability ladder
# ---------------------------------------------------------------------------------------------
def test_isa_tier_ladder_picks_the_highest_match():
    assert CpuInfo(flags={"avx", "avx2", "avx512f", "amx_tile"}).isa_tier == "amx"
    assert CpuInfo(flags={"avx", "avx2", "avx512f", "avx512bw"}).isa_tier == "avx512"
    assert CpuInfo(flags={"avx", "avx2"}).isa_tier == "avx2"
    assert CpuInfo(flags={"avx", "sse4_2"}).isa_tier == "avx"
    assert CpuInfo(flags={"neon"}).isa_tier == "neon"
    assert CpuInfo(flags={"asimd"}).isa_tier == "neon"
    assert CpuInfo(flags=set()).isa_tier == "baseline"
    assert CpuInfo(flags={"sse2", "mmx"}).isa_tier == "baseline"


def test_isa_tier_infers_neon_from_arch_when_flags_are_missing():
    # Several ARM platforms report no usable flag list at all; the arch string is the fallback.
    assert CpuInfo(arch="arm64").isa_tier == "neon"
    assert CpuInfo(arch="aarch64").isa_tier == "neon"
    assert CpuInfo(arch="x86_64").isa_tier == "baseline"


def test_isa_tier_is_case_insensitive_and_prefix_matched():
    assert CpuInfo(flags={"AVX512F"}).isa_tier == "avx512"
    assert CpuInfo(flags={"AMX_BF16"}).isa_tier == "amx"


# ---------------------------------------------------------------------------------------------
# HardwareProfile.fingerprint — stable over the immutable machine, blind to what moves
# ---------------------------------------------------------------------------------------------
def test_fingerprint_is_stable_and_short():
    fp = _profile().fingerprint()
    assert fp == _profile().fingerprint()
    assert len(fp) == 12
    assert all(c in "0123456789abcdef" for c in fp)


def test_fingerprint_ignores_available_memory_and_measured_bandwidth():
    base = _profile()
    fp = base.fingerprint()

    # Another process took RAM.
    moved = replace(base, memory=replace(base.memory, available_bytes=3 * fu.GIB))
    assert moved.fingerprint() == fp

    # A game took VRAM.
    gpu = replace(base.gpus[0], vram_available_bytes=1 * fu.GIB)
    assert replace(base, gpus=[gpu]).fingerprint() == fp

    # The bandwidth probe ran (or didn't) this time.
    unmeasured = replace(base, memory=replace(base.memory, measured_read_gbps=None,
                                              measured_copy_gbps=None, latency_ns=None))
    assert unmeasured.fingerprint() == fp

    # Disk filled up / storage probe results differ.
    disk = replace(base, storage=[replace(base.storage[0], free_bytes=2 * fu.GIB,
                                          measured_seq_read_gbps=None)])
    assert disk.fingerprint() == fp

    # Interconnect probe skipped, OS patched, detection re-stamped.
    assert replace(base, interconnect=InterconnectInfo()).fingerprint() == fp
    assert replace(base, os_version="10.0.99999").fingerprint() == fp
    assert replace(base, detected_at="").fingerprint() == fp


def test_fingerprint_changes_when_the_machine_actually_changes():
    base = _profile()
    fp = base.fingerprint()
    assert replace(base, cpu=replace(base.cpu, model="Intel Core i9-13900K")).fingerprint() != fp
    assert replace(base, cpu=replace(base.cpu, physical_cores=8)).fingerprint() != fp
    assert replace(base, cpu=replace(base.cpu, logical_cores=16)).fingerprint() != fp
    assert replace(base, cpu=replace(base.cpu, flags={"avx512f"})).fingerprint() != fp  # isa tier
    assert replace(base, memory=replace(base.memory, total_bytes=32 * fu.GIB)).fingerprint() != fp
    assert replace(base, os_name="Linux").fingerprint() != fp
    assert replace(base, gpus=[]).fingerprint() != fp
    assert replace(base, gpus=[replace(base.gpus[0], vram_total_bytes=12 * fu.GIB)]).fingerprint() != fp
    assert replace(base, gpus=[replace(base.gpus[0], name="GeForce RTX 3090")]).fingerprint() != fp


def test_fingerprint_ignores_gpu_enumeration_order():
    a = GpuInfo(index=0, name="RTX 4090", vram_total_bytes=24 * fu.GIB)
    b = GpuInfo(index=1, name="RTX 3090", vram_total_bytes=24 * fu.GIB)
    assert HardwareProfile(gpus=[a, b]).fingerprint() == HardwareProfile(gpus=[b, a]).fingerprint()


def test_fingerprint_of_an_empty_profile_does_not_crash():
    # Total detection failure is a legal state; the planner still needs a cache key.
    assert len(HardwareProfile().fingerprint()) == 12


# ---------------------------------------------------------------------------------------------
# Serialization — round-trippable, deterministic, strict on unknown keys
# ---------------------------------------------------------------------------------------------
def test_hardware_profile_json_round_trip():
    base = _profile()
    back = HardwareProfile.from_json(base.to_json())
    assert back == base
    assert back.fingerprint() == base.fingerprint()
    assert back.cpu.flags == {"avx", "avx2", "fma"}
    assert back.gpus[0].bandwidth_gbps == 1008.0
    assert back.interconnect.p2p_gbps is None


def test_hardware_profile_dict_round_trip_and_sorted_sets():
    d = _profile().to_dict()
    assert d["cpu"]["flags"] == ["avx", "avx2", "fma"]  # sets serialize sorted, not hash-ordered
    assert d["gpus"][0]["backend"] == "cuda"
    assert HardwareProfile.from_dict(d) == _profile()
    # Serialization is deterministic: the same profile always produces the same bytes.
    assert _profile().to_json() == _profile().to_json()


def test_model_profile_round_trip():
    m = ModelProfile(repo_id="Qwen/Qwen3-30B-A3B-GGUF", architecture="qwen3moe", kind="moe",
                     params_total=30_000_000_000, params_active=3_000_000_000, n_layers=48,
                     n_embd=2048, n_heads=32, n_kv_heads=4, head_dim=128, context_native=32768,
                     vocab_size=151936, n_expert=128, n_expert_used=8, quant="q4_K_M",
                     weights_bytes=18 * fu.GIB, source="gguf", name="Qwen3 30B A3B")
    back = ModelProfile.from_json(m.to_json())
    assert back == m
    assert ModelProfile.from_dict(m.to_dict()) == m


def test_decoding_is_strict_about_unknown_fields():
    d = _profile().to_dict()
    d["gpu_count"] = 1  # a field that does not exist — a typo or a rename must be loud
    with pytest.raises(FleetError) as exc:
        HardwareProfile.from_dict(d)
    assert "gpu_count" in str(exc.value)


def test_decoding_is_tolerant_of_missing_fields():
    # A cache written by an older ForgeLoop must still load, taking defaults for what it lacks.
    back = HardwareProfile.from_dict({"os_name": "Linux"})
    assert back.os_name == "Linux"
    assert back.cpu.physical_cores == 0
    assert back.gpus == []
    assert back.memory.effective_bandwidth_gbps is None


def test_decoding_rejects_bad_enum_values_and_bad_json():
    with pytest.raises(FleetError):
        InferenceConfig.from_dict({"mode": "warp_drive"})
    with pytest.raises(FleetError):
        HardwareProfile.from_json("{not json")
    with pytest.raises(FleetError):
        HardwareProfile.from_dict({"gpus": "one"})  # wrong shape for a list field


def test_ints_decode_into_float_fields():
    # JSON has a single number type; 41 must arrive as 41.0 in a float field.
    back = HardwareProfile.from_dict({"memory": {"measured_read_gbps": 41}})
    assert isinstance(back.memory.measured_read_gbps, float)


def test_enums_serialize_as_their_value():
    d = InferenceConfig(mode=ExecutionMode.FULL_GPU).to_dict()
    assert d["mode"] == "full_gpu"
    assert json.loads(json.dumps(d))["mode"] == "full_gpu"
    assert InferenceConfig.from_dict(d).mode is ExecutionMode.FULL_GPU


# ---------------------------------------------------------------------------------------------
# InferenceConfig.key — the benchmark cache key
# ---------------------------------------------------------------------------------------------
def test_key_is_stable_and_short():
    c = InferenceConfig(model_path="m.gguf")
    assert c.key() == InferenceConfig(model_path="m.gguf").key()
    assert len(c.key()) == 12


def test_key_ignores_host_and_port():
    base = InferenceConfig(model_path="m.gguf")
    assert replace(base, host="0.0.0.0").key() == base.key()
    assert replace(base, port=9999).key() == base.key()
    assert replace(base, host="::1", port=1234).key() == base.key()


@pytest.mark.parametrize("changes", [
    {"model_path": "other.gguf"},
    {"runtime": "vllm"},
    {"context": 8192},
    {"gpu_layers": 33},
    {"layers_total": 48},
    {"tensor_split": [0.5, 0.5]},
    {"cache_type_k": "q8_0"},
    {"cache_type_v": "q8_0"},
    {"batch": 1024},
    {"ubatch": 128},
    {"threads": 8},
    {"flash_attn": True},
    {"mmap": False},
    {"mlock": True},
    {"mode": ExecutionMode.FULL_GPU},
    {"draft_model": "draft.gguf"},
    {"extra": {"--rope-scale": "2"}},
])
def test_key_changes_when_a_tuning_field_changes(changes):
    base = InferenceConfig(model_path="m.gguf")
    assert replace(base, **changes).key() != base.key()


def test_key_ignores_extra_dict_insertion_order():
    a = InferenceConfig(extra={"a": "1", "b": "2"})
    b = InferenceConfig(extra={"b": "2", "a": "1"})
    assert a.key() == b.key()


# ---------------------------------------------------------------------------------------------
# UserPreference.normalized_use_cases
# ---------------------------------------------------------------------------------------------
def test_normalized_use_cases_sums_to_one():
    w = UserPreference(use_cases={"code": 3.0, "chat": 1.0}).normalized_use_cases()
    assert w == {"code": 0.75, "chat": 0.25}
    assert abs(sum(w.values()) - 1.0) < 1e-12


def test_normalized_use_cases_defaults_to_general():
    assert UserPreference().normalized_use_cases() == {"general": 1.0}
    assert UserPreference(use_cases={}).normalized_use_cases() == {"general": 1.0}
    assert UserPreference(use_cases={"code": 0.0}).normalized_use_cases() == {"general": 1.0}
    assert UserPreference(use_cases={"code": -2.0}).normalized_use_cases() == {"general": 1.0}


def test_normalized_use_cases_drops_unusable_weights_and_keeps_order():
    w = UserPreference(use_cases={"code": 2.0, "chat": 0.0, "tools": -1.0,
                                 "reasoning": 2.0, "junk": "nope"}).normalized_use_cases()
    assert w == {"code": 0.5, "reasoning": 0.5}
    assert list(w) == ["code", "reasoning"]


def test_single_use_case_normalizes_to_one():
    assert UserPreference(use_cases={"code": 7.0}).normalized_use_cases() == {"code": 1.0}


# ---------------------------------------------------------------------------------------------
# Small derived properties — the guards that keep partial detection from crashing
# ---------------------------------------------------------------------------------------------
def test_effective_bandwidth_prefers_measured_and_never_guesses():
    assert MemoryInfo(measured_read_gbps=41.2, measured_copy_gbps=30.0).effective_bandwidth_gbps == 41.2
    assert MemoryInfo(measured_copy_gbps=30.0).effective_bandwidth_gbps == 30.0
    # Spec-sheet data present but nothing measured -> unknown, NOT a theoretical figure.
    assert MemoryInfo(speed_mhz=6000, channels=2).effective_bandwidth_gbps is None


def test_kv_head_dim_prefers_explicit_and_guards_division():
    assert ModelProfile(head_dim=128, n_embd=4096, n_heads=32).kv_head_dim == 128
    assert ModelProfile(n_embd=4096, n_heads=32).kv_head_dim == 128
    assert ModelProfile(n_embd=4096).kv_head_dim == 0  # n_heads unknown -> unknown, not ZeroDivision
    assert ModelProfile().kv_head_dim == 0


def test_is_moe_and_is_sharded():
    assert ModelProfile(kind="moe").is_moe
    assert ModelProfile(n_expert=128).is_moe  # implied even when kind was never set
    assert not ModelProfile(kind="dense", n_expert=0).is_moe
    assert ModelFile(shard_total=3, shard_index=1).is_sharded
    assert not ModelFile(shard_total=1).is_sharded
    assert not ModelFile().is_sharded


def test_hardware_aggregates_and_primaries():
    p = _profile()
    assert p.total_vram_bytes == 24 * fu.GIB
    assert p.available_vram_bytes == 22 * fu.GIB
    assert p.primary_gpu is not None and p.primary_gpu.index == 0
    assert p.primary_storage is not None and p.primary_storage.path == "C:/models"

    empty = HardwareProfile()
    assert empty.total_vram_bytes == 0
    assert empty.primary_gpu is None
    assert empty.primary_storage is None

    multi = HardwareProfile(gpus=[GpuInfo(index=0, vram_total_bytes=8 * fu.GIB),
                                  GpuInfo(index=1, vram_total_bytes=24 * fu.GIB)],
                            storage=[StorageInfo(path="/a", free_bytes=10),
                                     StorageInfo(path="/b", free_bytes=99)])
    assert multi.total_vram_bytes == 32 * fu.GIB
    assert multi.primary_gpu.index == 1          # largest VRAM wins, not first
    assert multi.primary_storage.path == "/b"    # most free space wins


def test_primary_gpu_ties_break_on_lowest_index():
    p = HardwareProfile(gpus=[GpuInfo(index=1, vram_total_bytes=fu.GIB),
                              GpuInfo(index=0, vram_total_bytes=fu.GIB)])
    assert p.primary_gpu.index == 0


def test_runtime_profile_supports_is_case_insensitive():
    r = RuntimeProfile(name="llama.cpp", features={"flash_attn", "KV_Quant"})
    assert r.supports("flash_attn") and r.supports("FLASH_ATTN")
    assert r.supports("kv_quant")
    assert not r.supports("tensor_split")
    assert not RuntimeProfile().supports("anything")  # unknown features -> assume nothing


def test_every_record_constructs_with_no_arguments():
    # Partial detection must never crash: each record has to have a usable neutral default.
    for cls in (ft.CpuInfo, ft.MemoryInfo, ft.GpuInfo, ft.StorageInfo, ft.InterconnectInfo,
                ft.HardwareProfile, ft.QuantProfile, ft.ModelFile, ft.ModelProfile,
                ft.MemoryEstimate, ft.RuntimeProfile, ft.InferenceConfig, ft.PerfPrediction,
                ft.BenchmarkResult, ft.Feasibility, ft.Candidate, ft.UserPreference,
                ft.Recommendation):
        assert cls() is not None


def test_default_inference_config_is_the_safe_one():
    c = InferenceConfig()
    assert c.gpu_layers == 0 and c.mode is ExecutionMode.CPU_RAM and c.mmap is True


def test_defaults_of_the_verdict_records_are_pessimistic():
    # A default Feasibility/BenchmarkResult must not read as "yes, it works".
    assert Feasibility().feasible is False
    assert ft.BenchmarkResult().ok is False and ft.BenchmarkResult().sane is False
    assert ft.QuantProfile().measured is False
    assert ft.PerfPrediction().basis == "analytic"


def test_enums_are_plain_strings_for_config_files():
    assert Profile.BALANCED == "balanced"
    assert ExecutionMode.HYBRID == "hybrid"
    assert Profile("quality") is Profile.QUALITY


def test_package_reexports_the_contract():
    import forgeloop.fleet as fleet
    for name in fleet.__all__:
        assert hasattr(fleet, name), name
    assert issubclass(fleet.FleetError, Exception)


# ---------------------------------------------------------------------------------------------
# util — formatting edges
# ---------------------------------------------------------------------------------------------
def test_fmt_bytes_edges():
    assert fu.fmt_bytes(None) == "?"
    assert fu.fmt_bytes(float("nan")) == "?"
    assert fu.fmt_bytes(float("inf")) == "?"
    assert fu.fmt_bytes("banana") == "?"
    assert fu.fmt_bytes(0) == "0 B"
    assert fu.fmt_bytes(512) == "512 B"
    assert fu.fmt_bytes(1023) == "1023 B"
    assert fu.fmt_bytes(1024) == "1.0 KB"
    assert fu.fmt_bytes(fu.MIB) == "1.0 MB"
    assert fu.fmt_bytes(fu.GIB) == "1.0 GB"
    assert fu.fmt_bytes(int(18.3 * fu.GIB)) == "18.3 GB"
    assert fu.fmt_bytes(24 * fu.GIB) == "24.0 GB"
    assert fu.fmt_bytes(1024 * fu.GIB) == "1.0 TB"
    assert fu.fmt_bytes(-1536) == "-1.5 KB"          # deficits keep their sign
    assert fu.fmt_bytes(int(1.5 * fu.GIB), digits=2) == "1.50 GB"


def test_fmt_tps_and_pct():
    assert fu.fmt_tps(None) == "?"
    assert fu.fmt_tps(12.44) == "12.4 tok/s"
    assert fu.fmt_tps(0) == "0.0 tok/s"
    assert fu.pct(None) == "?"
    assert fu.pct(0.734) == "73%"
    assert fu.pct(0.734, digits=1) == "73.4%"
    assert fu.pct(1.0) == "100%"


def test_clamp():
    assert fu.clamp(5, 0, 10) == 5
    assert fu.clamp(-1, 0, 10) == 0
    assert fu.clamp(99, 0, 10) == 10
    assert fu.clamp(float("nan"), 0.0, 1.0) == 0.0  # a NaN must never reach a score
    with pytest.raises(ValueError):
        fu.clamp(1, 10, 0)


def test_short_hash_is_deterministic_and_unambiguous():
    assert fu.short_hash("a", "b") == fu.short_hash("a", "b")
    assert len(fu.short_hash("x")) == 12
    assert fu.short_hash("a", "b") != fu.short_hash("ab")       # separator prevents concat collisions
    assert fu.short_hash("a", "b") != fu.short_hash("b", "a")   # order matters
    assert len(fu.short_hash("x", length=8)) == 8
    with pytest.raises(ValueError):
        fu.short_hash("x", length=0)


def test_human_duration():
    assert fu.human_duration(None) == "?"
    assert fu.human_duration(0) == "0 ms"
    assert fu.human_duration(0.82) == "820 ms"
    assert fu.human_duration(4.24) == "4.2 s"
    assert fu.human_duration(72) == "1m 12s"
    assert fu.human_duration(7500) == "2h 5m"
    assert fu.human_duration(90000) == "1d 1h"
    assert fu.human_duration(-3.0).startswith("-")


def test_bar_is_exactly_width_and_monotonic():
    assert len(fu.bar(0.5)) == 10
    assert len(fu.bar(0.5, width=24)) == 24
    assert fu.bar(0.0) == "░" * 10
    assert fu.bar(1.0) == "█" * 10
    assert fu.bar(0.5) == "█████░░░░░"
    assert fu.bar(2.0) == fu.bar(1.0)      # clamps rather than overflowing the column
    assert fu.bar(-1.0) == fu.bar(0.0)
    assert fu.bar(None) == fu.bar(0.0)
    assert fu.bar(0.05) != fu.bar(0.0)     # sub-cell resolution: 5% is visibly non-empty
    filled = [len(fu.bar(i / 20).rstrip("░")) for i in range(21)]
    assert filled == sorted(filled)
    with pytest.raises(ValueError):
        fu.bar(0.5, width=0)


def test_join_nonempty():
    assert fu.join_nonempty(["a", None, "", "b"]) == "a b"
    assert fu.join_nonempty([None, None]) == ""
    assert fu.join_nonempty(["a", "b"], sep=", ") == "a, b"


# ---------------------------------------------------------------------------------------------
# util — JSON helpers
# ---------------------------------------------------------------------------------------------
def test_write_json_round_trip_and_missing_default(tmp_path):
    p = tmp_path / "nested" / "models.json"
    assert fu.read_json(p, default={"cold": True}) == {"cold": True}
    fu.write_json(p, {"a": 1, "b": [1, 2]})
    assert p.exists()
    assert fu.read_json(p) == {"a": 1, "b": [1, 2]}
    assert p.read_text(encoding="utf-8").endswith("\n")


def test_write_json_leaves_no_temp_files_and_overwrites(tmp_path):
    p = tmp_path / "c.json"
    fu.write_json(p, {"v": 1})
    fu.write_json(p, {"v": 2})
    assert fu.read_json(p) == {"v": 2}
    assert [f.name for f in tmp_path.iterdir()] == ["c.json"]


def test_read_json_raises_on_corruption_rather_than_pretending_it_is_cold(tmp_path):
    p = tmp_path / "broken.json"
    p.write_text("{oops", encoding="utf-8")
    with pytest.raises(ValueError):
        fu.read_json(p, default={})


def test_write_json_handles_unicode(tmp_path):
    p = tmp_path / "u.json"
    fu.write_json(p, {"bar": fu.bar(0.5), "model": "Qwen3-30B"})
    assert fu.read_json(p)["bar"] == fu.bar(0.5)
