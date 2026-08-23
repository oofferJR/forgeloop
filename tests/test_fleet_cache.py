"""Batch-12: the fleet store (forgeloop/fleet/cache.py).

Hermetic by construction. No network, no GPU, no huggingface_hub import, no real home directory:
every path function takes an injectable ``env``/``system``, and every store takes an explicit
``path``, so this suite exercises the Windows, macOS and Linux branches from whichever platform it
happens to be running on.

The two things worth being strict about here are the two that silently destroy user value: a
staleness rule that turns a runtime upgrade into a cold cache, and a "median" computed over three
runs of two different machines. Both are asserted directly."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from forgeloop.fleet import cache as fc
from forgeloop.fleet import util as fu
from forgeloop.fleet.types import (
    BenchmarkResult,
    CpuInfo,
    FleetError,
    GpuInfo,
    HardwareProfile,
    InferenceConfig,
    MemoryInfo,
    ModelFile,
)


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------
def _hw(gpu_name: str = "GeForce RTX 4090", vram_gib: int = 24, ram_gib: int = 64,
        driver: str = "551.86", bandwidth: float = 1008.0) -> HardwareProfile:
    """A deterministic machine. Only the fields the cache keys on are varied by the tests."""
    return HardwareProfile(
        cpu=CpuInfo(model="AMD Ryzen 9 5950X", physical_cores=16, logical_cores=32,
                    flags={"avx2"}),
        memory=MemoryInfo(total_bytes=ram_gib * fu.GIB, available_bytes=ram_gib * fu.GIB // 2,
                          measured_read_gbps=41.0),
        gpus=[GpuInfo(index=0, name=gpu_name, backend="cuda", vram_total_bytes=vram_gib * fu.GIB,
                      vram_available_bytes=vram_gib * fu.GIB, driver_version=driver,
                      bandwidth_gbps=bandwidth)],
        os_name="Windows",
    )


def _result(decode: float, ok: bool = True, sane: bool = True, load: float = 3.0,
            error: str = None) -> BenchmarkResult:
    return BenchmarkResult(config_key="cfg", decode_tps=decode, prefill_tps=decode * 20,
                           load_time_s=load, ok=ok, sane=sane, error=error, samples=3)


def _store(tmp_path: Path) -> fc.ConfigStore:
    return fc.ConfigStore(path=tmp_path / "configs.json")


def _bench(tmp_path: Path) -> fc.BenchStore:
    return fc.BenchStore(path=tmp_path / "results.jsonl")


# ---------------------------------------------------------------------------------------------
# cache_root / layout
# ---------------------------------------------------------------------------------------------
def test_cache_root_honors_forgeloop_home_on_every_platform():
    """FORGELOOP_HOME wins over the platform rule, and the fleet lives under it."""
    for system in ("Windows", "Darwin", "Linux", ""):
        root = fc.cache_root(env={"FORGELOOP_HOME": "/scratch/fl"}, system=system)
        assert root == Path("/scratch/fl") / "fleet"


def test_cache_root_windows_uses_localappdata_not_roaming():
    root = fc.cache_root(env={"LOCALAPPDATA": r"C:\Users\x\AppData\Local"}, system="Windows")
    assert root == Path(r"C:\Users\x\AppData\Local") / "forgeloop" / "fleet"


def test_cache_root_windows_falls_back_to_userprofile():
    root = fc.cache_root(env={"USERPROFILE": r"C:\Users\x"}, system="Windows")
    assert root == Path(r"C:\Users\x") / "AppData" / "Local" / "forgeloop" / "fleet"


def test_cache_root_macos():
    root = fc.cache_root(env={"HOME": "/Users/x"}, system="Darwin")
    assert root == Path("/Users/x/Library/Application Support/forgeloop/fleet")


def test_cache_root_linux_prefers_xdg_then_dot_forgeloop():
    with_xdg = fc.cache_root(env={"HOME": "/home/x", "XDG_DATA_HOME": "/home/x/.local/share"},
                             system="Linux")
    assert with_xdg == Path("/home/x/.local/share/forgeloop/fleet")
    without = fc.cache_root(env={"HOME": "/home/x"}, system="Linux")
    assert without == Path("/home/x/.forgeloop/fleet")


def test_cache_root_is_pure_and_creates_nothing(tmp_path):
    """Asking where the cache would live must not make it exist."""
    root = fc.cache_root(env={"FORGELOOP_HOME": str(tmp_path / "nope")})
    assert not root.exists()


def test_ensure_layout_creates_every_subdir(tmp_path):
    root = fc.ensure_layout(env={"FORGELOOP_HOME": str(tmp_path)})
    assert root == tmp_path / "fleet"
    for name in fc.SUBDIRS:
        assert (root / name).is_dir()
    # Idempotent.
    assert fc.ensure_layout(env={"FORGELOOP_HOME": str(tmp_path)}) == root


def test_subdir_rejects_a_typo(tmp_path):
    """A typo'd subdirectory must fail loudly, not create a second empty directory."""
    with pytest.raises(FleetError):
        fc.subdir("benchmark", root=tmp_path)


def test_named_subdir_helpers(tmp_path):
    env = {"FORGELOOP_HOME": str(tmp_path)}
    assert fc.models_dir(env=env).name == "models"
    assert fc.benchmarks_dir(env=env).name == "benchmarks"
    assert fc.configs_dir(env=env).name == "configs"
    assert fc.metadata_dir(env=env).name == "metadata"
    assert fc.runtime_dir(env=env).name == "runtime"
    assert fc.logs_dir(env=env).name == "logs"


# ---------------------------------------------------------------------------------------------
# huggingface_hub cache sharing
# ---------------------------------------------------------------------------------------------
def test_hf_cache_dir_resolution_order():
    assert fc.hf_cache_dir(env={"HF_HUB_CACHE": "/a"}) == Path("/a")
    assert fc.hf_cache_dir(env={"HUGGINGFACE_HUB_CACHE": "/b"}) == Path("/b")
    assert fc.hf_cache_dir(env={"HF_HOME": "/c"}) == Path("/c/hub")
    assert fc.hf_cache_dir(env={"XDG_CACHE_HOME": "/d", "HOME": "/home/x"}) == \
        Path("/d/huggingface/hub")
    assert fc.hf_cache_dir(env={"HOME": "/home/x"}) == Path("/home/x/.cache/huggingface/hub")
    # The newer variable wins over the legacy one.
    assert fc.hf_cache_dir(env={"HF_HUB_CACHE": "/a", "HUGGINGFACE_HUB_CACHE": "/b"}) == Path("/a")


def test_hf_repo_dirname():
    assert fc.hf_repo_dirname("Qwen/Qwen2.5-Coder-7B") == "models--Qwen--Qwen2.5-Coder-7B"
    assert fc.hf_repo_dirname("gpt2") == "models--gpt2"


def _make_hub(root: Path, repo_id: str, sha: str, files: dict, ref_main: str = None) -> Path:
    """Build a huggingface_hub-shaped cache: blobs/ hold the bytes, snapshots/<sha>/ the names.

    Files are written as REAL FILES in the snapshot (the Windows layout, where the library copies
    instead of symlinking) unless the value is a Path, in which case a symlink is attempted."""
    repo = root / fc.hf_repo_dirname(repo_id)
    snap = repo / "snapshots" / sha
    snap.mkdir(parents=True, exist_ok=True)
    (repo / "blobs").mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        target = snap.joinpath(*name.split("/"))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    if ref_main is not None:
        (repo / "refs").mkdir(parents=True, exist_ok=True)
        (repo / "refs" / "main").write_text(ref_main, encoding="utf-8")
    return repo


def test_find_in_hf_cache_finds_an_already_downloaded_file(tmp_path):
    """The whole point: never re-download what huggingface-cli already put on the disk."""
    hub = tmp_path / "hub"
    _make_hub(hub, "Qwen/Qwen2.5-Coder-7B", "abc123", {"model-q4.gguf": b"GGUF" * 64})
    found = fc.find_in_hf_cache("Qwen/Qwen2.5-Coder-7B", "model-q4.gguf", cache_dir=hub)
    assert found is not None
    assert found.name == "model-q4.gguf"
    assert found.read_bytes().startswith(b"GGUF")


def test_find_in_hf_cache_returns_the_snapshot_path_not_the_blob(tmp_path):
    """A sharded model is found by NAME in its own directory, so the snapshot path is what we hand
    to a runtime — the blob store's hashed names have no siblings."""
    hub = tmp_path / "hub"
    blob_dir = tmp_path / "hub" / fc.hf_repo_dirname("org/m") / "blobs"
    _make_hub(hub, "org/m", "sha1", {"a-00001-of-00002.gguf": b"x" * 16})
    blob = blob_dir / "deadbeef"
    blob.write_bytes(b"x" * 16)
    snapshot = hub / fc.hf_repo_dirname("org/m") / "snapshots" / "sha1" / "a-00001-of-00002.gguf"
    try:
        snapshot.unlink()
        snapshot.symlink_to(blob)
    except (OSError, NotImplementedError):
        pytest.skip("this filesystem/user cannot create symlinks")
    found = fc.find_in_hf_cache("org/m", "a-00001-of-00002.gguf", cache_dir=hub)
    assert found == snapshot                      # the name-bearing path, not blobs/deadbeef
    assert fc.hf_blob_for(found) == blob.resolve()  # the indirection is still available


def test_find_in_hf_cache_rejects_a_broken_symlink(tmp_path):
    """A pruned blob leaves a dangling link. Reporting a cache hit for bytes nobody has would send
    the launcher at a file that cannot be opened."""
    hub = tmp_path / "hub"
    _make_hub(hub, "org/m", "sha1", {"model.gguf": b"x" * 16})
    snapshot = hub / fc.hf_repo_dirname("org/m") / "snapshots" / "sha1" / "model.gguf"
    missing = hub / fc.hf_repo_dirname("org/m") / "blobs" / "gone"
    try:
        snapshot.unlink()
        snapshot.symlink_to(missing)
    except (OSError, NotImplementedError):
        pytest.skip("this filesystem/user cannot create symlinks")
    assert fc.find_in_hf_cache("org/m", "model.gguf", cache_dir=hub) is None


def test_find_in_hf_cache_rejects_an_empty_file(tmp_path):
    """A zero-byte file is never a weight — it is an interrupted download."""
    hub = tmp_path / "hub"
    _make_hub(hub, "org/m", "sha1", {"model.gguf": b""})
    assert fc.find_in_hf_cache("org/m", "model.gguf", cache_dir=hub) is None


def test_find_in_hf_cache_prefers_the_revision_named_by_refs_main(tmp_path):
    hub = tmp_path / "hub"
    _make_hub(hub, "org/m", "aaa", {"model.gguf": b"old" * 8})
    _make_hub(hub, "org/m", "zzz", {"model.gguf": b"new" * 8}, ref_main="zzz")
    found = fc.find_in_hf_cache("org/m", "model.gguf", cache_dir=hub)
    assert found is not None and found.parent.name == "zzz"


def test_find_in_hf_cache_handles_nested_filenames_and_misses(tmp_path):
    hub = tmp_path / "hub"
    _make_hub(hub, "org/m", "sha1", {"q4_k_m/model.gguf": b"y" * 8})
    assert fc.find_in_hf_cache("org/m", "q4_k_m/model.gguf", cache_dir=hub) is not None
    # Windows-style separators from a catalog entry resolve identically.
    assert fc.find_in_hf_cache("org/m", "q4_k_m\\model.gguf", cache_dir=hub) is not None
    assert fc.find_in_hf_cache("org/m", "absent.gguf", cache_dir=hub) is None
    assert fc.find_in_hf_cache("other/repo", "model.gguf", cache_dir=hub) is None


def test_find_in_hf_cache_refuses_to_walk_out_of_the_cache(tmp_path):
    """A ``..`` in a catalog-supplied filename never becomes a filesystem probe."""
    hub = tmp_path / "hub"
    _make_hub(hub, "org/m", "sha1", {"model.gguf": b"z" * 8})
    assert fc.find_in_hf_cache("org/m", "../../../etc/passwd", cache_dir=hub) is None


def test_find_in_hf_cache_on_a_cold_machine(tmp_path):
    """No hub cache at all is a normal state, not an error."""
    assert fc.find_in_hf_cache("org/m", "model.gguf", cache_dir=tmp_path / "nothing") is None


# ---------------------------------------------------------------------------------------------
# Keys
# ---------------------------------------------------------------------------------------------
def test_model_key_prefers_content_over_name():
    sha = "a" * 64
    assert fc.model_key(ModelFile(repo_id="o/r", filename="m.gguf", sha256=sha)) == f"sha256:{sha}"
    assert fc.model_key(ModelFile(repo_id="o/r", filename="m.gguf")) == "name:o/r/m.gguf"
    assert fc.model_key(sha.upper()) == f"sha256:{sha}"


def test_model_key_normalizes_paths_but_keeps_the_whole_string():
    assert fc.model_key(r"C:\Models\a.gguf") == fc.model_key("c:/models/a.gguf")
    # Two repos shipping the same basename are NOT the same model.
    assert fc.model_key("a/model.gguf") != fc.model_key("b/model.gguf")


def test_driver_signature_is_order_independent():
    a = HardwareProfile(gpus=[GpuInfo(index=0, name="A", driver_version="1"),
                              GpuInfo(index=1, name="B", driver_version="2")])
    b = HardwareProfile(gpus=[GpuInfo(index=1, name="B", driver_version="2"),
                              GpuInfo(index=0, name="A", driver_version="1")])
    assert fc.driver_signature(a) == fc.driver_signature(b)
    assert fc.driver_signature(HardwareProfile()) == ""


# ---------------------------------------------------------------------------------------------
# ConfigStore
# ---------------------------------------------------------------------------------------------
def test_config_store_roundtrip_and_exact_hit(tmp_path):
    store = _store(tmp_path)
    hw, cfg = _hw(), InferenceConfig(model_path="m.gguf", gpu_layers=32, context=8192)
    store.put(hw, "m.gguf", cfg, _result(41.0), runtime_name="llama.cpp", runtime_version="b4142")

    hit = store.get(hw, "m.gguf", "llama.cpp", "b4142")
    assert hit is not None
    assert hit.stale is None
    assert hit.config.gpu_layers == 32
    assert hit.config.key() == cfg.key()
    assert hit.benchmark.decode_tps == 41.0


def test_config_store_misses_on_a_different_machine_or_model(tmp_path):
    store = _store(tmp_path)
    store.put(_hw(), "m.gguf", InferenceConfig(), _result(41.0), "llama.cpp", "b4142")
    assert store.get(_hw(gpu_name="GeForce RTX 3060", vram_gib=12), "m.gguf",
                     "llama.cpp", "b4142") is None
    assert store.get(_hw(), "other.gguf", "llama.cpp", "b4142") is None
    assert store.get(_hw(), "m.gguf", "vllm", "0.6.0") is None


def test_config_store_flags_a_runtime_upgrade_as_stale_instead_of_missing(tmp_path):
    """A llama.cpp upgrade must not silently throw away an autotune the user paid minutes for."""
    store = _store(tmp_path)
    store.put(_hw(), "m.gguf", InferenceConfig(gpu_layers=32), _result(41.0),
              "llama.cpp", "b4142")
    hit = store.get(_hw(), "m.gguf", "llama.cpp", "b4300")
    assert hit is not None
    assert hit.config.gpu_layers == 32
    assert hit.stale and "b4142 -> b4300" in hit.stale


def test_config_store_flags_a_driver_change_on_an_exact_hit(tmp_path):
    store = _store(tmp_path)
    store.put(_hw(driver="551.86"), "m.gguf", InferenceConfig(), _result(41.0),
              "llama.cpp", "b4142")
    hit = store.get(_hw(driver="560.94"), "m.gguf", "llama.cpp", "b4142")
    assert hit is not None
    assert hit.stale and "driver" in hit.stale.lower()


def test_config_store_reports_both_reasons_at_once(tmp_path):
    store = _store(tmp_path)
    store.put(_hw(driver="551.86"), "m.gguf", InferenceConfig(), _result(41.0),
              "llama.cpp", "b4142")
    hit = store.get(_hw(driver="560.94"), "m.gguf", "llama.cpp", "b4300")
    assert hit is not None
    assert "b4142 -> b4300" in hit.stale and "driver" in hit.stale.lower()


def test_config_store_never_persists_a_staleness_verdict(tmp_path):
    store = _store(tmp_path)
    store.put(_hw(), "m.gguf", InferenceConfig(), _result(41.0), "llama.cpp", "b1")
    store.get(_hw(driver="new"), "m.gguf", "llama.cpp", "b1")  # computes a stale reason
    raw = json.loads((tmp_path / "configs.json").read_text(encoding="utf-8"))
    assert all(e["stale"] is None for e in raw["entries"].values())
    assert all(entry.stale is None for entry in store.entries())


def test_config_store_picks_the_most_recent_of_several_old_versions(tmp_path):
    store = _store(tmp_path)
    hw = _hw()
    store.put(hw, "m.gguf", InferenceConfig(gpu_layers=10), _result(10.0), "llama.cpp", "b1",
              saved_at="2026-01-01T00:00:00Z")
    store.put(hw, "m.gguf", InferenceConfig(gpu_layers=20), _result(20.0), "llama.cpp", "b2",
              saved_at="2026-02-01T00:00:00Z")
    hit = store.get(hw, "m.gguf", "llama.cpp", "b3")
    assert hit is not None and hit.config.gpu_layers == 20


def test_config_store_is_atomic_and_schema_versioned(tmp_path):
    store = _store(tmp_path)
    store.put(_hw(), "m.gguf", InferenceConfig(), _result(41.0), "llama.cpp", "b1")
    raw = json.loads((tmp_path / "configs.json").read_text(encoding="utf-8"))
    assert raw["schema_version"] == fc.CONFIG_SCHEMA_VERSION
    assert not list(tmp_path.glob("*.tmp-*"))  # no temp file left behind


def test_config_store_quarantines_a_corrupt_file_and_returns_empty(tmp_path, caplog):
    path = tmp_path / "configs.json"
    path.write_text("{not json at all", encoding="utf-8")
    store = fc.ConfigStore(path=path)
    assert store.entries() == []
    assert store.get(_hw(), "m.gguf", "llama.cpp", "b1") is None
    quarantined = list(tmp_path.glob("configs.json.corrupt-*"))
    assert len(quarantined) == 1
    assert quarantined[0].read_text(encoding="utf-8") == "{not json at all"


def test_config_store_quarantine_name_is_deterministic(tmp_path):
    """Content-hashed, not timestamped: reading the same corruption twice makes one file, not two."""
    for _ in range(2):
        (tmp_path / "configs.json").write_text("garbage", encoding="utf-8")
        fc.ConfigStore(path=tmp_path / "configs.json").entries()
    assert len(list(tmp_path.glob("configs.json.corrupt-*"))) == 1


def test_config_store_survives_a_file_written_by_a_newer_forgeloop(tmp_path):
    """Unknown keys are dropped, not raised on — a cache must never break a version rollback."""
    path = tmp_path / "configs.json"
    path.write_text(json.dumps({
        "schema_version": 99,
        "unknown_top_level": True,
        "entries": {
            "k1": {
                "key": "k1", "hardware_fingerprint": _hw().fingerprint(),
                "model_key": "name:m.gguf", "runtime_name": "llama.cpp", "runtime_version": "b1",
                "driver_signature": fc.driver_signature(_hw()),
                "config": {"model_path": "m.gguf", "gpu_layers": 7, "future_flag": "yes"},
                "benchmark": {"decode_tps": 12.5, "ok": True, "sane": True, "future_metric": 1},
                "saved_at": "2026-01-01T00:00:00Z", "future_field": [1, 2, 3],
            }
        },
    }), encoding="utf-8")
    hit = fc.ConfigStore(path=path).get(_hw(), "m.gguf", "llama.cpp", "b1")
    assert hit is not None
    assert hit.config.gpu_layers == 7
    assert hit.benchmark.decode_tps == 12.5
    assert not list(tmp_path.glob("*.corrupt-*"))  # forward compatibility is not corruption


def test_config_store_drops_one_bad_entry_and_keeps_the_rest(tmp_path):
    store = _store(tmp_path)
    store.put(_hw(), "m.gguf", InferenceConfig(gpu_layers=5), _result(41.0), "llama.cpp", "b1")
    raw = json.loads((tmp_path / "configs.json").read_text(encoding="utf-8"))
    raw["entries"]["broken"] = {"config": {"gpu_layers": "not-an-int-shaped-object"}}
    raw["entries"]["broken"]["config"] = []  # a list where an object belongs
    (tmp_path / "configs.json").write_text(json.dumps(raw), encoding="utf-8")
    entries = fc.ConfigStore(path=tmp_path / "configs.json").entries()
    assert len(entries) == 1 and entries[0].config.gpu_layers == 5


def test_config_store_clear(tmp_path):
    store = _store(tmp_path)
    store.put(_hw(), "m.gguf", InferenceConfig(), _result(1.0), "llama.cpp", "b1")
    store.clear()
    assert store.entries() == []
    store.clear()  # idempotent


# ---------------------------------------------------------------------------------------------
# Similarity classes
# ---------------------------------------------------------------------------------------------
def test_capacity_classes_bucket_at_the_documented_edges():
    assert fc.vram_class(0) == "none"
    assert fc.vram_class(6 * fu.GIB) == "4-8"
    assert fc.vram_class(8 * fu.GIB) == "8-12"
    assert fc.vram_class(24 * fu.GIB) == "24-48"
    assert fc.vram_class(80 * fu.GIB) == "48+"
    assert fc.ram_class(16 * fu.GIB) == "16-32"
    assert fc.ram_class(256 * fu.GIB) == "128+"


def test_bandwidth_unknown_is_its_own_class():
    """An unmeasured machine must never be filed alongside a measured one."""
    assert fc.bandwidth_class(None) == "unknown"
    assert fc.bandwidth_class(1008.0) == "800+"
    assert fc.bandwidth_class(1008.0) != fc.bandwidth_class(None)


def test_similarity_key_separates_machines_that_run_differently():
    base = _hw()
    assert fc.similarity_key(base) == fc.similarity_key(_hw())
    assert fc.similarity_key(base) != fc.similarity_key(_hw(gpu_name="GeForce RTX 3060",
                                                            vram_gib=12))
    assert fc.similarity_key(base) != fc.similarity_key(_hw(ram_gib=16))
    assert fc.similarity_key(base) != fc.similarity_key(_hw(bandwidth=None))


def test_similarity_traits_uses_measured_ram_bandwidth_on_a_cpu_only_machine():
    cpu_only = HardwareProfile(memory=MemoryInfo(total_bytes=32 * fu.GIB,
                                                 measured_read_gbps=45.0))
    traits = fc.similarity_traits(cpu_only)
    assert traits["gpu_name"] == "" and traits["vram_class"] == "none"
    assert traits["bandwidth_class"] == "0-100"


# ---------------------------------------------------------------------------------------------
# BenchStore
# ---------------------------------------------------------------------------------------------
def test_bench_store_appends_and_reads_back(tmp_path):
    store, hw = _bench(tmp_path), _hw()
    store.append(hw, "m.gguf", _result(40.0), runtime_name="llama.cpp", runtime_version="b1")
    store.append(hw, "m.gguf", _result(42.0), runtime_name="llama.cpp", runtime_version="b1")
    records = store.records()
    assert [r.result.decode_tps for r in records] == [40.0, 42.0]
    assert records[0].hardware_fingerprint == hw.fingerprint()
    assert records[0].gpu_name == "geforce rtx 4090"
    # One object per line — the append-only property that makes a crash cost one result.
    assert len((tmp_path / "results.jsonl").read_text(encoding="utf-8").strip().splitlines()) == 2


def test_bench_store_returns_none_below_the_minimum_sample_size(tmp_path):
    """A median over two runs is not a statistic, and must not be presented as one."""
    store, hw = _bench(tmp_path), _hw()
    for tps in [40.0, 42.0][:fc.MIN_SIMILAR_SAMPLES - 1]:
        store.append(hw, "m.gguf", _result(tps))
    assert store.similar(hw, "m.gguf") is None


def test_bench_store_similar_reports_only_observed_values(tmp_path):
    store, hw = _bench(tmp_path), _hw()
    values = [30.0, 35.0, 40.0, 45.0, 50.0]
    for tps in values:
        store.append(hw, "m.gguf", _result(tps))
    summary = store.similar(hw, "m.gguf")
    assert summary is not None
    assert summary.samples == len(values)
    for figure in (summary.decode_tps_p10, summary.decode_tps_median, summary.decode_tps_p90):
        assert figure in values          # nearest-rank: never an interpolation
    assert summary.decode_tps_median == 40.0
    assert summary.decode_tps_p10 <= summary.decode_tps_median <= summary.decode_tps_p90


def test_bench_store_excludes_insane_and_failed_runs(tmp_path):
    """A run that 'succeeded' while emitting garbage at 300 tok/s must not poison the median."""
    store, hw = _bench(tmp_path), _hw()
    for tps in (30.0, 35.0, 40.0):
        store.append(hw, "m.gguf", _result(tps))
    store.append(hw, "m.gguf", _result(300.0, ok=True, sane=False))
    store.append(hw, "m.gguf", _result(0.0, ok=False, sane=False))
    summary = store.similar(hw, "m.gguf")
    assert summary is not None and summary.samples == 3
    assert summary.decode_tps_p90 == 40.0


def test_bench_store_similar_ignores_other_machines_and_other_models(tmp_path):
    store, hw = _bench(tmp_path), _hw()
    other = _hw(gpu_name="GeForce RTX 3060", vram_gib=12)
    for tps in (30.0, 35.0, 40.0):
        store.append(hw, "m.gguf", _result(tps))
    for tps in (5.0, 6.0, 7.0):
        store.append(other, "m.gguf", _result(tps))
        store.append(hw, "other.gguf", _result(tps))
    summary = store.similar(hw, "m.gguf")
    assert summary is not None and summary.samples == 3
    assert summary.decode_tps_p10 >= 30.0


def test_bench_store_skips_one_unreadable_line(tmp_path):
    """A Ctrl-C during an append costs the last result, never the history."""
    store, hw = _bench(tmp_path), _hw()
    store.append(hw, "m.gguf", _result(40.0))
    with (tmp_path / "results.jsonl").open("a", encoding="utf-8") as fh:
        fh.write('{"result": {"decode_tps": 4')  # truncated mid-write
    store.append(hw, "m.gguf", _result(42.0))
    assert [r.result.decode_tps for r in store.records()] == [40.0, 42.0]


def test_bench_store_missing_file_is_empty_not_an_error(tmp_path):
    store = fc.BenchStore(path=tmp_path / "never-written.jsonl")
    assert store.records() == []
    assert store.similar(_hw(), "m.gguf") is None


# ---------------------------------------------------------------------------------------------
# Telemetry policy
# ---------------------------------------------------------------------------------------------
def test_telemetry_is_off_unless_explicitly_opted_in():
    assert fc.telemetry_enabled(env={}) is False
    assert fc.telemetry_enabled(env={"FORGELOOP_TELEMETRY": "no"}) is False
    assert fc.telemetry_enabled(env={"FORGELOOP_TELEMETRY": "maybe"}) is False
    assert fc.telemetry_enabled(env={"FORGELOOP_TELEMETRY": ""}) is False
    for value in ("1", "true", "TRUE", "yes", "on"):
        assert fc.telemetry_enabled(env={"FORGELOOP_TELEMETRY": value}) is True


def test_redact_keeps_only_allowlisted_numbers(tmp_path):
    result = _result(41.0, error="CUDA error while generating: <the user's prompt was here>")
    redacted = fc.redact(result)
    assert set(redacted) == set(fc.TELEMETRY_RESULT_FIELDS) | {"had_error"}
    assert redacted["had_error"] is True
    assert "error" not in redacted
    blob = json.dumps(redacted)
    assert "prompt" not in blob and "CUDA" not in blob


def test_redact_of_a_record_drops_the_machine_id_and_hashes_the_model_path(tmp_path):
    store, hw = _bench(tmp_path), _hw()
    record = store.append(hw, r"C:\Users\alice\models\secret-project.gguf", _result(41.0))
    redacted = fc.redact(record)
    blob = json.dumps(redacted)
    assert "alice" not in blob                       # a local path carries a user name
    assert "secret-project" not in blob
    assert hw.fingerprint() not in blob              # a stable machine id is a tracking cookie
    assert redacted["model_key_hash"] == fu.short_hash(record.model_key)
    assert redacted["similarity_key"] == record.similarity_key
    assert redacted["result"]["decode_tps"] == 41.0


def test_redact_rejects_the_wrong_type():
    with pytest.raises(FleetError):
        fc.redact({"decode_tps": 41.0})


def test_module_contains_no_upload_code():
    """The telemetry policy is enforced by absence, and this test is what keeps it that way."""
    source = Path(fc.__file__).read_text(encoding="utf-8")
    for forbidden in ("urllib.request", "http.client", "requests.", "socket.", "urlopen",
                      "sendto", "POST"):
        assert forbidden not in source, f"cache.py must contain no network code (found {forbidden})"
