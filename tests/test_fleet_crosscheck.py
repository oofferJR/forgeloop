"""Cross-module invariants for ``forgeloop/fleet`` — the contracts no single module owns.

Every test here exists because a real defect slipped through the per-module suites: each module was
internally consistent and correct, and the bug lived in the seam between two of them. Those are the
expensive ones, because both sides look right in isolation and the per-module tests are the ones
people run.

What is pinned here, and the failure each pin is for:

* **The GQA trap.** Three different places size a KV cache. All three must use ``n_kv_heads`` and
  all three must agree, or the planner and the recovery ladder disagree about the size of the thing
  the ladder is shrinking.
* **One bandwidth unit.** ``bandwidth`` measures in binary GB/s, ``recommend`` multiplies by GIB,
  and ``predict`` used to multiply by 1e9 — a 7.4% disagreement about the same machine's memory
  bus, in a number that is multiplied straight into a tokens-per-second claim.
* **One memory budget.** ``catalog`` (which ``recommend`` runs on) and ``feasibility`` (which
  ``plan`` and ``serve`` run on) must not disagree about how much of the machine may be spent, or
  ``recommend`` hands the user a configuration ``plan`` refuses.
* **The MoE trap.** ``params_total`` must size memory and ``params_active`` must drive speed, in
  that combination, across module boundaries.
* **The plain-view contract survives the real narrator**, not just the fixture.
* **Import purity.** Importing any fleet module must not run a subprocess, open a socket or write a
  file — asserted in a fresh interpreter, because the in-process suite has long since imported
  everything.
* **The security controls are wired in**, not merely written and tested in isolation.
"""
from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest

from forgeloop.fleet import candidates as fc_candidates
from forgeloop.fleet import catalog as fc_catalog
from forgeloop.fleet import cli as fc_cli
from forgeloop.fleet import feasibility as fc_feasibility
from forgeloop.fleet import memory as fc_memory
from forgeloop.fleet import predict as fc_predict
from forgeloop.fleet import recommend as fc_recommend
from forgeloop.fleet import recovery as fc_recovery
from forgeloop.fleet.bandwidth import _gbps
from forgeloop.fleet.runtimes import llamacpp as fc_llamacpp
from forgeloop.fleet.types import (
    CpuInfo,
    ExecutionMode,
    GpuInfo,
    HardwareProfile,
    InferenceConfig,
    MemoryInfo,
    ModelFile,
    ModelProfile,
    StorageInfo,
)
from forgeloop.fleet.util import GIB, MIB


# =============================================================================================
# Fixtures — real architectures, stated as arithmetic
# =============================================================================================
def llama3_70b() -> ModelProfile:
    """Llama-3-70B: 80 layers, **64 query heads but 8 KV heads**, head dim 128.

    The canonical GQA shape and the reason these tests exist: the naive
    ``n_heads``-based formula over-states its cache by exactly 8x."""
    return ModelProfile(
        name="llama-3-70b", repo_id="meta/Llama-3-70B", n_layers=80, n_heads=64, n_kv_heads=8,
        head_dim=128, n_embd=8192, vocab_size=128256, params_total=70_000_000_000,
        params_active=70_000_000_000, quant="q4_k_m", context_native=8192,
    )


def deepseek_v3() -> ModelProfile:
    """A 671B-total / 37B-active mixture of experts: 256 experts, 8 routed per token."""
    return ModelProfile(
        name="deepseek-v3", repo_id="deepseek/V3", n_layers=61, n_heads=128, n_kv_heads=128,
        head_dim=128, n_embd=7168, vocab_size=129280, params_total=671_000_000_000,
        params_active=37_000_000_000, n_expert=256, n_expert_used=8, quant="q4_k_m",
        kind="moe", context_native=131072,
    )


def workstation() -> HardwareProfile:
    return HardwareProfile(
        cpu=CpuInfo(physical_cores=8, logical_cores=16, base_mhz=3600, flags={"avx2"}),
        memory=MemoryInfo(total_bytes=128 * GIB, available_bytes=110 * GIB, kind="ddr5"),
        gpus=[GpuInfo(index=0, vendor="NVIDIA", name="RTX 4090", backend="cuda",
                      vram_total_bytes=24 * GIB, vram_available_bytes=23 * GIB,
                      bandwidth_gbps=1008.0, pcie_gen=4, pcie_width=16)],
        storage=[StorageInfo(path="/models", kind="nvme", free_bytes=2000 * GIB,
                             total_bytes=4000 * GIB)],
        os_name="Linux",
    )


def windows_box() -> HardwareProfile:
    """The development machine's shape: a 6 GB discrete card under WDDM."""
    return HardwareProfile(
        cpu=CpuInfo(physical_cores=6, logical_cores=12, flags={"avx2"}),
        memory=MemoryInfo(total_bytes=32 * GIB, available_bytes=17 * GIB, kind="ddr4"),
        gpus=[GpuInfo(index=0, vendor="NVIDIA", name="RTX 2060", backend="cuda",
                      vram_total_bytes=6 * GIB, vram_available_bytes=5 * GIB)],
        storage=[StorageInfo(path="C:/models", kind="ssd", free_bytes=60 * GIB,
                             total_bytes=400 * GIB)],
        os_name="Windows",
    )


# =============================================================================================
# The GQA trap — three implementations, one answer
# =============================================================================================
def test_every_kv_implementation_uses_kv_heads_and_they_all_agree():
    """``memory``, ``candidates`` and ``recovery`` must size the same cache identically.

    They are three separate code paths — the estimator, the candidate screen, and the recovery
    ladder's ordering proxy — and each one independently has to resist the single most common
    estimator bug there is."""
    model = llama3_70b()
    context = 8192

    # The arithmetic, written out: 2 sides x 80 layers x 8 KV heads x 128 head dim x 2 bytes.
    expected = 2 * 80 * 8 * 128 * 2 * context
    naive_with_query_heads = 2 * 80 * 64 * 128 * 2 * context
    assert naive_with_query_heads == expected * 8, "the fixture must actually exercise GQA"

    assert fc_memory.kv_cache_bytes(model, context) == expected
    assert fc_candidates.kv_bytes(model, context, "f16", "f16") == expected

    config = InferenceConfig(context=context, cache_type_k="f16", cache_type_v="f16",
                             gpu_layers=80, layers_total=80, model_path="x.gguf")
    vram, _ram = fc_recovery.pressure(config, model)
    # ``pressure`` also carries a weights term (0 here) and a scratch term; the KV part is what is
    # being pinned, so subtract the scratch the config implies.
    scratch = float(config.ubatch) * float(model.n_embd) * 4.0
    assert vram - scratch == pytest.approx(float(expected), rel=1e-9)


def test_the_kv_bit_tables_are_one_table():
    """A hand-copied second table is a table that will eventually disagree."""
    for name, bits in fc_memory.KV_TYPE_BITS.items():
        assert fc_candidates.KV_ELEMENT_BYTES[name] == pytest.approx(bits / 8.0), name
        assert fc_recovery._KV_BITS[name] == pytest.approx(bits), name
    assert set(fc_candidates.KV_ELEMENT_BYTES) == set(fc_memory.KV_TYPE_BITS)
    assert set(fc_recovery._KV_BITS) == set(fc_memory.KV_TYPE_BITS)


def test_quantized_kv_carries_its_block_scale_everywhere():
    """``q8_0`` is 8.5 bits per element, not 8 — the block's f16 scale is real memory.

    Treating it as a round 8 under-states the cache by 6%, and under-stating a cache is how a
    planner produces a configuration that OOMs."""
    assert fc_memory.KV_TYPE_BITS["q8_0"] == 8.5
    assert fc_candidates.KV_ELEMENT_BYTES["q8_0"] == pytest.approx(34 / 32)
    model = llama3_70b()
    exact = fc_memory.kv_cache_bytes(model, 4096, kv_bits_k="q8_0", kv_bits_v="q8_0")
    assert exact == fc_candidates.kv_bytes(model, 4096, "q8_0", "q8_0")


# =============================================================================================
# Units — one GB/s across the package
# =============================================================================================
def test_the_whole_fleet_uses_one_bandwidth_unit():
    """``predict`` must convert GB/s the same way ``bandwidth`` produced it.

    ``bandwidth._gbps`` divides a byte count by ``GIB``, so its output is binary GB/s. ``predict``
    multiplied by 1e9 for a while, which read every MEASURED bandwidth 7.4% low and therefore
    quoted every decode rate 6.9% slow. ``recommend`` multiplied by ``GIB`` all along, so the two
    engines disagreed about the same machine."""
    assert fc_predict.GBPS_TO_BYTES == float(GIB), "predict must speak binary GB/s"
    # Round trip: 4 GiB read in 1 second is 4 GB/s, and 4 GB/s must convert back to 4 GiB/s.
    assert _gbps(4 * GIB, 1.0) == pytest.approx(4.0)
    assert 4.0 * fc_predict.GBPS_TO_BYTES == pytest.approx(float(4 * GIB))


def test_a_measured_bandwidth_survives_the_module_boundary_intact():
    """A figure measured by ``bandwidth`` and consumed by ``predict`` must not change value."""
    measured_gbps = _gbps(10 * GIB, 1.0)
    hardware = workstation()
    hardware.memory.measured_read_gbps = measured_gbps
    bytes_per_second, was_measured = fc_predict.ram_bandwidth_bytes(hardware)
    assert was_measured is True
    assert bytes_per_second == pytest.approx(float(10 * GIB)), (
        "10 GiB/s measured must arrive as 10 GiB/s of bytes, not as 10e9"
    )


# =============================================================================================
# One memory budget
# =============================================================================================
@pytest.mark.parametrize("hardware", [windows_box(), workstation()], ids=["windows", "linux"])
def test_recommend_and_plan_spend_the_same_machine(hardware):
    """``catalog.usable_memory_bytes`` (the recommender) must equal ``feasibility`` (the planner).

    They used to differ by 512 MiB of VRAM and ~3 GB of RAM on a Windows desktop, because
    feasibility charges a documented WDDM allowance and the catalog's near-copy of the rule did
    not. The visible symptom was `fleet recommend` promising an 8K window on a model `fleet plan`
    then sized at 4K on the same box."""
    budget = fc_catalog.usable_memory_bytes(hardware)
    assert budget.vram_bytes == fc_feasibility.usable_vram_bytes(hardware)
    assert budget.ram_bytes == fc_feasibility.usable_ram_bytes(hardware)


def test_the_windows_allowance_is_actually_charged():
    """The guard for the specific regression: a Windows profile must be held back more than a
    Linux profile with the identical hardware, in BOTH engines at once."""
    win = windows_box()
    linux = windows_box()
    linux.os_name = "Linux"
    assert fc_catalog.usable_memory_bytes(win).vram_bytes < \
        fc_catalog.usable_memory_bytes(linux).vram_bytes
    assert fc_catalog.usable_memory_bytes(win).ram_bytes < \
        fc_catalog.usable_memory_bytes(linux).ram_bytes


def test_unified_memory_is_still_one_pool_after_delegation():
    """Delegating the margin must not lose the unified collapse — summing an Apple Silicon GPU's
    'VRAM' with the RAM it is carved out of is the worst arithmetic error available here."""
    mac = HardwareProfile(
        cpu=CpuInfo(physical_cores=10, flags={"neon"}),
        memory=MemoryInfo(total_bytes=36 * GIB, available_bytes=30 * GIB, kind="unified"),
        gpus=[GpuInfo(index=0, vendor="Apple", name="M3 Max", backend="metal",
                      vram_total_bytes=27 * GIB, unified_memory=True)],
        os_name="Darwin",
    )
    budget = fc_catalog.usable_memory_bytes(mac)
    assert budget.unified is True
    assert budget.vram_bytes == 0
    assert budget.total_bytes < 36 * GIB


# =============================================================================================
# The MoE trap — total sizes memory, active sizes speed
# =============================================================================================
def test_a_671b_37b_model_is_stored_whole_and_read_sparsely():
    """Both halves of the MoE contract, asserted together because either alone is a bug.

    Sizing a 671B/37B model as a dense 37B for MEMORY loses 90% of its footprint and produces a
    plan that cannot load. Sizing it as a dense 671B for COMPUTE makes it eighteen times slower
    than it is, which rejects the one architecture that is viable on a small machine."""
    moe = deepseek_v3()
    dense = deepseek_v3()
    dense.params_active = dense.params_total
    dense.kind = "dense"
    dense.n_expert = 0
    dense.n_expert_used = 0
    assert moe.is_moe and not dense.is_moe

    hardware = workstation()
    config = InferenceConfig(mode=ExecutionMode.CPU_RAM, context=4096, gpu_layers=0,
                             layers_total=61, model_path="x.gguf")

    moe_estimate = fc_memory.estimate(moe, config, hardware)
    dense_estimate = fc_memory.estimate(dense, config, hardware)
    assert moe_estimate.weights_bytes == dense_estimate.weights_bytes, (
        "memory is sized on params_total: every expert has to be somewhere"
    )

    active_bytes, ratio = fc_predict.active_weight_bytes(moe, moe_estimate)
    assert ratio == pytest.approx(37 / 671, rel=0.01)
    assert active_bytes == pytest.approx(moe_estimate.weights_bytes * ratio, rel=1e-6)

    moe_tps = fc_predict.predict(moe, config, hardware, moe_estimate).decode_tps
    dense_tps = fc_predict.predict(dense, config, hardware, dense_estimate).decode_tps
    assert moe_tps > dense_tps * 10, "decode speed must follow params_active"


def test_the_recommender_also_reads_moe_sparsely():
    """The second engine has to get the same answer; it has its own arithmetic."""
    catalog = fc_catalog.load()
    entry = catalog.get("qwen3-30b-a3b")
    assert entry.is_moe and entry.params_active < entry.params_total
    assert entry.weights_bytes("Q4_K_M") == fc_catalog.weights_bytes_for(
        entry.params_total, "Q4_K_M"), "storage is sized on the total"
    assert entry.active_fraction < 0.2


# =============================================================================================
# The plain-view contract, against the REAL narrator
# =============================================================================================
def test_the_default_view_can_sanitize_what_the_real_narrator_writes():
    """``plain_jargon(_plainify(x))`` must be empty for the narrator's actual vocabulary.

    The CLI suite asserts the default view is jargon-free using an injected fake whose ``why`` and
    ``caveats`` were already plain English — so it passed while the shipped command printed
    ``Q5_K_M`` and ``tok/s``. These are the real sentences."""
    lines = [
        "Qwen3-4B at Q5_K_M — scores 0.44 on your requested mix (general); that is a hand-set "
        "prior from the catalog, not a benchmark result.",
        "Predicted ~62.2 tok/s decode (analytic — computed from a memory-bandwidth PRIOR for "
        "hardware like this, not measured here; no model has actually been run here yet).",
        "Everything resident on the GPU: 3.8 GB of VRAM, 132.0 MB of the memory budget left over.",
        "8,192-token context, KV cache 767.1 MB.",
        "Split: 4.0 GB on the GPU and 2.0 GB in system RAM — the RAM half sets the pace.",
        "needs a ~2.8 GB download (size estimated from bits-per-weight; the hub stage confirms "
        "the real file)",
        "IQ3_XXS is below the quality floor this engine chooses willingly",
    ]
    for line in lines:
        assert fc_cli.plain_jargon(fc_cli._plainify(line)) == [], line


def test_a_model_reference_is_a_proper_noun_but_a_format_tag_is_not():
    """The exemption must be exactly as wide as it claims and no wider."""
    assert fc_cli.plain_jargon("forgeloop fleet serve Qwen/Qwen3-4B-GGUF") == []
    assert fc_cli.plain_jargon("D:/models/Qwen3-8B-Q4_K_M.gguf") == []
    assert fc_cli.plain_jargon("https://huggingface.co/Qwen/Qwen3-4B-GGUF") == []
    # ...but a slash does not launder jargon.
    assert "tok/s" in fc_cli.plain_jargon("it writes 12.4 tok/s")
    assert "q4_k_m" in fc_cli.plain_jargon("pick Q4_K_M")
    assert "gguf" in fc_cli.plain_jargon("a GGUF file")


def test_a_catalog_id_reaches_plan_as_a_repository():
    """``forgeloop fleet plan qwen3-4b`` — the exact command ``recommend`` prints — must resolve.

    It used to reach the hub verbatim and come back as ``HTTP 401 (authentication required or the
    token is invalid - set HF_TOKEN)`` for a repository named ``qwen3-4b``, sending the user off to
    find a credential that would not have helped."""
    resolved = fc_cli.resolve_reference("qwen3-4b")
    assert "/" in resolved, f"catalog id did not expand: {resolved!r}"
    assert resolved in fc_catalog.load().get("qwen3-4b").gguf_repos


@pytest.mark.parametrize("reference", [
    "Qwen/Qwen3-4B-GGUF",
    "Qwen/Qwen3-4B-GGUF:Q4_K_M",
    "https://huggingface.co/Qwen/Qwen3-4B-GGUF",
    "D:/models/Qwen3-8B-Q4_K_M.gguf",
    "not-a-catalog-id-at-all",
    "",
])
def test_resolution_never_comes_between_a_user_and_what_they_typed(reference):
    """Anything already reference-shaped, and anything unknown, passes through byte for byte."""
    assert fc_cli.resolve_reference(reference) == reference


def test_a_recommendation_names_something_plan_can_resolve():
    """The next step a recommendation prints has to be a command that runs.

    ``model_id`` is the catalog's own short id (``qwen3-4b``); the hub has never heard of it, and
    handing it to ``fleet plan`` produced an HTTP 401 against a repository that does not exist."""
    catalog = fc_catalog.load()
    for entry in catalog.all():
        assert entry.gguf_repos, f"{entry.id} has no GGUF repo to point a user at"
        assert "/" in entry.gguf_repos[0], entry.id


# =============================================================================================
# Import purity
# =============================================================================================
_PURITY_PROBE = textwrap.dedent(
    """
    import sys

    # A sys audit hook OBSERVES rather than replaces. Monkeypatching subprocess.Popen or
    # socket.socket instead breaks the standard library itself the moment something subclasses
    # them (`ssl.SSLSocket(socket)`, `asyncio.windows_utils.Popen(subprocess.Popen)`), which turns
    # this probe into a test of the import machinery rather than of forgeloop.
    WATCHED = {
        "subprocess.Popen": "subprocess",
        "os.system": "subprocess",
        "os.exec": "subprocess",
        "os.spawn": "subprocess",
        "socket.connect": "network",
        "urllib.Request": "network",
    }
    violations = []
    armed = [False]

    def hook(event, args):
        if not armed[0]:
            return
        if event in WATCHED:
            violations.append(WATCHED[event] + ":" + event)
        elif event == "open":
            mode = str(args[1] or "")
            if any(flag in mode for flag in ("w", "a", "x", "+")):
                violations.append("write:" + str(args[0]))

    sys.addaudithook(hook)

    import importlib
    armed[0] = True
    for name in %r:
        importlib.import_module("forgeloop.fleet." + name)
    armed[0] = False

    print("VIOLATIONS:" + repr(sorted(set(violations))))
    """
)

_FLEET_MODULES = (
    "autotune", "bandwidth", "bench", "cache", "candidates", "catalog", "cli", "download",
    "feasibility", "gguf", "hardware", "hub", "inspect", "memory", "plan", "predict", "quant",
    "rank", "recommend", "recovery", "security", "session", "types", "util",
    "runtimes", "runtimes.base", "runtimes.llamacpp",
)


def test_importing_the_fleet_touches_nothing():
    """No subprocess, no socket, no write, at import time, in a FRESH interpreter.

    In-process this is untestable: by the time any test runs, every module is already in
    ``sys.modules`` and its import-time code has run. So this spawns a real interpreter with the
    dangerous entry points replaced, and imports the whole package."""
    probe = _PURITY_PROBE % (list(_FLEET_MODULES),)
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True,
                            timeout=180)
    assert result.returncode == 0, result.stderr[-4000:]
    line = [ln for ln in result.stdout.splitlines() if ln.startswith("VIOLATIONS:")]
    assert line, result.stdout[-2000:] + result.stderr[-2000:]
    assert line[0] == "VIOLATIONS:[]", line[0]


# =============================================================================================
# The security controls are wired in, not merely written
# =============================================================================================
def test_the_launched_server_does_not_inherit_credentials():
    """``security.sandbox_env`` existed, was documented and was tested — and nothing on the launch
    path called it, so every server ForgeLoop started inherited the user's whole environment."""
    poisoned = {
        "PATH": "/usr/bin", "SYSTEMROOT": "C:/Windows", "HOME": "/home/u", "TEMP": "/tmp",
        "CUDA_VISIBLE_DEVICES": "0", "CUDA_PATH": "/opt/cuda",
        "AWS_SECRET_ACCESS_KEY": "hunter2", "GITHUB_TOKEN": "ghp_secret",
        "HF_TOKEN": "hf_secret", "OPENAI_API_KEY": "sk-secret", "MY_SERVICE_PASSWORD": "p",
    }
    env = fc_llamacpp.server_env(poisoned)
    for leaked in ("AWS_SECRET_ACCESS_KEY", "GITHUB_TOKEN", "HF_TOKEN", "OPENAI_API_KEY",
                   "MY_SERVICE_PASSWORD"):
        assert leaked not in env, f"{leaked} reached the launched server"
    for needed in ("PATH", "SYSTEMROOT", "TEMP", "CUDA_VISIBLE_DEVICES", "CUDA_PATH"):
        assert needed in env, f"{needed} was scrubbed and the server will not start"


def test_the_spawn_helper_actually_passes_the_scrubbed_environment(monkeypatch):
    """The wiring itself, not just the helper: ``_default_spawn`` must set ``env=``."""
    seen = {}

    class FakePopen:
        def __init__(self, argv, **kwargs):
            seen["argv"] = argv
            seen["kwargs"] = kwargs
            self.pid = 4242

    monkeypatch.setattr(fc_llamacpp.subprocess, "Popen", FakePopen)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "hunter2")
    fc_llamacpp._default_spawn(["llama-server", "-m", "x.gguf"], log_file=None)
    env = seen["kwargs"].get("env")
    assert env is not None, "_default_spawn must not let the child inherit os.environ"
    assert "AWS_SECRET_ACCESS_KEY" not in env


def test_the_download_path_refuses_a_file_that_executes_when_loaded():
    """``security.scan_repo_files`` was never called by anything. Now it gates the download."""
    from forgeloop.fleet.session import refuse_unsafe_files
    from forgeloop.fleet.types import FleetError

    safe = [ModelFile(repo_id="org/repo", filename="model-Q4_K_M.gguf", size_bytes=1)]
    refuse_unsafe_files(safe)  # must not raise

    poisoned = safe + [ModelFile(repo_id="org/repo", filename="pytorch_model.bin", size_bytes=1)]
    with pytest.raises(FleetError) as exc:
        refuse_unsafe_files(poisoned)
    assert "pytorch_model.bin" in str(exc.value)


def test_the_server_binds_loopback_unless_told_otherwise():
    assert fc_llamacpp.DEFAULT_HOST == "127.0.0.1"
    assert InferenceConfig().host == "127.0.0.1"


def test_remote_code_is_denied_by_default():
    from forgeloop.fleet.security import trust_remote_code_allowed

    assert trust_remote_code_allowed(env={}) is False
    assert trust_remote_code_allowed(explicit=False, env={"FORGELOOP_TRUST_REMOTE_CODE": "1"}) is False


# =============================================================================================
# What the user is told a download will cost
# =============================================================================================
def _plan_for_download(files):
    """A minimal :class:`Plan` whose chosen config is the Q4_K_M file of ``REPO``."""
    from forgeloop.fleet.hub import HubRef
    from forgeloop.fleet.plan import Plan
    from forgeloop.fleet.types import Candidate, Feasibility, MemoryEstimate, PerfPrediction

    model = ModelProfile(name="Qwen3-4B", repo_id=_DL_REPO, quant="q4_k_m", n_layers=36,
                         n_heads=32, n_kv_heads=8, head_dim=128, n_embd=2560, vocab_size=151936,
                         params_total=4_022_000_000, params_active=4_022_000_000)
    config = InferenceConfig(runtime="llama.cpp", model_path=_DL_FILE, context=4096,
                             gpu_layers=36, layers_total=36, mode=ExecutionMode.FULL_GPU)
    chosen = Candidate(config=config, model=model, estimate=MemoryEstimate(),
                       prediction=PerfPrediction(), feasibility=Feasibility(True, "fits", 1))
    return Plan(reference=_DL_REPO, ref=HubRef(kind="repo", repo_id=_DL_REPO, revision="main"),
                model=model, model_files=list(files), chosen=chosen, stage="done")


_DL_REPO = "Qwen/Qwen3-4B-GGUF"
_DL_FILE = "Qwen3-4B-Q4_K_M.gguf"


def test_a_file_already_on_disk_is_not_counted_as_a_download(tmp_path, monkeypatch):
    """``plan`` must not ask the user to approve a download the launcher is going to skip.

    ``Plan.download_bytes`` summed the hub's listing sizes unconditionally, so a model already
    sitting in the fleet's own cache still printed "First-time setup 2.3 GB to download, once" and
    `serve` asked for consent to a fetch that never happened. The launcher
    (``session.ensure_model``) was right all along — only the number shown to the user was wrong,
    which is the more dangerous way round."""
    from forgeloop.fleet import cache as fc_cache

    monkeypatch.setenv("FORGELOOP_HOME", str(tmp_path))
    files = [ModelFile(repo_id=_DL_REPO, filename=_DL_FILE, size_bytes=2_497_280_256,
                       quant="Q4_K_M")]

    assert _plan_for_download(files).download_bytes == 2_497_280_256, "nothing is on disk yet"

    target = fc_cache.models_dir() / fc_cache.hf_repo_dirname(_DL_REPO) / _DL_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"GGUF")

    assert fc_cache.find_local_model(_DL_REPO, _DL_FILE) == target
    assert _plan_for_download(files).download_bytes == 0, (
        "the file is on disk; the plan must not claim a download"
    )


def test_the_launcher_and_the_plan_use_one_lookup(tmp_path, monkeypatch):
    """``session._find_local`` (decides whether a fetch happens) and ``cache.find_local_model``
    (decides what the user is told) must be the same code, not two copies that can drift."""
    from forgeloop.fleet import cache as fc_cache
    from forgeloop.fleet.session import _find_local

    monkeypatch.setenv("FORGELOOP_HOME", str(tmp_path))
    assert _find_local(_DL_REPO, _DL_FILE) is None
    target = fc_cache.models_dir() / fc_cache.hf_repo_dirname(_DL_REPO) / _DL_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"GGUF")
    assert _find_local(_DL_REPO, _DL_FILE) == fc_cache.find_local_model(_DL_REPO, _DL_FILE) == target


# =============================================================================================
# The conservative direction
# =============================================================================================
def test_the_recommenders_kv_prior_is_not_below_the_exact_arithmetic():
    """The recommender has no model geometry, so it uses a power law. That law must not read LOW
    against the exact estimator for a mainstream GQA shape, because reading low is what turns
    "won't fit" into "will fit"."""
    model = llama3_70b()
    exact_per_token = fc_memory.kv_cache_bytes(model, 1024) / 1024
    prior_per_token = fc_recommend.kv_bytes_per_token(model.params_total)
    assert prior_per_token >= exact_per_token * 0.99, (
        f"prior {prior_per_token:.0f} B/token is below the exact {exact_per_token:.0f} B/token"
    )


def test_compute_buffer_never_reports_less_than_its_floor():
    """The term whose under-estimate produces an OOM at token 1 has a floor, and it holds even for
    a model small enough that every named term rounds to nothing."""
    tiny = ModelProfile(name="tiny", n_layers=4, n_heads=4, n_kv_heads=4, head_dim=32, n_embd=128,
                        vocab_size=1000, params_total=1_000_000, params_active=1_000_000,
                        quant="q4_k_m")
    assert fc_memory.compute_buffer_bytes(tiny, 1, 1, 128, True) >= 64 * MIB
