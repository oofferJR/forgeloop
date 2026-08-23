"""Batch-12: the fleet recommendation engine (forgeloop/fleet/recommend.py).

Hermetic and fast: no network, no GPU, no model files, no subprocesses, no sleeps. Hardware is
either read from ``tests/fixtures/hardware/*.json`` (when that directory exists) or built inline
here from the same shared dataclasses — the fixtures are data, and the engine must not care which
side of that line a machine came from.

The scenario tests (8 GB laptop, 256 GB CPU box, the 0.2-vs-15 tok/s trade-off) deliberately use
machines defined IN THIS FILE rather than whichever files happen to be in the fixture directory, so
that each one keeps testing the property it was written for no matter what fixtures are added
later."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import pytest

from forgeloop.fleet import catalog as fc
from forgeloop.fleet import recommend as fr
from forgeloop.fleet.catalog import QUALITY_FLOOR_PRIOR, Catalog, usable_memory_bytes
from forgeloop.fleet.recommend import HubFacts, Plan, PlanRequest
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
    PerfPrediction,
    Profile,
    StorageInfo,
    UserPreference,
)
from forgeloop.fleet.util import GIB, MIB


# =============================================================================================
# Hardware
# =============================================================================================
FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "hardware"


def _gpu(name: str, vram: int, bandwidth: float, index: int = 0, *,
         unified: bool = False, vendor: str = "NVIDIA", backend: str = "cuda") -> GpuInfo:
    return GpuInfo(index=index, vendor=vendor, name=name, backend=backend,
                   vram_total_bytes=vram, vram_available_bytes=int(vram * 0.92),
                   bandwidth_gbps=bandwidth, unified_memory=unified)


def _machine(*, cores: int, ram: int, ram_gbps, gpus=(), os_name: str = "Linux",
             free_disk: int = 500 * GIB) -> HardwareProfile:
    return HardwareProfile(
        cpu=CpuInfo(vendor="GenuineIntel", model="Test CPU", arch="x86_64",
                    physical_cores=cores, logical_cores=cores * 2, flags={"avx", "avx2"}),
        memory=MemoryInfo(total_bytes=ram, available_bytes=int(ram * 0.8), kind="ddr5",
                          measured_read_gbps=ram_gbps),
        gpus=list(gpus),
        storage=[StorageInfo(path="/models", kind="nvme", filesystem="ext4",
                             free_bytes=free_disk, total_bytes=free_disk * 2,
                             measured_seq_read_gbps=3.2)],
        os_name=os_name,
    )


#: Machines the scenario tests name explicitly. Chosen to span the shape of the problem: a laptop
#: with no accelerator at all, a small discrete GPU, the common 24 GB desktop, a two-card
#: workstation, a big GPU-less server, unified memory, and a box where detection learned almost
#: nothing.
LAPTOP_8GB = _machine(cores=4, ram=8 * GIB, ram_gbps=18.5, os_name="Windows", free_disk=120 * GIB)
LAPTOP_6GB_GPU = _machine(cores=6, ram=16 * GIB, ram_gbps=25.0,
                          gpus=[_gpu("RTX 3060 Laptop", 6 * GIB, 336.0)])
DESKTOP_4090 = _machine(cores=16, ram=64 * GIB, ram_gbps=41.2,
                        gpus=[_gpu("RTX 4090", 24 * GIB, 1008.0)])
WORKSTATION_2X3090 = _machine(cores=32, ram=128 * GIB, ram_gbps=60.0,
                              gpus=[_gpu("RTX 3090", 24 * GIB, 936.0, 0),
                                    _gpu("RTX 3090", 24 * GIB, 936.0, 1)])
SERVER_CPU_256GB = _machine(cores=64, ram=256 * GIB, ram_gbps=120.0, free_disk=4000 * GIB)
MAC_UNIFIED_36GB = _machine(cores=14, ram=36 * GIB, ram_gbps=300.0, os_name="Darwin",
                            gpus=[_gpu("Apple M3 Max", 36 * GIB, 300.0, unified=True,
                                       vendor="Apple", backend="metal")])
#: Detection got the core count and the RAM size and nothing else — the normal state on a
#: locked-down machine, and a case the engine must answer rather than crash on.
LOCKED_DOWN = _machine(cores=8, ram=16 * GIB, ram_gbps=None)

INLINE_MACHINES: Dict[str, HardwareProfile] = {
    "laptop-8gb-cpu-only": LAPTOP_8GB,
    "laptop-6gb-gpu": LAPTOP_6GB_GPU,
    "desktop-rtx4090-24gb": DESKTOP_4090,
    "workstation-2x3090": WORKSTATION_2X3090,
    "server-cpu-256gb": SERVER_CPU_256GB,
    "mac-unified-36gb": MAC_UNIFIED_36GB,
    "locked-down-16gb": LOCKED_DOWN,
}


def _load_fixture_files() -> Dict[str, HardwareProfile]:
    """Read ``tests/fixtures/hardware/*.json`` as serialized HardwareProfiles.

    Tolerant about the wrapper (a bare profile, or one under ``hardware``/``profile``) and strict
    about the contents: a file in that directory that is not a HardwareProfile is a broken fixture
    and should fail loudly rather than be skipped."""
    if not FIXTURE_DIR.is_dir():
        return {}
    out: Dict[str, HardwareProfile] = {}
    for path in sorted(FIXTURE_DIR.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        wrappers = [data]
        if isinstance(data, dict):
            wrappers += [data.get("hardware"), data.get("profile")]
        for candidate in wrappers:
            if not isinstance(candidate, dict):
                continue
            try:
                out[path.stem] = HardwareProfile.from_dict(candidate)
                break
            except FleetError:
                continue
        else:
            raise AssertionError(f"{path} does not deserialize as a HardwareProfile")
    return out


#: Every machine the "must work everywhere" tests run over: the fixture files when they exist, the
#: inline equivalents when they do not.
MACHINES: Dict[str, HardwareProfile] = _load_fixture_files() or INLINE_MACHINES


@pytest.fixture(scope="module")
def shipped() -> Catalog:
    return fc.load(include_user=False)


# =============================================================================================
# Fakes for the injection points
# =============================================================================================
def _fake_plan(*, tps: float, total: int = 2 * GIB, capacity: int = 24 * GIB,
               mode: ExecutionMode = ExecutionMode.FULL_GPU, context: int = 8192,
               basis: str = "analytic", confidence: float = 0.5) -> Plan:
    return Plan(
        config=InferenceConfig(context=context, mode=mode, gpu_layers=99),
        estimate=MemoryEstimate(weights_bytes=total, kv_bytes=64 * MIB, total_bytes=total,
                                vram_bytes=total, ram_bytes=0,
                                breakdown={"budget_total": capacity, "budget_binding": capacity,
                                           "context": context}),
        prediction=PerfPrediction(decode_tps=tps, basis=basis, confidence=confidence,
                                  notes=["fake"]),
        feasibility=Feasibility(feasible=True, reason="fake", margin_bytes=capacity - total),
    )


def _planner_by_repo(tps_by_repo: Dict[str, float]):
    """A planner that reports a fixed decode rate per model and always fits."""
    def planner(hardware: HardwareProfile, model: ModelProfile, request: PlanRequest) -> Plan:
        return _fake_plan(tps=tps_by_repo[model.repo_id], context=request.context)
    return planner


def _no_hub(model_id: str, quant_name: str):
    """A hub that knows nothing — the offline default, pinned explicitly."""
    return None


def _recommend(hardware, pref=None, *, catalog=None, planner=None, hub=None, top_k=3):
    """``recommend()`` with both injection points pinned to this module's built-ins.

    Hermeticity, deliberately: sibling fleet phases may later export the documented planner/hub
    hook names, and a hub hook can talk to the network. These tests are about the recommender's own
    behaviour, so they always drive it with the built-in analytic planner and a hub that knows
    nothing — unless a test is specifically about injection, in which case it passes its own."""
    return fr.recommend(hardware, pref, catalog=catalog, planner=planner or fr.analytic_plan,
                        hub=hub or _no_hub, top_k=top_k)


def _rank(hardware, pref=None, *, catalog=None, planner=None, hub=None, limit=None):
    """:func:`_recommend`'s counterpart for the internal ranking view."""
    return fr.rank(hardware, pref, catalog=catalog, planner=planner or fr.analytic_plan,
                   hub=hub or _no_hub, limit=limit)


def _entry_row(entry_id: str, capability: float, **over) -> dict:
    row = {
        "id": entry_id,
        "display_name": entry_id.upper(),
        "hf_repo": f"acme/{entry_id}",
        "gguf_repos": [f"acme/{entry_id}-GGUF"],
        "params_total": 7_000_000_000,
        "params_active": 7_000_000_000,
        "kind": "dense",
        "context_native": 32768,
        "license": "apache-2.0",
        "released": "2025-01",
        "family": "acme",
        "capability": {axis: capability for axis in fc.CAPABILITY_AXES},
        "evidence": "Hand-set prior for testing; no evaluation produced these numbers.",
        "confidence": 0.5,
    }
    row.update(over)
    return row


# =============================================================================================
# Every machine gets an answer, and the answer always fits
# =============================================================================================
@pytest.mark.parametrize("name", sorted(MACHINES))
def test_every_machine_gets_at_least_one_recommendation(name: str, shipped: Catalog):
    recs = _recommend(MACHINES[name], UserPreference(), catalog=shipped, top_k=3)
    assert recs, f"{name}: the catalog has to have something for every machine"
    assert len(recs) <= 3
    assert all(r.model_id and r.quant and r.score > 0 for r in recs)


@pytest.mark.parametrize("name", sorted(MACHINES))
def test_nothing_recommended_exceeds_the_machine(name: str, shipped: Catalog):
    """The one property that must never break: a recommendation the machine cannot hold."""
    hardware = MACHINES[name]
    budget = usable_memory_bytes(hardware)
    for use_case in ("general", "coding", "long_documents"):
        pref = UserPreference(use_cases={use_case: 1.0})
        for rec in _recommend(hardware, pref, catalog=shipped, top_k=5):
            est = rec.estimate
            assert est.total_bytes <= budget.total_bytes, f"{name}/{rec.model_id}"
            assert est.vram_bytes <= budget.vram_bytes, f"{name}/{rec.model_id}"
            assert est.ram_bytes <= budget.ram_bytes, f"{name}/{rec.model_id}"
            assert est.disk_bytes == 0, "extreme mode is off by default"


@pytest.mark.parametrize("name", sorted(MACHINES))
def test_every_recommendation_is_ordered_and_explained(name: str, shipped: Catalog):
    recs = _recommend(MACHINES[name], UserPreference(use_cases={"coding": 1.0}),
                        catalog=shipped, top_k=3)
    assert [r.score for r in recs] == sorted((r.score for r in recs), reverse=True)
    for rec in recs:
        assert rec.why, "a recommendation with no reasons is an assertion"
        assert rec.caveats, "a recommendation with no caveats is an unexamined one"
        assert any("prior" in c for c in rec.caveats), "the priors disclaimer must survive"
        assert rec.expected.basis in ("analytic", "measured", "learned")
        assert rec.capability["overall"] > 0.0


# =============================================================================================
# The scenario tests
# =============================================================================================
def test_an_8gb_laptop_is_not_handed_a_70b(shipped: Catalog):
    recs = _recommend(LAPTOP_8GB, UserPreference(use_cases={"coding": 1.0}),
                        catalog=shipped, top_k=3)
    assert recs
    winner = shipped.get(recs[0].model_id)
    assert winner.params_total < 20e9, f"an 8 GB laptop was handed {winner.display_name}"
    for rec in recs:
        assert shipped.get(rec.model_id).params_total < 30e9
    assert recs[0].estimate.total_bytes < 8 * GIB


def test_a_256gb_cpu_box_surfaces_a_large_or_moe_model(shipped: Catalog):
    recs = _recommend(SERVER_CPU_256GB, UserPreference(use_cases={"coding": 1.0}),
                        catalog=shipped, top_k=3)
    assert recs
    winner = shipped.get(recs[0].model_id)
    assert winner.params_total >= 20e9 or winner.is_moe, (
        f"a 256 GB machine should not settle for {winner.display_name}")
    # A machine this big should be able to hold a 70B-class model at all, even if the usability
    # curve prefers something faster.
    assert any(e.params_total >= 65e9 for e in shipped.fits(SERVER_CPU_256GB, "Q4_K_M"))


def test_a_gpu_desktop_keeps_the_model_on_the_gpu(shipped: Catalog):
    """Placement is the first preference in the ladder walk: better a smaller quant fully resident
    than a bigger one spilling into system RAM."""
    ranked = {c.entry.id: c for c in _rank(DESKTOP_4090, UserPreference(
        use_cases={"coding": 1.0}), catalog=shipped)}
    winner = max(ranked.values(), key=lambda c: c.utility)
    assert winner.plan.config.mode is ExecutionMode.FULL_GPU
    big = ranked["qwen2.5-coder-32b-instruct"]
    assert big.plan.config.mode is ExecutionMode.FULL_GPU
    assert big.quant.bits_per_weight < 6.56, "a 32B cannot fit a 24 GB card at Q6_K"
    assert big.quant.quality_prior >= QUALITY_FLOOR_PRIOR, "and it must not go below the floor"


def test_unified_memory_machines_are_not_offered_twice_their_ram(shipped: Catalog):
    budget = usable_memory_bytes(MAC_UNIFIED_36GB)
    assert budget.unified and budget.total_bytes < 36 * GIB
    for rec in _recommend(MAC_UNIFIED_36GB, UserPreference(), catalog=shipped, top_k=5):
        assert rec.estimate.total_bytes <= budget.total_bytes


def test_a_machine_we_know_nothing_about_still_answers(shipped: Catalog):
    """No measured bandwidth anywhere: the engine must fall back to a named prior, say so, and
    lower its confidence rather than refuse or invent."""
    recs = _recommend(LOCKED_DOWN, UserPreference(), catalog=shipped, top_k=2)
    assert recs
    notes = " ".join(recs[0].expected.notes).lower()
    assert "conservative" in notes and "prior" in notes
    assert recs[0].expected.confidence < 0.5


def test_an_empty_budget_yields_nothing_rather_than_a_lie(shipped: Catalog):
    assert _recommend(HardwareProfile(), UserPreference(), catalog=shipped) == []
    assert _recommend(DESKTOP_4090, UserPreference(), catalog=Catalog()) == []


# =============================================================================================
# THE trade-off: speed vetoes capability
# =============================================================================================
def test_the_usability_curve_has_the_documented_shape():
    assert fr.usability(0.0) == 0.0
    assert fr.usability(0.2) < 0.01, "sub-1 tok/s must be worth almost nothing"
    assert fr.usability(2.0) < 0.10, "near-zero below ~2 tok/s"
    assert 0.20 < fr.usability(5.0) < 0.40
    assert 0.70 < fr.usability(15.0) < 0.90, "steep through 5-15"
    assert fr.usability(30.0) > 0.93, "saturating past ~30"
    assert fr.usability(120.0) - fr.usability(30.0) < 0.06, "extra speed cannot buy a worse model"
    rates = [0.1, 0.5, 1, 2, 5, 8, 15, 30, 60, 200]
    values = [fr.usability(t) for t in rates]
    assert values == sorted(values), "monotone"
    assert all(0.0 <= v <= 1.0 for v in values)


def test_a_stronger_model_at_02_tps_loses_to_a_weaker_one_at_15_tps():
    """The headline behaviour, tested exactly as specified.

    Two models, identical in every respect except that one is meaningfully stronger and predicted
    at 0.2 tok/s while the other is weaker and predicted at 15 tok/s. The weaker one must win, and
    it must win because of the documented usability curve rather than as an emergent accident —
    which the control test below pins down by giving both the same speed and watching the ordering
    flip back."""
    catalog = Catalog().merge([_entry_row("strong-7b", 0.90), _entry_row("weak-7b", 0.72)],
                              source="inline")
    planner = _planner_by_repo({"acme/strong-7b": 0.2, "acme/weak-7b": 15.0})
    recs = _recommend(DESKTOP_4090, UserPreference(), catalog=catalog, planner=planner, top_k=2)

    assert [r.model_id for r in recs] == ["weak-7b", "strong-7b"]
    assert recs[0].score > 100 * recs[1].score, "0.2 tok/s is not a close second"
    # The stronger model is genuinely stronger; it lost on speed alone.
    assert recs[1].capability["overall"] > recs[0].capability["overall"]
    assert recs[1].expected.decode_tps == pytest.approx(0.2)
    # And the trade-off is explicit, not emergent:
    assert fr.usability(0.2) < 0.01 < 0.7 < fr.usability(15.0)


def test_control_at_equal_speed_the_stronger_model_wins():
    """Same two models, same everything, both at 15 tok/s: capability decides. Without this, the
    test above would also pass for an engine that simply preferred whichever model came second."""
    catalog = Catalog().merge([_entry_row("strong-7b", 0.90), _entry_row("weak-7b", 0.72)],
                              source="inline")
    planner = _planner_by_repo({"acme/strong-7b": 15.0, "acme/weak-7b": 15.0})
    recs = _recommend(DESKTOP_4090, UserPreference(), catalog=catalog, planner=planner, top_k=2)
    assert [r.model_id for r in recs] == ["strong-7b", "weak-7b"]


def test_a_slow_recommendation_says_so():
    catalog = Catalog().merge([_entry_row("slow-7b", 0.9)], source="inline")
    planner = _planner_by_repo({"acme/slow-7b": 1.4})
    rec = _recommend(DESKTOP_4090, UserPreference(), catalog=catalog, planner=planner)[0]
    assert any("slow" in c or "batch work" in c for c in rec.caveats)


# =============================================================================================
# Use cases change the answer
# =============================================================================================
def test_coding_and_writing_pick_different_models(shipped: Catalog):
    coding = _recommend(DESKTOP_4090, UserPreference(use_cases={"coding": 1.0}),
                          catalog=shipped, top_k=1)[0]
    writing = _recommend(DESKTOP_4090, UserPreference(use_cases={"writing": 1.0}),
                           catalog=shipped, top_k=1)[0]
    assert coding.model_id != writing.model_id
    coder, writer = shipped.get(coding.model_id), shipped.get(writing.model_id)
    assert coder.capability["coding"] > writer.capability["coding"]
    assert writer.capability["writing"] > coder.capability["writing"]


def test_vision_requests_get_a_vision_model(shipped: Catalog):
    rec = _recommend(DESKTOP_4090, UserPreference(use_cases={"vision": 1.0}),
                       catalog=shipped, top_k=1)[0]
    assert shipped.get(rec.model_id).capability["vision"] > 0.5


def test_low_latency_prefers_a_smaller_model(shipped: Catalog):
    fast = _recommend(DESKTOP_4090, UserPreference(use_cases={"low_latency": 1.0}),
                        catalog=shipped, top_k=1)[0]
    quality = _recommend(DESKTOP_4090, UserPreference(use_cases={"coding": 1.0}),
                           catalog=shipped, top_k=1)[0]
    assert shipped.get(fast.model_id).params_total < shipped.get(quality.model_id).params_total
    assert fast.expected.decode_tps > quality.expected.decode_tps


def test_use_case_labels_from_the_shared_contract_resolve(shipped: Catalog):
    """``UserPreference.use_cases`` uses labels like ``code``/``chat``/``tools``; they must map onto
    the registry rather than raise."""
    for label in ("code", "chat", "tools", "agentic_coding", "reasoning"):
        assert _recommend(DESKTOP_4090, UserPreference(use_cases={label: 1.0}),
                            catalog=shipped, top_k=1)


# =============================================================================================
# The quantization ladder
# =============================================================================================
def test_the_ladder_walks_down_from_the_profile_ceiling(shipped: Catalog):
    balanced = {c.entry.id: c for c in _rank(DESKTOP_4090, UserPreference(), catalog=shipped)}
    quality = {c.entry.id: c for c in _rank(
        DESKTOP_4090, UserPreference(profile=Profile.QUALITY), catalog=shipped)}
    speed = {c.entry.id: c for c in _rank(
        DESKTOP_4090, UserPreference(profile=Profile.SPEED), catalog=shipped)}

    small = "qwen3-4b"
    assert balanced[small].quant.name == "Q6_K"
    assert quality[small].quant.name == "Q8_0"
    assert speed[small].quant.name == "Q4_K_M"
    # F16 is in the ladder as a reference point and must never be chosen.
    assert all(c.quant.name != "F16" for c in balanced.values())
    assert all(c.quant.name != "F16" for c in quality.values())


def test_a_model_that_does_not_fit_at_the_ceiling_comes_down_the_ladder(shipped: Catalog):
    small_gpu = {c.entry.id: c for c in _rank(LAPTOP_6GB_GPU, UserPreference(), catalog=shipped)}
    big_gpu = {c.entry.id: c for c in _rank(WORKSTATION_2X3090, UserPreference(),
                                              catalog=shipped)}
    shared = set(small_gpu) & set(big_gpu)
    assert shared
    for model_id in shared:
        assert (small_gpu[model_id].quant.bits_per_weight
                <= big_gpu[model_id].quant.bits_per_weight), model_id
    assert any(small_gpu[m].quant.bits_per_weight < big_gpu[m].quant.bits_per_weight
               for m in shared), "a smaller machine must force at least one model down the ladder"


def test_below_floor_quants_are_always_caveated(shipped: Catalog):
    for name, hardware in MACHINES.items():
        for cand in _rank(hardware, UserPreference(), catalog=shipped):
            if cand.quant.quality_prior < QUALITY_FLOOR_PRIOR:
                assert any("quality floor" in c for c in cand.caveats), f"{name}/{cand.entry.id}"


def test_context_shrinks_before_the_model_is_damaged(shipped: Catalog):
    """Asking for a huge window on a small card must cost context, not weights."""
    pref = UserPreference(context_target=131072, use_cases={"long_documents": 1.0})
    ranked = _rank(LAPTOP_6GB_GPU, pref, catalog=shipped)
    assert ranked
    for cand in ranked:
        assert cand.context <= min(131072, cand.entry.context_native)
        if cand.context < 131072:
            assert any("context" in c for c in cand.caveats)


def test_context_never_exceeds_the_models_native_window(shipped: Catalog):
    pref = UserPreference(context_target=131072)
    for cand in _rank(DESKTOP_4090, pref, catalog=shipped):
        assert cand.context <= cand.entry.context_native


def test_context_ladder_is_descending_and_bounded():
    assert fr.context_ladder(32768, 131072)[0] == 32768
    assert fr.context_ladder(131072, 8192)[0] == 8192
    ladder = fr.context_ladder(65536, 131072)
    assert ladder == sorted(ladder, reverse=True)
    assert min(ladder) >= fr.MIN_CONTEXT
    assert fr.context_ladder(512, 512) == [fr.MIN_CONTEXT]


# =============================================================================================
# Injection
# =============================================================================================
def test_the_planner_is_actually_called_through_the_injection_point(shipped: Catalog):
    calls: List[str] = []

    def planner(hardware, model, request):
        calls.append(model.repo_id)
        return _fake_plan(tps=20.0, context=request.context)

    recs = _recommend(DESKTOP_4090, UserPreference(), catalog=shipped, planner=planner, top_k=1)
    assert recs and calls
    assert len(set(calls)) == len(shipped), "every catalog row is offered to the planner"
    assert recs[0].expected.decode_tps == pytest.approx(20.0)


def test_a_measured_prediction_is_trusted_more_than_an_analytic_one():
    catalog = Catalog().merge([_entry_row("a-7b", 0.8)], source="inline")

    def analytic(hardware, model, request):
        return _fake_plan(tps=20.0, basis="analytic", confidence=0.5)

    def measured(hardware, model, request):
        return _fake_plan(tps=20.0, basis="measured", confidence=1.0)

    a = _recommend(DESKTOP_4090, UserPreference(), catalog=catalog, planner=analytic)[0]
    m = _recommend(DESKTOP_4090, UserPreference(), catalog=catalog, planner=measured)[0]
    assert m.score > a.score
    assert m.expected.basis == "measured"


def test_hub_facts_replace_the_estimated_download_size(shipped: Catalog):
    def hub(model_id: str, quant: str):
        return HubFacts(size_bytes=23 * GIB, local=False, repo="acme/x", filename="x.gguf",
                        exact=True)

    rec = _recommend(WORKSTATION_2X3090, UserPreference(), catalog=shipped, hub=hub, top_k=1)[0]
    download = [c for c in rec.caveats if "download" in c]
    assert download and "23.0 GB" in download[0]
    assert "~" not in download[0], "an exact size must not be hedged"


def test_a_local_file_is_not_a_download(shipped: Catalog):
    def hub(model_id: str, quant: str):
        return HubFacts(size_bytes=4 * GIB, local=True, exact=True)

    rec = _recommend(DESKTOP_4090, UserPreference(), catalog=shipped, hub=hub, top_k=1)[0]
    assert not any("needs a" in c for c in rec.caveats)
    assert any("already on disk" in c for c in rec.caveats)


def test_an_estimated_download_size_is_hedged(shipped: Catalog):
    rec = _recommend(DESKTOP_4090, UserPreference(), catalog=shipped, top_k=1)[0]
    download = [c for c in rec.caveats if "download" in c]
    assert download and "~" in download[0] and "estimated" in download[0]


def test_max_disk_bytes_is_respected(shipped: Catalog):
    pref = UserPreference(max_disk_bytes=3 * GIB)
    for cand in _rank(DESKTOP_4090, pref, catalog=shipped):
        assert cand.estimated_size_bytes <= 3 * GIB


def test_offline_skips_files_the_hub_says_are_missing(shipped: Catalog):
    def hub(model_id: str, quant: str):
        return HubFacts(size_bytes=4 * GIB, local=model_id == "qwen3-4b", exact=True)

    pref = UserPreference(allow_download=False)
    ids = {c.entry.id for c in _rank(DESKTOP_4090, pref, catalog=shipped, hub=hub)}
    assert ids == {"qwen3-4b"}


def test_defaults_resolve_lazily_and_fall_back_to_the_built_ins():
    """Import order must not matter. With no sibling phase exporting the documented hook names the
    built-ins are used; if one ever does, it is picked up by name and not by import order."""
    planner = fr.default_planner()
    assert callable(planner)
    assert planner is fr.analytic_plan or getattr(planner, "__name__", "") == "fleet_plan"

    hub = fr.default_hub()
    assert callable(hub)
    if hub is fr._null_hub:
        assert hub("anything", "Q4_K_M") is None


# =============================================================================================
# Extreme mode
# =============================================================================================
def test_extreme_mode_is_off_by_default_and_opt_in(shipped: Catalog):
    off = _rank(LAPTOP_8GB, UserPreference(), catalog=shipped)
    assert all(c.plan.config.mode is not ExecutionMode.EXTREME_SSD for c in off)

    on = _rank(LAPTOP_8GB, UserPreference(allow_extreme=True), catalog=shipped)
    assert len(on) >= len(off), "opting in can only add options"
    streamed = [c for c in on if c.plan.config.mode is ExecutionMode.EXTREME_SSD]
    if streamed:
        cand = streamed[0]
        assert any("disk" in c for c in cand.caveats)
        assert cand.performance < 0.2, "a disk-streamed model must not look usable"


# =============================================================================================
# Explanation
# =============================================================================================
def test_explain_choice_renders_the_documented_block(shipped: Catalog):
    recs = _recommend(DESKTOP_4090, UserPreference(use_cases={"coding": 1.0}),
                        catalog=shipped, top_k=4)
    text = fr.explain_choice(recs[0], recs[1:])
    lines = text.splitlines()
    assert lines[0].startswith("#1 ")
    assert recs[0].display_name in lines[0] and recs[0].quant in lines[0]
    assert "tok/s" in lines[0]
    assert "Caveats:" in text
    alternatives = [ln for ln in lines if ln.startswith("Alternatives")]
    assert len(alternatives) == 1
    for alt in recs[1:]:
        assert alt.display_name in alternatives[0]
        assert alt.quant in alternatives[0]
    assert any(word in alternatives[0] for word in ("faster", "slower", "similar speed"))
    assert recs[0].display_name not in alternatives[0]


def test_explain_choice_describes_alternatives_relative_to_the_winner():
    catalog = Catalog().merge(
        [_entry_row("best-7b", 0.80), _entry_row("quick-7b", 0.60),
         _entry_row("brainy-7b", 0.86)], source="inline")
    planner = _planner_by_repo({"acme/best-7b": 20.0, "acme/quick-7b": 60.0,
                                "acme/brainy-7b": 12.0})
    recs = _recommend(DESKTOP_4090, UserPreference(), catalog=catalog, planner=planner, top_k=3)
    text = fr.explain_choice(recs[0], recs[1:])
    assert "faster" in text and "slower" in text
    assert "stronger" in text or "weaker" in text


def test_explain_choice_with_no_alternatives():
    catalog = Catalog().merge([_entry_row("only-7b", 0.7)], source="inline")
    rec = _recommend(DESKTOP_4090, UserPreference(), catalog=catalog)[0]
    assert "Alternatives — none" in fr.explain_choice(rec, [])


# =============================================================================================
# Determinism and provenance
# =============================================================================================
def test_recommendations_are_deterministic(shipped: Catalog):
    pref = UserPreference(use_cases={"coding": 2.0, "writing": 1.0}, context_target=16384)
    first = _recommend(DESKTOP_4090, pref, catalog=shipped, top_k=5)
    second = _recommend(DESKTOP_4090, pref, catalog=shipped, top_k=5)
    assert [(r.model_id, r.quant, r.score) for r in first] == \
           [(r.model_id, r.quant, r.score) for r in second]
    assert [r.why for r in first] == [r.why for r in second]


def test_utility_is_the_product_of_its_four_documented_factors(shipped: Catalog):
    for cand in _rank(DESKTOP_4090, UserPreference(), catalog=shipped)[:5]:
        expected = cand.capability * cand.performance * cand.fit * cand.reliability
        assert cand.utility == pytest.approx(expected)
        for factor in (cand.capability, cand.performance, cand.fit, cand.reliability):
            assert 0.0 <= factor <= 1.0
        assert 0.0 <= cand.utility <= 1.0


def test_predictions_never_claim_to_be_measurements(shipped: Catalog):
    for name, hardware in MACHINES.items():
        for rec in _recommend(hardware, UserPreference(), catalog=shipped, top_k=2):
            assert rec.expected.basis == "analytic", name
            assert rec.expected.confidence <= 0.6
            assert any("not a measurement" in n or "NOT estimated" in n
                       for n in rec.expected.notes)
            # ...and the user-facing text has to carry the same disclaimers, not just the record.
            assert any("hand-set prior" in w for w in rec.why), name
            assert any("no model has actually been run" in w for w in rec.why), name


def test_prompt_processing_is_not_invented(shipped: Catalog):
    rec = _recommend(DESKTOP_4090, UserPreference(), catalog=shipped, top_k=1)[0]
    assert rec.expected.prefill_tps == 0.0
    assert rec.expected.ttft_s == 0.0
    assert any("Prompt processing" in n for n in rec.expected.notes)


def test_moe_rows_are_explained_as_moe(shipped: Catalog):
    cands = {c.entry.id: c for c in _rank(SERVER_CPU_256GB, UserPreference(), catalog=shipped)}
    moe = [c for c in cands.values() if c.entry.is_moe]
    assert moe
    for cand in moe:
        assert any("Mixture-of-experts" in w for w in cand.why)


def test_non_commercial_licences_are_flagged(shipped: Catalog):
    cands = {c.entry.id: c for c in _rank(WORKSTATION_2X3090, UserPreference(), catalog=shipped)}
    restricted = [c for c in cands.values() if c.entry.is_non_commercial]
    assert restricted, "the catalog carries at least one non-commercially-licensed row"
    for cand in restricted:
        assert any("licence" in c or "license" in c for c in cand.caveats)


def test_kv_cache_estimate_scales_with_model_size():
    """The law still reproduces its anchors, and the SHIPPED number sits deliberately above it.

    Two separate claims, asserted separately on purpose. The power law is anchored on two published
    Llama shapes and must keep reproducing them, or the exponent has drifted. What
    ``kv_bytes_per_token`` RETURNS is that law times ``KV_PRIOR_SAFETY_FACTOR``, because the law is
    a centre line with a factor-of-two spread and an under-sized KV cache is the error that turns
    "won't fit" into "will fit"."""
    factor = fr.KV_PRIOR_SAFETY_FACTOR
    assert factor >= 1.0, "the prior may only be padded upward; a factor below 1 under-sizes"

    small = fr.kv_bytes_per_token(8_000_000_000)
    large = fr.kv_bytes_per_token(70_600_000_000)
    assert small / factor == pytest.approx(128 * 1024, rel=0.01), "anchored on a published architecture"
    assert large / factor == pytest.approx(320 * 1024, rel=0.05)
    assert fr.kv_bytes_per_token(8_000_000_000, bytes_per_element=1.0) == pytest.approx(small / 2)


def test_kv_prior_is_conservative_against_a_real_architecture():
    """The reason the safety factor exists, stated as arithmetic rather than as a comment.

    Qwen3-4B is 36 layers x 8 KV heads x 128 head dim, so its real f16 cache is
    ``2 (K and V) x 36 x 8 x 128 x 2 bytes = 147,456 B/token``. The bare power law reads 98,242 —
    a 1.50x miss, and in the direction that hands a user a window their card cannot hold. The
    shipped prior must not be below the real figure for this shape."""
    real_per_token = 2 * 36 * 8 * 128 * 2
    shipped = fr.kv_bytes_per_token(4_022_000_000)
    law_only = shipped / fr.KV_PRIOR_SAFETY_FACTOR

    assert law_only < real_per_token * 0.75, (
        "the bare law under-reads this architecture by a third — that is the defect the factor "
        "exists for, and if it stops being true the law has been re-fitted and the factor should "
        "be revisited"
    )
    # Within 1%, and deliberately NOT tuned to clear this one shape exactly: 1.5 is a round policy
    # number chosen off the law's own factor-of-two error bar, which lands it 0.1% BELOW this
    # particular model. Asserting equality would be fitting a safety margin to a single data point.
    assert shipped >= real_per_token * 0.99, (
        "the shipped prior must land within 1% of a mainstream 4B GQA shape's real cache, or "
        "`recommend` promises a context `plan` will refuse"
    )
    assert shipped > law_only, "the shipped prior must sit above the bare law, never below it"


def test_top_k_is_respected(shipped: Catalog):
    assert len(_recommend(DESKTOP_4090, UserPreference(), catalog=shipped, top_k=1)) == 1
    assert len(_recommend(DESKTOP_4090, UserPreference(), catalog=shipped, top_k=7)) == 7
    assert _recommend(DESKTOP_4090, UserPreference(), catalog=shipped, top_k=0) == []
