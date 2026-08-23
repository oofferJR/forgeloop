"""Batch-12: the fleet model catalog (forgeloop/fleet/catalog.py + data/fleet/models.json).

Hermetic by construction: no network, no GPU, no model files, no user home. The one test that
exercises the user-overlay path points ``FORGELOOP_HOME`` at a tmp dir, so a developer who happens
to have a real ``~/.forgeloop/fleet/models.json`` cannot change the outcome of this suite.

Two kinds of test live here. The ordinary kind checks the loader, the queries and the scoring. The
other kind — :func:`test_every_row_declares_its_numbers_are_priors` and its neighbours — guards the
repo's core discipline: the shipped capability numbers are hand-set priors, and the file is not
allowed to drift into claiming otherwise."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from forgeloop.fleet import catalog as fc
from forgeloop.fleet.catalog import (
    CAPABILITY_AXES,
    QUANT_LADDER,
    USE_CASES,
    Catalog,
    CatalogEntry,
    CatalogError,
)
from forgeloop.fleet.types import (
    CpuInfo,
    FleetError,
    GpuInfo,
    HardwareProfile,
    MemoryInfo,
    StorageInfo,
)
from forgeloop.fleet.util import GIB


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def shipped() -> Catalog:
    """The shipped catalog, loaded WITHOUT any user overlay (hermetic)."""
    return fc.load(include_user=False)


def _row(**over) -> dict:
    """A minimal valid row, overridable field by field, for validation tests."""
    row = {
        "id": "test-model-7b",
        "display_name": "Test Model 7B",
        "hf_repo": "acme/Test-Model-7B",
        "gguf_repos": ["acme/Test-Model-7B-GGUF"],
        "params_total": 7_000_000_000,
        "params_active": 7_000_000_000,
        "kind": "dense",
        "context_native": 32768,
        "license": "apache-2.0",
        "released": "2025-01",
        "family": "test",
        "capability": {axis: 0.5 for axis in CAPABILITY_AXES},
        "evidence": "Hand-set prior for testing; no evaluation was run to produce these numbers.",
        "confidence": 0.5,
    }
    row.update(over)
    return row


def _hw(ram_bytes: int, vram_bytes: int = 0, *, unified: bool = False) -> HardwareProfile:
    """A machine with the given memory. Everything else is neutral/undetected on purpose."""
    gpus = []
    if vram_bytes:
        gpus = [GpuInfo(index=0, vendor="NVIDIA", name="Test GPU", backend="cuda",
                        vram_total_bytes=vram_bytes, vram_available_bytes=int(vram_bytes * 0.95),
                        bandwidth_gbps=900.0, unified_memory=unified)]
    return HardwareProfile(
        cpu=CpuInfo(model="Test CPU", physical_cores=8, logical_cores=16, flags={"avx2"}),
        memory=MemoryInfo(total_bytes=ram_bytes, available_bytes=int(ram_bytes * 0.9),
                          measured_read_gbps=40.0),
        gpus=gpus,
        storage=[StorageInfo(path="/models", kind="nvme", free_bytes=500 * GIB,
                             total_bytes=1000 * GIB)],
        os_name="Linux",
    )


# =============================================================================================
# The shipped catalog: shape, coverage, and honesty
# =============================================================================================
def test_shipped_catalog_loads_and_is_not_tiny(shipped: Catalog):
    assert len(shipped) >= 20, "the recommender needs a real ranking problem on every fixture"
    assert len(shipped.ids()) == len(set(shipped.ids()))
    assert shipped.sources and shipped.sources[0].endswith("models.json")


def test_every_row_scores_every_axis_in_range(shipped: Catalog):
    for e in shipped:
        assert set(e.capability) == set(CAPABILITY_AXES), e.id
        for axis, value in e.capability.items():
            assert 0.0 <= value <= 1.0, f"{e.id}.{axis} = {value}"
        assert 0.0 <= e.confidence <= 1.0, e.id


def test_every_row_declares_its_numbers_are_priors(shipped: Catalog):
    """The repo rule is 'never invent benchmark numbers'. These ARE invented, so every row has to
    say so in its own evidence string — that is what makes them honest rather than fabricated."""
    for e in shipped:
        assert "prior" in e.evidence.lower(), f"{e.id}: evidence does not name its numbers a prior"
        assert len(e.evidence) >= 60, f"{e.id}: evidence is too thin to be evidence"


def test_no_row_attributes_a_number_to_a_benchmark(shipped: Catalog):
    """A guard against the failure mode the whole file is designed to avoid: a hand-set number
    quietly acquiring a benchmark's authority in a later edit."""
    forbidden = ("mmlu", "humaneval", "swe-bench", "swebench", "gsm8k", "aime", "gpqa", "mbpp",
                 "livecodebench", "arena elo", "lmsys", "pass@1", "score of", "benchmarked")
    for e in shipped:
        text = f"{e.evidence} {e.notes}".lower()
        hits = [f for f in forbidden if f in text]
        assert not hits, f"{e.id}: evidence names {hits} — either cite the harness or drop it"


def test_catalog_covers_the_hardware_spread(shipped: Catalog):
    """Every hardware fixture must have something plausible to win, which means the catalog needs
    rows at every size tier — otherwise the ranking on some machine is a formality."""
    sizes = [e.params_billions for e in shipped]
    assert any(b <= 4.0 for b in sizes), "no small (<=4B) rows"
    assert any(7.0 <= b <= 16.0 for b in sizes), "no mid (7-16B) rows"
    assert any(22.0 <= b <= 35.0 for b in sizes), "no large (22-35B) rows"
    assert any(b >= 65.0 for b in sizes), "no 70B-class rows"
    moe = [e for e in shipped if e.is_moe]
    assert len(moe) >= 2, "need at least two mixture-of-experts rows"
    for e in moe:
        assert e.params_active < e.params_total, e.id


def test_coder_specialists_are_represented(shipped: Catalog):
    """ForgeLoop's own use case is coding agents; a catalog without code specialists would make the
    product's headline query worse than useless."""
    coders = [e for e in shipped if "coder" in e.tags]
    assert len(coders) >= 3, "need several code-specialised rows"
    families = {e.family for e in coders}
    assert len(families) >= 3, f"code specialists come from too few families: {families}"
    # ... and a specialist has to actually be scored as one, or carrying it changes nothing.
    for e in coders:
        assert e.capability["coding"] > e.capability["writing"], e.id


def test_dense_rows_have_active_equal_total(shipped: Catalog):
    for e in shipped:
        if e.kind == "dense":
            assert e.params_active == e.params_total, e.id


def test_context_and_licence_look_like_facts(shipped: Catalog):
    for e in shipped:
        assert e.context_native >= 4096, e.id
        assert e.license, e.id
        assert len(e.released) >= 7 and e.released[4] == "-", e.id


# =============================================================================================
# Validation: a malformed row is rejected with a message naming the field
# =============================================================================================
@pytest.mark.parametrize("mutation, needle", [
    ({"capability": {**{a: 0.5 for a in CAPABILITY_AXES}, "coding": 1.4}}, "capability.coding"),
    ({"capability": {**{a: 0.5 for a in CAPABILITY_AXES}, "vibes": 0.5}}, "capability"),
    ({"kind": "sparse"}, "kind"),
    ({"confidence": 1.5}, "confidence"),
    ({"released": "March 2025"}, "released"),
    ({"id": "Test Model"}, "id"),
    ({"gguf_repos": []}, "gguf_repos"),
    ({"evidence": "guess"}, "evidence"),
    ({"params_active": 9_000_000_000}, "params_active"),
    ({"params_total": -1}, "params_total"),
    ({"context_native": "32k"}, "context_native"),
])
def test_malformed_row_is_rejected_naming_the_field(tmp_path: Path, mutation, needle):
    bad = _row(**mutation)
    path = tmp_path / "models.json"
    path.write_text(json.dumps({"models": [bad]}), encoding="utf-8")
    with pytest.raises(CatalogError) as exc:
        fc.load(path, include_user=False)
    message = str(exc.value)
    assert needle in message, message
    assert bad["id"] in message or "id" in message, message


def test_missing_required_field_is_named(tmp_path: Path):
    bad = _row()
    del bad["evidence"]
    path = tmp_path / "models.json"
    path.write_text(json.dumps([bad]), encoding="utf-8")
    with pytest.raises(CatalogError) as exc:
        fc.load(path, include_user=False)
    assert "evidence" in str(exc.value)
    assert "test-model-7b" in str(exc.value)


def test_unknown_field_is_rejected(tmp_path: Path):
    path = tmp_path / "models.json"
    path.write_text(json.dumps([_row(capabilty={})]), encoding="utf-8")
    with pytest.raises(CatalogError) as exc:
        fc.load(path, include_user=False)
    assert "capabilty" in str(exc.value)


def test_duplicate_ids_in_one_file_are_rejected(tmp_path: Path):
    path = tmp_path / "models.json"
    path.write_text(json.dumps([_row(), _row()]), encoding="utf-8")
    with pytest.raises(CatalogError) as exc:
        fc.load(path, include_user=False)
    assert "duplicate id" in str(exc.value)


def test_catalog_error_is_a_fleet_error(tmp_path: Path):
    """One ``except FleetError`` has to catch the whole provisioning path."""
    with pytest.raises(FleetError):
        fc.load(tmp_path / "does-not-exist.json", include_user=False)


def test_invalid_json_and_missing_file_are_catalog_errors(tmp_path: Path):
    path = tmp_path / "models.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(CatalogError) as exc:
        fc.load(path, include_user=False)
    assert "not valid JSON" in str(exc.value)


# =============================================================================================
# Queries
# =============================================================================================
def test_get_find_and_unknown_id(shipped: Catalog):
    entry = shipped.get("qwen3-8b")
    assert entry.display_name == "Qwen3-8B"
    assert shipped.get("QWEN3-8B") is entry, "id lookup is case-insensitive"
    assert shipped.find("nope-9000") is None
    with pytest.raises(CatalogError) as exc:
        shipped.get("qwen3-8")
    assert "did you mean" in str(exc.value)


def test_by_family_groups_every_entry(shipped: Catalog):
    grouped = shipped.by_family()
    assert sum(len(v) for v in grouped.values()) == len(shipped)
    assert all(e.family == family for family, members in grouped.items() for e in members)
    assert len(grouped) >= 8


def test_search_is_and_not_or(shipped: Catalog):
    coder = shipped.search("coder")
    assert coder and all("coder" in e.haystack() for e in coder)
    both = shipped.search("qwen coder 32b")
    assert both and all("qwen" in e.haystack() and "coder" in e.haystack() for e in both)
    assert len(both) < len(coder)
    assert shipped.search("") == shipped.all()
    assert shipped.search("definitely-not-a-model") == []


def test_search_ranks_an_exact_id_first(shipped: Catalog):
    hits = shipped.search("qwen3-8b")
    assert hits[0].id == "qwen3-8b"


def test_fits_screens_by_machine(shipped: Catalog):
    tiny = shipped.fits(_hw(8 * GIB), "Q4_K_M")
    big = shipped.fits(_hw(256 * GIB), "Q4_K_M")
    assert tiny, "an 8 GB machine must still have candidates"
    assert len(tiny) < len(big) <= len(shipped)
    assert all(e.params_billions < 20 for e in tiny), "a 20B+ model cannot fit in 8 GB at Q4"
    assert any(e.params_billions >= 65 for e in big)
    assert shipped.fits(_hw(0), "Q4_K_M") == [], "an undetected machine screens to nothing"


def test_fits_is_monotone_in_quantization(shipped: Catalog):
    """A harsher quant can only ever admit more models, never fewer."""
    q6 = {e.id for e in shipped.fits(_hw(16 * GIB), "Q6_K")}
    q4 = {e.id for e in shipped.fits(_hw(16 * GIB), "Q4_K_M")}
    q2 = {e.id for e in shipped.fits(_hw(16 * GIB), "Q2_K")}
    assert q6 <= q4 <= q2


# =============================================================================================
# Merge and the user overlay
# =============================================================================================
def test_merge_replaces_in_place_and_appends(shipped: Catalog):
    before = shipped.ids()
    override = _row(id="qwen3-8b", display_name="My Tuned Qwen3-8B", confidence=0.9)
    addition = _row(id="acme-13b", display_name="ACME 13B")
    merged = shipped.merge([override, addition], source="user")

    assert len(merged) == len(shipped) + 1
    assert merged.get("qwen3-8b").display_name == "My Tuned Qwen3-8B"
    assert merged.ids()[:len(before)] == before, "a replacement must not reshuffle the listing"
    assert merged.ids()[-1] == "acme-13b"
    assert merged.get("acme-13b").source == "user"
    # The receiver is a value and must be untouched.
    assert shipped.get("qwen3-8b").display_name == "Qwen3-8B"
    assert len(shipped) == len(before)


def test_merge_validates_dict_rows(shipped: Catalog):
    with pytest.raises(CatalogError) as exc:
        shipped.merge([_row(id="acme-13b", confidence=7.0)])
    assert "confidence" in str(exc.value)


def test_merge_accepts_a_catalog_and_entries(shipped: Catalog):
    other = Catalog().merge([_row(id="acme-13b")], source="inline")
    assert len(shipped.merge(other)) == len(shipped) + 1
    assert len(shipped.merge(other.all())) == len(shipped) + 1


def test_user_file_under_the_fleet_cache_root_wins(tmp_path: Path, monkeypatch):
    """The headline extension story: a user file overrides a shipped row without editing it."""
    monkeypatch.setenv("FORGELOOP_HOME", str(tmp_path))
    assert fc.fleet_home() == tmp_path / "fleet"
    assert fc.user_catalog_path() == tmp_path / "fleet" / "models.json"

    overlay = fc.user_catalog_path()
    overlay.parent.mkdir(parents=True, exist_ok=True)
    overlay.write_text(json.dumps({"models": [
        _row(id="qwen3-8b", display_name="Locally Tuned Qwen3-8B", confidence=0.99),
        _row(id="acme-13b", display_name="ACME 13B"),
    ]}), encoding="utf-8")

    plain = fc.load(include_user=False)
    merged = fc.load()
    assert merged.get("qwen3-8b").display_name == "Locally Tuned Qwen3-8B"
    assert merged.get("acme-13b").display_name == "ACME 13B"
    assert len(merged) == len(plain) + 1
    assert plain.get("qwen3-8b").display_name == "Qwen3-8B", "include_user=False stays hermetic"
    assert str(overlay) in merged.sources


def test_a_broken_user_overlay_fails_loudly(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("FORGELOOP_HOME", str(tmp_path))
    overlay = fc.user_catalog_path()
    overlay.parent.mkdir(parents=True, exist_ok=True)
    overlay.write_text(json.dumps([_row(kind="dense", params_active=1)]), encoding="utf-8")
    with pytest.raises(CatalogError) as exc:
        fc.load()
    assert "params_active" in str(exc.value)


def test_fleet_home_is_the_packages_single_cache_root(monkeypatch):
    """The user catalog overlay must resolve to the SAME directory the rest of the fleet writes to.

    That layout is platform-specific and is owned by ``forgeloop.fleet.cache.cache_root``. This test
    previously asserted ``~/.forgeloop/fleet`` unconditionally, which is only the Linux/fallback
    branch — on Windows the fleet's state lives under ``%LOCALAPPDATA%``. A second, hard-coded rule
    here would put a user's ``models.json`` somewhere the loader never looks at, and the overlay
    would appear to be silently ignored."""
    from forgeloop.fleet.cache import cache_root

    monkeypatch.delenv("FORGELOOP_HOME", raising=False)
    assert fc.fleet_home() == cache_root()
    assert fc.fleet_home().name == "fleet"


def test_fleet_home_tracks_the_platform_rule_not_a_hard_coded_tilde(monkeypatch, tmp_path):
    """Delegation is real, not a coincidence of whatever OS runs the suite: flip the platform under
    ``cache_root`` and the catalog's answer must move with it."""
    from forgeloop.fleet import cache as fcache

    monkeypatch.delenv("FORGELOOP_HOME", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "AppData" / "Local"))
    monkeypatch.setattr(fcache.platform, "system", lambda: "Windows")
    assert fc.fleet_home() == tmp_path / "AppData" / "Local" / "forgeloop" / "fleet"
    assert fc.user_catalog_path() == fc.fleet_home() / "models.json"

    monkeypatch.setattr(fcache.platform, "system", lambda: "Darwin")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("USERPROFILE", raising=False)
    assert fc.fleet_home() == tmp_path / "Library" / "Application Support" / "forgeloop" / "fleet"


# =============================================================================================
# Use cases and scoring
# =============================================================================================
def test_use_case_registry_is_well_formed():
    required = {"general", "homework", "writing", "coding", "math", "research", "vision",
                "long_documents", "roleplay", "tool_use", "agentic_coding", "low_latency"}
    assert required <= set(USE_CASES)
    for name, weights in USE_CASES.items():
        assert weights, name
        assert set(weights) <= set(CAPABILITY_AXES), f"{name} weights an unknown axis"
        assert all(w > 0 for w in weights.values()), name
        assert abs(sum(weights.values()) - 1.0) < 1e-9, f"{name} weights sum to {sum(weights.values())}"


def test_use_cases_are_actually_different():
    """A registry where two use cases resolve to the same vector is a registry with a bug."""
    vectors = {name: tuple(round(v, 6) for v in fc.resolve_use_cases(name).values())
               for name in USE_CASES}
    assert len(set(vectors.values())) == len(vectors)


def test_resolve_use_cases_accepts_every_documented_form():
    assert fc.resolve_use_cases(None) == fc.resolve_use_cases("general")
    assert fc.resolve_use_cases({}) == fc.resolve_use_cases("general")
    assert fc.resolve_use_cases("code") == fc.resolve_use_cases("coding"), "aliases resolve"
    assert fc.resolve_use_cases(["coding"]) == fc.resolve_use_cases("coding")
    blend = fc.resolve_use_cases({"coding": 3.0, "writing": 1.0})
    assert abs(sum(blend.values()) - 1.0) < 1e-9
    assert blend["coding"] > fc.resolve_use_cases("writing")["coding"]
    # A bare capability axis is the documented escape hatch.
    axis_only = fc.resolve_use_cases("reasoning")
    assert axis_only["reasoning"] == 1.0
    with pytest.raises(CatalogError) as exc:
        fc.resolve_use_cases("vibes")
    assert "unknown use case" in str(exc.value)


def test_capability_score_is_bounded_and_deterministic(shipped: Catalog):
    for e in shipped:
        for use_case in USE_CASES:
            score = fc.capability_score(e, use_case)
            assert 0.0 <= score <= 1.0, (e.id, use_case)
            assert score == fc.capability_score(e, use_case)


def test_use_case_weighting_changes_the_ranking(shipped: Catalog):
    """The registry has to actually do something: the best model for code is not the best model for
    prose, and the ordering flips both ways."""
    best_coding = max(shipped, key=lambda e: (fc.capability_score(e, "coding"), e.id))
    best_writing = max(shipped, key=lambda e: (fc.capability_score(e, "writing"), e.id))
    assert best_coding.id != best_writing.id
    assert best_coding.capability["coding"] > best_writing.capability["coding"]
    assert best_writing.capability["writing"] > best_coding.capability["writing"]


def test_a_specialist_beats_a_generalist_on_its_own_axis(shipped: Catalog):
    coder = shipped.get("qwen2.5-coder-7b-instruct")
    generalist = shipped.get("llama-3.1-8b-instruct")
    assert fc.capability_score(coder, "coding") > fc.capability_score(generalist, "coding")
    assert fc.capability_score(generalist, "writing") > fc.capability_score(coder, "writing")


def test_vision_use_case_excludes_text_only_models(shipped: Catalog):
    ranked = sorted(shipped, key=lambda e: -fc.capability_score(e, "vision"))
    assert ranked[0].capability["vision"] > 0.0
    text_only = [e for e in shipped if e.capability["vision"] == 0.0][0]
    assert fc.capability_score(text_only, "vision") < fc.capability_score(ranked[0], "vision") / 2


def test_confidence_breaks_ties_without_overruling_capability():
    """The documented contract for the confidence discount: it settles a tie and cannot do more."""
    caps = {axis: 0.60 for axis in CAPABILITY_AXES}
    sure = CatalogEntry(id="sure", display_name="Sure", hf_repo="a/b", gguf_repos=("a/b-GGUF",),
                        params_total=7_000_000_000, params_active=7_000_000_000, kind="dense",
                        context_native=8192, license="apache-2.0", released="2025-01",
                        family="t", capability=caps, evidence="prior " * 10, confidence=1.0)
    unsure = fc.CatalogEntry(**{**sure.__dict__, "id": "unsure", "confidence": 0.0})
    assert fc.capability_score(sure, "general") > fc.capability_score(unsure, "general")

    # ...but a genuinely better model still wins even at zero confidence.
    better = fc.CatalogEntry(**{**unsure.__dict__, "id": "better",
                                "capability": {a: 0.75 for a in CAPABILITY_AXES}})
    assert fc.capability_score(better, "general") > fc.capability_score(sure, "general")

    # ...because the discount is bounded by the documented constant.
    ratio = fc.capability_score(unsure, "general") / fc.capability_score(sure, "general")
    assert ratio == pytest.approx(1.0 - fc.CONFIDENCE_DISCOUNT, abs=1e-9)


# =============================================================================================
# Quantization ladder and size arithmetic
# =============================================================================================
def test_quant_ladder_is_ordered_and_honest():
    """Ordered by SIZE, largest first — the order the recommender walks to get bytes back.

    This used to also assert that ``quality_prior`` descends in lockstep. It does not, and demanding
    that it did is what produced the bug: Q2_K's entry carried its block-layout size of 2.63 bpw
    (which sorts last and keeps both lists monotone) instead of the ~3.35 bpw a real Q2_K file
    weighs. ``Catalog.fits`` screens with these numbers, so the tidy-looking invariant understated a
    Q2_K download by 27% and let the recommender offer a model that cannot load. The truth is that
    Q2_K is bigger AND worse than IQ3_XXS; the ladder now says so, and
    ``recommend._ladder_ceiling`` skips such rungs rather than the table lying about their size."""
    bits = [q.bits_per_weight for q in QUANT_LADDER]
    assert bits == sorted(bits, reverse=True), "ladder must run largest-first"
    assert len(set(bits)) == len(bits), "two rungs of the same size make the walk ambiguous"
    assert all(0.0 < q.quality_prior <= 1.0 for q in QUANT_LADDER)
    assert not any(q.measured for q in QUANT_LADDER), "no quality prior here is a measurement"
    assert all(q.notes for q in QUANT_LADDER)


def test_quant_ladder_sizes_come_from_the_quant_registry():
    """Bits-per-weight has exactly one owner. A second copy is how Q2_K drifted to 2.63."""
    from forgeloop.fleet import quant as fq

    for entry in QUANT_LADDER:
        assert entry.bits_per_weight == fq.get(entry.name).bits_per_weight, entry.name
        assert entry.family == fq.get(entry.name).family, entry.name
    assert fc.quant_by_name("Q2_K").bits_per_weight == pytest.approx(3.35), (
        "a real Q2_K file is a ~3.35 bpw mix, not the 2.5625 bpw its blocks suggest"
    )
    assert (fc.quant_by_name("Q2_K").bits_per_weight
            > fc.quant_by_name("IQ3_XXS").bits_per_weight), "Q2_K is the BIGGER of the two"


def test_the_recommender_never_walks_onto_a_dominated_rung():
    """A rung that is both bigger and worse than one below it can never be the right answer.

    The ladder keeps Q2_K so a user who already has such a file can name it; the walk must not
    offer it, because IQ3_XXS is smaller AND has the higher prior, so it fits wherever Q2_K does."""
    from forgeloop.fleet.recommend import _ladder_ceiling
    from forgeloop.fleet.types import Profile

    for profile in Profile:
        rungs = _ladder_ceiling(profile)
        bits = [q.bits_per_weight for q in rungs]
        priors = [q.quality_prior for q in rungs]
        assert bits == sorted(bits, reverse=True), profile
        assert priors == sorted(priors, reverse=True), (
            f"{profile}: walking down must trade quality for size, never lose both"
        )
    assert "Q2_K" not in {q.name for q in _ladder_ceiling(Profile.MAKE_IT_RUN)}
    assert "IQ3_XXS" in {q.name for q in _ladder_ceiling(Profile.MAKE_IT_RUN)}


def test_quant_by_name_is_strict():
    assert fc.quant_by_name("q4_k_m").name == "Q4_K_M"
    with pytest.raises(CatalogError) as exc:
        fc.quant_by_name("Q4_0_XL")
    assert "unknown quantization" in str(exc.value)


def test_weights_bytes_tracks_bits_per_weight(shipped: Catalog):
    entry = shipped.get("qwen2.5-coder-32b-instruct")
    q4 = entry.weights_bytes("Q4_K_M")
    q8 = entry.weights_bytes("Q8_0")
    assert q8 > q4 > 0
    # Within the overhead prior, doubling the bits doubles the bytes.
    assert 1.7 < q8 / q4 < 1.85
    nominal = entry.params_total * 4.83 / 8
    assert nominal <= q4 <= nominal * 1.10, "overhead is a small surcharge, not a fudge factor"


def test_gguf_overhead_is_larger_for_small_models():
    assert fc.gguf_overhead_factor(500_000_000) > fc.gguf_overhead_factor(70_000_000_000)


# =============================================================================================
# Memory budget policy
# =============================================================================================
def test_budget_reserves_headroom_but_not_a_fixed_percentage():
    small = fc.usable_memory_bytes(_hw(8 * GIB))
    large = fc.usable_memory_bytes(_hw(256 * GIB))
    assert 0 < small.ram_bytes < 8 * GIB
    assert large.ram_bytes > 250 * GIB * 0.75, "a flat reserve must not strand tens of GB"
    assert large.ram_bytes < 256 * GIB


def test_unified_memory_is_never_double_counted():
    """The worst arithmetic mistake this function could make: summing a unified GPU's 'VRAM' with
    the system RAM it is carved out of, which turns 'will not fit' into 'will fit'."""
    unified = fc.usable_memory_bytes(_hw(36 * GIB, 36 * GIB, unified=True))
    assert unified.unified is True
    assert unified.vram_bytes == 0
    assert unified.total_bytes < 36 * GIB

    discrete = fc.usable_memory_bytes(_hw(36 * GIB, 24 * GIB))
    assert discrete.unified is False
    assert discrete.vram_bytes > 0
    assert discrete.total_bytes > 36 * GIB


def test_multi_gpu_vram_sums():
    hw = _hw(64 * GIB, 24 * GIB)
    hw.gpus.append(GpuInfo(index=1, vendor="NVIDIA", name="Test GPU", backend="cuda",
                           vram_total_bytes=24 * GIB, vram_available_bytes=23 * GIB,
                           bandwidth_gbps=900.0))
    assert fc.usable_memory_bytes(hw).vram_bytes > 40 * GIB


def test_undetected_machine_budgets_nothing_rather_than_guessing():
    assert fc.usable_memory_bytes(HardwareProfile()).total_bytes == 0


def test_entry_round_trips_through_its_own_schema(shipped: Catalog):
    """``to_dict`` output must be reloadable, or a user cannot copy a shipped row into an overlay."""
    payload = [copy.deepcopy(e.to_dict()) for e in shipped.all()[:5]]
    reloaded = Catalog().merge(payload, source="round-trip")
    assert [e.id for e in reloaded] == [e["id"] for e in payload]
    assert reloaded.all()[0].capability == shipped.all()[0].capability
