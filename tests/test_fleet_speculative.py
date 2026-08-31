"""Batch-15: automatic speculative decoding (forgeloop/fleet/speculative.py).

Speculative decoding is the largest speed win available to a big model on a weak box and the one
nobody turns on, because turning it on means answering four questions that have no local tooling:
which second model, does its tokenizer match, does it fit in the VRAM the first model did not take,
and how many tokens should it propose. This suite is about the two ways that feature can be a
disaster rather than a win.

**The first disaster is a wrong pairing.** Verification compares TOKEN IDS. A draft whose vocabulary
is not the target's does not fail loudly — it produces wrong tokens, or is rejected deep inside
llama.cpp's loader with a message nobody reads. So :func:`compatible` is tested as a GATE, in both
directions: it must accept the pairing that really is safe (``qwen3moe`` drafting with ``qwen3``,
same 151936-token vocabulary), and it must refuse everything it cannot positively verify —
mismatched vocabularies, mismatched architecture families, an unknown vocabulary, a profile whose
fields were guessed from a filename, and a tokenizer-model string that disagrees. The asymmetry is
the point: refusing a good pair costs a speedup, accepting a bad one costs a broken server.

**The second disaster is a draft that is not free.** The mechanism only pays because the target's
forward pass over ``k+1`` positions costs what a pass over one position costs — decode is bandwidth
bound. That stops being true the moment the draft is expensive: either because its weights were
pushed out of VRAM (and now every proposal is paid at host-memory bandwidth), or because it evicted
the target's weights to get in (a certain slowdown traded for an unmeasured speedup), or because it
is simply too big relative to a mixture-of-experts target whose active parameter count is small by
construction. Each of those is asserted here as a REFUSAL, because a feature that is silently a bad
idea is worse than a feature that is off.

**And the standing rule of this repository: no fabricated benchmarks.** Speculative decoding is
where the temptation is worst, because "2-3x faster" is a number everyone has heard and nobody here
has measured. So the acceptance rate is a named prior with a wide band, every prediction comes back
as a labelled RANGE, and the tests below pin all of it: no prior may claim to be measured, no
predicted range may be degenerate, every label must say the rate was assumed, and the only tok/s
figures allowed to appear anywhere in the module are the two this machine actually produced
(27 tok/s for Qwen3-4B fully on GPU, 2.08 tok/s for the 30B MoE with
``--n-cpu-moe 42 --no-mmap``).

Also pinned: the flag graveyard. This build spells the knobs ``--spec-draft-n-max`` /
``--spec-draft-n-min`` / ``--spec-draft-p-min``; the previous generation's ``--draft-max`` and
``--draft-min`` are REMOVED and exit with an error if passed. An omission cannot be tested, so the
dead spellings are enumerated and asserted absent — from the emitted flags, and from the whole argv
built through the real ``build_argv``.

Hermetic and fast: no GPU, no model file, no subprocess, no network, no clock. Every hub, catalog,
disk lookup and metadata read is injected."""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

from forgeloop.fleet import speculative as sp
from forgeloop.fleet.runtimes.llamacpp import HelpCapabilities, build_argv
from forgeloop.fleet.types import (
    CpuInfo,
    FleetError,
    GpuInfo,
    HardwareProfile,
    InferenceConfig,
    MemoryInfo,
    ModelProfile,
    StorageInfo,
)
from forgeloop.fleet.util import GIB, MIB

SPEC_SOURCE = Path(sp.__file__).read_text(encoding="utf-8")


# =============================================================================================
# Fixtures — this machine, the model on its disk, and the siblings it might draft with
# =============================================================================================
def rtx2060(vram: float = 6.0, available_vram: float = 5.0) -> HardwareProfile:
    """The development box: RTX 2060 6 GB, 31.8 GB RAM with ~16 GB available, NVMe."""
    return HardwareProfile(
        cpu=CpuInfo(vendor="GenuineIntel", physical_cores=6, logical_cores=12, flags={"avx2"}),
        memory=MemoryInfo(total_bytes=int(31.8 * GIB), available_bytes=int(16.1 * GIB),
                          kind="ddr4"),
        gpus=[GpuInfo(index=0, vendor="NVIDIA", name="NVIDIA GeForce RTX 2060", backend="cuda",
                      vram_total_bytes=int(vram * GIB),
                      vram_available_bytes=int(available_vram * GIB),
                      bandwidth_gbps=336.0)],
        storage=[StorageInfo(path="C:/", kind="nvme", free_bytes=200 * GIB, total_bytes=900 * GIB)],
        os_name="Windows",
    )


def target_30b() -> ModelProfile:
    """Qwen3-Coder-30B-A3B-Instruct Q4_K_M — the 17.28 GiB MoE actually on this disk.

    3.3B active parameters out of 30.5B total, which is the number that makes the draft-sizing
    interesting: a "small" 4B dense model is LARGER per token than this 30B model is."""
    return ModelProfile(
        repo_id="Qwen/Qwen3-Coder-30B-A3B-Instruct-GGUF",
        name="qwen3-coder-30b-a3b-instruct",
        architecture="qwen3moe", kind="moe",
        n_layers=48, n_heads=32, n_kv_heads=4, head_dim=128, n_embd=2048,
        vocab_size=151936, context_native=262144,
        params_total=30_500_000_000, params_active=3_300_000_000,
        n_expert=128, n_expert_used=8,
        quant="Q4_K_M", weights_bytes=int(17.28 * GIB), source="gguf",
    )


def sibling(
    repo_id: str,
    params: int,
    weights: int,
    *,
    vocab: int = 151936,
    architecture: str = "qwen3",
    source: str = "gguf",
    n_layers: int = 28,
    n_kv_heads: int = 8,
) -> ModelProfile:
    """A dense Qwen3-shaped sibling: the class of model a draft is supposed to be."""
    return ModelProfile(
        repo_id=repo_id, name=repo_id.rsplit("/", 1)[-1].lower(),
        architecture=architecture, kind="dense",
        n_layers=n_layers, n_heads=16, n_kv_heads=n_kv_heads, head_dim=128, n_embd=1024,
        vocab_size=vocab, context_native=32768,
        params_total=params, params_active=params,
        quant="Q4_K_M", weights_bytes=weights, source=source,
    )


def qwen3_06b() -> ModelProfile:
    """Qwen3-0.6B Q4_K_M — the sibling the brief names as the right draft for a Qwen3 MoE."""
    return sibling("Qwen/Qwen3-0.6B-GGUF", 600_000_000, 400 * MIB)


def qwen3_17b() -> ModelProfile:
    """Qwen3-1.7B Q4_K_M — the other sibling the brief names."""
    return sibling("Qwen/Qwen3-1.7B-GGUF", 1_700_000_000, 1100 * MIB)


def qwen3_4b() -> ModelProfile:
    """Qwen3-4B Q4_K_M — the 2.3 GB file that is ALREADY on this disk, and a bad draft anyway.

    Kept as a fixture precisely because it is the tempting wrong answer: it is local, it is the same
    lineage, its tokenizer matches, and it reads MORE bytes per token (2.3 GiB dense) than the 30B
    MoE target does (~1.87 GiB active). Speculation with it is arithmetically a loss."""
    return sibling("Qwen/Qwen3-4B-GGUF", 4_022_000_000, int(2.3 * GIB), n_layers=36)


def candidate(profile: ModelProfile, *, local: str = "", compatible: bool = True,
              reason: str = "verified") -> sp.DraftCandidate:
    """A :class:`DraftCandidate` wrapping a profile, as ``survey_drafts`` would have built it."""
    return sp.DraftCandidate(
        repo_id=profile.repo_id,
        local_path=local,
        params_total=profile.params_total,
        params_active=profile.params_active,
        weights_bytes=profile.weights_bytes,
        publisher=sp.publisher_of(profile.repo_id),
        family=sp.family_key(profile.repo_id),
        lineage=sp.lineage_key(profile.repo_id),
        role=sp.role_of(profile.repo_id),
        variant=sp.variant_of(profile.repo_id),
        compatible=compatible,
        reason=reason,
        profile=profile,
    )


@dataclass(frozen=True)
class FakePlacement:
    """The two numbers :func:`size_draft` reads off a real ``MoePlacement``, and nothing else.

    Structural, not a subclass: the module reads ``vram_bytes`` / ``vram_budget`` /
    ``host_weight_fraction`` by attribute precisely so this suite never has to build a real
    placement solve, and so a change in that module cannot silently change what is tested here."""

    vram_bytes: int
    vram_budget: int
    host_weight_fraction: float = 0.87


@dataclass(frozen=True)
class FakeRow:
    """A catalog row with exactly the attributes :func:`survey_drafts` reads."""

    id: str
    hf_repo: str
    gguf_repos: Tuple[str, ...]
    params_total: int
    params_active: int
    family: str


class FakeCatalog:
    """An injected catalog. ``all()`` is the only method the module uses."""

    def __init__(self, rows: List[FakeRow]) -> None:
        self.rows = rows

    def all(self) -> List[FakeRow]:
        return list(self.rows)


class FakeHub:
    """An injected hub client. Records its queries so tests can assert it was NOT called."""

    def __init__(self, hits: Optional[List[Dict[str, Any]]] = None,
                 error: Optional[Exception] = None) -> None:
        self.hits = hits or []
        self.error = error
        self.queries: List[str] = []

    def search_models(self, query: str, *, limit: int = 20, gguf: bool = True) -> List[Dict[str, Any]]:
        self.queries.append(query)
        if self.error is not None:
            raise self.error
        return list(self.hits)


def catalog_of(*profiles: ModelProfile) -> FakeCatalog:
    """Build a catalog whose rows describe these profiles, one GGUF repo each."""
    rows = []
    for p in profiles:
        base = p.repo_id.replace("-GGUF", "")
        rows.append(FakeRow(
            id=base.rsplit("/", 1)[-1].lower(), hf_repo=base, gguf_repos=(p.repo_id,),
            params_total=p.params_total, params_active=p.params_active,
            family=sp.family_key(base),
        ))
    return FakeCatalog(rows)


def resolver(*profiles: ModelProfile):
    """A :data:`ProfileLookup` that resolves exactly these profiles, by repo id. Never touches disk."""
    table = {p.repo_id: p for p in profiles}

    def lookup(repo_id: str, path: str) -> Optional[sp.ModelFacts]:
        profile = table.get(repo_id)
        return sp.ModelFacts(profile=profile) if profile is not None else None

    return lookup


def local_map(**paths: str):
    """A :data:`LocalLookup` over an explicit repo -> path map. Never touches disk.

    Keys are repo ids with ``/`` and ``-`` replaced by ``_`` so they can be keyword arguments; the
    lookup normalizes the same way, so the mapping is exact rather than fuzzy."""
    def key(repo_id: str) -> str:
        return repo_id.replace("/", "_").replace("-", "_").replace(".", "_")

    table = {k: v for k, v in paths.items()}

    def lookup(repo_id: str) -> Optional[str]:
        return table.get(key(repo_id))

    return lookup


def no_local(repo_id: str) -> Optional[str]:
    """A :data:`LocalLookup` that finds nothing. The state of a fresh machine."""
    return None


# =============================================================================================
# 1. Compatibility — the gate that decides whether the server produces tokens or garbage
# =============================================================================================
def test_matching_vocabulary_and_family_is_compatible():
    """The pairing the whole feature exists for: a MoE target and its dense sibling.

    ``qwen3moe`` and ``qwen3`` are different architecture STRINGS and the same model family; they
    ship the same 151936-token vocabulary. Requiring the strings to match would refuse the single
    most useful pairing there is, so the family is what is compared."""
    ok, reason = sp.compatible(target_30b(), qwen3_06b())
    assert ok is True, reason
    assert "151936" in reason
    assert "qwen3" in reason


def test_mismatched_vocabulary_is_refused_and_the_reason_names_both_sizes():
    """The hard requirement. Different vocabularies mean token id 4711 is two different tokens."""
    ok, reason = sp.compatible(
        target_30b(),
        sibling("Qwen/Qwen2.5-0.5B-Instruct-GGUF", 494_000_000, 350 * MIB,
                vocab=152064, architecture="qwen2"),
    )
    assert ok is False
    assert "151936" in reason and "152064" in reason
    assert "tokenizer" in reason.lower()


def test_mismatched_architecture_family_is_refused_even_when_the_vocabularies_agree():
    """Equal vocabulary SIZES are not equal tokenizers, and two families can collide by accident.

    This is the case that would otherwise slip through: the numbers match, so a size-only check says
    yes, and the pair loads and produces nonsense."""
    ok, reason = sp.compatible(
        target_30b(),
        sibling("meta-llama/Llama-3.2-1B-Instruct-GGUF", 1_200_000_000, 800 * MIB,
                vocab=151936, architecture="llama"),
    )
    assert ok is False
    assert "architecture" in reason.lower()
    assert "llama" in reason and "qwen3" in reason


def test_the_moe_suffix_is_the_only_thing_collapsed_not_the_generation():
    """``qwen3moe`` -> ``qwen3``, but ``qwen2`` never becomes ``qwen3``."""
    assert sp.architecture_family("qwen3moe") == "qwen3"
    assert sp.architecture_family("qwen3") == "qwen3"
    assert sp.architecture_family("Qwen3MoE") == "qwen3"
    assert sp.architecture_family("qwen2") != sp.architecture_family("qwen3")
    assert sp.architecture_family("llama") == "llama"


def test_an_unknown_vocabulary_is_refused_rather_than_assumed_to_match():
    """A 0 in ``vocab_size`` means "we do not know", and unknown is not permission."""
    unknown = replace(qwen3_06b(), vocab_size=0)
    ok, reason = sp.compatible(target_30b(), unknown)
    assert ok is False
    assert "unknown" in reason.lower()


def test_a_guessed_profile_can_never_verify_a_pairing():
    """``source="heuristic"`` means the fields were inferred from a filename. Not evidence.

    The dangerous version of this bug is subtle: a name-derived profile can carry a plausible
    vocabulary size copied from a sibling, and comparing two guesses produces a confident answer
    built out of nothing."""
    guessed = replace(qwen3_06b(), source="heuristic")
    ok, reason = sp.compatible(target_30b(), guessed)
    assert ok is False
    assert "heuristic" in reason or "guess" in reason

    ok_target, reason_target = sp.compatible(replace(target_30b(), source="heuristic"), qwen3_06b())
    assert ok_target is False
    assert "heuristic" in reason_target or "guess" in reason_target


def test_a_disagreeing_tokenizer_model_string_is_refused():
    """When the caller HAS read ``tokenizer.ggml.model`` from both files, it is decisive."""
    ok, reason = sp.compatible(
        target_30b(), qwen3_06b(), target_tokenizer="gpt2", draft_tokenizer="llama",
    )
    assert ok is False
    assert "tokenizer model" in reason.lower()

    ok_same, _ = sp.compatible(
        target_30b(), qwen3_06b(), target_tokenizer="gpt2", draft_tokenizer="gpt2",
    )
    assert ok_same is True


def test_compatible_is_true_only_when_every_piece_of_evidence_is_present():
    """A property over the whole fixture set: True implies verified vocab, family and provenance.

    Written as an exhaustive sweep rather than as more one-off cases so that a future relaxation of
    the gate has to break this test rather than slip past a list of examples."""
    target = target_30b()
    candidates = [
        qwen3_06b(),
        qwen3_17b(),
        qwen3_4b(),
        replace(qwen3_06b(), vocab_size=152064),
        replace(qwen3_06b(), vocab_size=0),
        replace(qwen3_06b(), architecture="llama"),
        replace(qwen3_06b(), architecture=""),
        replace(qwen3_06b(), source="heuristic"),
        replace(qwen3_06b(), source="config.json"),
    ]
    for draft in candidates:
        ok, reason = sp.compatible(target, draft)
        assert isinstance(reason, str) and reason
        if ok:
            assert draft.vocab_size == target.vocab_size > 0
            assert sp.architecture_family(draft.architecture) == \
                sp.architecture_family(target.architecture)
            assert draft.source != "heuristic"


def test_compatible_refuses_things_that_are_not_profiles():
    """A bare name is not a model. No duck typing on the one gate that prevents a broken server."""
    ok, reason = sp.compatible(target_30b(), "Qwen/Qwen3-0.6B")  # type: ignore[arg-type]
    assert ok is False
    assert "ModelProfile" in reason


# =============================================================================================
# 2. Name parsing — the search heuristics, stated so they can be argued with
# =============================================================================================
@pytest.mark.parametrize(
    "text,family,lineage",
    [
        ("Qwen/Qwen3-Coder-30B-A3B-Instruct", "qwen3-coder", "qwen3"),
        ("Qwen/Qwen3-4B", "qwen3", "qwen3"),
        ("Qwen/Qwen3-0.6B-GGUF", "qwen3", "qwen3"),
        ("bartowski/Qwen2.5-Coder-1.5B-Instruct-GGUF", "qwen2.5-coder", "qwen2.5"),
        ("meta-llama/Llama-3.1-8B-Instruct", "llama-3.1", "llama-3.1"),
    ],
)
def test_family_and_lineage_extraction(text: str, family: str, lineage: str):
    """The version stays attached to the brand: ``qwen2.5`` must never collapse into ``qwen3``.

    Splitting on ``.`` would do exactly that, which is why :func:`name_tokens` does not."""
    assert sp.family_key(text) == family
    assert sp.lineage_key(text) == lineage


def test_packaging_and_quant_noise_does_not_change_a_model_s_identity():
    """``Qwen3-4B``, ``Qwen3-4B-GGUF`` and a Q4_K_M filename are the same model."""
    assert sp.family_key("Qwen/Qwen3-4B") == sp.family_key("bartowski/Qwen3-4B-GGUF")
    assert sp.lineage_key("unsloth/Qwen3-4B-GGUF") == "qwen3"


def test_the_publisher_is_read_separately_and_only_as_a_weak_signal():
    """A GGUF republisher is not the model's author, which is why it ranks last."""
    assert sp.publisher_of("bartowski/Qwen3-4B-GGUF") == "bartowski"
    assert sp.publisher_of("Qwen/Qwen3-4B") == "qwen"
    assert sp.publisher_of("Qwen3-4B") == ""


# =============================================================================================
# 3. find_draft — the feature: the right sibling, preferring one already on this disk
# =============================================================================================
def test_finds_the_smallest_compatible_sibling():
    """Qwen3-Coder-30B-A3B-Instruct -> Qwen3-0.6B, ahead of Qwen3-1.7B. Smaller draft, cheaper."""
    target = target_30b()
    found = sp.find_draft(
        target,
        catalog=catalog_of(qwen3_06b(), qwen3_17b()),
        local=no_local,
        profile_for=resolver(qwen3_06b(), qwen3_17b()),
    )
    assert [c.repo_id for c in found] == ["Qwen/Qwen3-0.6B-GGUF", "Qwen/Qwen3-1.7B-GGUF"]
    assert all(c.compatible for c in found)


def test_a_model_already_on_this_disk_outranks_a_smaller_one_that_is_not():
    """A draft you must download first is a worse deal than a larger one you already have.

    The download is minutes of wall clock paid before any benefit; the size difference is a few
    percent of a speedup that is itself an estimate. That is why already-local sits ABOVE size in
    :meth:`DraftCandidate.sort_key`."""
    found = sp.find_draft(
        target_30b(),
        catalog=catalog_of(qwen3_06b(), qwen3_17b()),
        local=local_map(Qwen_Qwen3_1_7B_GGUF="C:/models/qwen3-1.7b-q4.gguf"),
        profile_for=resolver(qwen3_06b(), qwen3_17b()),
    )
    assert found[0].repo_id == "Qwen/Qwen3-1.7B-GGUF"
    assert found[0].is_local is True
    assert found[0].params_total > found[1].params_total, "the local one really is the larger one"


def test_returns_empty_rather_than_a_bad_pick_when_nothing_is_compatible():
    """Every sibling has the wrong vocabulary. The answer is "none", not "the least wrong one"."""
    wrong = sibling("Qwen/Qwen2.5-0.5B-Instruct-GGUF", 494_000_000, 350 * MIB,
                    vocab=152064, architecture="qwen2")
    found = sp.find_draft(
        target_30b(),
        catalog=FakeCatalog([FakeRow(
            id="qwen2.5-0.5b-instruct", hf_repo="Qwen/Qwen2.5-0.5B-Instruct",
            gguf_repos=(wrong.repo_id,), params_total=494_000_000, params_active=494_000_000,
            family="qwen3",  # a mislabelled row: the catalog says sibling, the file says otherwise
        )]),
        local=no_local,
        profile_for=resolver(wrong),
    )
    assert found == []


def test_an_unverifiable_candidate_is_dropped_but_the_survey_explains_why():
    """No resolver means no tokenizer evidence, which means no draft — and a printable reason.

    "ForgeLoop found no draft model" is a useless thing to show a user when the truth is "it found
    one and could not verify it without downloading it first", so the refusals are kept."""
    target = target_30b()
    cat = catalog_of(qwen3_06b())
    assert sp.find_draft(target, catalog=cat, local=no_local,
                         profile_for=lambda repo, path: None) == []

    surveyed = sp.survey_drafts(target, catalog=cat, local=no_local,
                                profile_for=lambda repo, path: None)
    assert surveyed, "the candidate must still be reported, with its verdict"
    assert all(not c.compatible for c in surveyed)
    assert "verif" in surveyed[0].reason.lower()


def test_a_draft_bigger_than_the_target_s_active_parameters_is_refused_with_its_reason():
    """Qwen3-4B is local, same lineage, matching tokenizer — and reads MORE bytes per token.

    The 30B MoE routes 3.3B active parameters per token. A 4B dense "small" model is larger than
    that. This is the trap the mixture-of-experts architecture sets for draft selection, and the
    pre-filter names it explicitly rather than silently dropping the row."""
    surveyed = sp.survey_drafts(
        target_30b(),
        catalog=catalog_of(qwen3_4b()),
        local=local_map(Qwen_Qwen3_4B_GGUF="C:/models/qwen3-4b-q4.gguf"),
        profile_for=resolver(qwen3_4b()),
    )
    assert surveyed and not any(c.compatible for c in surveyed)
    assert "too large" in surveyed[0].reason
    assert "active" in surveyed[0].reason
    assert sp.find_draft(
        target_30b(), catalog=catalog_of(qwen3_4b()),
        local=local_map(Qwen_Qwen3_4B_GGUF="C:/models/qwen3-4b-q4.gguf"),
        profile_for=resolver(qwen3_4b()),
    ) == []


def test_the_target_is_never_offered_as_its_own_draft():
    """A model drafting for itself has a cost ratio of 1.0 and is a pure loss. Republishes too."""
    target = target_30b()
    cat = FakeCatalog([FakeRow(
        id="qwen3-coder-30b-a3b-instruct", hf_repo="Qwen/Qwen3-Coder-30B-A3B-Instruct",
        gguf_repos=("Qwen/Qwen3-Coder-30B-A3B-Instruct-GGUF",
                    "bartowski/Qwen3-Coder-30B-A3B-Instruct-GGUF"),
        params_total=30_500_000_000, params_active=3_300_000_000, family="qwen3-coder",
    )])
    surveyed = sp.survey_drafts(target, catalog=cat, local=no_local,
                                profile_for=resolver(target))
    assert [c.repo_id for c in surveyed] == []


def test_local_only_never_proposes_something_that_would_have_to_be_downloaded():
    """``local_only=True`` is a promise: nothing in the result requires a download."""
    found = sp.find_draft(
        target_30b(),
        catalog=catalog_of(qwen3_06b(), qwen3_17b()),
        local_only=True,
        local=local_map(Qwen_Qwen3_1_7B_GGUF="C:/models/qwen3-1.7b-q4.gguf"),
        profile_for=resolver(qwen3_06b(), qwen3_17b()),
    )
    assert [c.repo_id for c in found] == ["Qwen/Qwen3-1.7B-GGUF"]
    assert all(c.is_local for c in found)


def test_local_only_does_not_touch_the_hub_at_all():
    """Not "ignores the results" — does not make the call. An offline plan must not wait on DNS."""
    hub = FakeHub(error=AssertionError("the hub must not be consulted when local_only=True"))
    found = sp.find_draft(
        target_30b(), hub=hub, catalog=catalog_of(qwen3_06b()), local_only=True,
        local=local_map(Qwen_Qwen3_0_6B_GGUF="C:/models/q.gguf"),
        profile_for=resolver(qwen3_06b()),
    )
    assert hub.queries == []
    assert [c.repo_id for c in found] == ["Qwen/Qwen3-0.6B-GGUF"]


def test_a_failing_hub_degrades_to_no_hub_candidates_rather_than_a_failed_plan():
    """Offline, rate-limited or behind a proxy are normal states for a local-first tool."""
    hub = FakeHub(error=OSError("getaddrinfo failed"))
    found = sp.find_draft(
        target_30b(), hub=hub, catalog=catalog_of(qwen3_06b()),
        local=no_local, profile_for=resolver(qwen3_06b()),
    )
    assert [c.repo_id for c in found] == ["Qwen/Qwen3-0.6B-GGUF"]
    assert hub.queries, "the hub was consulted; it just failed"


def test_hub_hits_from_another_lineage_are_ignored():
    """A search for ``qwen3`` returns plenty that is not Qwen3. The lineage filter is not optional."""
    hub = FakeHub(hits=[{"id": "unsloth/Qwen3-0.6B-GGUF"}, {"id": "bartowski/Llama-3.2-1B-GGUF"}])
    surveyed = sp.survey_drafts(
        target_30b(), hub=hub, catalog=None, local=no_local,
        profile_for=resolver(sibling("unsloth/Qwen3-0.6B-GGUF", 600_000_000, 400 * MIB)),
    )
    assert [c.repo_id for c in surveyed] == ["unsloth/Qwen3-0.6B-GGUF"]


def test_ranking_is_total_and_deterministic():
    """Same inputs, same order, every run — the ranking feeds output a user reads and diffs."""
    kwargs = dict(
        catalog=catalog_of(qwen3_06b(), qwen3_17b()),
        local=no_local,
        profile_for=resolver(qwen3_06b(), qwen3_17b()),
    )
    first = [c.repo_id for c in sp.find_draft(target_30b(), **kwargs)]
    for _ in range(3):
        assert [c.repo_id for c in sp.find_draft(target_30b(), **kwargs)] == first
    keys = [c.sort_key() for c in sp.find_draft(target_30b(), **kwargs)]
    assert keys == sorted(keys)


def test_between_two_siblings_of_the_same_size_the_instruct_one_wins():
    """"The smallest sibling" is not quite the rule; it is the smallest sibling of the same ROLE.

    A base model and an instruct model share a tokenizer but not an output style, so the instruct
    one drafts better for an instruct target. The tiebreak sits BELOW size, because size moves the
    cost (arithmetic) while role moves the acceptance rate (a prior), and arithmetic outranks a
    prior."""
    base = sibling("Qwen/Qwen3-0.6B-GGUF", 600_000_000, 400 * MIB)
    tuned = sibling("Qwen/Qwen3-0.6B-Instruct-GGUF", 600_000_000, 400 * MIB)
    cat = FakeCatalog([FakeRow(
        id="qwen3-0.6b", hf_repo="Qwen/Qwen3-0.6B",
        gguf_repos=(base.repo_id, tuned.repo_id),
        params_total=600_000_000, params_active=600_000_000, family="qwen3",
    )])
    found = sp.find_draft(target_30b(), catalog=cat, local=no_local,
                          profile_for=resolver(base, tuned))
    assert found[0].repo_id == "Qwen/Qwen3-0.6B-Instruct-GGUF"
    assert found[0].role == sp.role_of(target_30b().repo_id) == "instruct"

    smaller_base = sibling("Qwen/Qwen3-0.4B-GGUF", 400_000_000, 300 * MIB)
    cat_sizes = FakeCatalog([FakeRow(
        id="qwen3-small", hf_repo="Qwen/Qwen3-0.6B",
        gguf_repos=(tuned.repo_id, smaller_base.repo_id),
        params_total=600_000_000, params_active=600_000_000, family="qwen3",
    )])
    by_size = sp.find_draft(target_30b(), catalog=cat_sizes, local=no_local,
                            profile_for=resolver(tuned, smaller_base))
    assert by_size[0].repo_id == "Qwen/Qwen3-0.4B-GGUF", "size still outranks role"


def test_the_same_publisher_as_the_target_breaks_a_tie_and_nothing_more():
    """Publisher is the LAST key: it must not outrank locality or size.

    Two identically-sized siblings, one from the target's own publisher — the tie breaks toward it.
    Then the same pair with the third-party one already downloaded: locality wins, because a
    download is a real cost and a publisher name is not."""
    same_size_official = sibling("Qwen/Qwen3-0.6B-GGUF", 600_000_000, 400 * MIB)
    same_size_third_party = sibling("bartowski/Qwen3-0.6B-GGUF", 600_000_000, 400 * MIB)
    cat = FakeCatalog([FakeRow(
        id="qwen3-0.6b", hf_repo="Qwen/Qwen3-0.6B",
        gguf_repos=(same_size_third_party.repo_id, same_size_official.repo_id),
        params_total=600_000_000, params_active=600_000_000, family="qwen3",
    )])
    both = resolver(same_size_official, same_size_third_party)

    found = sp.find_draft(target_30b(), catalog=cat, local=no_local, profile_for=both)
    assert found[0].repo_id == "Qwen/Qwen3-0.6B-GGUF"

    found_local = sp.find_draft(
        target_30b(), catalog=cat,
        local=local_map(bartowski_Qwen3_0_6B_GGUF="C:/models/b.gguf"), profile_for=both,
    )
    assert found_local[0].repo_id == "bartowski/Qwen3-0.6B-GGUF"


def test_a_malformed_catalog_row_is_skipped_not_fatal():
    """Planning must survive a bad overlay row; the good rows still produce a draft."""
    class Broken:
        @property
        def family(self):
            raise RuntimeError("boom")

    cat = FakeCatalog([Broken()] + catalog_of(qwen3_06b()).rows)  # type: ignore[list-item]
    found = sp.find_draft(target_30b(), catalog=cat, local=no_local,
                          profile_for=resolver(qwen3_06b()))
    assert [c.repo_id for c in found] == ["Qwen/Qwen3-0.6B-GGUF"]


def test_the_default_lookups_are_safe_to_call_and_never_network():
    """The production defaults exist and short-circuit on empty input without touching anything."""
    assert sp.default_local_lookup("") is None
    assert sp.default_profile_lookup("Qwen/Qwen3-0.6B-GGUF", "") is None
    assert sp.ModelFacts.from_gguf_path("C:/definitely/not/a/real/model.gguf") is None


# =============================================================================================
# 4. size_draft — the draft is a guest in the target's VRAM, never a squatter
# =============================================================================================
def test_the_draft_goes_on_the_device_when_the_target_left_room():
    """1.5 GiB of headroom, a 400 MiB draft plus its own KV cache: it fits, so it goes on."""
    spec = sp.size_draft(
        target_30b(), candidate(qwen3_06b(), local="C:/models/q.gguf"),
        rtx2060(), FakePlacement(vram_bytes=int(3.5 * GIB), vram_budget=5 * GIB),
        context=4096,
    )
    assert spec.enabled is True
    assert spec.draft_on_gpu is True
    assert spec.fits_beside_target is True
    assert spec.draft_gpu_layers == qwen3_06b().n_layers
    assert spec.draft_vram_bytes == spec.draft_weight_bytes + spec.draft_kv_bytes
    assert any("does not emit a draft-specific offload flag" in n for n in spec.notes), (
        "the sizing budgets room for the draft; it cannot command llama.cpp to put it there, and "
        "the notes must say which of those two things happened"
    )


def test_the_draft_never_evicts_target_weights_from_vram():
    """**The invariant this function exists to hold.** No headroom means host RAM, not eviction.

    Making room by pushing target layers off the device trades a CERTAIN slowdown (the target now
    streams weights it used to hold, on every token) for a speculative gain that depends on an
    acceptance rate nobody has measured. ForgeLoop does not make that trade on a user's behalf, so
    the sizing must place the draft in host RAM and say so."""
    tight = FakePlacement(vram_bytes=int(4.9 * GIB), vram_budget=5 * GIB)
    spec = sp.size_draft(target_30b(), candidate(qwen3_06b(), local="C:/models/q.gguf"),
                         rtx2060(), tight, context=4096)
    assert spec.fits_beside_target is False
    assert spec.draft_on_gpu is False
    assert spec.draft_gpu_layers == 0
    assert spec.draft_vram_bytes == 0
    assert spec.target_vram_bytes == tight.vram_bytes, "the target's VRAM figure is never reduced"
    assert "evict" in " ".join(spec.notes)


@pytest.mark.parametrize("headroom_gib", [0.0, 0.25, 0.5, 1.0, 2.0, 4.0])
def test_the_draft_footprint_never_exceeds_the_headroom_at_any_size(headroom_gib: float):
    """Swept rather than spot-checked: at no headroom does the on-device draft overrun the budget."""
    budget = 5 * GIB
    placement = FakePlacement(vram_bytes=int(budget - headroom_gib * GIB), vram_budget=budget)
    spec = sp.size_draft(target_30b(), candidate(qwen3_06b(), local="C:/models/q.gguf"),
                         rtx2060(), placement, context=4096)
    if spec.draft_on_gpu:
        assert spec.draft_vram_bytes + sp.DRAFT_VRAM_MARGIN_BYTES <= spec.vram_headroom_bytes
        assert spec.target_vram_bytes + spec.draft_vram_bytes <= spec.vram_budget
    else:
        assert spec.draft_vram_bytes == 0


def test_the_draft_s_own_kv_cache_is_counted_against_the_headroom():
    """The term everyone forgets: llama.cpp allocates a SECOND KV cache, for the draft model.

    Sized at a long context it is not a rounding error on a 6 GB card. The proof is a headroom that
    accommodates the draft's weights comfortably and is defeated by its cache."""
    draft = candidate(qwen3_06b(), local="C:/models/q.gguf")
    short = sp.size_draft(target_30b(), draft, rtx2060(),
                          FakePlacement(vram_bytes=0, vram_budget=5 * GIB), context=2048)
    long = sp.size_draft(target_30b(), draft, rtx2060(),
                         FakePlacement(vram_bytes=0, vram_budget=5 * GIB), context=65536)
    assert long.draft_kv_bytes > short.draft_kv_bytes > 0

    headroom = draft.weights_bytes + sp.DRAFT_VRAM_MARGIN_BYTES + short.draft_kv_bytes // 2
    squeezed = sp.size_draft(
        target_30b(), draft, rtx2060(),
        FakePlacement(vram_bytes=5 * GIB - headroom, vram_budget=5 * GIB), context=2048,
    )
    assert squeezed.draft_weight_bytes < squeezed.vram_headroom_bytes, "weights alone would fit"
    assert squeezed.fits_beside_target is False, "the KV cache is what makes it not fit"


def test_the_vram_margin_is_really_kept():
    """The margin is a policy reserve for a compute buffer this module does not model.

    Two placements either side of the exact boundary: one byte of extra demand flips the verdict, so
    the reserve is genuinely being consulted rather than documented and then ignored."""
    draft = candidate(qwen3_06b(), local="C:/models/q.gguf")
    probe = sp.size_draft(target_30b(), draft, rtx2060(),
                          FakePlacement(vram_bytes=0, vram_budget=5 * GIB), context=4096)
    need = probe.draft_weight_bytes + probe.draft_kv_bytes
    budget = 5 * GIB

    exact = sp.size_draft(
        target_30b(), draft, rtx2060(),
        FakePlacement(vram_bytes=budget - (need + sp.DRAFT_VRAM_MARGIN_BYTES), vram_budget=budget),
        context=4096,
    )
    assert exact.fits_beside_target is True

    one_short = sp.size_draft(
        target_30b(), draft, rtx2060(),
        FakePlacement(vram_bytes=budget - (need + sp.DRAFT_VRAM_MARGIN_BYTES) + 1,
                      vram_budget=budget),
        context=4096,
    )
    assert one_short.fits_beside_target is False


def test_an_unknown_vram_budget_keeps_the_draft_off_the_device():
    """No placement means the target's device usage is unknown. Unknown is not empty.

    Assuming a free card would put a draft on top of a target we cannot see, which is the failure
    that shows up as an out-of-memory error at load time with no explanation."""
    spec = sp.size_draft(target_30b(), candidate(qwen3_06b(), local="C:/models/q.gguf"),
                         rtx2060(), None, context=4096)
    assert spec.draft_on_gpu is False
    assert spec.vram_headroom_bytes == 0


def test_size_draft_refuses_an_incompatible_draft_before_sizing_anything():
    """Compatibility is upstream of arithmetic; a rejected pair produces a disabled config."""
    bad = candidate(qwen3_06b(), compatible=False, reason="tokenizer mismatch: 151936 vs 152064")
    spec = sp.size_draft(target_30b(), bad, rtx2060(),
                         FakePlacement(vram_bytes=0, vram_budget=5 * GIB))
    assert spec.enabled is False
    assert "tokenizer mismatch" in spec.reason
    assert spec.extra_flags(b10588_caps()) == {}


def test_size_draft_with_no_draft_is_a_disabled_config_not_an_error():
    """"No draft" is the common state on a fresh machine, not an exceptional one."""
    spec = sp.size_draft(target_30b(), None, rtx2060(), None)
    assert spec.enabled is False and spec.n_max == 0
    assert "no draft" in spec.reason.lower()


# =============================================================================================
# 5. Draft length — the tradeoff between wasting the batch and wasting the drafting
# =============================================================================================
def test_expected_accepted_matches_the_closed_form():
    """``1 + a + a^2 + ... + a^k``, computed the long way, against the geometric-sum shortcut."""
    for acceptance in (0.0, 0.1, 0.5, 0.7, 0.9, 0.99):
        for k in range(0, 9):
            longhand = sum(acceptance ** i for i in range(k + 1))
            assert sp.expected_accepted(acceptance, k) == pytest.approx(longhand, rel=1e-9)


def test_a_draft_that_is_never_accepted_emits_exactly_one_token():
    """The floor of the mechanism: at zero acceptance you get the target's own token and nothing."""
    assert sp.expected_accepted(0.0, 8) == pytest.approx(1.0)
    assert sp.speculative_speedup(0.0, 4, 0.1) < 1.0, "and you paid for four draft passes"


def test_higher_acceptance_buys_a_longer_draft():
    """The optimum moves UP with acceptance: more proposals survive, so more are worth making."""
    lengths = [sp.best_n_max(a, 0.05) for a in (0.3, 0.5, 0.7, 0.85, 0.95)]
    assert lengths == sorted(lengths)
    assert lengths[0] < lengths[-1]


def test_a_more_expensive_draft_buys_a_shorter_one():
    """And DOWN with cost: each proposal is paid for whether or not it is accepted."""
    lengths = [sp.best_n_max(0.7, r) for r in (0.02, 0.1, 0.3, 0.6, 1.0)]
    assert lengths == sorted(lengths, reverse=True)


def test_the_chosen_length_is_always_inside_the_documented_bounds():
    """Never zero (that is ordinary decoding) and never past the ceiling (never tried here)."""
    for acceptance in (0.0, 0.25, 0.5, 0.75, 0.95):
        for ratio in (0.001, 0.01, 0.1, 0.5, 2.0):
            k = sp.best_n_max(acceptance, ratio)
            assert sp.N_MAX_FLOOR <= k <= sp.N_MAX_CEILING


def test_the_chosen_length_really_is_the_argmax_and_ties_go_to_the_shorter_draft():
    """Ties break down: a shorter draft means a smaller draft cache and less wasted work."""
    for acceptance in (0.3, 0.6, 0.9):
        for ratio in (0.01, 0.2, 0.8):
            k = sp.best_n_max(acceptance, ratio)
            best = sp.speculative_speedup(acceptance, k, ratio)
            for other in range(sp.N_MAX_FLOOR, sp.N_MAX_CEILING + 1):
                value = sp.speculative_speedup(acceptance, other, ratio)
                assert value <= best + 1e-12
                if value == pytest.approx(best, rel=1e-12) and other < k:
                    pytest.fail(f"a shorter draft ({other}) tied with the chosen one ({k})")


# =============================================================================================
# 6. predicted_speedup — a range with a label, never a confident number
# =============================================================================================
def test_the_prediction_is_a_range_and_the_label_says_it_is_an_estimate():
    """Three things the label must carry: that it is estimated, which prior, and that nobody
    measured the acceptance rate on this machine."""
    low, high, label = sp.predicted_speedup(target_30b(), qwen3_06b())
    assert low < high, "a single number would read as a measurement"
    assert "ESTIMATED" in label
    assert "NOT measured" in label
    assert "acceptance" in label.lower()
    assert "prior" in label.lower()


def test_the_range_is_never_degenerate_for_any_prior():
    """Every named prior has a real band, so no path can collapse to one number."""
    for prior in sp.ACCEPTANCE_PRIORS.values():
        low, high, label = sp.predicted_speedup(target_30b(), qwen3_06b(), prior)
        assert low < high, f"{prior.name} produced a degenerate range"
        assert prior.name in label


def test_a_bare_acceptance_number_is_banded_rather_than_believed():
    """``acceptance=0.7`` is an assumption, and it comes back looking like one."""
    prior = sp.acceptance_band(0.7)
    assert prior.low < 0.7 < prior.high
    assert prior.measured is False
    assert "did not measure" in prior.basis or "not measure" in prior.basis
    low, high, label = sp.predicted_speedup(target_30b(), qwen3_06b(), 0.7)
    assert low < high
    assert "caller_supplied" in label


def test_no_acceptance_prior_in_this_module_claims_to_be_measured():
    """The standing rule. The day one is measured, this test is the place that has to be edited."""
    for prior in sp.ACCEPTANCE_PRIORS.values():
        assert prior.measured is False, f"{prior.name} claims to be measured"
        assert "prior" in prior.basis.lower() or "never measured" in prior.basis.lower()


def test_a_degenerate_or_impossible_prior_is_rejected_at_construction():
    """A band that is a point, or a rate outside its own band, cannot be built."""
    with pytest.raises(FleetError):
        sp.AcceptancePrior(name="point", rate=0.7, low=0.7, high=0.7, basis="")
    with pytest.raises(FleetError):
        sp.AcceptancePrior(name="outside", rate=0.9, low=0.5, high=0.8, basis="")
    with pytest.raises(FleetError):
        sp.AcceptancePrior(name="certain", rate=1.0, low=0.9, high=1.0, basis="")


def test_the_speedup_rises_with_acceptance_and_falls_with_draft_cost():
    """The two levers, in the two directions the mechanism says they must move."""
    rising = [sp.speculative_speedup(a, 4, 0.05) for a in (0.2, 0.4, 0.6, 0.8, 0.95)]
    assert rising == sorted(rising)
    falling = [sp.speculative_speedup(0.7, 4, r) for r in (0.02, 0.1, 0.3, 0.8)]
    assert falling == sorted(falling, reverse=True)


def test_a_draft_as_expensive_as_the_target_is_a_slowdown():
    """``r = 1`` means every proposal costs a full target pass. The formula says no, loudly."""
    assert sp.speculative_speedup(0.7, 4, 1.0) < 1.0
    assert sp.speculative_speedup(0.9, 1, 1.0) < 1.0


def test_an_unpriceable_pairing_reports_no_change_rather_than_a_made_up_gain():
    """Missing byte counts produce 1.0x and an explanation, never an invented multiplier."""
    unpriced = replace(qwen3_06b(), weights_bytes=0, params_total=0, quant="")
    low, high, label = sp.predicted_speedup(target_30b(), unpriced)
    assert (low, high) == (1.0, 1.0)
    assert "no speedup can be estimated" in label
    assert "rather than inventing" in label


def test_residency_is_priced_when_the_hardware_says_where_things_live():
    """A draft on the device next to a host-resident target is far cheaper than the byte ratio says.

    This is the whole reason ``--cpu-moe`` machines are the interesting case: the target streams its
    experts at host-memory bandwidth while a fully-resident draft runs at device bandwidth, and a
    cost model that ignored that would refuse the configuration that wins the most."""
    bytes_only, basis_bytes = sp.draft_cost_ratio(target_30b(), candidate(qwen3_06b()))
    resident, basis_resident = sp.draft_cost_ratio(
        target_30b(), candidate(qwen3_06b()),
        hardware=rtx2060(), draft_on_gpu=True, target_host_weight_fraction=0.87,
    )
    assert basis_bytes == "active_bytes"
    assert basis_resident == "active_bytes_and_bandwidth"
    assert resident < bytes_only


def test_an_unknown_residency_prices_both_models_in_the_same_pool():
    """With no placement, the bandwidths cancel — the neutral assumption, not the flattering one."""
    neutral, _ = sp.draft_cost_ratio(
        target_30b(), candidate(qwen3_06b()),
        hardware=rtx2060(), draft_on_gpu=False, target_host_weight_fraction=None,
    )
    bytes_only, _ = sp.draft_cost_ratio(target_30b(), candidate(qwen3_06b()))
    assert neutral == pytest.approx(bytes_only, rel=1e-9)


# =============================================================================================
# 7. should_speculate — the honest gate, one test per documented losing case
# =============================================================================================
def test_no_draft_model_is_a_clear_no_and_not_an_error():
    """The state of a fresh machine. The answer is "run without it", phrased for a human."""
    ok, reason = sp.should_speculate(target_30b(), None, rtx2060())
    assert ok is False
    assert "no compatible draft" in reason


def test_an_unverifiable_pairing_is_refused_because_it_fails_silently():
    """Losing case: a wrong pairing produces wrong tokens rather than an error."""
    bad = candidate(qwen3_06b(), compatible=False,
                    reason="tokenizer mismatch: 151936 vs 152064")
    ok, reason = sp.should_speculate(target_30b(), bad, rtx2060())
    assert ok is False
    assert "tokenizer mismatch" in reason
    assert "worse than the speed you already have" in reason


def test_a_model_that_is_already_fast_enough_is_left_alone():
    """Losing case: complexity that buys nothing perceptible.

    Calibrated against the one measurement this repository has for a fast configuration on this box
    — Qwen3-4B Q4_K_M fully on GPU at 27 tok/s. The threshold itself is a ForgeLoop policy choice,
    and the message says so rather than implying the number was derived."""
    ok, reason = sp.should_speculate(
        target_30b(), candidate(qwen3_06b(), local="C:/m/q.gguf"), rtx2060(),
        FakePlacement(vram_bytes=int(3.5 * GIB), vram_budget=5 * GIB),
        baseline_tps=27.0,
    )
    assert ok is False
    assert "27.0 tok/s" in reason
    assert "policy" in reason


def test_a_slow_model_is_not_waved_through_on_speed_alone():
    """The 2.08 tok/s case is BELOW the threshold, so the fast-enough branch must not fire."""
    ok, reason = sp.should_speculate(
        target_30b(), candidate(qwen3_06b(), local="C:/m/q.gguf"), rtx2060(),
        FakePlacement(vram_bytes=int(3.5 * GIB), vram_budget=5 * GIB),
        baseline_tps=2.78,
    )
    assert ok is True, reason
    assert "fast enough" not in reason


def test_a_low_acceptance_pairing_is_refused_because_acceptance_is_the_whole_mechanism():
    """Losing case: a different lineage or a different finetune, where nothing is expected to match.

    Checked twice — through the named cross-lineage prior, and through a caller-supplied rate below
    the floor — because both are ways a user can end up here."""
    ok, reason = sp.should_speculate(
        target_30b(), candidate(qwen3_06b(), local="C:/m/q.gguf"), rtx2060(),
        FakePlacement(vram_bytes=0, vram_budget=5 * GIB),
        acceptance=sp.CROSS_LINEAGE,
    )
    assert ok is False
    assert "acceptance" in reason
    assert "cross_lineage" in reason

    ok_low, reason_low = sp.should_speculate(
        target_30b(), candidate(qwen3_06b(), local="C:/m/q.gguf"), rtx2060(),
        FakePlacement(vram_bytes=0, vram_budget=5 * GIB), acceptance=0.2,
    )
    assert ok_low is False
    assert "floor" in reason_low


def test_a_draft_that_cannot_sit_beside_the_target_is_refused_not_squeezed_in():
    """Losing case: the draft would displace target weights from VRAM.

    ForgeLoop does not evict, so the draft lands in host RAM — and a host-RAM draft next to a
    device-resident target pays host bandwidth on every proposal, which is exactly the thing that
    was supposed to be cheap. The verdict is no."""
    ok, reason = sp.should_speculate(
        target_30b(), candidate(qwen3_06b(), local="C:/m/q.gguf"), rtx2060(),
        FakePlacement(vram_bytes=int(4.95 * GIB), vram_budget=5 * GIB),
    )
    assert ok is False
    assert "does not fit beside the target" in reason
    assert "KV cache" in reason
    assert "evict" in reason


def test_a_draft_that_costs_as_much_as_the_target_is_refused_by_the_arithmetic():
    """Losing case: the mixture-of-experts trap, refused on bytes rather than on vibes.

    Qwen3-4B is 2.3 GiB of dense weights read on every token. Qwen3-Coder-30B-A3B routes ~1.87 GiB
    of active weights per token. The "small" model is the expensive one, so ``1 + k*r`` eats the
    entire gain and no acceptance rate in any band we are willing to assume can rescue it."""
    ok, reason = sp.should_speculate(
        target_30b(), candidate(qwen3_4b(), local="C:/models/qwen3-4b-q4.gguf"), rtx2060(),
        FakePlacement(vram_bytes=0, vram_budget=0, host_weight_fraction=1.0),
        acceptance=sp.SAME_LINEAGE_SAME_TUNE,
    )
    assert ok is False
    assert "does not clear the bar" in reason
    assert f"{sp.MIN_WORTHWHILE_SPEEDUP:.2f}x policy minimum" in reason


def test_the_yes_verdict_still_carries_the_estimate_s_label():
    """Even when it says yes, it never reports a speculative speedup as a fact."""
    ok, reason = sp.should_speculate(
        target_30b(), candidate(qwen3_06b(), local="C:/m/q.gguf"), rtx2060(),
        FakePlacement(vram_bytes=int(3.0 * GIB), vram_budget=5 * GIB),
    )
    assert ok is True, reason
    assert "ESTIMATED" in reason
    assert "NOT measured" in reason
    assert "Benchmark the pair" in reason


def test_a_pessimistic_band_that_dips_below_one_is_disclosed_as_a_possible_slowdown():
    """A range straddling 1.0x means "this might be worse". The user is told, not shielded."""
    spec = sp.SpecConfig(
        enabled=True, draft_repo="Qwen/Qwen3-0.6B-GGUF", draft_path="C:/m/q.gguf",
        n_max=2, n_min=1, p_min=0.75, draft_on_gpu=True, fits_beside_target=True,
        target_vram_bytes=0, vram_budget=5 * GIB, cost_ratio=0.45,
        cost_basis="active_bytes", reason="constructed for this test",
    )
    low, high, _ = sp.predicted_speedup(target_30b(), qwen3_06b(), sp.SAME_LINEAGE_MIXED_TUNE,
                                        n_max=2, cost_ratio=0.45)
    assert low < 1.0 < high, "the fixture must actually straddle 1.0 for this test to mean anything"
    ok, reason = sp.should_speculate(
        target_30b(), candidate(qwen3_06b(), local="C:/m/q.gguf"), rtx2060(),
        spec=spec, acceptance=sp.SAME_LINEAGE_MIXED_TUNE,
    )
    assert ok is True
    assert "SLOWDOWN" in reason


def test_concurrency_is_disclosed_as_a_reservation():
    """Speculation is a batch-1 latency optimization; a busy server is a different situation."""
    ok, reason = sp.should_speculate(
        target_30b(), candidate(qwen3_06b(), local="C:/m/q.gguf"), rtx2060(),
        FakePlacement(vram_bytes=int(3.0 * GIB), vram_budget=5 * GIB), parallel=4,
    )
    assert ok is True, reason
    assert "concurrent slots" in reason


def test_the_gate_refuses_to_judge_without_a_hardware_profile():
    """Whether a draft is cheap depends entirely on where it lives, which needs a machine."""
    ok, reason = sp.should_speculate(target_30b(), candidate(qwen3_06b()), None)
    assert ok is False
    assert "hardware profile" in reason


def test_every_verdict_is_a_bool_and_a_non_empty_sentence():
    """A sweep over the whole decision surface: nothing returns a bare False with no explanation."""
    scenarios = [
        (None, FakePlacement(vram_bytes=0, vram_budget=5 * GIB), None, 1),
        (candidate(qwen3_06b(), compatible=False, reason="x"),
         FakePlacement(vram_bytes=0, vram_budget=5 * GIB), None, 1),
        (candidate(qwen3_06b(), local="C:/m/q.gguf"),
         FakePlacement(vram_bytes=int(4.99 * GIB), vram_budget=5 * GIB), None, 1),
        (candidate(qwen3_06b(), local="C:/m/q.gguf"),
         FakePlacement(vram_bytes=0, vram_budget=5 * GIB), 27.0, 1),
        (candidate(qwen3_06b(), local="C:/m/q.gguf"),
         FakePlacement(vram_bytes=0, vram_budget=5 * GIB), 2.78, 8),
        (candidate(qwen3_4b(), local="C:/m/4b.gguf"),
         FakePlacement(vram_bytes=0, vram_budget=0, host_weight_fraction=1.0), None, 1),
        (candidate(qwen3_06b()), None, None, 1),
    ]
    for draft, placement, tps, parallel in scenarios:
        ok, reason = sp.should_speculate(target_30b(), draft, rtx2060(), placement,
                                         baseline_tps=tps, parallel=parallel)
        assert isinstance(ok, bool)
        assert isinstance(reason, str) and len(reason) > 40, (ok, reason)


# =============================================================================================
# 8. Flags — the graveyard, and the invariant that nothing digs it up
# =============================================================================================
def b10588_caps() -> HelpCapabilities:
    """The installed build's flag set: the CURRENT speculative spellings and no legacy ones.

    Shaped after llama.cpp b10588 (CUDA), which is the binary at
    ``%LOCALAPPDATA%/forgeloop/fleet/bin/llama-server.exe`` on this machine."""
    valued = ("--model", "-m", "--ctx-size", "-c", "--n-gpu-layers", "-ngl", "--host", "--port",
              "--alias", "-md", "--spec-draft-model", "--spec-draft-n-max", "--spec-draft-n-min",
              "--spec-draft-p-min", "--spec-draft-override-tensor", "--threads", "-t",
              "--batch-size", "-b", "--ubatch-size", "-ub", "--cache-type-k", "-ctk",
              "--cache-type-v", "-ctv", "--override-tensor", "-ot")
    switches = ("--no-mmap", "--cpu-moe", "--spec-draft-cpu-moe", "--no-webui", "--metrics")
    return HelpCapabilities.declared(valued + switches, valued=valued, version="b10588")


def legacy_caps() -> HelpCapabilities:
    """A hypothetical build that still lists the REMOVED spellings, to prove we never take them."""
    base = b10588_caps()
    return HelpCapabilities.declared(
        tuple(base.flags) + sp.RETIRED_SPEC_FLAGS + ("--draft-model", "--model-draft"),
        valued=tuple(f for f in base.flags if base.takes_value(f))
        + sp.RETIRED_SPEC_FLAGS + ("--draft-model", "--model-draft"),
        version="legacy",
    )


def enabled_spec() -> sp.SpecConfig:
    """A sized, enabled configuration for the good case on this machine."""
    spec = sp.size_draft(
        target_30b(), candidate(qwen3_06b(), local="C:/models/qwen3-0.6b-q4.gguf"),
        rtx2060(), FakePlacement(vram_bytes=int(3.0 * GIB), vram_budget=5 * GIB), context=4096,
    )
    assert spec.enabled, spec.reason
    return spec


def test_the_current_spellings_are_emitted_and_gated_on_the_build():
    """Only the flags this build's ``--help`` actually lists come out."""
    flags = enabled_spec().extra_flags(b10588_caps())
    assert set(flags) == {sp.FLAG_N_MAX, sp.FLAG_N_MIN, sp.FLAG_P_MIN}
    assert flags[sp.FLAG_N_MAX] == str(enabled_spec().n_max)

    partial = HelpCapabilities.declared((sp.FLAG_N_MAX, "--model"),
                                        valued=(sp.FLAG_N_MAX, "--model"))
    assert set(enabled_spec().extra_flags(partial)) == {sp.FLAG_N_MAX}


def test_a_build_we_could_not_interrogate_gets_no_tuning_flags():
    """Same rule as ``HelpCapabilities.baseline``: an unreadable ``--help`` is not a licence."""
    assert enabled_spec().extra_flags(None) == {}


def test_the_retired_spellings_are_never_emitted_even_by_a_build_that_accepts_them():
    """``--draft-max`` / ``--draft-min`` are removed on this build and exit with an error.

    Asserted against a capability set that DOES list them, because the failure this guards is a
    rename quietly reappearing in a copied line, and a build that accepts the dead flag is exactly
    where such a line would survive review."""
    flags = enabled_spec().extra_flags(legacy_caps())
    for dead in sp.RETIRED_SPEC_FLAGS:
        assert dead not in flags
    assert set(flags) == {sp.FLAG_N_MAX, sp.FLAG_N_MIN, sp.FLAG_P_MIN}


def test_the_emitted_and_the_retired_vocabularies_are_disjoint():
    """A structural guarantee, so no future edit can put a dead spelling into the live list."""
    assert not set(sp.SPEC_FLAGS).intersection(sp.RETIRED_SPEC_FLAGS)
    assert not set(sp.DRAFT_MODEL_SPELLINGS).intersection(sp.RETIRED_SPEC_FLAGS)
    assert sp.SPEC_FLAGS == (sp.FLAG_N_MAX, sp.FLAG_N_MIN, sp.FLAG_P_MIN)


def test_no_retired_spelling_appears_anywhere_in_the_module_except_the_graveyard():
    """Source-level guard: the only place ``--draft-max`` may be written is the list of dead flags.

    A test that merely checks the OUTPUT cannot see a dead flag hard-coded into a help string, a
    default, or a docstring example somebody might copy."""
    for dead in sp.RETIRED_SPEC_FLAGS:
        occurrences = SPEC_SOURCE.count(f'"{dead}"')
        assert occurrences == 1, f"{dead} appears {occurrences} times as a literal; expected only " \
                                 f"its entry in RETIRED_SPEC_FLAGS"


def test_the_full_argv_carries_the_draft_and_none_of_the_dead_flags():
    """End to end through the real ``build_argv``: what would actually be handed to llama-server.

    ``-md`` is the spelling both flag generations share, which is why the draft path travels on
    ``InferenceConfig.draft_model`` (where ``build_argv`` already gates it) rather than through the
    ``extra`` passthrough."""
    spec = enabled_spec()
    config = InferenceConfig(model_path="C:/models/qwen3-coder-30b.gguf", context=4096,
                             gpu_layers=12, mmap=False)
    launched = spec.apply_to_config(config, b10588_caps())
    result = build_argv(launched, b10588_caps())

    assert "-md" in result.argv
    assert result.argv[result.argv.index("-md") + 1] == spec.draft_path
    assert sp.FLAG_N_MAX in result.argv
    assert result.argv[result.argv.index(sp.FLAG_N_MAX) + 1] == str(spec.n_max)
    for dead in sp.RETIRED_SPEC_FLAGS + ("--draft-model", "--model-draft"):
        assert dead not in result.argv
    assert not [d for d in result.dropped if "spec-draft" in d], result.dropped


def test_applying_a_spec_config_changes_the_benchmark_cache_key():
    """A speculative configuration is a different configuration and must not reuse a cached run."""
    config = InferenceConfig(model_path="C:/models/qwen3-coder-30b.gguf", context=4096)
    launched = enabled_spec().apply_to_config(config, b10588_caps())
    assert launched.key() != config.key()
    assert launched.draft_model == enabled_spec().draft_path
    assert config.draft_model is None, "the original config is not mutated"


def test_a_disabled_spec_config_leaves_the_configuration_alone():
    """Off means off — including not clearing a ``draft_model`` the caller chose themselves."""
    config = InferenceConfig(model_path="C:/m/t.gguf", draft_model="C:/m/user-chosen.gguf")
    disabled = sp.size_draft(target_30b(), None, rtx2060(), None)
    assert disabled.apply_to_config(config, b10588_caps()) is config


def test_a_build_with_no_draft_flag_cannot_speculate_and_says_so_in_its_own_terms():
    """The absent case, distinguished from the losing ones and from "we did not look"."""
    ancient = HelpCapabilities.declared(("--model", "-m", "--ctx-size", "-c"),
                                        valued=("--model", "-m", "--ctx-size", "-c"))
    ok, reason = sp.runtime_supports_speculation(ancient)
    assert ok is False
    assert "no draft-model flag" in reason

    ok_current, reason_current = sp.runtime_supports_speculation(b10588_caps())
    assert ok_current is True
    assert "-md" in reason_current

    unread_ok, unread_reason = sp.runtime_supports_speculation(None)
    assert unread_ok is False
    assert "could not be read" in unread_reason
    assert "not a refusal by the build" in unread_reason

    refused, refusal = sp.should_speculate(
        target_30b(), candidate(qwen3_06b(), local="C:/m/q.gguf"), rtx2060(),
        FakePlacement(vram_bytes=int(3.0 * GIB), vram_budget=5 * GIB), caps=ancient,
    )
    assert refused is False
    assert "no draft-model flag" in refusal


def test_a_serialized_config_carries_its_acceptance_prior_with_it():
    """A draft length recorded without the assumption it rests on is a number with no way back."""
    data = enabled_spec().to_dict()
    assert data["n_max"] == enabled_spec().n_max
    assert data["acceptance"]["measured"] is False
    assert data["acceptance"]["low"] < data["acceptance"]["high"]
    assert data["cost_basis"]


def test_the_moe_only_draft_flags_are_documented_and_never_emitted():
    """``--spec-draft-cpu-moe`` and ``--spec-draft-override-tensor`` exist here as verified names.

    They are not emitted because ForgeLoop does not pick a mixture-of-experts draft, and an omission
    with a stated reason is different from an omission by oversight."""
    flags = enabled_spec().extra_flags(b10588_caps())
    assert sp.FLAG_DRAFT_CPU_MOE not in flags
    assert sp.FLAG_DRAFT_OVERRIDE_TENSOR not in flags
    notes = " ".join(enabled_spec().notes)
    assert sp.FLAG_DRAFT_CPU_MOE in notes and sp.FLAG_DRAFT_OVERRIDE_TENSOR in notes


# =============================================================================================
# 9. Honesty — no fabricated benchmark survives this file
# =============================================================================================
def test_the_only_token_rates_in_the_module_are_the_two_this_machine_measured():
    """Every ``N tok/s`` literal in the source is enumerated and pinned.

    Speculative decoding is where the temptation to write "2-3x" or "reaches 40 tok/s" is worst,
    because those figures exist in the world and none of them came from this box. The two that did:
    27 tok/s (Qwen3-4B Q4_K_M fully on GPU) and 2.08 tok/s (Qwen3-Coder-30B-A3B-Instruct Q4_K_M with
    ``--n-cpu-moe 42 --no-mmap``)."""
    quoted = set(re.findall(r"(\d+(?:\.\d+)?)\s*tok/s", SPEC_SOURCE))
    assert quoted <= {"27", "2.08"}, f"unrecognized token rate(s) in speculative.py: {quoted}"


def test_no_speedup_multiplier_is_hard_coded_in_the_module():
    """No ``2.5x`` anywhere: every multiplier this module prints is computed from the formula.

    The single permitted literal is ``1.0x`` — the explicit no-op returned when a pairing cannot be
    priced — and even that is checked in context, because "1.0x" written next to anything other than
    "no change" would be a claim rather than a refusal. The policy thresholds are named constants
    and are formatted at runtime, never written down as an ``Nx`` promise."""
    claims = set(re.findall(r"\b\d+(?:\.\d+)?x\b", SPEC_SOURCE))
    assert claims <= {"1.0x"}, (
        f"a hard-coded speedup claim appears in speculative.py: {claims}. Speedups must be computed "
        f"from speculative_speedup(), never written down."
    )
    for match in re.finditer(r"1\.0x", SPEC_SOURCE):
        window = SPEC_SOURCE[match.start(): match.end() + 60]
        assert "no change" in window, f"1.0x used as a claim rather than a stated no-op: {window!r}"


def test_every_policy_constant_is_documented_as_policy_rather_than_measurement():
    """The named thresholds must say, in their own comments, that nothing was measured to pick them."""
    for name in ("FAST_ENOUGH_TPS", "MIN_WORTHWHILE_SPEEDUP", "ACCEPTANCE_FLOOR",
                 "ACCEPTANCE_BAND_HALF_WIDTH", "DRAFT_VRAM_MARGIN_BYTES",
                 "DRAFT_ACTIVE_FRACTION_MAX"):
        assert hasattr(sp, name), name
        block = SPEC_SOURCE.split(f"\n{name}:")[0].rsplit("\n\n", 1)[-1]
        lowered = block.lower()
        assert "polic" in lowered or "prior" in lowered or "pre-filter" in lowered, (
            f"{name} is not documented as a policy choice or a prior")


def test_every_sized_configuration_carries_the_acceptance_caveat_in_its_notes():
    """A user reading the notes must be told the draft length rests on an unmeasured assumption."""
    notes = " ".join(enabled_spec().notes).lower()
    assert "assumed acceptance" in notes
    assert "not measured" in notes


def test_the_module_never_reports_a_measured_basis_for_a_speculative_prediction():
    """Sweep the whole prediction surface: no path can produce a label without its disclaimer."""
    for prior in list(sp.ACCEPTANCE_PRIORS.values()) + [sp.acceptance_band(0.6)]:
        for ratio in (0.01, 0.2, 0.9, 1.5):
            _, _, label = sp.predicted_speedup(target_30b(), qwen3_06b(), prior, cost_ratio=ratio)
            assert "ESTIMATED" in label
            assert "NOT measured" in label
            assert "confidence low" in label


def test_the_thrash_measurement_is_quoted_only_with_its_flags():
    """2.08 tok/s is meaningless without ``--n-cpu-moe 42 --no-mmap``; do not orphan it.

    The placement is half the claim. The same file at ``--cpu-moe`` measured 1.17 tok/s and at a
    plain layer-fraction split 0.489, and ``--cpu-moe --no-mmap`` does not load on this machine at
    all — so a rate quoted without its flags is not a slightly vague fact, it is a different one."""
    for match in re.finditer(r"2\.08 tok/s", SPEC_SOURCE):
        window = SPEC_SOURCE[max(0, match.start() - 400): match.end() + 400]
        assert "--n-cpu-moe" in window and "--no-mmap" in window


# =============================================================================================
# 10. Purity — this module plans, it does not act
# =============================================================================================
def test_the_planning_path_touches_no_disk_and_no_network():
    """With every seam injected, nothing may open a file, spawn a process or resolve a name.

    Asserted by sabotage rather than by inspection, because the failure mode is a default argument
    quietly reaching for :func:`default_local_lookup` on a machine with a cold cache."""
    import builtins
    import socket
    import subprocess

    def boom(what: str):
        def f(*args, **kwargs):
            raise AssertionError(f"speculative planning touched {what}: {args[:2]!r}")
        return f

    saved = (builtins.open, socket.socket.connect, socket.getaddrinfo, subprocess.Popen)
    builtins.open = boom("open")            # type: ignore[assignment]
    socket.socket.connect = boom("connect")  # type: ignore[method-assign]
    socket.getaddrinfo = boom("getaddrinfo")  # type: ignore[assignment]
    subprocess.Popen = boom("Popen")        # type: ignore[misc]
    try:
        found = sp.find_draft(
            target_30b(), catalog=catalog_of(qwen3_06b()), local=no_local,
            profile_for=resolver(qwen3_06b()),
        )
        spec = sp.size_draft(target_30b(), found[0], rtx2060(),
                             FakePlacement(vram_bytes=int(3.0 * GIB), vram_budget=5 * GIB))
        sp.should_speculate(target_30b(), found[0], rtx2060(),
                            FakePlacement(vram_bytes=int(3.0 * GIB), vram_budget=5 * GIB),
                            spec=spec)
        sp.predicted_speedup(target_30b(), found[0])
    finally:
        builtins.open, socket.socket.connect, socket.getaddrinfo, subprocess.Popen = saved


def test_the_whole_pipeline_is_deterministic():
    """Same machine, same catalog, same answer — byte for byte, run after run."""
    def once() -> Tuple[str, int, bool, str]:
        found = sp.find_draft(target_30b(), catalog=catalog_of(qwen3_06b(), qwen3_17b()),
                              local=no_local, profile_for=resolver(qwen3_06b(), qwen3_17b()))
        spec = sp.size_draft(target_30b(), found[0], rtx2060(),
                             FakePlacement(vram_bytes=int(3.0 * GIB), vram_budget=5 * GIB))
        ok, reason = sp.should_speculate(target_30b(), found[0], rtx2060(),
                                         FakePlacement(vram_bytes=int(3.0 * GIB),
                                                       vram_budget=5 * GIB), spec=spec)
        return spec.draft_repo, spec.n_max, ok, reason

    results = [once() for _ in range(4)]
    assert len(set(results)) == 1
