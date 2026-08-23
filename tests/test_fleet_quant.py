"""Batch-12: the fleet quantization knowledge base (forgeloop/fleet/quant.py).

Two things are being defended here, and they are not the same thing:

1. **Arithmetic that must be right.** Bits-per-weight drives every size estimate in the package, so
   the well-known anchors (Q8_0 = 8.5, Q4_0 = 4.5, Q6_K = 6.5625, IQ4_XS = 4.25) are asserted
   explicitly. If someone "tidies" Q4_0 to 4.0 because the name says four, these tests fail.
2. **A prior that must keep announcing that it is a prior.** ``measured`` is False on every entry,
   and there is a test that says so out loud. When a real eval pipeline lands, that test is the one
   that has to be consciously updated — which is exactly the moment someone should be thinking
   about the difference between an estimate and a measurement.

Plus the filename parser, whose failure mode is silent and expensive: reading ``Q2_K_S`` as ``Q2_K``
does not raise anything, it just sizes a model 6% wrong and picks the wrong config.

Hermetic: no network, no filesystem, no GPU."""
from __future__ import annotations

import copy

import pytest

from forgeloop.fleet import quant as fq
from forgeloop.fleet.types import QuantProfile

# The formats the fleet is required to know. Kept as a literal list rather than derived from the
# registry, so that deleting an entry fails a test instead of silently shrinking the contract.
REQUIRED = [
    "F32", "F16", "BF16", "Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q5_0", "Q5_1",
    "Q4_K_M", "Q4_K_S", "Q4_0", "Q4_1", "Q3_K_L", "Q3_K_M", "Q3_K_S", "Q2_K", "Q2_K_S",
    "IQ4_NL", "IQ4_XS", "IQ3_M", "IQ3_S", "IQ3_XXS", "IQ2_M", "IQ2_S", "IQ2_XS", "IQ2_XXS",
    "IQ1_M", "IQ1_S", "TQ1_0", "TQ2_0",
]


@pytest.fixture
def restore_registry():
    """Snapshot QUANTS and put it back afterwards.

    :func:`set_measured_quality` mutates module state on purpose, so any test that calls it has to
    clean up or it leaks a 'measured' entry into every later test in the session."""
    saved = copy.deepcopy(fq.QUANTS)
    yield
    for name, profile in saved.items():
        fq.QUANTS[name] = profile


# ---------------------------------------------------------------------------------------------
# The registry itself
# ---------------------------------------------------------------------------------------------
def test_every_required_quant_is_registered():
    missing = [n for n in REQUIRED if n not in fq.QUANTS]
    assert not missing, f"registry is missing {missing}"


def test_registry_is_ordered_best_first_by_bits_per_weight():
    bpws = [fq.QUANTS[n].bits_per_weight for n in fq.QUANT_NAMES]
    assert bpws == sorted(bpws, reverse=True)
    assert fq.QUANT_NAMES[0] == "F32"
    assert fq.QUANT_NAMES[-1] == "IQ1_S"


@pytest.mark.parametrize(
    "name,bpw",
    [
        # Effective bits-per-weight INCLUDING block-scale overhead, from llama.cpp's table. The
        # legacy formats are exact block arithmetic; the _K_M/_K_S mixes are the published
        # whole-file figures for a 7B-class dense model.
        ("F32", 32.0),
        ("F16", 16.0),
        ("BF16", 16.0),
        ("Q8_0", 8.5),        # 32 int8 + one fp16 scale = 34 bytes / 32 weights
        ("Q6_K", 6.5625),
        ("Q5_1", 6.0),        # 5-bit + fp16 scale + fp16 min = 24 bytes / 32 weights
        ("Q5_0", 5.5),        # 5-bit + fp16 scale = 22 bytes / 32 weights
        ("Q4_1", 5.0),        # 4-bit + fp16 scale + fp16 min = 20 bytes / 32 weights
        ("Q4_K_M", 4.83),
        ("Q4_0", 4.5),        # 4-bit + fp16 scale = 18 bytes / 32 weights -> NOT 4.0
        ("IQ4_NL", 4.5),
        ("IQ4_XS", 4.25),
        ("IQ3_XXS", 3.06),
        ("IQ2_XXS", 2.06),
        ("IQ1_S", 1.56),
    ],
)
def test_known_bits_per_weight_anchors(name, bpw):
    assert fq.get(name).bits_per_weight == pytest.approx(bpw)


def test_q2_k_is_bigger_than_its_name_suggests():
    """The whole reason the IQ2 family exists: 'Q2' files are ~3.35 bpw, not ~2.5."""
    assert fq.get("Q2_K").bits_per_weight > 3.0
    assert fq.get("IQ2_M").bits_per_weight < fq.get("Q2_K").bits_per_weight


def test_nothing_is_measured_yet():
    """THE invariant of this module. When an eval pipeline lands, this test changes deliberately."""
    unmeasured = [q.name for q in fq.QUANTS.values() if not q.measured]
    assert unmeasured == list(fq.QUANT_NAMES)


def test_every_entry_has_a_note_and_a_legal_family():
    for name, profile in fq.QUANTS.items():
        assert profile.name == name
        assert profile.notes.strip(), f"{name} has no note"
        assert profile.family in {"float", "k", "i", "legacy", "ternary"}, name
        assert 0.0 <= profile.quality_prior <= 1.0


def test_quality_prior_is_monotone_in_bits_per_weight():
    """Non-strict monotonicity across the whole table, which is what keeps the OOM ladder sane:
    stepping down in bytes can never accidentally step UP in believed quality."""
    ordered = sorted(fq.QUANTS.values(), key=lambda q: q.bits_per_weight)
    priors = [q.quality_prior for q in ordered]
    assert priors == sorted(priors)


def test_float_formats_are_the_reference_point():
    for name in ("F32", "F16", "BF16"):
        assert fq.get(name).quality_prior == 1.0
        assert fq.get(name).family == "float"


def test_quality_prior_curve_increases_and_saturates():
    prev = -1.0
    for bpw in (1.0, 1.56, 2.06, 3.0, 4.83, 8.5):
        q = fq.quality_prior_for_bpw(bpw)
        assert 0.0 <= q < 1.0
        assert q > prev
        prev = q
    # Asymptotic to 1.0; the 3-decimal rounding saturates it somewhere above ~15 bpw, which is the
    # region where "indistinguishable from fp16" is the intended claim anyway.
    assert fq.quality_prior_for_bpw(16.0) == 1.0
    assert fq.quality_prior_for_bpw(4.83) < fq.quality_prior_for_bpw(6.5625)


def test_quality_prior_curve_rejects_nonsense():
    with pytest.raises(ValueError):
        fq.quality_prior_for_bpw(0.0)
    with pytest.raises(ValueError):
        fq.quality_prior_for_bpw(float("nan"))


# ---------------------------------------------------------------------------------------------
# Lookup
# ---------------------------------------------------------------------------------------------
def test_get_is_case_and_whitespace_insensitive():
    assert fq.get("q4_k_m") is fq.QUANTS["Q4_K_M"]
    assert fq.get("  Q4_K_M  ") is fq.QUANTS["Q4_K_M"]
    assert fq.get(fq.QUANTS["Q4_K_M"]) is fq.QUANTS["Q4_K_M"]


def test_get_unknown_raises_keyerror_that_actually_helps():
    with pytest.raises(KeyError) as exc:
        fq.get("Q4_KM")
    message = str(exc.value)
    assert "Q4_KM" in message
    assert "Q4_K_M" in message  # the close-match hint


def test_has():
    assert fq.has("iq4_xs") and not fq.has("IQ9_ZZ") and not fq.has("")


# ---------------------------------------------------------------------------------------------
# The measurement seam
# ---------------------------------------------------------------------------------------------
def test_set_measured_quality_overwrites_the_prior_and_records_provenance(restore_registry):
    before = fq.get("Q4_K_M").quality_prior
    updated = fq.set_measured_quality("q4_k_m", 0.88, "forgeloop eval run 2026-08-21")
    assert updated is fq.QUANTS["Q4_K_M"]
    assert updated.measured is True
    assert updated.quality_prior == 0.88 != before
    assert "MEASURED" in updated.notes and "2026-08-21" in updated.notes


def test_set_measured_quality_validates(restore_registry):
    with pytest.raises(ValueError):
        fq.set_measured_quality("Q4_K_M", 1.5, "src")
    with pytest.raises(ValueError):
        fq.set_measured_quality("Q4_K_M", float("nan"), "src")
    with pytest.raises(ValueError, match="source"):
        fq.set_measured_quality("Q4_K_M", 0.5, "   ")
    with pytest.raises(KeyError):
        fq.set_measured_quality("NOPE", 0.5, "src")
    assert fq.get("Q4_K_M").measured is False


def test_a_measurement_may_reorder_quality_but_never_the_size_ladder(restore_registry):
    """Reality is allowed to contradict the prior. The OOM ladder ranks on BYTES, so it does not
    care — which is exactly why it ranks on bytes."""
    ladder_before = [q.name for q in fq.smaller_than("Q4_K_M")]
    fq.set_measured_quality("IQ4_XS", 0.99, "hypothetical eval")
    assert fq.rank_by_quality()[0].name in {"F32", "F16", "BF16"}
    assert fq.get("IQ4_XS").quality_prior > fq.get("Q4_K_M").quality_prior
    assert [q.name for q in fq.smaller_than("Q4_K_M")] == ladder_before


# ---------------------------------------------------------------------------------------------
# Ranking and the OOM-recovery ladder
# ---------------------------------------------------------------------------------------------
def test_rank_by_quality_is_total_and_deterministic():
    ranked = fq.rank_by_quality()
    assert len(ranked) == len(fq.QUANTS)
    assert [q.name for q in ranked] == [q.name for q in fq.rank_by_quality()]
    assert ranked[0].name == "F32"
    assert ranked[-1].name == "IQ1_S"


def test_smaller_than_walks_down_in_bytes():
    ladder = fq.smaller_than("Q4_K_M")
    assert ladder[0].name == "Q4_K_S"
    assert all(q.bits_per_weight < fq.get("Q4_K_M").bits_per_weight for q in ladder)
    assert [q.bits_per_weight for q in ladder] == sorted(
        (q.bits_per_weight for q in ladder), reverse=True
    )


def test_equal_size_formats_are_not_on_each_others_ladder():
    """IQ4_NL and Q4_0 are both 4.5 bpw. Proposing one as the OOM fix for the other frees zero
    bytes and would turn a recovery loop into an infinite one."""
    assert "IQ4_NL" not in [q.name for q in fq.smaller_than("Q4_0")]
    assert "Q4_0" not in [q.name for q in fq.smaller_than("IQ4_NL")]


def test_next_smaller_and_the_end_of_the_ladder():
    assert fq.next_smaller("Q8_0").name == "Q6_K"
    assert fq.next_smaller("Q4_K_M").name == "Q4_K_S"
    assert fq.next_smaller("IQ1_S") is None


def test_walking_the_whole_ladder_terminates():
    seen, current = [], fq.get("F32")
    while current is not None:
        seen.append(current.name)
        current = fq.next_smaller(current)
    assert seen[0] == "F32" and seen[-1] == "IQ1_S"
    assert len(seen) == len(set(seen))


# ---------------------------------------------------------------------------------------------
# Filename parsing
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "filename,expected",
    [
        ("model-Q4_K_M.gguf", "Q4_K_M"),
        ("Model.IQ3_XXS.gguf", "IQ3_XXS"),
        ("foo-q4_k_m-00001-of-00009.gguf", "Q4_K_M"),
        ("model-f16.gguf", "F16"),
        ("model-bf16.gguf", "BF16"),
        ("model-F32.GGUF", "F32"),
        ("Qwen_Qwen3-8B-Q4_K_M.gguf", "Q4_K_M"),
        ("Meta-Llama-3-8B-Instruct-IQ4_XS.gguf", "IQ4_XS"),
        ("TinyLlama_Q4_0.gguf", "Q4_0"),
        ("llama-2-7b.Q5_K_S.gguf", "Q5_K_S"),
        ("Q4_K_M/model-00001-of-00009.gguf", "Q4_K_M"),   # quant-as-subfolder layout
        ("some/dir/IQ2_M/weights.gguf", "IQ2_M"),
        ("model-TQ1_0.gguf", "TQ1_0"),
        ("Q4_K_M.gguf", "Q4_K_M"),                        # tag is the whole basename
        ("model-Q4_K_M", "Q4_K_M"),                       # no extension at all
    ],
)
def test_parse_quant_finds_the_tag(filename, expected):
    assert fq.parse_quant(filename) == expected


@pytest.mark.parametrize(
    "filename,expected",
    [
        # THE TRAP: "Q2_K" is a prefix of "Q2_K_S" and "_" is a legal separator, so a naive scan
        # matches the shorter tag and sizes the file wrong. Longest tag must win.
        ("model-Q2_K_S.gguf", "Q2_K_S"),
        ("model-Q2_K.gguf", "Q2_K"),
        ("model-Q3_K_S.gguf", "Q3_K_S"),
        ("model-Q3_K_M.gguf", "Q3_K_M"),
        ("model-Q3_K_L.gguf", "Q3_K_L"),
        # "F16" is a substring of "BF16"; the longer tag (and the boundary rule) must win.
        ("model-BF16.gguf", "BF16"),
        ("model-IQ4_NL.gguf", "IQ4_NL"),
        ("model-IQ4_XS.gguf", "IQ4_XS"),
        ("model-IQ2_XXS.gguf", "IQ2_XXS"),
        ("model-IQ2_XS.gguf", "IQ2_XS"),
        ("model-IQ2_S.gguf", "IQ2_S"),
        ("model-IQ1_M.gguf", "IQ1_M"),
        ("model-IQ1_S.gguf", "IQ1_S"),
    ],
)
def test_parse_quant_longest_tag_wins(filename, expected):
    assert fq.parse_quant(filename) == expected


@pytest.mark.parametrize(
    "filename",
    [
        "",
        "   ",
        "model.gguf",
        "pytorch_model.bin",
        "config.json",
        "sf16-notaquant.gguf",     # "F16" is there but not delimited
        "model-Q9_K_Z.gguf",       # not a real format
    ],
)
def test_parse_quant_returns_none_when_there_is_no_tag(filename):
    assert fq.parse_quant(filename) is None


def test_parse_quant_basename_beats_directory():
    assert fq.parse_quant("Q2_K/model-Q6_K.gguf") == "Q6_K"


def test_parse_quant_documents_its_third_party_approximation():
    """bartowski's Q6_K_L / Q8_0_L (fp16 embeddings) are not upstream formats; they parse down to
    their base, which UNDER-estimates size. Asserted so the behaviour is a decision, not a
    surprise."""
    assert fq.parse_quant("gemma-2-9b-it-Q6_K_L.gguf") == "Q6_K"
    assert fq.parse_quant("gemma-2-9b-it-Q8_0_L.gguf") == "Q8_0"


@pytest.mark.parametrize(
    "filename,expected",
    [
        ("foo-00003-of-00009.gguf", (3, 9)),
        ("Llama-3.3-70B-Instruct-Q4_K_M-00001-of-00002.gguf", (1, 2)),
        ("Q2_K/Llama-3.3-70B-Instruct-00002-of-00002.gguf", (2, 2)),
        ("model.gguf", (None, None)),
        ("", (None, None)),
        ("model-00000-of-00009.gguf", (None, None)),   # 1-based; index 0 is malformed
        ("model-00010-of-00009.gguf", (None, None)),   # index beyond total is malformed
        ("dir-00001-of-00002/model-00003-of-00004.gguf", (3, 4)),  # last match wins
    ],
)
def test_parse_shard(filename, expected):
    assert fq.parse_shard(filename) == expected


@pytest.mark.parametrize(
    "first,index,expected",
    [
        # The zero-padded llama.cpp spelling: width preserved, total echoed.
        ("m-00001-of-00009.gguf", 7, "m-00007-of-00009.gguf"),
        # Hand-rolled narrow suffixes are real (parse_shard accepts them), so shard_name must vary
        # them. A stricter private pattern used to return the FIRST shard for every index here,
        # which downloaded part 1 N times and never fetched the rest.
        ("model-1-of-3.gguf", 2, "model-2-of-3.gguf"),
        ("model-1-of-3.gguf", 3, "model-3-of-3.gguf"),
        # Separator and case are copied verbatim, never normalised into a name the repo lacks.
        ("m_00001_of_00003.gguf", 2, "m_00002_of_00003.gguf"),
        ("m-00001-OF-00003.bin", 2, "m-00002-OF-00003.bin"),
        # Directory components may carry digits; the LAST marker is the real one.
        ("d-00001-of-00002/m-00001-of-00004.gguf", 3, "d-00001-of-00002/m-00003-of-00004.gguf"),
        # Nothing to vary.
        ("model.gguf", 2, "model.gguf"),
        ("", 1, ""),
        # parse_shard refuses to call this a shard, so shard_name must not rewrite it as one.
        ("q4-0-of-1", 2, "q4-0-of-1"),
    ],
)
def test_shard_name_preserves_the_repos_own_spelling(first, index, expected):
    assert fq.shard_name(first, index) == expected


def test_shard_name_and_parse_shard_agree_on_what_a_shard_is():
    """The invariant the session depends on: if parse_shard says N parts, expanding 1..N yields N
    DISTINCT names, each of which parses back to its own index."""
    for first in ("m-00001-of-00004.gguf", "m-1-of-4.gguf", "m_1_of_4.gguf"):
        index, total = fq.parse_shard(first)
        assert (index, total) == (1, 4)
        names = [fq.shard_name(first, i) for i in range(1, total + 1)]
        assert len(set(names)) == total, f"{first}: expansion collapsed onto one name"
        assert [fq.parse_shard(n) for n in names] == [(i, total) for i in range(1, total + 1)]
        assert len({fq.shard_group(n) for n in names}) == 1, "one split, one group key"


def test_strip_shard_suffix():
    assert fq.strip_shard_suffix("m-00001-of-00009.gguf") == "m.gguf"
    assert fq.strip_shard_suffix("Q4_K_M/m-00001-of-00009.gguf") == "Q4_K_M/m.gguf"
    assert fq.strip_shard_suffix("m.gguf") == "m.gguf"
    # Two shard families collapse onto the same base name, which is what makes grouping work.
    assert (fq.strip_shard_suffix("m-00001-of-00009.gguf")
            == fq.strip_shard_suffix("m-00007-of-00009.gguf"))


# ---------------------------------------------------------------------------------------------
# Sizing
# ---------------------------------------------------------------------------------------------
def test_bytes_for_is_params_times_bpw_over_eight():
    assert fq.bytes_for(8_000_000_000, "Q8_0") == 8_500_000_000
    assert fq.bytes_for(8_000_000_000, "Q4_0") == 4_500_000_000
    assert fq.bytes_for(7_000_000_000, "F16") == 14_000_000_000
    assert fq.bytes_for(0, "Q4_K_M") == 0


def test_bytes_for_accepts_a_profile_and_a_lowercase_name():
    assert fq.bytes_for(1_000_000, fq.get("Q6_K")) == fq.bytes_for(1_000_000, "q6_k")


def test_bytes_for_is_a_lower_bound_next_to_a_real_file():
    """A real Qwen3-8B Q4_K_M GGUF (the number in tests/fixtures/hub) is BIGGER than the naive
    product, because the embedding/output tensors are kept at higher precision. The estimator is a
    floor, and this test is the reminder."""
    real_file_bytes = 5_027_782_400
    assert fq.bytes_for(8_190_000_000, "Q4_K_M") < real_file_bytes


def test_bytes_for_rejects_nonsense():
    with pytest.raises(ValueError):
        fq.bytes_for(-1, "Q4_K_M")
    with pytest.raises(ValueError):
        fq.bytes_for(float("inf"), "Q4_K_M")
    with pytest.raises(ValueError):
        fq.bytes_for("eight billion", "Q4_K_M")
    with pytest.raises(KeyError):
        fq.bytes_for(1_000, "NOT_A_QUANT")


def test_registry_entries_are_the_shared_contract_type():
    assert all(isinstance(q, QuantProfile) for q in fq.QUANTS.values())


# =============================================================================================
# One owner for bits-per-weight
# =============================================================================================
def test_every_quant_table_in_the_package_agrees_on_bits_per_weight():
    """Three modules hold a quant table; exactly one of them may decide what a format COSTS.

    ``bits_per_weight`` is physics — there is one right answer per format — and it is the input to
    every "does this fit" decision in the fleet. ``catalog.QUANT_LADDER`` (the coarse screen behind
    ``fleet recommend``) and ``candidates.QUANT_PRIORS`` (the planner's seam) therefore take theirs
    from this registry and add only their own quality priors on top.

    They used to each carry a copy, and the copies had already drifted: the catalog said Q2_K was
    2.63 bpw — the block-layout figure, not what a real mixed Q2_K file weighs — understating that
    download by 27%, and candidates said Q5_K_M was 5.68 against 5.67 here. The magnitudes differ
    wildly in importance; the failure mode does not, which is why this asserts equality and not a
    tolerance."""
    from forgeloop.fleet.candidates import QUANT_PRIORS
    from forgeloop.fleet.catalog import QUANT_LADDER

    for entry in QUANT_LADDER:
        owner = fq.get(entry.name)
        assert entry.bits_per_weight == owner.bits_per_weight, f"catalog ladder: {entry.name}"
        assert entry.family == owner.family, f"catalog ladder: {entry.name}"

    for key, profile in QUANT_PRIORS.items():
        owner = fq.get(key)
        assert profile.bits_per_weight == owner.bits_per_weight, f"candidates: {key}"
        assert profile.family == owner.family, f"candidates: {key}"
        assert profile.name == key, "candidates keys its table by the canonical lower-case name"


def test_q2_k_is_the_misnomer_the_registry_says_it_is():
    """Q2_K is not a 2-bit format on disk, and no table in the package may imply that it is.

    The blocks are 2.5625 bpw, but the mix keeps attention and output tensors at Q4_K/Q6_K, so real
    files land near 3.35 — BIGGER than IQ3_XXS, which is also better. Every consumer must screen
    with the file rate, or it will offer a download that does not fit."""
    from forgeloop.fleet.candidates import QUANT_PRIORS
    from forgeloop.fleet.catalog import quant_by_name

    assert fq.get("Q2_K").bits_per_weight == pytest.approx(3.35)
    assert quant_by_name("Q2_K").bits_per_weight == pytest.approx(3.35)
    assert QUANT_PRIORS["q2_k"].bits_per_weight == pytest.approx(3.35)
    assert fq.get("Q2_K").bits_per_weight > fq.get("IQ3_XXS").bits_per_weight
