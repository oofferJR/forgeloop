"""Batch-15: imatrix / dynamic quant preference (forgeloop/fleet/quantpref.py).

The module makes a genuinely useful claim — at one file size, a calibrated or per-tensor build is
worth more than an evenly-quantized one — and that claim is exactly the kind that decays into a
fabricated benchmark if nobody is watching. So three different things are defended here:

1. **Classification, in BOTH directions.** A missed marker costs a user some free quality; an
   invented one inflates a quality prior on the strength of nothing, which is the failure this repo
   refuses to ship. The negative cases are therefore as load-bearing as the positive ones, and the
   sharpest of them is ``Q3_K_L``: an upstream llama.cpp format name whose suffix looks exactly like
   bartowski's per-tensor marker. Reading it as "dynamic" would conjure a scheme out of a stock
   file. Equally sharp: an ordinary ``...-Q4_K_M.gguf`` must come back ``unknown``, never ``plain``,
   because absence of a marker is not evidence of an uncalibrated build.

2. **A prior that keeps announcing that it is a prior.** Every sentence the module returns is
   scanned for the vocabulary of measurement. The invariant is machine-checkable and deliberately
   simple: the uppercase token ``MEASURED`` appears in an adjustment sentence if and only if
   :func:`~forgeloop.fleet.quantpref.set_measured_adjustment` has installed real evidence for that
   exact pair. Nothing quotes a perplexity delta or a benchmark, because nothing was run.

3. **The size-scaling and the ordering.** Large at 2 bits, invisible at 6 — the whole reason the
   feature is worth having on a 6 GB box, where the choice is between 2- and 3-bit files. And
   ``prefer`` must reorder same-size candidates without ever becoming a sort by size, which would
   silently hand the user a smaller download than the one they asked for.

Hermetic: no network, no filesystem, no GPU, no model. Every input is a literal."""
from __future__ import annotations

import pytest

from forgeloop.fleet import quant as fq
from forgeloop.fleet import quantpref as qp
from forgeloop.fleet.quantpref import QuantScheme
from forgeloop.fleet.types import ModelFile

PLAIN = QuantScheme.PLAIN
IMATRIX = QuantScheme.IMATRIX
DYNAMIC = QuantScheme.DYNAMIC
UNKNOWN = QuantScheme.UNKNOWN

# Vocabulary that would turn an estimate into a claim of evidence. Checked case-insensitively over
# every string the module can print while nothing has been measured.
CLAIM_WORDS = ("measured", "perplexity", "benchmark", "we tested", "bits per byte", "kl-div")


@pytest.fixture
def restore_measurements():
    """Snapshot and restore :data:`MEASURED_ADJUSTMENTS`.

    :func:`set_measured_adjustment` mutates module state on purpose (the same design as
    ``quant.set_measured_quality``), so a test that calls it must clean up or it leaks a
    'measured' pair into every later test in the session — including the ones asserting that
    nothing is measured."""
    saved = dict(qp.MEASURED_ADJUSTMENTS)
    yield
    qp.MEASURED_ADJUSTMENTS.clear()
    qp.MEASURED_ADJUSTMENTS.update(saved)


def mf(filename: str, size: int = 1_000_000, quant: str | None = None) -> ModelFile:
    """A ModelFile shaped like something ``HubClient.list_files`` would really return."""
    return ModelFile(
        repo_id="acme/Model-GGUF",
        filename=filename,
        size_bytes=size,
        quant=quant if quant is not None else fq.parse_quant(filename),
    )


# =============================================================================================
# Classification — positives
# =============================================================================================
@pytest.mark.parametrize(
    "filename,expected",
    [
        # unsloth's UD- prefix: per-tensor precision, published for exactly the big-MoE-on-a-small-
        # box case this batch is about.
        ("Qwen3-30B-A3B-UD-Q4_K_XL.gguf", DYNAMIC),
        ("DeepSeek-R1-UD-IQ2_M.gguf", DYNAMIC),
        ("Qwen3-Coder-30B-A3B-Instruct-UD-Q2_K_XL.gguf", DYNAMIC),
        # bartowski's _L / _XL mixes: embeddings and output head kept above the tag's width.
        ("Meta-Llama-3.1-8B-Instruct-Q6_K_L.gguf", DYNAMIC),
        ("Qwen3-4B-Q8_0_L.gguf", DYNAMIC),
        # The i-quant families are built against an importance matrix.
        ("Meta-Llama-3.1-8B-Instruct-IQ3_M.gguf", IMATRIX),
        ("Qwen3-30B-A3B-IQ2_XXS.gguf", IMATRIX),
        # mradermacher's weighted/imatrix marker.
        ("Qwen2.5-72B-Instruct.i1-Q4_K_M.gguf", IMATRIX),
        # Explicit per-file imatrix tags.
        ("gemma-2-9b-it-Q4_K_M-imat.gguf", IMATRIX),
        ("Model.imatrix.Q5_K_M.gguf", IMATRIX),
        # Explicit "this one is NOT calibrated" tags are the only filename route to `plain`.
        ("Model-static-Q4_K_M.gguf", PLAIN),
        ("Model-no-imat-Q4_K_M.gguf", PLAIN),
    ],
)
def test_filename_markers_classify(filename, expected):
    assert qp.detect_scheme(filename) is expected


def test_the_quant_as_subfolder_layout_is_searched_too():
    """The marker can live in a directory component — that is how sharded UD sets are published.

    Same rule ``quant.parse_quant`` follows for the tag itself; a classifier that only looked at the
    basename would return ``unknown`` for every sharded unsloth download."""
    assert qp.detect_scheme("UD-Q4_K_XL/Model-00001-of-00002.gguf") is DYNAMIC


def test_dynamic_wins_when_both_markers_are_present():
    """``UD-IQ2_M`` carries a dynamic marker AND an i-quant marker. That is agreement, not conflict.

    Every dynamic scheme ForgeLoop knows of is imatrix-calibrated as well, so the per-tensor verdict
    is the more informative of the two and must not be downgraded to ``imatrix`` — nor turned into
    ``unknown`` by a naive 'two markers disagree' rule."""
    detection = qp.detect_scheme_detail("DeepSeek-R1-UD-IQ2_M.gguf")
    assert detection.scheme is DYNAMIC
    assert len(detection.reasons) == 2, detection.reasons


# =============================================================================================
# Classification — negatives, which are the ones that keep the module honest
# =============================================================================================
@pytest.mark.parametrize(
    "filename",
    [
        # The single most important case in this file: an ordinary, unmarked, extremely common
        # filename. `plain` here would be an invention — plenty of unmarked files are calibrated.
        "Qwen3-4B-Q4_K_M.gguf",
        "Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf",
        "model.gguf",
        "Mistral-7B-Instruct-v0.3-Q5_K_S.gguf",
        # 'Yi-1.5' contains the characters of an 'i1' marker in a different order and a '1.5' that
        # is a model version. Neither may fire.
        "Yi-1.5-9B-Chat-Q4_K_M.gguf",
        "",
    ],
)
def test_unmarked_files_are_unknown_and_never_plain(filename):
    scheme = qp.detect_scheme(filename)
    assert scheme is UNKNOWN
    assert scheme is not PLAIN


def test_the_upstream_q3_k_l_format_is_not_a_dynamic_marker():
    """``Q3_K_L`` is llama.cpp's own name, not a publisher's per-tensor mix.

    The dynamic rule keys on a ``_L``/``_XL`` suffix beyond an upstream format name, so it MUST
    consult the registry before firing. Without that check every stock Q3_K_L download in the world
    would be credited with a scheme it does not have — and at 4.27 bpw the inflated prior would be
    quietly wrong rather than loudly wrong."""
    assert fq.has("Q3_K_L")  # the premise: it really is an upstream name
    assert qp.detect_scheme("Meta-Llama-3.1-8B-Instruct-Q3_K_L.gguf") is UNKNOWN


def test_contradictory_filename_markers_resolve_to_unknown():
    """Both 'static' and 'imat' in one name: nobody should be making a claim about this file.

    Resolving to the flattering reading would be the fabrication; resolving to ``plain`` would be a
    different one. ``unknown`` is the only honest answer, and it costs nothing — plain and unknown
    earn the identical multiplier."""
    detection = qp.detect_scheme_detail("Model-static-imat-Q4_K_M.gguf")
    assert detection.scheme is UNKNOWN
    assert detection.basis == "filename"
    assert all("conflicting" in r for r in detection.reasons), detection.reasons


def test_a_contradiction_stops_the_ladder_instead_of_falling_through():
    """A contradictory filename is not "no evidence" — a weaker level must not break the tie.

    If the card were allowed to decide here, a repo-wide 'imatrix' blurb would override a file that
    explicitly says it is static, which is precisely backwards."""
    detection = qp.detect_scheme_detail(
        "Model-static-imat-Q4_K_M.gguf",
        {"card": "All quants made using an importance matrix."},
    )
    assert detection.scheme is UNKNOWN
    assert detection.basis == "filename"


def test_detection_never_raises_on_junk_input():
    """A classifier that raises on an odd listing entry gets wrapped in a bare except by its caller.

    Degrade to ``unknown`` with a reason instead."""
    for junk in (None, 123, object(), b"bytes", {"nothing": "useful"}):
        assert qp.detect_scheme(junk) is UNKNOWN


# =============================================================================================
# Classification — repo listing and card evidence
# =============================================================================================
def test_an_imatrix_sibling_classifies_an_unmarked_file():
    """The common real case: bartowski-style repos where the FILES carry no marker but the
    calibration data sits right there in the listing."""
    detection = qp.detect_scheme_detail(mf("Model-Q4_K_M.gguf"),
                                        ["Model-Q4_K_M.gguf", "imatrix.dat", "README.md"])
    assert detection.scheme is IMATRIX
    assert detection.basis == "repo"
    assert "imatrix.dat" in detection.reasons[0]


def test_a_gguf_only_listing_does_not_imply_plain():
    """``HubClient.list_files`` defaults to ``gguf_only=True``, which filters ``imatrix.dat`` out.

    So "no imatrix sibling" usually means "we did not ask for it". Reading that as evidence of an
    uncalibrated build would turn a listing flag into a quality claim."""
    scheme = qp.detect_scheme(mf("Model-Q4_K_M.gguf"),
                              [mf("Model-Q4_K_M.gguf"), mf("Model-Q5_K_M.gguf")])
    assert scheme is UNKNOWN
    assert scheme is not PLAIN


def test_the_raw_model_info_payload_shape_is_accepted():
    """``HubClient.get_model`` returns ``{"siblings": [{"rfilename": ...}]}``; that must work as-is,
    because forcing every caller to reshape it is how a signal ends up unused."""
    payload = {
        "id": "acme/Model-GGUF",
        "siblings": [{"rfilename": "Model-Q4_K_M.gguf"}, {"rfilename": "imatrix_unsloth.dat"}],
    }
    assert qp.detect_scheme(mf("Model-Q4_K_M.gguf"), payload) is IMATRIX


def test_a_one_shot_iterable_listing_is_accepted():
    """Callers hold listings in whatever shape they got them; a generator must not silently mean
    'no evidence'."""
    listing = (name for name in ("Model-Q4_K_M.gguf", "imatrix.dat"))
    assert qp.detect_scheme(mf("Model-Q4_K_M.gguf"), listing) is IMATRIX


def test_another_files_per_file_marker_is_not_repo_wide_evidence():
    """A sibling named ``Model-imat-Q5_K_M.gguf`` describes THAT file, not this one.

    The sibling rule requires the literal word 'imatrix' as its own filename component, so a
    repo that mixes calibrated and uncalibrated files cannot launder one file's marker onto
    another's."""
    listing = ["Model-Q4_K_M.gguf", "Model-imat-Q5_K_M.gguf"]
    assert qp.detect_scheme(mf("Model-Q4_K_M.gguf"), listing) is UNKNOWN


def test_card_prose_can_classify_when_nothing_else_does():
    assert qp.detect_scheme(mf("Model-Q4_K_M.gguf"),
                            {"card": "All quants made using an importance matrix."}) is IMATRIX
    assert qp.detect_scheme(mf("Model-Q4_K_M.gguf"),
                            {"card": "These are static quants of Foo-7B."}) is PLAIN
    assert qp.detect_scheme(mf("Model-Q4_K_M.gguf"),
                            {"card": "Unsloth Dynamic 2.0 quants of Foo."}) is DYNAMIC


def test_the_card_that_points_at_another_repo_does_not_become_an_imatrix_claim():
    """The exact prose of an uncalibrated repo: "static quants ... imatrix quants are available at".

    A substring search for 'imatrix' would classify every one of those repos as calibrated — a
    silent, repo-wide quality inflation from a sentence that says the opposite. Matching both
    phrases makes the card contradictory, which resolves to ``unknown``: not the most informative
    answer available, but the safe one, and free."""
    card = {"card": "static quants of Foo-7B. weighted/imatrix quants are available at acme/Bar."}
    assert qp.detect_scheme(mf("Model-Q4_K_M.gguf"), card) is not IMATRIX
    assert qp.detect_scheme(mf("Model-Q4_K_M.gguf"), card) is UNKNOWN


def test_the_filename_outranks_the_repo_and_the_card():
    """Precedence, because the filename is the only statement about THIS file."""
    card = {"card": "These are static quants of Foo-7B.", "siblings": []}
    assert qp.detect_scheme("Model-UD-Q4_K_XL.gguf", card) is DYNAMIC
    detection = qp.detect_scheme_detail(mf("Model-IQ2_M.gguf"), card)
    assert detection.scheme is IMATRIX
    assert detection.basis == "filename"


def test_basis_reports_which_level_decided():
    assert qp.detect_scheme_detail("Model-UD-Q4_K_XL.gguf").basis == "filename"
    assert qp.detect_scheme_detail(mf("m-Q4_K_M.gguf"), ["imatrix.dat"]).basis == "repo"
    assert qp.detect_scheme_detail(mf("m-Q4_K_M.gguf"), {"card": "imatrix"}).basis == "card"
    detection = qp.detect_scheme_detail("m-Q4_K_M.gguf")
    assert detection.basis == "none"
    assert detection.reasons and "not evidence" in detection.reasons[0]


# =============================================================================================
# The adjustment curve
# =============================================================================================
def test_the_adjustment_is_large_at_two_bits():
    """At 2 bits the quantization error IS the model's behaviour, so how it is allocated dominates.

    This is the number that pays for the whole module on a 6 GB box, where the realistic choice is
    between 2- and 3-bit files. Asserted in two bands, because the effect is a curve and not a step:
    full strength at and below 2.06 bpw, and still worth several percent across the rest of the
    sub-3-bit range."""
    for profile in [q for q in fq.QUANTS.values() if q.bits_per_weight <= 2.06]:
        dynamic, _ = qp.quality_adjustment(profile.name, DYNAMIC)
        imatrix, _ = qp.quality_adjustment(profile.name, IMATRIX)
        assert dynamic >= 1.11, (profile.name, dynamic)
        assert imatrix >= 1.07, (profile.name, imatrix)
    for profile in [q for q in fq.QUANTS.values() if q.bits_per_weight < 3.0]:
        dynamic, _ = qp.quality_adjustment(profile.name, DYNAMIC)
        assert dynamic >= 1.05, (profile.name, dynamic)


def test_the_adjustment_is_negligible_at_six_bits_and_above():
    """By 6 bpw every scheme is close to the fp16 original; claiming a difference would be claiming
    to resolve something ForgeLoop cannot. Not zero — a hard cutoff would put a discontinuity in the
    middle of the k-quant range — but under half a percent, i.e. invisible in a ranking."""
    tall = [q for q in fq.QUANTS.values() if q.bits_per_weight >= 6.0]
    assert tall, "the registry must still contain 6+ bpw formats"
    for profile in tall:
        for scheme in (DYNAMIC, IMATRIX):
            multiplier, sentence = qp.quality_adjustment(profile.name, scheme)
            assert 1.0 <= multiplier < 1.005, (profile.name, scheme, multiplier)
            assert "no meaningful adjustment" in sentence


def test_the_two_bit_and_six_bit_adjustments_differ_by_an_order_of_magnitude():
    """The point of the module, stated as one assertion: this is a bit-depth-scaled effect, not a
    flat family bonus. A flat bonus is what quant.py deliberately refused to encode."""
    low, _ = qp.quality_adjustment("IQ2_XXS", DYNAMIC)
    high, _ = qp.quality_adjustment("Q6_K", DYNAMIC)
    assert (low - 1.0) > 10 * (high - 1.0)


def test_the_adjustment_decreases_monotonically_with_bits_per_weight():
    """Monotone by construction (one decaying curve), asserted so a future edit that hand-writes a
    per-format table cannot quietly break it."""
    for scheme in (DYNAMIC, IMATRIX):
        ordered = sorted(fq.QUANTS.values(), key=lambda q: q.bits_per_weight)
        values = [qp.quality_adjustment(q.name, scheme)[0] for q in ordered]
        assert values == sorted(values, reverse=True), scheme


def test_plain_and_unknown_are_exactly_one_everywhere():
    """Plain is the REFERENCE (quant.py's prior already describes an ordinary build), not a penalty;
    unknown earns nothing because ForgeLoop could not verify it. They are equal on purpose: that is
    what makes ``detect_scheme``'s willingness to answer 'unknown' cost the user nothing."""
    for name in fq.QUANT_NAMES:
        assert qp.quality_adjustment(name, PLAIN)[0] == 1.0
        assert qp.quality_adjustment(name, UNKNOWN)[0] == 1.0


def test_adjustment_weight_is_the_documented_curve():
    assert qp.adjustment_weight(2.0) == 1.0
    assert qp.adjustment_weight(1.5) == 1.0          # clamped at and below the full-strength point
    assert qp.adjustment_weight(6.0) == pytest.approx(qp.NEGLIGIBLE_FRACTION, abs=1e-6)
    assert qp.adjustment_weight(4.0) == pytest.approx(0.1414, abs=5e-4)
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            qp.adjustment_weight(bad)


def test_adjusted_quality_stays_in_range_and_never_falls_below_the_prior():
    for name in fq.QUANT_NAMES:
        prior = fq.get(name).quality_prior
        for scheme in QuantScheme:
            value = qp.adjusted_quality(name, scheme)
            assert 0.0 <= value <= 1.0, (name, scheme, value)
            assert value >= round(prior, 4) - 1e-9, (name, scheme, value, prior)


def test_the_adjustment_can_outrank_the_next_rung_up_at_the_bottom_of_the_ladder():
    """Documented, intended, and the reason detect_scheme gives up so readily.

    A dynamic 2.06 bpw file scoring above a plain 2.31 bpw one is the free-quality move the module
    exists to make; it is also exactly what a misclassification would do wrongly."""
    assert qp.adjusted_quality("IQ2_XXS", DYNAMIC) > qp.adjusted_quality("IQ2_XS", PLAIN)
    # ...and it is small enough that it cannot leap a whole bit.
    assert qp.adjusted_quality("IQ2_XXS", DYNAMIC) < qp.adjusted_quality("IQ3_XXS", PLAIN)


def test_unknown_quant_and_unknown_scheme_raise_rather_than_degrade():
    """A silently dropped adjustment is a bug nobody would ever see."""
    with pytest.raises(KeyError) as excinfo:
        qp.quality_adjustment("Q4_KM", DYNAMIC)
    assert "Did you mean" in str(excinfo.value)
    with pytest.raises(ValueError) as excinfo:
        qp.quality_adjustment("Q4_K_M", "imat")
    assert "imatrix" in str(excinfo.value)


def test_the_adjustment_is_deterministic():
    for name in ("IQ2_M", "Q4_K_M", "Q6_K"):
        for scheme in QuantScheme:
            first = qp.quality_adjustment(name, scheme)
            assert first == qp.quality_adjustment(name, scheme)


# =============================================================================================
# Nothing claims a measurement
# =============================================================================================
def test_nothing_is_measured_by_default():
    """The state every shipped run is in: ForgeLoop has evaluated no (quant, scheme) pair."""
    assert qp.MEASURED_ADJUSTMENTS == {}
    assert qp.is_measured("IQ2_M", IMATRIX) is False
    assert qp.measured_adjustment("IQ2_M", IMATRIX) is None


def test_no_adjustment_sentence_claims_evidence_it_does_not_have():
    """Every sentence, for every quant, for every scheme: hedged, and free of the vocabulary of
    measurement. The uppercase ``MEASURED`` token is the module's own sentinel and must appear
    nowhere while nothing has been measured."""
    for name in fq.QUANT_NAMES:
        for scheme in QuantScheme:
            _, sentence = qp.quality_adjustment(name, scheme)
            low = sentence.lower()
            for word in CLAIM_WORDS:
                assert word not in low, (name, scheme, word, sentence)
            assert "MEASURED" not in sentence
            assert ("estimated" in low or "prior" in low or "no adjustment" in low), sentence


def test_explanations_are_hedged_too():
    """``explain`` is the line a user reads while choosing a download, so it carries the same rule."""
    for scheme in QuantScheme:
        text = qp.explain("Model-Q4_K_M.gguf", scheme)
        low = text.lower()
        for word in CLAIM_WORDS:
            assert word not in low, (scheme, word, text)
    assert "prior" in qp.explain("m.gguf", DYNAMIC).lower()
    assert "prior" in qp.explain("m.gguf", IMATRIX).lower()


# =============================================================================================
# The measurement seam
# =============================================================================================
def test_the_measured_seam_replaces_the_prior_for_exactly_one_pair(restore_measurements):
    record = qp.set_measured_adjustment("IQ2_M", IMATRIX, 1.09, "forgeloop bench 2026-08-29")
    assert record.quant == "IQ2_M" and record.scheme is IMATRIX

    multiplier, sentence = qp.quality_adjustment("IQ2_M", IMATRIX)
    assert multiplier == 1.09
    assert "MEASURED" in sentence
    assert "forgeloop bench 2026-08-29" in sentence
    assert qp.is_measured("IQ2_M", IMATRIX) is True

    # ...and NOTHING else moved: not the other scheme at the same quant, not the same scheme at a
    # neighbouring bit depth. A measurement does not generalize itself across the curve, because
    # the size of the effect depending on bit depth is the module's whole thesis.
    assert qp.is_measured("IQ2_M", DYNAMIC) is False
    assert "MEASURED" not in qp.quality_adjustment("IQ2_M", DYNAMIC)[1]
    assert "MEASURED" not in qp.quality_adjustment("IQ2_S", IMATRIX)[1]
    assert qp.quality_adjustment("IQ2_S", IMATRIX)[0] < 1.09


def test_a_measured_multiplier_flows_into_adjusted_quality(restore_measurements):
    before = qp.adjusted_quality("IQ2_M", IMATRIX)
    qp.set_measured_adjustment("IQ2_M", IMATRIX, 1.20, "held-out task pass-rate")
    after = qp.adjusted_quality("IQ2_M", IMATRIX)
    assert after > before
    assert after == pytest.approx(round(fq.get("IQ2_M").quality_prior * 1.20, 4))


def test_a_measurement_may_be_overwritten_by_a_better_one(restore_measurements):
    qp.set_measured_adjustment("IQ2_M", IMATRIX, 1.09, "first pass")
    qp.set_measured_adjustment("IQ2_M", IMATRIX, 1.04, "larger eval, second pass")
    assert qp.quality_adjustment("IQ2_M", IMATRIX)[0] == 1.04
    assert "larger eval" in qp.quality_adjustment("IQ2_M", IMATRIX)[1]


def test_the_seam_refuses_input_that_would_launder_a_guess(restore_measurements):
    # Unattributed: indistinguishable from a prior, which defeats the point of the seam.
    with pytest.raises(ValueError, match="source"):
        qp.set_measured_adjustment("IQ2_M", IMATRIX, 1.09, "   ")
    # There is nothing to measure about a file whose scheme could not be determined.
    with pytest.raises(ValueError, match="nothing to measure"):
        qp.set_measured_adjustment("IQ2_M", UNKNOWN, 1.09, "somewhere")
    # A multiplier, not a percentage and not a perplexity ratio.
    for bad in (9.0, 0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="multiplier"):
            qp.set_measured_adjustment("IQ2_M", IMATRIX, bad, "somewhere")
    with pytest.raises(KeyError):
        qp.set_measured_adjustment("NOPE_K_M", IMATRIX, 1.09, "somewhere")
    assert qp.MEASURED_ADJUSTMENTS == {}, "a rejected call must leave no partial state"


# =============================================================================================
# prefer()
# =============================================================================================
def test_prefer_puts_the_better_characterized_scheme_first_at_equal_size():
    """The free-quality move: four ~17.3 GB files of one model, ordered by how well characterized
    they are rather than by whatever order the API happened to list them in."""
    plain = mf("Model-static-Q4_K_M.gguf", 17_100_000_000)
    unknown = mf("Model-Q4_K_M.gguf", 17_280_000_000)
    imatrix = mf("Model.i1-Q4_K_M.gguf", 17_300_000_000)
    dynamic = mf("Model-UD-Q4_K_XL.gguf", 17_500_000_000)

    ordered = qp.prefer([unknown, plain, dynamic, imatrix])
    assert [f.filename for f in ordered] == [
        dynamic.filename, imatrix.filename, plain.filename, unknown.filename
    ]


def test_prefer_never_moves_a_smaller_file_ahead_of_a_larger_one():
    """The failure this guards against is handing the user a different download than they asked for.

    A 9 GB dynamic file is not a substitute for a 17 GB one, however well characterized it is; the
    size ladder belongs to the planner, and ``prefer`` only breaks ties inside it."""
    big = mf("Model-Q4_K_M.gguf", 17_280_000_000)
    mid = mf("Model-i1-IQ3_M.gguf", 13_000_000_000)
    small = mf("Model-UD-IQ2_M.gguf", 9_000_000_000)
    files = [big, mid, small]

    ordered = qp.prefer(files)
    assert ordered == files
    # Exhaustively: no pair of differently-sized files is inverted, in either input order.
    for candidate in (files, list(reversed(files))):
        result = qp.prefer(candidate)
        for i, a in enumerate(result):
            for b in result[i + 1:]:
                if a.size_bytes != b.size_bytes:
                    assert candidate.index(a) < candidate.index(b), (a.filename, b.filename)


def test_prefer_groups_by_a_tight_size_window():
    """5% is chosen against the quant ladder itself — Q4_K_S and Q4_K_M are 5.5% apart — so the
    window can never call two genuinely different rungs 'the same size' and let a scheme preference
    override half a rung of real precision."""
    near_a = mf("Model-Q4_K_M.gguf", 100_000_000)          # unknown
    near_b = mf("Model-UD-Q4_K_XL.gguf", 96_000_000)       # dynamic, 4% smaller -> same group
    assert [f.filename for f in qp.prefer([near_a, near_b])] == [near_b.filename, near_a.filename]

    far_a = mf("Model-Q4_K_M.gguf", 100_000_000)
    far_b = mf("Model-UD-Q4_K_XL.gguf", 90_000_000)        # 10% smaller -> a different rung
    assert qp.prefer([far_a, far_b]) == [far_a, far_b]


def test_prefer_does_not_chain_a_run_of_small_steps_into_one_big_group():
    """Anchored clustering, not chained: a group spans at most the tolerance FROM ITS LARGEST
    member, so no group can ever be wider than 5%.

    Neighbour-to-neighbour chaining would merge this whole ladder of ~3% steps into one 8%-wide
    group and let the dynamic file at the bottom march to the front — which is exactly the "you
    asked for 100 GB and got 92" failure ``prefer`` must never produce. Here the ladder breaks into
    {100, 97} and {94.5, 92}: the dynamic file wins its own group and goes no further."""
    a = mf("A-Q4_K_M.gguf", 100_000_000)
    b = mf("B-Q4_K_M.gguf", 97_000_000)
    c = mf("C-Q4_K_M.gguf", 94_500_000)
    d = mf("D-UD-Q4_K_XL.gguf", 92_000_000)                # dynamic, but 8% below the largest
    ordered = qp.prefer([a, b, c, d])
    assert ordered[0] is a, "nothing 8% smaller may reach the front"
    assert [f.filename for f in ordered] == [a.filename, b.filename, d.filename, c.filename]


def test_prefer_is_deterministic_and_idempotent():
    files = [
        mf("Model-UD-Q4_K_XL.gguf", 17_500_000_000),
        mf("Model-Q4_K_M.gguf", 17_280_000_000),
        mf("Model.i1-Q4_K_M.gguf", 17_300_000_000),
        mf("Model-static-Q4_K_M.gguf", 17_100_000_000),
    ]
    once = qp.prefer(files)
    assert qp.prefer(files) == once
    assert qp.prefer(once) == once
    # Any input permutation of one size group produces the same output ordering.
    assert qp.prefer(list(reversed(files))) == once


def test_prefer_breaks_scheme_ties_on_filename():
    """Two equally-characterized files at the same size need a total order, or the output depends on
    dict iteration or API listing order."""
    b = mf("Model-UD-Q4_K_XL-b.gguf", 17_000_000_000)
    a = mf("Model-UD-Q4_K_XL-a.gguf", 17_000_000_000)
    assert [f.filename for f in qp.prefer([b, a])] == [a.filename, b.filename]


def test_prefer_leaves_unknown_sizes_alone():
    """A size of 0 means 'cannot be compared', so such a file is its own group and never moves.

    Silently treating unknown as 0 bytes and grouping them together would let a file whose size the
    API failed to report be reordered against anything at all."""
    files = [mf("Model-Q4_K_M.gguf", 0), mf("Model-UD-Q4_K_XL.gguf", 0)]
    assert qp.prefer(files) == files


def test_prefer_preserves_the_objects_and_the_multiset():
    files = [
        mf("Model-Q4_K_M.gguf", 17_280_000_000),
        mf("Model-UD-Q4_K_XL.gguf", 17_500_000_000),
        mf("Model-IQ2_M.gguf", 9_000_000_000),
    ]
    ordered = qp.prefer(files)
    assert len(ordered) == len(files)
    assert {id(f) for f in ordered} == {id(f) for f in files}, "prefer must not copy candidates"


def test_prefer_handles_trivial_inputs():
    assert qp.prefer([]) == []
    single = [mf("Model-Q4_K_M.gguf")]
    assert qp.prefer(single) == single


def test_prefer_passes_repo_evidence_to_every_candidate():
    """One repo listing informs the whole batch — otherwise the sibling signal, which is repo-level
    by nature, could never affect an ordering."""
    listing = ["imatrix.dat", "Model-Q4_K_M.gguf", "Model-static-Q4_K_M.gguf"]
    calibrated = mf("Model-Q4_K_M.gguf", 17_280_000_000)
    static = mf("Model-static-Q4_K_M.gguf", 17_300_000_000)
    ordered = qp.prefer([static, calibrated], listing)
    assert [f.filename for f in ordered] == [calibrated.filename, static.filename]


def test_prefer_accepts_bare_filenames():
    """Sizes are unknown for bare strings, so nothing reorders — but nothing raises either, which is
    what lets a caller pass whatever listing it happens to be holding."""
    names = ["Model-Q4_K_M.gguf", "Model-UD-Q4_K_XL.gguf"]
    assert qp.prefer(names) == names


def test_prefer_permutes_only_within_a_size_group_when_sizes_interleave():
    """The documented invariant: output position i holds a file from the SAME size group as input
    position i. On a size-ordered list (the normal input) that is exactly 'no cross-size inversion';
    on an interleaved list the group sequence is still preserved exactly, which is the strongest
    claim a group-local permutation can make."""
    a = mf("A-Q4_K_M.gguf", 10_000_000_000)          # unknown, group 0
    b = mf("B-UD-IQ2_M.gguf", 5_000_000_000)         # dynamic, group 1
    c = mf("C-UD-Q4_K_XL.gguf", 10_000_000_000)      # dynamic, group 0
    ordered = qp.prefer([a, b, c])
    assert [f.filename for f in ordered] == [c.filename, b.filename, a.filename]
    assert ordered[1] is b, "the middle group's single member never moves"


# =============================================================================================
# Prose and the small API surface
# =============================================================================================
def test_explain_names_the_file_and_describes_the_scheme():
    text = qp.explain(mf("subdir/Qwen3-30B-A3B-UD-Q4_K_XL.gguf"), DYNAMIC)
    assert text.startswith("Qwen3-30B-A3B-UD-Q4_K_XL.gguf ")   # basename, not the whole path
    assert "attention" in text and "expert" in text
    unknown_text = qp.explain("model.gguf", UNKNOWN)
    assert "no adjustment" in unknown_text.lower()
    assert "not a worse file" in unknown_text


def test_explain_can_append_the_evidence():
    detection = qp.detect_scheme_detail("Model-UD-Q4_K_XL.gguf")
    text = qp.explain("Model-UD-Q4_K_XL.gguf", detection)
    assert "evidence:" in text
    assert "unsloth" in text.lower()


def test_scheme_coercion_accepts_every_shape_a_caller_holds():
    assert qp.coerce_scheme("IMATRIX") is IMATRIX
    assert qp.coerce_scheme(IMATRIX) is IMATRIX
    assert qp.coerce_scheme(qp.SchemeDetection(scheme=DYNAMIC)) is DYNAMIC
    with pytest.raises(ValueError):
        qp.coerce_scheme("importance-matrix")


def test_the_scheme_enum_serializes_as_a_plain_string():
    """A ``str`` enum, matching ``ExecutionMode`` — so a scheme lands in JSON as ``"imatrix"`` and
    compares equal to a plain string in a config."""
    assert QuantScheme.IMATRIX == "imatrix"
    assert [s.value for s in QuantScheme] == ["plain", "imatrix", "dynamic", "unknown"]
    assert set(qp.SCHEME_NAMES) == {s.value for s in QuantScheme}
    assert set(qp.SCHEME_GAIN) == set(QuantScheme)
    assert set(qp.SCHEME_ORDER) == set(QuantScheme)


def test_the_public_surface_is_exported():
    for name in qp.__all__:
        assert hasattr(qp, name), name
    for name in ("detect_scheme", "quality_adjustment", "prefer", "explain",
                 "set_measured_adjustment"):
        assert name in qp.__all__
