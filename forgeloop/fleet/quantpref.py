"""Quantization SCHEME preference — at a given file size, not every quant file is equal.

:mod:`forgeloop.fleet.quant` answers "what does this format cost, and how good do we believe a
format of that width is?" — and its answer is a function of bits-per-weight ALONE. That is a
deliberate, documented simplification, and this module is the part that was left on the table by it.

Two files can carry the same quant tag, occupy the same bytes, and still differ in how those bytes
were spent:

  * a **plain** quantization applies the format's recipe uniformly, deciding each block's scale from
    the weights themselves and nothing else;
  * an **imatrix** ("importance matrix") quantization first runs a calibration corpus through the
    model, records which weights actually move activations, and lets the quantizer spend its error
    budget where the model is most sensitive. Same layout, same bytes, different rounding decisions;
  * a **dynamic** / "UD"-style quantization goes further and varies the format PER TENSOR — keeping
    the token embedding, the attention tensors and the output head at higher precision while
    compressing the bulk (for a mixture-of-experts, the expert layers, which are most of the model)
    harder than the tag's nominal width.

**Why this matters most exactly where this repo's users live.** The spread between a careful and a
careless quantization is not constant: at 5-6 bits/weight every scheme is close to the fp16 original
and the difference is a rounding error, while at 2-3 bits the quantization error is the dominant
term in the model's behaviour and *how* you allocate it is most of the outcome. Someone fitting a
30B MoE onto a 6 GB card is choosing between 2- and 3-bit files; picking on bits-per-weight alone
throws away free quality for them and almost nothing for a user with a 24 GB card. So the adjustment
this module computes is scaled by bit depth: full strength at and below 2 bpw, ~2% of full strength
by 6 bpw (:func:`adjustment_weight`).

**Everything numeric in here is a PRIOR, exactly as in :mod:`forgeloop.fleet.quant`.** ForgeLoop has
not evaluated a single one of these pairs. No perplexity delta is quoted here, no benchmark is
cited, and no number in this file came from an experiment — they are two documented gain constants
(:data:`SCHEME_GAIN`) and one documented decay curve, anchored to each other and to quant.py's own
prior curve rather than to any external table:

  * the imatrix gain is set so that, at 2 bits, choosing a calibrated file is worth about the same
    as a QUARTER of a bit-per-weight of extra precision on quant.py's prior curve;
  * the dynamic gain is 1.5x that — about a third of a bit at 2 bits — because a dynamic scheme is
    imatrix-calibrated *and* allocates per tensor, so it should be at least as good as imatrix,
    while how much better is genuinely unknown and a dramatic increment would be invention.

:func:`set_measured_adjustment` is the seam a real evaluation lands on, and it mirrors
:func:`forgeloop.fleet.quant.set_measured_quality` on purpose: a measurement replaces the prior for
ONE (quant, scheme) pair — the pair it was actually measured on — and never generalizes itself to
other bit depths. Until then every sentence this module returns labels itself, as "estimated", "a
documented prior" or "no adjustment", and the token ``MEASURED`` (uppercase) appears in an
adjustment sentence **if and only if** a real measurement backs it. That is a machine-checkable
invariant, and ``tests/test_fleet_quantpref.py`` checks it.

**Classification returns ``unknown`` readily, and that is the entire safety story.** A wrong
``imatrix`` verdict inflates a quality prior on the strength of nothing, which is precisely the
fabrication this repo refuses to ship. So:

  * evidence is positive-only. **Absence of a marker is never evidence of a plain file** — most of
    the plain files in the world are named exactly like most of the calibrated ones. It is also
    frequently absence of *listing*: :meth:`forgeloop.fleet.hub.HubClient.list_files` defaults to
    ``gguf_only=True``, which filters ``imatrix.dat`` out of the listing entirely, so "no imatrix
    sibling" often means "we did not ask for it";
  * evidence is read in a fixed precedence — the file's own name, then the repo's file list, then
    the model card — because each level is a less specific statement about *this file*;
  * contradictory evidence at the winning level resolves to ``unknown``, never to the more
    flattering reading;
  * ``plain`` and ``unknown`` get the SAME multiplier (exactly 1.0), so resolving an ambiguity
    conservatively costs the user a sentence and never a byte.

**The markers are publisher conventions, not a standard.** ``UD-`` is unsloth's, ``i1-`` is
mradermacher's, a ``_L``/``_XL`` suffix on a k-quant tag is bartowski's and unsloth's. They are not
registered anywhere, nobody promises to keep them, and a new publisher may collide with them
tomorrow. They are also the only per-file signal that exists. :data:`MARKER_NOTES` documents each
one next to the rule that consumes it so an update is a data edit, not an archaeology exercise.

Honest limits, stated plainly:

  * **A file can be imatrix-calibrated badly.** The calibration corpus matters — a matrix built on
    English wikitext says little about a model that will be asked for Python — and nothing about a
    file discloses which corpus was used. This module cannot see that, so its imatrix verdict means
    "an importance matrix was involved", never "the right one was".
  * **"dynamic" lumps together distinct recipes.** unsloth's UD scheme and bartowski's
    embedding/output-at-f16 mixes are not the same thing and are not equally aggressive. One label
    covers both because ForgeLoop can distinguish them by marker but has measured neither.
  * **The i-quant inference is weakest where it matters least.** An ``IQ*`` tag is taken as evidence
    of an importance matrix; that is close to definitional at IQ1/IQ2/IQ3 and merely usual at
    ``IQ4_XS``/``IQ4_NL`` — where the bit-depth scaling has already shrunk the adjustment to under a
    percent, so being wrong there is nearly free.
  * **The adjustment can reorder rungs, on purpose.** At 2 bits a dynamic file can outrank a plain
    one a quarter of a bit larger. That is the whole point of the module, and it is also the one
    place a misclassification does real damage — which is the argument for how readily
    :func:`detect_scheme` gives up and says ``unknown``.
  * **Nothing here is a claim about speed.** i-quants cost more arithmetic to dequantize than
    k-quants; a per-tensor mix changes which kernels run. Whether any of that is faster on a given
    box is the benchmark stage's question, and this module does not touch it.

Pure stdlib, no I/O, no clock, no randomness: same inputs, same ordering, every run.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from forgeloop.fleet.quant import QuantLike, get as _get_quant, has as _known_quant, parse_quant
from forgeloop.fleet.types import ModelFile
from forgeloop.fleet.util import clamp


# =============================================================================================
# The scheme
# =============================================================================================
class QuantScheme(str, Enum):
    """How a GGUF file's bits were allocated, as far as ForgeLoop can actually tell.

    * ``PLAIN``   — an evenly-applied quantization recipe with no calibration claimed. This is what
                    :mod:`forgeloop.fleet.quant`'s prior curve already describes, so it is the
                    reference point and receives no adjustment.
    * ``IMATRIX`` — quantized against an importance matrix: a calibration pass decided which weights
                    are worth precision. Same bytes, better-spent bytes.
    * ``DYNAMIC`` — per-tensor precision assignment (unsloth's ``UD-``, bartowski's ``_L``/``_XL``
                    mixes): embeddings/attention/output kept higher, the bulk compressed harder.
                    Treated as a superset of ``IMATRIX`` — every dynamic scheme ForgeLoop knows of
                    is also imatrix-calibrated — so ``DYNAMIC`` wins when both markers are present.
    * ``UNKNOWN`` — no verdict. Returned whenever the evidence is missing, ambiguous or
                    contradictory, which is often. It is NOT a synonym for ``PLAIN``: it means
                    "nobody said", and it earns exactly the same (zero) adjustment.

    A ``str`` enum so it serializes as its value and compares equal to a plain string, matching
    :class:`forgeloop.fleet.types.ExecutionMode`."""

    PLAIN = "plain"
    IMATRIX = "imatrix"
    DYNAMIC = "dynamic"
    UNKNOWN = "unknown"


#: Canonical scheme values, in "best characterized first" order. Handy for CLI choices and help.
SCHEME_NAMES: Tuple[str, ...] = (
    QuantScheme.DYNAMIC.value,
    QuantScheme.IMATRIX.value,
    QuantScheme.PLAIN.value,
    QuantScheme.UNKNOWN.value,
)

#: Ordering used by :func:`prefer` within one size group. Higher is preferred. This is an ordering
#: over how well CHARACTERIZED a file is, not a quality measurement: ``PLAIN`` sits above
#: ``UNKNOWN`` despite an identical multiplier because quant.py's own notes point out that an
#: uncalibrated low-bit i-quant "can be much worse than its bpw suggests, and nothing in a filename
#: tells you which you have" — so at equal score, the file whose prior we actually believe applies
#: is shown first. A presentation choice, deliberately documented as one.
SCHEME_ORDER: Dict[QuantScheme, int] = {
    QuantScheme.DYNAMIC: 3,
    QuantScheme.IMATRIX: 2,
    QuantScheme.PLAIN: 1,
    QuantScheme.UNKNOWN: 0,
}


@dataclass
class SchemeDetection:
    """A classification plus WHY — the explanation any UI surfacing this owes the user.

    ``basis`` names the level of evidence that decided it, best first: ``"filename"`` (the file's
    own name — the most specific statement about this file), ``"repo"`` (a sibling in the repo's
    file listing, e.g. ``imatrix.dat``), ``"card"`` (prose on the model card, the weakest), or
    ``"none"`` (nothing said anything). ``reasons`` are human-readable and are meant to be printed
    next to the verdict, in the spirit of :class:`forgeloop.fleet.hub.RepoScore`."""

    scheme: QuantScheme = QuantScheme.UNKNOWN
    basis: str = "none"
    reasons: List[str] = field(default_factory=list)


# =============================================================================================
# The adjustment PRIOR
#
# multiplier(bpw, scheme) = 1 + SCHEME_GAIN[scheme] * adjustment_weight(bpw)
#
# Two constants and one curve, so that the absence of evidence is structural and visible rather
# than buried in a hand-written table that invites the reader to believe someone measured cells.
# Both gains are anchored against quant.py's OWN prior curve (see the module docstring) rather
# than against any external number, which keeps the whole package on one self-consistent scale.
# =============================================================================================

#: Full-strength multiplier gain per scheme, applied at or below :data:`BPW_FULL_STRENGTH` and
#: decayed above it. PRIORS — nothing here was measured.
#:
#: * ``IMATRIX`` 0.08 — at 2.06 bpw this is +7.5%, which on quant.py's curve is worth about a
#:   quarter of a bit-per-weight of extra precision (prior 0.650 -> 0.699, vs 0.706 at 2.31 bpw).
#: * ``DYNAMIC`` 0.12 — 1.5x imatrix, about a third of a bit at 2 bpw. A dynamic scheme is
#:   imatrix-calibrated AND spends per tensor, so it cannot be worse; how much better is unknown,
#:   and 1.5x is a deliberately modest increment rather than a dramatic one.
#: * ``PLAIN`` / ``UNKNOWN`` 0.0 — plain IS the reference the quant.py prior describes, and an
#:   unverified scheme earns nothing. That they are equal is intentional: it makes conservative
#:   classification free.
SCHEME_GAIN: Dict[QuantScheme, float] = {
    QuantScheme.DYNAMIC: 0.12,
    QuantScheme.IMATRIX: 0.08,
    QuantScheme.PLAIN: 0.0,
    QuantScheme.UNKNOWN: 0.0,
}

#: At or below this bits-per-weight the full :data:`SCHEME_GAIN` applies. 2.0 because that is where
#: the quantization error stops being a correction to the model and starts being the model.
BPW_FULL_STRENGTH = 2.0

#: The bits-per-weight at which the gain has decayed to :data:`NEGLIGIBLE_FRACTION` of full. 6.0
#: because at 6+ bits every scheme is close enough to the fp16 original that claiming a difference
#: would be claiming to resolve something ForgeLoop cannot.
BPW_NEGLIGIBLE = 6.0

#: What "negligible" means: 2% of full strength, i.e. a ~0.2% multiplier for a dynamic file at
#: 6 bpw. Small enough to be invisible in a ranking, not zero, because a hard cutoff would put a
#: discontinuity in the middle of the k-quant range where files really do sit either side of it.
NEGLIGIBLE_FRACTION = 0.02

#: Exponential decay rate, DERIVED from the three constants above rather than chosen. Solving
#: exp(-k * (6.0 - 2.0)) = 0.02 gives k ~ 0.978.
_DECAY = -math.log(NEGLIGIBLE_FRACTION) / (BPW_NEGLIGIBLE - BPW_FULL_STRENGTH)

#: Below this, an adjustment is reported as "no meaningful adjustment" in prose. The multiplier is
#: still returned exactly as computed — the threshold governs the SENTENCE, not the arithmetic,
#: because silently snapping a number to 1.0 to make prose tidier is how estimates start lying.
NEGLIGIBLE_MULTIPLIER_EPS = 0.005

#: Two files count as "the same size" for :func:`prefer` when the smaller is within this fraction of
#: the larger. 5% is chosen against the quant ladder itself: the tightest genuinely-different pair
#: in the registry is Q4_K_S (4.58 bpw) vs Q4_K_M (4.83), which are 5.5% apart, so a 5% window is
#: the widest one that still cannot call two different rungs "the same size" and let a scheme
#: preference override half a rung of real precision. Deliberately tight.
EQUAL_SIZE_TOLERANCE = 0.05


def adjustment_weight(bpw: float) -> float:
    """How much of :data:`SCHEME_GAIN` applies at ``bpw`` bits/weight — 1.0 at 2 bits, ~0.02 at 6.

    ``exp(-_DECAY * (bpw - 2))``, clamped to 1.0 at and below 2 bpw. Exported (like
    :func:`forgeloop.fleet.quant.quality_prior_for_bpw`) so a caller working with a format that is
    not in the registry can place it on the same curve instead of guessing a fresh number on a
    different scale.

    The shape encodes one belief and no measurements: the spread between a careful and a careless
    quantization grows as the bit budget shrinks, because at 5-6 bits the quantization error is a
    correction and at 2 bits it is the dominant term. Raises ``ValueError`` on a non-finite or
    non-positive ``bpw`` — there is no sensible weight for "zero bits"."""
    b = float(bpw)
    if not math.isfinite(b) or b <= 0.0:
        raise ValueError(f"adjustment_weight: bpw must be finite and > 0 (got {bpw!r})")
    if b <= BPW_FULL_STRENGTH:
        return 1.0
    return round(math.exp(-_DECAY * (b - BPW_FULL_STRENGTH)), 6)


# =============================================================================================
# The measurement seam
# =============================================================================================
@dataclass
class MeasuredAdjustment:
    """A real evaluation's verdict for ONE (quant, scheme) pair. Created only by
    :func:`set_measured_adjustment`.

    ``multiplier`` is on the same scale as the prior it replaces: a multiplier on
    :attr:`~forgeloop.fleet.types.QuantProfile.quality_prior`, so 1.09 means "9% better than the
    same format quantized plainly". ``source`` is mandatory provenance — an unattributed
    measurement is indistinguishable from a prior, which defeats the point of having a seam."""

    quant: str = ""
    scheme: QuantScheme = QuantScheme.UNKNOWN
    multiplier: float = 1.0
    source: str = ""


#: Measured overrides, keyed ``(canonical quant name, scheme value)``. EMPTY on import and empty in
#: every shipped run: ForgeLoop has evaluated nothing. Mutable on purpose, in the same way
#: :data:`forgeloop.fleet.quant.QUANTS` is; go through :func:`set_measured_adjustment` to write and
#: :func:`measured_adjustment` to read.
MEASURED_ADJUSTMENTS: Dict[Tuple[str, str], MeasuredAdjustment] = {}

# A multiplier outside this range is almost certainly a unit error — someone passing 8.0 for "+8%"
# or a raw perplexity ratio. Rejecting it loudly beats silently scoring a quant off the scale.
_MULTIPLIER_MIN = 0.25
_MULTIPLIER_MAX = 4.0


def set_measured_adjustment(
    quant: QuantLike, scheme: "QuantScheme | str", multiplier: float, source: str
) -> MeasuredAdjustment:
    """Replace the PRIOR adjustment for one (quant, scheme) pair with a MEASURED multiplier.

    The counterpart of :func:`forgeloop.fleet.quant.set_measured_quality`, and deliberately the same
    shape: an evaluation lands at the exact point it was run, one entry at a time, and every other
    entry keeps saying "estimated" until it has its own evidence. In particular a measurement at
    ``IQ2_M`` does NOT generalize to ``IQ4_XS`` — the whole thesis of this module is that the size
    of the effect depends on bit depth, so extrapolating one measurement across the curve would
    re-fabricate exactly what the measurement was supposed to remove.

    ``scheme`` may not be ``UNKNOWN``: there is nothing to measure about a file whose scheme could
    not be determined, and an entry under that key could never be looked up meaningfully.

    ``multiplier`` is validated to be finite and within [0.25, 4.0] — outside that it is a unit
    error, not a result. ``source`` must be non-empty. Returns the stored record; overwriting an
    existing pair is allowed (a better evaluation should win) and replaces it wholesale."""
    profile = _get_quant(quant)
    sch = coerce_scheme(scheme)
    if sch is QuantScheme.UNKNOWN:
        raise ValueError(
            "set_measured_adjustment: scheme must be one of "
            f"{QuantScheme.PLAIN.value}/{QuantScheme.IMATRIX.value}/{QuantScheme.DYNAMIC.value} — "
            "there is nothing to measure about a file whose scheme could not be determined"
        )
    m = float(multiplier)
    if not math.isfinite(m) or not (_MULTIPLIER_MIN <= m <= _MULTIPLIER_MAX):
        raise ValueError(
            f"set_measured_adjustment({profile.name}, {sch.value}): multiplier must be a finite "
            f"float in [{_MULTIPLIER_MIN}, {_MULTIPLIER_MAX}] — it MULTIPLIES a quality prior in "
            f"[0, 1], so 1.09 means '+9%' (got {multiplier!r})"
        )
    src = str(source or "").strip()
    if not src:
        raise ValueError(
            f"set_measured_adjustment({profile.name}, {sch.value}): a non-empty `source` is "
            f"required — an unattributed measurement is just another prior"
        )
    record = MeasuredAdjustment(quant=profile.name, scheme=sch, multiplier=m, source=src)
    MEASURED_ADJUSTMENTS[(profile.name, sch.value)] = record
    return record


def measured_adjustment(
    quant: QuantLike, scheme: "QuantScheme | str"
) -> Optional[MeasuredAdjustment]:
    """The measured record for a (quant, scheme) pair, or ``None`` when it is still a prior."""
    profile = _get_quant(quant)
    return MEASURED_ADJUSTMENTS.get((profile.name, coerce_scheme(scheme).value))


def is_measured(quant: QuantLike, scheme: "QuantScheme | str") -> bool:
    """True when :func:`quality_adjustment` for this pair returns evidence rather than a prior."""
    return measured_adjustment(quant, scheme) is not None


# =============================================================================================
# Marker vocabulary
#
# Every rule below is a PUBLISHER CONVENTION, not a standard. They are gathered here, each next to
# the note that explains it, so that updating one is a data edit.
# =============================================================================================
_SEP = r"[-._ /\\]"
_START = rf"(?:^|{_SEP})"
_END = rf"(?={_SEP}|$)"

#: What each marker means and who uses it — printed in :attr:`SchemeDetection.reasons` and kept
#: here so the rule and its justification cannot drift apart.
MARKER_NOTES: Dict[str, str] = {
    "ud": "an 'UD-' tag (unsloth Dynamic: per-tensor precision, imatrix-calibrated)",
    "xl": "a '_L'/'_XL' suffix beyond the upstream format name (a publisher mix that keeps the "
          "embedding/output tensors above the tag's nominal width)",
    "dynamic_word": "the word 'dynamic' in the filename",
    "i1": "an 'i1-' tag (mradermacher's marker for weighted/imatrix quants)",
    "imat_word": "an 'imat'/'imatrix' tag in the filename",
    "iquant": "an i-quant tag (IQ...), a family built against an importance matrix",
    "static_word": "a 'static' tag in the filename (the usual antonym of an imatrix build)",
    "no_imat": "an explicit 'no-imatrix' tag in the filename",
    "sibling": "an imatrix data file sits beside it in the repo listing",
    "card_imatrix": "the model card says the quants were made with an importance matrix",
    "card_dynamic": "the model card describes a dynamic/per-tensor quantization",
    "card_static": "the model card describes these as static (uncalibrated) quants",
}

# --- filename markers -------------------------------------------------------------------------
# 'UD-Q4_K_XL', 'UD-IQ2_M'. Anchored to a following quant-shaped token so a model whose NAME
# contains "ud" cannot trigger it.
_RE_UD = re.compile(rf"{_START}UD[-_](?=I?Q\d)", re.IGNORECASE)

# 'model.i1-Q4_K_M.gguf'. Same anchoring rule, and for the same reason: "i1" is two very common
# characters, and only "i1" immediately preceding a quant tag is mradermacher's marker.
_RE_I1 = re.compile(rf"{_START}I1{_SEP}(?=I?Q\d)", re.IGNORECASE)

# 'model-Q4_K_M-imat.gguf', 'model.imatrix.Q5_K_M.gguf'.
_RE_IMAT_WORD = re.compile(rf"{_START}I-?MAT(?:RIX)?{_END}", re.IGNORECASE)

# A quant-shaped token ending in '_L' or '_XL'. The capture is validated against the registry
# afterwards, which is load-bearing: 'Q3_K_L' is an UPSTREAM llama.cpp format name, not a publisher
# marker, and reading it as "dynamic" would invent a scheme out of a stock file.
_RE_L_SUFFIX = re.compile(rf"{_START}(I?Q\d[A-Z0-9_]*_(?:XL|L)){_END}", re.IGNORECASE)

_RE_DYNAMIC_WORD = re.compile(rf"{_START}DYNAMIC{_END}", re.IGNORECASE)
_RE_STATIC_WORD = re.compile(rf"{_START}STATIC{_END}", re.IGNORECASE)
_RE_NO_IMAT = re.compile(rf"{_START}NO[-_]?I-?MAT(?:RIX)?{_END}", re.IGNORECASE)

# Anything that still looks like a quant tag once the '_L'/'_XL' is removed.
_RE_QUANT_SHAPED = re.compile(r"^I?Q\d", re.IGNORECASE)

# --- repo-listing markers ---------------------------------------------------------------------
# The imatrix DATA file, not a model file that merely mentions imat in its name. Requiring the
# literal word "imatrix" as its own component keeps 'Model-imat-Q4_K_M.gguf' (another file's
# per-file marker, which says nothing about THIS file) from becoming repo-wide evidence.
_RE_IMATRIX_SIBLING = re.compile(
    r"(?:.*[-._])?imatrix(?:[-._][^/\\]*)?\.(?:dat|gguf|txt|json)$", re.IGNORECASE
)

# --- model-card markers -----------------------------------------------------------------------
_RE_CARD_IMATRIX = re.compile(r"\bi-?matrix\b|\bimportance matrix\b", re.IGNORECASE)
_RE_CARD_DYNAMIC = re.compile(
    r"\bdynamic\s+(?:\d+(?:\.\d+)?\s+)?quant|\bunsloth dynamic\b|\bUD-I?Q\d", re.IGNORECASE
)
_RE_CARD_STATIC = re.compile(
    r"\bstatic quants?\b|\bno imatrix\b|\bwithout an? importance matrix\b", re.IGNORECASE
)

_STRIPPED_SUFFIXES = (".gguf", ".gguf.part", ".bin", ".safetensors")

FileLike = Union[ModelFile, str]

__all__ = [
    "BPW_FULL_STRENGTH", "BPW_NEGLIGIBLE", "EQUAL_SIZE_TOLERANCE", "MARKER_NOTES",
    "MEASURED_ADJUSTMENTS", "NEGLIGIBLE_FRACTION", "NEGLIGIBLE_MULTIPLIER_EPS", "SCHEME_GAIN",
    "SCHEME_NAMES", "SCHEME_ORDER",
    "MeasuredAdjustment", "QuantScheme", "SchemeDetection",
    "adjusted_quality", "adjustment_weight", "coerce_scheme", "detect_scheme",
    "detect_scheme_detail", "explain", "is_measured", "measured_adjustment", "prefer",
    "quality_adjustment", "set_measured_adjustment",
]


# =============================================================================================
# Coercion helpers — every public entry point is liberal about what it is handed
# =============================================================================================
def coerce_scheme(scheme: "QuantScheme | SchemeDetection | str") -> QuantScheme:
    """Normalize a scheme argument to a :class:`QuantScheme`.

    Accepts the enum, a :class:`SchemeDetection` (so a caller can pass a detection result straight
    through without unwrapping it), or a case-insensitive string. Raises ``ValueError`` naming the
    valid values — a typo'd ``"imat"`` must not silently become ``UNKNOWN`` and quietly delete an
    adjustment the caller expected."""
    if isinstance(scheme, SchemeDetection):
        return scheme.scheme
    if isinstance(scheme, QuantScheme):
        return scheme
    text = str(scheme or "").strip().lower()
    try:
        return QuantScheme(text)
    except ValueError:
        raise ValueError(
            f"unknown quantization scheme {scheme!r} — expected one of {', '.join(SCHEME_NAMES)}"
        ) from None


def _filename_of(file: Any) -> str:
    """The path/name out of a :class:`~forgeloop.fleet.types.ModelFile`, a plain string, or a
    mapping with the Hub's own key names. Anything else yields ``""``, which classifies as
    ``UNKNOWN`` rather than raising — a listing with one odd entry should degrade, not explode."""
    if isinstance(file, str):
        return file
    if isinstance(file, Mapping):
        for key in ("filename", "rfilename", "path", "name"):
            val = file.get(key)
            if isinstance(val, str) and val:
                return val
        return ""
    val = getattr(file, "filename", None)
    return val if isinstance(val, str) else ""


def _size_of(file: Any) -> int:
    """The byte size of a candidate, or 0 when it is unknown/unparseable.

    0 means "cannot be compared by size", and :func:`prefer` treats such a file as its own size
    group so it is never reordered against anything."""
    if isinstance(file, Mapping):
        raw = file.get("size_bytes", file.get("size"))
    else:
        raw = getattr(file, "size_bytes", None)
    try:
        n = int(raw)
    except (TypeError, ValueError):
        return 0
    return n if n > 0 else 0


def _basename(path: str) -> str:
    """Last path component, for display. Splits on both separators — the fleet is cross-platform
    and a Hub path is always ``/`` even on Windows."""
    return re.split(r"[\\/]+", str(path or ""))[-1]


def _strip_ext(text: str) -> str:
    """Drop one known weights extension so a trailing tag ends at a boundary. Mirrors
    :mod:`forgeloop.fleet.quant`'s own rule, and for the same reason."""
    low = text.lower()
    for suffix in _STRIPPED_SUFFIXES:
        if low.endswith(suffix):
            return text[: -len(suffix)]
    return text


def _repo_view(repo_info: Any) -> Tuple[List[str], str]:
    """Normalize whatever the caller had into ``(filenames, card_text)``.

    Deliberately liberal, because there are three shapes in this codebase that all legitimately
    mean "the repo": the raw :meth:`forgeloop.fleet.hub.HubClient.get_model` payload (a mapping with
    ``siblings``), the :meth:`~forgeloop.fleet.hub.HubClient.list_files` result (a sequence of
    :class:`~forgeloop.fleet.types.ModelFile`), and a bare list of filenames. ``None`` and anything
    unrecognized yield ``([], "")``, i.e. no evidence — never an error, because a classifier that
    raises on an odd payload is a classifier that gets wrapped in a bare ``except`` by its caller.

    Card text is collected from the string fields a card could plausibly arrive in (``card``,
    ``readme``, ``description``, ``model_card``) plus ``tags``. NOTE that ``get_model`` does not
    return the README today, so card evidence only fires when a caller fetched it separately —
    another reason the absence of card evidence proves nothing."""
    if repo_info is None:
        return ([], "")
    names: List[str] = []
    chunks: List[str] = []

    def _add_entries(entries: Any) -> None:
        if not isinstance(entries, (list, tuple, set, frozenset)):
            return
        for entry in entries:
            name = _filename_of(entry)
            if name:
                names.append(name)

    if isinstance(repo_info, Mapping):
        for key in ("siblings", "files", "filenames"):
            _add_entries(repo_info.get(key))
        for key in ("card", "readme", "model_card", "modelCard", "description"):
            val = repo_info.get(key)
            if isinstance(val, str) and val:
                chunks.append(val)
        card_data = repo_info.get("cardData")
        if isinstance(card_data, str):
            chunks.append(card_data)
        elif isinstance(card_data, Mapping):
            for val in card_data.values():
                if isinstance(val, str):
                    chunks.append(val)
        tags = repo_info.get("tags")
        if isinstance(tags, (list, tuple, set, frozenset)):
            chunks.extend(t for t in tags if isinstance(t, str))
    elif isinstance(repo_info, str):
        chunks.append(repo_info)
    elif isinstance(repo_info, (list, tuple, set, frozenset)):
        _add_entries(repo_info)
    elif hasattr(repo_info, "__iter__"):
        # A generator or another one-shot iterable. Materialized once; a caller who hands the same
        # exhausted generator to two calls gets no evidence the second time, which is the caller's
        # bug and not one worth defending against by caching.
        _add_entries(list(repo_info))

    return (names, "\n".join(chunks))


# =============================================================================================
# Classification
# =============================================================================================
def _resolve(markers: Dict[QuantScheme, List[str]]) -> Tuple[Optional[QuantScheme], List[str]]:
    """Turn one level's marker set into a verdict, or ``None`` for "this level said nothing".

    Three rules, in order:

    1. Nothing found -> ``None``, and the caller falls through to the next, weaker level.
    2. ``PLAIN`` alongside ``IMATRIX``/``DYNAMIC`` -> ``UNKNOWN``. Contradictory evidence at one
       level is resolved conservatively and the caller must NOT fall through: a file that says both
       "static" and "imat" is a file nobody should be making claims about, and letting a weaker
       level break the tie would be picking the flattering reading on a coin flip.
    3. Otherwise the strongest marker wins, and ``DYNAMIC`` beats ``IMATRIX`` rather than
       conflicting with it — every dynamic scheme ForgeLoop knows of is imatrix-calibrated too, so
       both markers on one file is agreement, not contradiction."""
    found = {s: r for s, r in markers.items() if r}
    if not found:
        return (None, [])
    positive = [s for s in (QuantScheme.DYNAMIC, QuantScheme.IMATRIX) if s in found]
    if QuantScheme.PLAIN in found and positive:
        reasons = [f"conflicting evidence: {r}" for s in found for r in found[s]]
        return (QuantScheme.UNKNOWN, sorted(reasons))
    if positive:
        winner = positive[0]
        reasons = list(found[winner])
        if winner is QuantScheme.DYNAMIC and QuantScheme.IMATRIX in found:
            reasons.extend(found[QuantScheme.IMATRIX])
        return (winner, reasons)
    return (QuantScheme.PLAIN, list(found[QuantScheme.PLAIN]))


def _filename_markers(filename: str, quant_tag: Optional[str]) -> Dict[QuantScheme, List[str]]:
    """Markers carried by the file's own name — the most specific statement about this file.

    The whole path is searched, not just the basename, because the quant-as-subfolder layout
    (``UD-Q4_K_XL/model-00001-of-00002.gguf``) is real and puts the only marker in a directory
    component. Extensions are stripped first so a trailing tag ends at a boundary."""
    text = _strip_ext(str(filename or "").strip())
    out: Dict[QuantScheme, List[str]] = {s: [] for s in QuantScheme}
    if not text:
        return out

    if _RE_UD.search(text):
        out[QuantScheme.DYNAMIC].append(MARKER_NOTES["ud"])
    if _RE_DYNAMIC_WORD.search(text):
        out[QuantScheme.DYNAMIC].append(MARKER_NOTES["dynamic_word"])
    match = _RE_L_SUFFIX.search(text)
    if match:
        suffixed = match.group(1).upper()
        base = suffixed[:-3] if suffixed.endswith("_XL") else suffixed[:-2]
        # 'Q3_K_L' is upstream llama.cpp, NOT a publisher mix: a known registry name is never a
        # dynamic marker, however much its suffix looks like one.
        if not _known_quant(suffixed) and _RE_QUANT_SHAPED.match(base):
            out[QuantScheme.DYNAMIC].append(MARKER_NOTES["xl"])

    if _RE_I1.search(text):
        out[QuantScheme.IMATRIX].append(MARKER_NOTES["i1"])
    if _RE_IMAT_WORD.search(text) and not _RE_NO_IMAT.search(text):
        out[QuantScheme.IMATRIX].append(MARKER_NOTES["imat_word"])
    tag = quant_tag or parse_quant(text)
    if tag and _known_quant(tag) and _get_quant(tag).family == "i":
        out[QuantScheme.IMATRIX].append(MARKER_NOTES["iquant"])

    if _RE_STATIC_WORD.search(text):
        out[QuantScheme.PLAIN].append(MARKER_NOTES["static_word"])
    if _RE_NO_IMAT.search(text):
        out[QuantScheme.PLAIN].append(MARKER_NOTES["no_imat"])
    return out


def _repo_markers(filenames: Sequence[str]) -> Dict[QuantScheme, List[str]]:
    """Markers carried by the repo's file LISTING — repo-level, so weaker than the filename.

    One rule: an imatrix data file sitting beside the weights. It is strong evidence that the repo's
    quants were calibrated, and it is the signal that catches the common case where the model files
    themselves carry no marker at all.

    Its absence is worth nothing, and that is not pedantry:
    :meth:`forgeloop.fleet.hub.HubClient.list_files` filters to ``*.gguf`` by default, so an
    ``imatrix.dat`` is invisible in the listing most callers already have."""
    out: Dict[QuantScheme, List[str]] = {s: [] for s in QuantScheme}
    for name in filenames:
        if _RE_IMATRIX_SIBLING.search(_basename(name)):
            out[QuantScheme.IMATRIX].append(f"{MARKER_NOTES['sibling']} ({_basename(name)})")
            break
    return out


def _card_markers(card: str) -> Dict[QuantScheme, List[str]]:
    """Markers in the model card's prose — repo-level AND unstructured, so the weakest evidence.

    The failure mode this is written around is real and common: a card for an uncalibrated repo
    that says "static quants of X; weighted/imatrix quants are available at Y" mentions an imatrix
    while asserting the opposite about its own files. Matching both phrases makes that card
    CONTRADICTORY, which :func:`_resolve` turns into ``UNKNOWN`` — the safe reading, and free, since
    ``PLAIN`` and ``UNKNOWN`` earn the same multiplier."""
    out: Dict[QuantScheme, List[str]] = {s: [] for s in QuantScheme}
    text = str(card or "")
    if not text.strip():
        return out
    if _RE_CARD_DYNAMIC.search(text):
        out[QuantScheme.DYNAMIC].append(MARKER_NOTES["card_dynamic"])
    if _RE_CARD_IMATRIX.search(text):
        out[QuantScheme.IMATRIX].append(MARKER_NOTES["card_imatrix"])
    if _RE_CARD_STATIC.search(text):
        out[QuantScheme.PLAIN].append(MARKER_NOTES["card_static"])
    return out


def detect_scheme_detail(file: FileLike, repo_info: Any = None) -> SchemeDetection:
    """Classify one candidate file's quantization scheme, WITH the evidence that decided it.

    ``file`` is a :class:`~forgeloop.fleet.types.ModelFile` (its ``quant`` field is used when set,
    saving a re-parse) or a bare filename/path. ``repo_info`` is optional and may be the raw
    :meth:`forgeloop.fleet.hub.HubClient.get_model` payload, a sequence of ``ModelFile``, a list of
    filenames, or a card string — see :func:`_repo_view`.

    Evidence is read in strict precedence, best first:

    1. **the filename** — the only per-file signal, and the only one that can distinguish two files
       in the same repo;
    2. **the repo's file listing** — an ``imatrix.dat``/``imatrix.gguf`` sibling;
    3. **the model card** — prose, and the weakest.

    The first level that says anything decides, including when what it says is "these markers
    contradict each other", which resolves to ``UNKNOWN`` and stops (see :func:`_resolve`).

    **This function never guesses.** With no marker anywhere the answer is ``UNKNOWN``, not
    ``PLAIN``: an unmarked file is overwhelmingly the normal case, plenty of unmarked files are
    imatrix-calibrated, and a wrong ``PLAIN`` would be as much of an invention as a wrong
    ``IMATRIX``. It also never raises: bad input degrades to ``UNKNOWN`` with a reason."""
    filename = _filename_of(file)
    quant_tag = getattr(file, "quant", None) if not isinstance(file, str) else None
    if not isinstance(quant_tag, str) or not quant_tag:
        quant_tag = None

    names, card = _repo_view(repo_info)
    levels = (
        ("filename", _filename_markers(filename, quant_tag)),
        ("repo", _repo_markers(names)),
        ("card", _card_markers(card)),
    )
    for basis, markers in levels:
        scheme, reasons = _resolve(markers)
        if scheme is not None:
            return SchemeDetection(scheme=scheme, basis=basis, reasons=reasons)
    return SchemeDetection(
        scheme=QuantScheme.UNKNOWN,
        basis="none",
        reasons=["no scheme marker in the filename, the repo listing or the model card — and an "
                 "absent marker is not evidence of a plain quantization"],
    )


def detect_scheme(file: FileLike, repo_info: Any = None) -> QuantScheme:
    """Classify one candidate file as ``plain`` / ``imatrix`` / ``dynamic`` / ``unknown``.

    The verdict alone; :func:`detect_scheme_detail` returns the same verdict with the evidence, and
    anything that PRINTS a scheme should prefer that one so the user can see why. See
    :func:`detect_scheme_detail` for the precedence rules and for why ``unknown`` is common."""
    return detect_scheme_detail(file, repo_info).scheme


# =============================================================================================
# The adjustment
# =============================================================================================
def _label(scheme: QuantScheme) -> str:
    """The scheme's mid-sentence noun phrase, ARTICLE INCLUDED — "a importance-matrix build" is the
    kind of seam that makes generated prose read as generated."""
    return "an importance-matrix" if scheme is QuantScheme.IMATRIX else "a dynamic per-tensor"


def quality_adjustment(quant: QuantLike, scheme: "QuantScheme | str") -> Tuple[float, str]:
    """The MULTIPLIER on ``quant``'s quality prior implied by ``scheme``, and the sentence to print.

    ``multiplier = 1 + SCHEME_GAIN[scheme] * adjustment_weight(bits_per_weight)``, rounded to 4
    decimals so a printed table cannot leak meaningless precision and two runs cannot differ in the
    last float bit. Concretely, for a dynamic file: **+11.3% at 2.06 bpw, +0.8% at 4.83, +0.1% at
    6.56** — large where the choice is real, invisible where it is not.

    ``PLAIN`` and ``UNKNOWN`` both return exactly ``1.0``. Plain because quant.py's prior curve
    already describes an ordinary build — plain is the reference, not a penalty — and unknown
    because ForgeLoop does not credit a scheme it could not verify. That they are identical is what
    makes :func:`detect_scheme`'s eagerness to answer "unknown" free.

    The returned string is user-facing and self-labelling: it says "estimated" and names the prior,
    unless a real measurement has been installed for this exact pair via
    :func:`set_measured_adjustment`, in which case it says ``MEASURED`` and names the source. The
    uppercase token ``MEASURED`` appears in an adjustment sentence if and only if evidence backs it;
    the test suite enforces that.

    Raises ``KeyError`` (with close-match hints, from :func:`forgeloop.fleet.quant.get`) for an
    unknown quant name and ``ValueError`` for an unknown scheme, rather than degrading to 1.0 — a
    silently-dropped adjustment is a bug the caller would never see."""
    profile = _get_quant(quant)
    sch = coerce_scheme(scheme)
    bpw_txt = f"{profile.bits_per_weight:g} bits/weight"

    record = MEASURED_ADJUSTMENTS.get((profile.name, sch.value))
    if record is not None:
        mult = round(float(record.multiplier), 4)
        return (mult, (
            f"MEASURED x{mult:.4g} for a {sch.value} {profile.name} file ({bpw_txt}), "
            f"via {record.source}."
        ))

    mult = round(1.0 + SCHEME_GAIN[sch] * adjustment_weight(profile.bits_per_weight), 4)
    if sch is QuantScheme.UNKNOWN:
        return (mult, (
            f"no adjustment: nothing established how this {profile.name} file was quantized, and "
            f"ForgeLoop does not credit a scheme it could not verify."
        ))
    if sch is QuantScheme.PLAIN:
        return (mult, (
            f"no adjustment: the quality prior for {profile.name} ({bpw_txt}) already describes an "
            f"evenly-quantized build, which is what this is."
        ))
    pct = (mult - 1.0) * 100.0
    if abs(mult - 1.0) < NEGLIGIBLE_MULTIPLIER_EPS:
        return (mult, (
            f"no meaningful adjustment: at {bpw_txt} {_label(sch)} build and a plain one are "
            f"believed to be within {pct:+.1f}% of each other, which is finer than anything "
            f"ForgeLoop can resolve (estimated)."
        ))
    return (mult, (
        f"estimated {pct:+.1f}% on the quality prior for {profile.name} ({bpw_txt}): "
        f"{_label(sch)} build spends the same bytes where the model is most sensitive, and that "
        f"matters more the lower the bit depth. A documented prior — ForgeLoop has run no "
        f"evaluation of it."
    ))


def adjusted_quality(quant: QuantLike, scheme: "QuantScheme | str") -> float:
    """``quant``'s quality prior after the scheme adjustment, clamped into [0, 1].

    The number a ranker should use in place of
    :attr:`~forgeloop.fleet.types.QuantProfile.quality_prior` when it knows the scheme. Two
    properties worth stating because a caller will rely on them:

    * while everything here is a prior it is never WORSE than the unadjusted prior, because no
      scheme carries a penalty — ``PLAIN`` is the reference point, not a demerit. That guarantee
      belongs to the priors only: a multiplier installed by :func:`set_measured_adjustment` may
      legitimately land below 1.0, and should, if that is what the evaluation found.
    * it CAN reorder neighbouring rungs at the bottom of the ladder: a dynamic 2.06 bpw file scores
      above a plain 2.31 bpw one. That is the intended behaviour and the reason the module exists,
      and it is also why :func:`detect_scheme` is so willing to answer ``unknown``.

    Clamped because a measured multiplier installed via :func:`set_measured_adjustment` could
    otherwise push a near-1.0 prior above the fp16 reference, which is meaningless by definition."""
    profile = _get_quant(quant)
    multiplier, _ = quality_adjustment(profile, scheme)
    return round(clamp(float(profile.quality_prior) * multiplier, 0.0, 1.0), 4)


# =============================================================================================
# Preference ordering
# =============================================================================================
def _size_groups(items: Sequence[Any]) -> List[int]:
    """Assign each candidate a size-group id: same id == "the same size" for ranking purposes.

    ANCHORED clustering, not chained: the largest ungrouped file opens a group and everything within
    :data:`EQUAL_SIZE_TOLERANCE` **of that anchor** joins it; the first file outside the window opens
    the next group. Chaining (each file compared to its neighbour) would let a run of 4% steps span
    20% and quietly call a genuinely smaller file "the same size".

    Files with an unknown or non-positive size get a group each, so they are never reordered against
    anything. The walk is over a fully-specified ordering (size desc, then filename, then index), so
    the grouping is independent of the input order and identical on every run."""
    sizes = [_size_of(f) for f in items]
    order = sorted(range(len(items)), key=lambda i: (-sizes[i], _filename_of(items[i]), i))
    groups = [0] * len(items)
    gid = -1
    anchor: Optional[int] = None
    for i in order:
        size = sizes[i]
        if size <= 0:
            gid += 1
            anchor = None
            groups[i] = gid
            continue
        if anchor is None or size < anchor * (1.0 - EQUAL_SIZE_TOLERANCE):
            gid += 1
            anchor = size
        groups[i] = gid
    return groups


def prefer(files: Sequence[FileLike], repo_info: Any = None) -> List[FileLike]:
    """Reorder same-size candidates so the better-characterized scheme comes first.

    The free-quality move this module exists for: given a Q4_K_M and a UD-Q4_K_XL of the same model
    at the same size, hand the user the one whose bytes were spent more carefully. Ranking is by
    :data:`SCHEME_ORDER` (dynamic > imatrix > plain > unknown), then filename, then original
    position — a total order, so the output is identical on every run and ``prefer(prefer(x))``
    equals ``prefer(x)``.

    **It ranks on the scheme, not on the adjusted score.** Within a size group the bit depth is
    already pinned by the size, so the score ordering would just be the scheme ordering with extra
    steps — and this way a file whose quant tag ForgeLoop cannot even parse is still orderable.

    **It is not a sort by size, and must never become one.** The invariant: *output position i holds
    a file from the same size group as input position i*. Each group's members are permuted among
    exactly the slots that group already occupied, so a list ordered by size (what
    :func:`forgeloop.fleet.hub.group_files` and the candidate builder produce, and the normal input
    here) comes back with no cross-size pair inverted at all. If a caller hands in a list that
    interleaves sizes, the group sequence is still preserved exactly, but a file moving within its
    own group may pass a differently-sized neighbour that sat between its group's slots; sort by
    size first if that matters.

    ``repo_info`` is passed through to :func:`detect_scheme` unchanged, so one repo listing or card
    informs the whole batch. The returned list contains the SAME objects, never copies."""
    items = list(files)
    if len(items) < 2:
        return items
    schemes = [detect_scheme(f, repo_info) for f in items]
    groups = _size_groups(items)

    slots: Dict[int, List[int]] = {}
    for index, group in enumerate(groups):
        slots.setdefault(group, []).append(index)

    out: List[FileLike] = list(items)
    for positions in slots.values():
        if len(positions) < 2:
            continue
        ranked = sorted(
            positions,
            key=lambda i: (-SCHEME_ORDER[schemes[i]], _filename_of(items[i]), i),
        )
        for slot, source in zip(positions, ranked):
            out[slot] = items[source]
    return out


# =============================================================================================
# User-facing prose
# =============================================================================================
_EXPLANATIONS: Dict[QuantScheme, str] = {
    QuantScheme.DYNAMIC: (
        "uses a dynamic per-tensor recipe: it keeps the attention layers, the token embedding and "
        "the output head at higher precision and compresses the bulk — for a mixture-of-experts, "
        "the expert layers, which are most of the model — harder. At the same file size that "
        "usually holds up better than an evenly-quantized build, and the gap is widest at 2-3 bits "
        "and slight by 5-6. This is ForgeLoop's documented prior, not an evaluation it has run."
    ),
    QuantScheme.IMATRIX: (
        "was quantized against an importance matrix: a calibration pass recorded which weights "
        "actually move the model's output, and the quantizer spent its precision there. Same file "
        "size, better-spent bytes — a difference that is large at 2-3 bits and small by 5-6. This "
        "is ForgeLoop's documented prior, not an evaluation it has run. It also cannot tell you "
        "whether the calibration data suited the way you intend to use the model."
    ),
    QuantScheme.PLAIN: (
        "is an evenly-quantized build with no importance-matrix or per-tensor calibration claimed. "
        "That is exactly what ForgeLoop's quality prior for this format already assumes, so no "
        "adjustment is applied either way."
    ),
    QuantScheme.UNKNOWN: (
        "gives no indication of how it was quantized — no marker in the filename, and nothing in "
        "the repo listing or model card settled it. ForgeLoop applies no adjustment: most files "
        "are unmarked, plenty of them are calibrated, and crediting a scheme nobody stated would "
        "be inventing a quality claim. An unmarked file is not a worse file, only an unknown one."
    ),
}


def explain(file: FileLike, scheme: "QuantScheme | SchemeDetection | str") -> str:
    """One or two sentences of plain English about what ``scheme`` means for ``file``, for the CLI.

    Names the file by its basename so the line reads as being about a thing the user chose, and
    describes the SCHEME rather than the number — the number, and its estimated/measured label, come
    from :func:`quality_adjustment`. Every branch hedges explicitly, because on the day someone
    reads this line they are being told a reason to pick one download over another.

    Passing a :class:`SchemeDetection` instead of a bare scheme appends the evidence that decided
    it, which is what a ``--verbose`` explain should do."""
    sch = coerce_scheme(scheme)
    name = _basename(_filename_of(file)) or "this file"
    text = f"{name} {_EXPLANATIONS[sch]}"
    if isinstance(scheme, SchemeDetection) and scheme.reasons:
        text = f"{text} (evidence: {'; '.join(scheme.reasons)})"
    return text
