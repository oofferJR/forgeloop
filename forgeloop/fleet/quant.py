"""Fleet quantization knowledge base — what a GGUF quant COSTS, and what we merely BELIEVE it costs.

This module is the fleet's answer to two different questions that are constantly confused with each
other:

1. **"How many bytes will this model's weights occupy?"** — arithmetic. A quantization format has a
   fixed block layout, so its bits-per-weight is a *fact* about the format. :data:`QUANTS` carries
   those numbers and :func:`bytes_for` does the multiplication.
2. **"How much quality do I give up by using it?"** — NOT arithmetic, and not something this module
   knows. Every ``quality_prior`` in this file is a PRIOR: a smooth, monotone belief curve over
   bits-per-weight, chosen so the planner can rank candidates at all. **Not one of them came from
   running an evaluation.** ``measured`` is ``False`` on every single entry today, and any output
   that ranks on ``quality_prior`` must present it to the user as an assumption.

That distinction is the whole discipline of this repo — the judge is reality, and a number that did
not come from reality has to say so — so it is enforced in the data model (``QuantProfile.measured``,
authored in :mod:`forgeloop.fleet.types`) rather than left in a comment. When a real evaluation
pipeline exists (perplexity on a held-out corpus, or better, ForgeLoop's own execution-graded task
pass-rate per quant on a fixed model), it calls :func:`set_measured_quality` and the prior is
replaced entry by entry. Until that day, every consumer should read the ranking as "plausible
ordering", never as "measured quality".

**Bits per weight: what the numbers are and are not.** ``bits_per_weight`` is the EFFECTIVE
bits-per-weight from llama.cpp's quantization table — the whole-file cost INCLUDING block-scale
overhead (and, for the ``_S``/``_M``/``_L`` mixes, including the fact that llama.cpp deliberately
keeps some tensors at a *higher* precision than the format's name suggests). It is not the block's
nominal payload width:

  * ``Q4_0`` stores 32 weights as 32 nibbles plus one fp16 scale — 18 bytes for 32 weights, so
    **4.5** bpw, not 4.0.
  * ``Q8_0`` is 32 int8 plus an fp16 scale — 34 bytes for 32 weights, so **8.5** bpw, not 8.0.
  * ``Q4_K_M`` is a *mixture*: most tensors are Q4_K (4.5 bpw at block level) but attention ``v``
    and part of the feed-forward run at Q6_K, which is why the real files land near **4.83** bpw.
  * ``Q2_K`` is the extreme version of that effect. Its blocks are 2.5625 bpw, but the mix keeps
    enough tensors at Q4_K/Q6_K that real files land near **3.35** bpw — which is precisely why the
    i-quants (``IQ2_M`` at 2.7, ``IQ2_XXS`` at 2.06) exist and are genuinely smaller than "Q2".

These are reference figures for a 7B-class dense LLaMA-architecture model, which is the model
llama.cpp's published table is built on. **Real files deviate, sometimes by ~10%**, because the
tensors llama.cpp keeps at high precision — the token embedding and the output head — are a
size-independent tax that is a much larger *fraction* of a small model, and are inflated further by
a large vocabulary (a 128k-vocab 8B model can read ~0.4 bpw higher than the table). Therefore:
**whenever a real file size is known, use the file size.** :func:`bytes_for` says so in its own
docstring and exists only for the case where nothing better is available.

Limitations, stated plainly:

  * The priors are a *function of bpw alone*. They deliberately encode no family bonus, even though
    i-quants are widely reported to beat legacy quants at equal bpw and imatrix-calibrated files to
    beat uncalibrated ones. Both claims are probably true; neither is measured here, and inventing a
    bonus would be exactly the kind of confident fabrication this repo refuses to ship.
  * ``Q2_K_S``'s bpw is the least certain entry in the table (llama.cpp's own table rounds it to the
    same figure as ``Q2_K``); its note says so, and it should be trusted the least.
  * The registry only knows llama.cpp's *upstream* format names. Third-party mixes that append a
    suffix (bartowski's ``Q6_K_L``, ``Q8_0_L``, which keep embeddings at fp16) are parsed down to
    their base format by :func:`parse_quant` — a documented approximation that under-estimates their
    size, not a match.
  * Nothing here is a measurement of *speed*. Lower bpw usually means faster, but i-quants are more
    arithmetically expensive to dequantize than k-quants and can be slower at equal size on a
    CPU-bound machine. That is the benchmark stage's job to discover, not this module's to guess.
"""
from __future__ import annotations

import difflib
import math
import re
from typing import Dict, List, Optional, Tuple, Union

from forgeloop.fleet.types import QuantProfile

# =============================================================================================
# The quality PRIOR curve
#
# quality(bpw) = 1 - A * exp(-B * bpw), clamped into [0, 1] and rounded to 3 decimals.
#
# Why a curve rather than 31 hand-written numbers: a hand-written column invites the reader to
# believe that someone measured each cell. Nobody did. A single documented function makes the
# absence of evidence structural and visible, guarantees monotonicity in bpw by construction
# (so the OOM-recovery ladder can never propose a "smaller AND better" quant), and gives the
# future eval pipeline one obvious thing to replace, entry by entry, via set_measured_quality().
#
# The two constants are fitted to two anchor beliefs that the llama.cpp community's perplexity
# tables support qualitatively: Q4_K_M (4.83 bpw) retains ~0.95 of fp16 usefulness, and a 2.06 bpw
# i-quant retains ~0.65. They are anchors for a belief, NOT regression coefficients over data.
# The curve saturates but never reaches 1.0, so the float formats below can be pinned to exactly
# 1.0 (the reference point, by definition) without breaking monotonicity.
# =============================================================================================
_PRIOR_A = 1.488
_PRIOR_B = 0.7025

# Formats whose weights are stored at full float precision. They ARE the reference the priors are
# relative to, so their prior is 1.0 by definition rather than by curve. F32 is not "better than"
# F16 for inference quality in any way anyone has demonstrated; it is equal and twice the size.
_FLOAT_FAMILY = "float"


def quality_prior_for_bpw(bpw: float) -> float:
    """The prior belief, in [0, 1], that a format costing ``bpw`` bits/weight retains fp16 quality.

    Increasing in ``bpw`` and asymptotic to (never reaching) 1.0, so pinning the float formats to
    exactly 1.0 keeps the whole table monotone. Rounded to 3 decimals to stop meaningless precision
    leaking into printed tables — which does mean the rounded output reaches ``1.000`` somewhere
    above ~15 bpw, where the claim "indistinguishable from fp16" is the intended one anyway.

    This is a PRIOR — see the module docstring. It is exported so that a caller who invents a new
    quant format can place it on the same curve rather than guessing a fresh number on a different
    scale."""
    b = float(bpw)
    if not math.isfinite(b) or b <= 0.0:
        raise ValueError(f"quality_prior_for_bpw: bpw must be finite and > 0 (got {bpw!r})")
    q = 1.0 - _PRIOR_A * math.exp(-_PRIOR_B * b)
    if q < 0.0:
        q = 0.0
    elif q > 1.0:  # pragma: no cover - unreachable for finite bpw, kept as a guard
        q = 1.0
    return round(q, 3)


# =============================================================================================
# The registry
#
# (name, effective bits-per-weight, family, note). ORDERED best-first by bits_per_weight, which is
# also the order the OOM-recovery ladder walks. Effective bpw INCLUDING block-scale overhead and
# the mixed-precision tensor assignment of the _S/_M/_L variants, from llama.cpp's quantization
# table (7B-class dense reference model). See the module docstring for why real files deviate.
#
# `family` is "float" | "k" | "i" | "legacy" as documented on types.QuantProfile, plus "ternary"
# for the TQ formats — those are BitNet-style ternary packings and belong to none of the four
# documented families; mislabelling them as "legacy" or "k" would be a factual error.
# =============================================================================================
_TABLE: Tuple[Tuple[str, float, str, str], ...] = (
    ("F32", 32.0, _FLOAT_FAMILY,
     "Unquantized fp32. Never worth serving: twice F16's bytes for no demonstrated quality gain. "
     "Present because GGUF files in this format exist and must be sized correctly."),
    ("F16", 16.0, _FLOAT_FAMILY,
     "Unquantized fp16 — the reference point every quality_prior in this table is relative to. "
     "Exactly 2 bytes/weight, no block overhead."),
    ("BF16", 16.0, _FLOAT_FAMILY,
     "Unquantized bfloat16: same 16 bits and same prior as F16, wider exponent and less mantissa. "
     "Kernel support is patchier than F16 on older llama.cpp backends."),
    ("Q8_0", 8.5, "legacy",
     "32 int8 weights + one fp16 scale = 34 bytes/32 weights. Effectively lossless in practice; "
     "the usual reason to pick it is as a quality CEILING to compare cheaper quants against."),
    ("Q6_K", 6.5625, "k",
     "k-quant, 6.5625 bpw exactly at block level. The point past which further precision has never "
     "been shown to matter for serving; a common 'quality' default when VRAM allows."),
    ("Q5_1", 6.0, "legacy",
     "Original-era format: 5-bit payload + fp16 scale + fp16 min = 24 bytes/32 weights. Superseded "
     "by the k-quants at the same size; kept for old files."),
    ("Q5_K_M", 5.67, "k",
     "Mixture around Q5_K with some tensors at Q6_K. The usual 'I have headroom' step above "
     "Q4_K_M."),
    ("Q5_K_S", 5.52, "k",
     "Uniform Q5_K (5.5 bpw at block level) with the standard high-precision embedding/output tax. "
     "Within noise of Q5_0's size while being a better format."),
    ("Q5_0", 5.5, "legacy",
     "5-bit payload + fp16 scale = 22 bytes/32 weights. Same size as Q5_K_S and generally worse; "
     "there is no reason to choose it for a new download."),
    ("Q4_1", 5.0, "legacy",
     "4-bit payload + fp16 scale + fp16 min = 20 bytes/32 weights. Larger than Q4_K_M and, by "
     "every community table, worse. Legacy only."),
    ("Q4_K_M", 4.83, "k",
     "The default recommendation almost everywhere: Q4_K with attention-v and part of the FFN at "
     "Q6_K. The best-understood point on the size/quality curve, which is why it is the anchor the "
     "prior curve is fitted through."),
    ("Q4_K_S", 4.58, "k",
     "Uniform Q4_K, roughly 4.5-4.6 bpw depending on the model's vocabulary tax. ~5% smaller than "
     "Q4_K_M for a quality drop that is small but consistently reported."),
    ("IQ4_NL", 4.5, "i",
     "Non-linear 4-bit i-quant. Same size as Q4_0 and widely reported to be clearly better; the "
     "prior does NOT encode that, because nobody here measured it."),
    ("Q4_0", 4.5, "legacy",
     "The original 4-bit format: 16 nibbles + fp16 scale = 18 bytes/32 weights. Historically the "
     "'4-bit' everyone quoted. Superseded by Q4_K_S/IQ4_NL at the same size."),
    ("Q3_K_L", 4.27, "k",
     "Q3_K with the largest high-precision mix — so large that it costs MORE bytes than IQ4_XS "
     "while being a 3-bit format underneath. Rarely the right choice; kept for completeness."),
    ("IQ4_XS", 4.25, "i",
     "4.25 bpw non-linear i-quant. The smallest quant that most people still describe as "
     "'unremarkable to use', and the usual first rung of the OOM ladder below Q4_K_M."),
    ("Q3_K_M", 3.91, "k",
     "3-bit k-quant mixture. Degradation starts being noticeable here on smaller models; large "
     "models tolerate it far better (a 70B at Q3 generally beats a 13B at Q6 on the same bytes)."),
    ("IQ3_M", 3.66, "i",
     "3.66 bpw i-quant mixture. Needs an importance matrix (imatrix) to be produced well — an "
     "uncalibrated IQ3 file can be much worse than its bpw suggests, and nothing in a filename "
     "tells you which you have."),
    ("Q3_K_S", 3.5, "k",
     "Uniform Q3_K plus the embedding/output tax. Between IQ3_S and Q3_K_M in size; the i-quants "
     "are generally the better use of these bytes."),
    ("IQ3_S", 3.44, "i",
     "3.44 bpw i-quant. imatrix-dependent (see IQ3_M)."),
    ("Q2_K", 3.35, "k",
     "The great misnomer: 2.5625 bpw blocks, but the mix keeps enough tensors at Q4_K/Q6_K that "
     "real files land near 3.35 bpw. That gap is exactly why the IQ2 family was created."),
    ("IQ3_XS", 3.3, "i",
     "3.3 bpw i-quant, between IQ3_XXS and IQ3_S. imatrix-dependent."),
    ("Q2_K_S", 3.16, "k",
     "APPROXIMATE — the least certain number in this table. A smaller Q2_K mix; llama.cpp's own "
     "table rounds it to the same file size as Q2_K, and reported values scatter roughly between "
     "2.9 and 3.2 bpw. Treat it as +/- 0.3 and prefer a real file size."),
    ("IQ3_XXS", 3.06, "i",
     "3.06 bpw i-quant. Below this line every format is a 'the alternative is not running at all' "
     "choice, not a quality choice."),
    ("IQ2_M", 2.7, "i",
     "2.7 bpw i-quant, and genuinely smaller than Q2_K despite the name ordering. Viable mainly on "
     "large (>=30B) models, where there is enough redundancy to absorb it."),
    ("IQ2_S", 2.5, "i",
     "2.5 bpw i-quant. Large models only; expect visible degradation on anything small."),
    ("IQ2_XS", 2.31, "i",
     "2.31 bpw i-quant. Emergency-fit territory."),
    ("IQ2_XXS", 2.06, "i",
     "2.06 bpw i-quant. Emergency-fit territory; imatrix quality dominates the outcome."),
    ("TQ2_0", 2.06, "ternary",
     "Ternary (BitNet-style) 2-bit packing. ONLY meaningful for models actually trained ternary — "
     "applying it to a normal fp16 model is not a supported path and the prior below says nothing "
     "useful about that case."),
    ("IQ1_M", 1.75, "i",
     "1.75 bpw. Output is often still grammatical and often still wrong; ForgeLoop's agents need "
     "tool-call fidelity, which is the first thing to go. Last resort."),
    ("TQ1_0", 1.69, "ternary",
     "Ternary (BitNet-style) 1.69 bpw packing. Same caveat as TQ2_0: natively-ternary models only."),
    ("IQ1_S", 1.56, "i",
     "1.56 bpw, the smallest format llama.cpp ships. Included so the 'make it run' profile has a "
     "final rung, not because it is recommended."),
)


def _build_registry() -> "Dict[str, QuantProfile]":
    """Materialize :data:`QUANTS` from ``_TABLE``, ordered by descending bits_per_weight.

    Sorting here (rather than trusting the literal order) means a future edit that inserts a row in
    the wrong place cannot silently corrupt the OOM ladder. The sort is stable and fully specified
    (``-bpw``, then name) so the registry order is byte-identical on every run and platform."""
    rows = sorted(_TABLE, key=lambda r: (-r[1], r[0]))
    out: Dict[str, QuantProfile] = {}
    for name, bpw, family, note in rows:
        prior = 1.0 if family == _FLOAT_FAMILY else quality_prior_for_bpw(bpw)
        out[name] = QuantProfile(
            name=name,
            bits_per_weight=float(bpw),
            quality_prior=prior,
            family=family,
            measured=False,  # See the module docstring. True ONLY via set_measured_quality().
            notes=note,
        )
    return out


#: The registry: quant name (canonical UPPERCASE) -> :class:`~forgeloop.fleet.types.QuantProfile`,
#: ordered best-first by effective bits-per-weight. Mutable on purpose — :func:`set_measured_quality`
#: overwrites entries in place as real evaluations arrive — but callers must treat it as read-only
#: and go through :func:`get`, which is case-insensitive and raises a helpful error.
QUANTS: Dict[str, QuantProfile] = _build_registry()

#: Canonical names in registry order (best-first). Handy for building CLI choices and help text.
QUANT_NAMES: Tuple[str, ...] = tuple(QUANTS)

# Match longest-first so that a name which is a PREFIX of another can never win. The concrete trap
# this defends against: "Q2_K" is a prefix of "Q2_K_S", and "_" is a legal separator, so a naive
# scan of "model-Q2_K_S.gguf" matches "Q2_K" and silently sizes the file 6% too large. Same shape
# of bug for "F16" inside "BF16" (there the preceding "B" is not a separator, so the boundary rule
# also catches it, but ordering makes it impossible either way).
_MATCH_ORDER: Tuple[str, ...] = tuple(sorted(QUANTS, key=lambda n: (-len(n), n)))

# Characters that may sit either side of a quant tag inside a filename. "_" has to be in here —
# "TinyLlama_Q4_0.gguf" is a real naming style — which is exactly what makes _MATCH_ORDER
# load-bearing rather than a micro-optimisation. The path separators are in here so that the
# quant-as-subfolder layout ("Q4_K_M/model-00001-of-00009.gguf") resolves on the full-path pass.
_BOUNDARY = r"[-._ /\\]"
_QUANT_RES: Dict[str, "re.Pattern[str]"] = {
    name: re.compile(rf"(?:^|{_BOUNDARY})" + re.escape(name) + rf"(?={_BOUNDARY}|$)")
    for name in _MATCH_ORDER
}

# Sharded GGUF naming, fixed by llama.cpp's gguf-split: "<base>-00003-of-00009.gguf" (1-based,
# zero-padded to 5). The pattern is deliberately a little looser on the padding width and the
# separator, because a few repos hand-roll the suffix.
_SHARD_RE = re.compile(r"[-._](\d{1,5})[-_]of[-_](\d{1,5})", re.IGNORECASE)

# Extensions stripped before matching, so ".../model-Q4_K_M.gguf" ends at a tag boundary.
_STRIPPED_SUFFIXES = (".gguf", ".gguf.part", ".bin", ".safetensors")

QuantLike = Union[str, QuantProfile]

__all__ = [
    "QUANTS", "QUANT_NAMES",
    "bytes_for", "get", "has", "next_smaller", "parse_quant", "parse_shard",
    "quality_prior_for_bpw", "rank_by_quality", "set_measured_quality", "shard_group",
    "shard_name", "smaller_than", "strip_shard_suffix",
]


# =============================================================================================
# Lookup
# =============================================================================================
def has(name: str) -> bool:
    """True if ``name`` is a known quant (case-insensitive, whitespace-tolerant)."""
    return _canon(name) in QUANTS


def _canon(name: object) -> str:
    """Normalize a user-supplied quant name to the registry's canonical form (UPPER, trimmed)."""
    if isinstance(name, QuantProfile):
        return str(name.name).strip().upper()
    return str(name or "").strip().upper()


def get(name: QuantLike) -> QuantProfile:
    """Look up a quant by name, case-insensitively. Accepts a :class:`QuantProfile` (returns the
    registry's copy) so callers can be sloppy about what they are holding.

    Raises ``KeyError`` naming the closest known spellings — a typo'd ``"Q4_KM"`` should not cost
    anyone a stack-trace read. Returns the LIVE registry object, so a profile fetched before a
    :func:`set_measured_quality` call reflects the measurement afterwards; treat it as read-only."""
    key = _canon(name)
    try:
        return QUANTS[key]
    except KeyError:
        close = difflib.get_close_matches(key, QUANT_NAMES, n=3, cutoff=0.5)
        hint = f" Did you mean: {', '.join(close)}?" if close else ""
        raise KeyError(
            f"unknown quantization {name!r} (normalized to {key!r}).{hint} "
            f"Known quants, best-first: {', '.join(QUANT_NAMES)}"
        ) from None


def set_measured_quality(name: QuantLike, value: float, source: str) -> QuantProfile:
    """Replace one entry's PRIOR with a MEASURED quality score and flip ``measured`` to True.

    This is the seam the whole "estimated is not measured" story hangs on: when an eval pipeline
    (perplexity on a held-out corpus, or better, ForgeLoop's own execution-graded pass-rate for a
    fixed model at each quant) produces a number, it lands here, and every ranking downstream starts
    using evidence for that one entry while still using priors for the others.

    ``source`` is mandatory and non-empty — a measurement with no provenance is indistinguishable
    from a prior, which defeats the point — and is appended to the entry's ``notes`` because
    :class:`~forgeloop.fleet.types.QuantProfile` has no dedicated provenance field.

    ``value`` must be in [0, 1] on the same scale as the priors (1.0 == fp16 reference).

    NOTE: this can legitimately BREAK the table's monotonicity in bits-per-weight, and that is
    correct behaviour, not a bug — if a real evaluation says a 4.25 bpw i-quant beats a 4.5 bpw
    legacy quant, the ranking should say so. :func:`smaller_than` deliberately ranks on bytes, not
    on quality, so the OOM-recovery ladder stays sane either way. Returns the updated profile."""
    profile = get(name)
    v = float(value)
    if not math.isfinite(v) or not (0.0 <= v <= 1.0):
        raise ValueError(
            f"set_measured_quality({profile.name}): value must be a finite float in [0, 1] "
            f"(got {value!r})"
        )
    src = str(source or "").strip()
    if not src:
        raise ValueError(
            f"set_measured_quality({profile.name}): a non-empty `source` is required — an "
            f"unattributed measurement is just another prior"
        )
    profile.quality_prior = v
    profile.measured = True
    profile.notes = f"{profile.notes} MEASURED {v:.4g} via {src}.".strip()
    return profile


def rank_by_quality() -> List[QuantProfile]:
    """All known quants, best-believed-quality first.

    Ties (and today the table has several, since the prior is a function of bpw alone) break on
    larger bits-per-weight, then on name — so the order is total and deterministic. Remember that
    ``measured`` is False for every entry until an eval pipeline says otherwise; anything printing
    this list owes the user that caveat."""
    return sorted(
        QUANTS.values(),
        key=lambda q: (-float(q.quality_prior), -float(q.bits_per_weight), q.name),
    )


def smaller_than(name: QuantLike) -> List[QuantProfile]:
    """The OOM-recovery ladder: every quant STRICTLY smaller than ``name``, largest first.

    Strictly smaller is the load-bearing word. ``IQ4_NL`` and ``Q4_0`` are both 4.5 bpw, so neither
    appears in the other's ladder: swapping between them frees exactly zero bytes and would turn a
    retry loop into an infinite one. Ranked on BYTES rather than on quality, because that is the
    only axis that can actually resolve an out-of-memory failure."""
    profile = get(name)
    bpw = float(profile.bits_per_weight)
    return sorted(
        (q for q in QUANTS.values() if float(q.bits_per_weight) < bpw),
        key=lambda q: (-float(q.bits_per_weight), q.name),
    )


def next_smaller(name: QuantLike) -> Optional[QuantProfile]:
    """The next rung down the ladder, or ``None`` when ``name`` is already the smallest format.

    ``None`` means "there is nothing left to try" and the caller must escalate to a different fix
    (offload layers to CPU, shrink the context, pick a smaller model) rather than re-quantizing."""
    ladder = smaller_than(name)
    return ladder[0] if ladder else None


# =============================================================================================
# Filename parsing
# =============================================================================================
def _strip_ext(text: str) -> str:
    """Drop one known weights extension so a trailing tag ends at end-of-string."""
    low = text.lower()
    for suffix in _STRIPPED_SUFFIXES:
        if low.endswith(suffix):
            return text[: -len(suffix)]
    return text


def parse_quant(filename: str) -> Optional[str]:
    """Extract the canonical quant tag from a GGUF filename/path, or ``None`` if there is none.

    Case-insensitive and separator-tolerant, so all of these resolve:

    * ``model-Q4_K_M.gguf``                    -> ``"Q4_K_M"``
    * ``Model.IQ3_XXS.gguf``                   -> ``"IQ3_XXS"``
    * ``foo-q4_k_m-00001-of-00009.gguf``       -> ``"Q4_K_M"``
    * ``model-f16.gguf``                       -> ``"F16"``
    * ``Q4_K_M/model-00001-of-00009.gguf``     -> ``"Q4_K_M"`` (the subfolder layout that unsloth
      and mradermacher use for sharded sets, where the basename carries no tag at all)

    **Longest tag wins.** Candidates are tried longest-first, so ``Q2_K_S`` is never mis-read as
    ``Q2_K`` and ``BF16`` is never mis-read as ``F16``. A tag must also be delimited on both sides
    by a separator (``-``, ``.``, ``_``, space) or a string end, so ``"sf16-model"`` does not match.

    The basename is searched before the directory components: when both carry a tag the file's own
    name is the more specific statement about that file.

    KNOWN APPROXIMATION: third-party mixes that extend an upstream name — bartowski's ``Q6_K_L`` /
    ``Q8_0_L``, which keep the embedding and output tensors at fp16 — are not in the registry, so
    they parse down to their base (``Q6_K``, ``Q8_0``). The tag returned is then a slight
    UNDER-estimate of the file's true size, which is one more reason the caller should prefer a
    real file size when it has one."""
    text = str(filename or "")
    if not text.strip():
        return None
    text = _strip_ext(text.strip())
    parts = [p for p in re.split(r"[\\/]+", text) if p]
    if not parts:
        return None
    # Basename first (most specific), then the whole path (catches the quant-as-subfolder layout).
    for haystack in (parts[-1], text):
        upper = haystack.upper()
        for name in _MATCH_ORDER:
            if _QUANT_RES[name].search(upper):
                return name
    return None


def parse_shard(filename: str) -> Tuple[Optional[int], Optional[int]]:
    """Parse a sharded-GGUF suffix: ``"model-00003-of-00009.gguf"`` -> ``(3, 9)``.

    Returns ``(None, None)`` for an unsharded name, an unparseable one, or a nonsensical one
    (index 0, total 0, index > total) — a malformed suffix is "we do not know how this file is
    split", and inventing ``(0, 9)`` would silently corrupt the shard grouping downstream.

    The LAST match in the string wins, because the directory component of a path may legitimately
    contain digits that look like a suffix while the real one is always at the end of the basename.
    1-based, matching ``gguf-split``'s own convention and
    :class:`~forgeloop.fleet.types.ModelFile`'s ``shard_index``."""
    text = _strip_ext(str(filename or "").strip())
    if not text:
        return (None, None)
    matches = list(_SHARD_RE.finditer(text))
    if not matches:
        return (None, None)
    idx, total = int(matches[-1].group(1)), int(matches[-1].group(2))
    if idx < 1 or total < 1 or idx > total:
        return (None, None)
    return (idx, total)


def strip_shard_suffix(filename: str) -> str:
    """Remove a trailing ``-00003-of-00009`` shard suffix, leaving the shard family's base name.

    Used to decide which files belong to the same multi-file model (see
    :func:`forgeloop.fleet.hub.group_files`). Only the LAST occurrence is removed, and the
    extension is preserved, so ``"a/Q4_K_M/m-00001-of-00009.gguf"`` -> ``"a/Q4_K_M/m.gguf"``.
    A name with no shard suffix comes back unchanged."""
    text = str(filename or "")
    matches = list(_SHARD_RE.finditer(_strip_ext(text)))
    if not matches:
        return text
    last = matches[-1]
    return text[: last.start()] + text[last.end():]


def shard_group(filename: str) -> str:
    """The shard-independent identity of a filename: every member of one split maps to one key.

    This is :func:`strip_shard_suffix` under a name that says what it is FOR. Callers use it to
    decide "do these two filenames belong to the same split?" — grouping a repo listing
    (:func:`forgeloop.fleet.hub.group_files`), validating a set is complete
    (:func:`forgeloop.fleet.download.verify_shard_set`), and reconstructing a set from a grouped
    plan entry (:mod:`forgeloop.fleet.session`). Those three MUST agree, which is why the marker
    lives here and not in each of them.

    An unsharded name is its own group. That is safe for the completeness check because unsharded
    files are skipped there, and it is what makes ``m.gguf`` and ``m-00001-of-00009.gguf`` share a
    key — deliberate: they are the same model, described two ways."""
    return strip_shard_suffix(filename)


def shard_name(first_shard: str, index: int) -> str:
    """Shard ``index`` of the set ``first_shard`` belongs to, preserving the repo's own spelling.

    Derived from the real filename by substitution rather than rebuilt from a template, because the
    index width is not fixed (``-1-of-3`` and ``-00001-of-00003`` are both real, as are ``_`` and
    ``.`` separators) and a regenerated name that differs by two zeroes is a 404.

    Lives here, with the marker it needs, rather than in the one module that happens to call it:
    a private copy of the pattern that was stricter than :func:`parse_shard` would silently return
    ``first_shard`` UNCHANGED for every index, so a caller expanding a 3-shard set would get the
    same file three times, download part 1 thrice and never fetch parts 2 and 3.

    The LAST marker wins, matching :func:`parse_shard`. ONLY the index digits are substituted —
    the separators, the case of ``of`` and the total are copied byte-for-byte from the original, so
    ``m_1_of_3.gguf``, ``m-00001-OF-00003.gguf`` and ``m.1-of-3.bin`` all round-trip in their own
    spelling instead of being normalised into a name the repo does not serve. A name with no marker
    comes back unchanged (there is nothing to vary)."""
    text = str(first_shard or "")
    if parse_shard(text) == (None, None):
        # Same validity rule as parse_shard, deliberately: a name the parser refuses to call a
        # shard (``q4-0-of-1``) must not be rewritten as one here, or the two would disagree about
        # what a shard set even is — which is the whole class of bug this consolidation removes.
        return text
    # Match against the extension-stripped name so a ".gguf"/".safetensors" tail cannot host a
    # marker, but splice into the ORIGINAL: _strip_ext only removes a suffix, so offsets agree.
    start, end = list(_SHARD_RE.finditer(_strip_ext(text)))[-1].span(1)
    return text[:start] + f"{index:0{end - start}d}" + text[end:]


# =============================================================================================
# Sizing
# =============================================================================================
def bytes_for(params: int, quant: QuantLike) -> int:
    """Weights size in bytes for ``params`` parameters at ``quant``: ``params * bpw / 8``.

    **This is a LOWER BOUND, and the file size should be preferred whenever it is known.** Two
    reasons, both structural rather than incidental:

    1. llama.cpp keeps the token-embedding and output tensors at a higher precision than the
       format's name implies. That is a roughly size-independent tax, so it is a larger *fraction*
       of a small model, and it grows with the vocabulary — a 128k-vocab model can land ~0.4 bpw
       above the table figure.
    2. GGUF carries metadata, the tokenizer (a merges table for a large BPE vocabulary is not
       small) and per-tensor alignment padding, none of which this multiplication accounts for.

    So: use this when all you have is a parameter count (a name-derived guess, a config.json), and
    use ``ModelFile.size_bytes`` the moment the hub or the local filesystem tells you the truth.
    It also says nothing about RUNTIME footprint — the KV cache, the compute buffers and the
    context all sit on top; that is the memory estimator's job.

    Rounds to the nearest byte. Raises ValueError on a negative or non-finite parameter count."""
    profile = get(quant)
    try:
        n = float(params)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"bytes_for: params must be numeric (got {params!r})") from exc
    if not math.isfinite(n) or n < 0:
        raise ValueError(f"bytes_for: params must be finite and >= 0 (got {params!r})")
    return int(round(n * float(profile.bits_per_weight) / 8.0))
