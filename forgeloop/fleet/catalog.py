"""Fleet model catalog — the curated answer to "which models exist, and what are they good at?".

The rest of ``forgeloop/fleet`` answers physical questions: how many bytes does this file need, how
many of them cross which bus per token, will it start. Those questions have arithmetic answers. This
module answers the one question that does NOT — *is this model any good at the thing I am about to
ask it* — and it answers it with a hand-curated capability database (``data/fleet/models.json``)
plus a registry of what each use case cares about.

**Mechanism.** ``data/fleet/models.json`` holds one row per model family/size we are willing to
recommend. Each row carries its identity (id, HF repo, GGUF repos), its shape (total vs active
parameters, dense vs MoE, native context), its licence and release month, and a ``capability`` map
over ten fixed axes in ``[0, 1]``. :func:`load` validates every row against that schema and refuses
the file otherwise, naming the offending id AND field, because a catalog that silently drops a
malformed row produces a recommendation that is wrong for reasons nobody can see.
:data:`USE_CASES` maps a user-facing task ("agentic_coding") to a weight vector over those axes, and
:func:`capability_score` reduces (entry, use cases) to one number the ranker can multiply.

**Why the numbers are shaped the way they are — and what they are NOT.** This repo's standing rule
is that the judge is reality and a number that did not come from reality must say so. The capability
scores in ``models.json`` did not come from reality. They are COARSE HAND-SET PRIORS encoding
relative reputation — within a family and against similarly-sized peers — and every row says so in
its own ``evidence`` string. They are deliberately NOT presented as, derived from, or attributed to
any benchmark. Two consequences are wired into the code rather than left to good intentions:

  * Each row carries ``confidence`` in ``[0, 1]``: how well characterised we believe that row to be.
    :func:`capability_score` folds it in as a BOUNDED discount (:data:`CONFIDENCE_DISCOUNT`, 10%), so
    a poorly-characterised row loses a tie to a well-characterised one but a genuinely large
    capability gap still wins. Confidence breaks ties; it does not overrule the estimate.
  * :func:`load` requires ``evidence`` to be non-empty on every row. A row that cannot say where its
    numbers came from does not load.

The ordering within a family (bigger is stronger, coder fine-tunes code better than their bases,
mixture-of-experts rows are cheap per token) is the part worth trusting. The absolute values are
placeholders for the aggregated-eval pipeline described in ``data/fleet/README.md``.

**Extending without forking.** A user can drop their own ``models.json`` under the fleet cache root
(:func:`fleet_home`, which is :func:`forgeloop.fleet.cache.cache_root` — platform-specific, and
``FORGELOOP_HOME`` overrides it) and :func:`load` merges it over
the shipped file: same id replaces, new id extends. That is why :meth:`Catalog.merge` returns a NEW
catalog instead of mutating — a merge result is a value, and two callers holding the same base
catalog must not be able to see each other's overlays.

**Honest limitations.** (a) ``hf_repo`` and ``gguf_repos`` are POINTERS, not verified facts: nothing
here contacts the network, so a repo that has been renamed or gated will only fail later, in the hub
stage, with a clear message. (b) :meth:`Catalog.fits` is a coarse PREFILTER — weights at a nominal
bits-per-weight plus a flat allowance — and deliberately generous; the real feasibility decision
belongs to the estimator, which knows the context length, the KV dtype and the runtime's overhead.
(c) :data:`QUANT_LADDER`'s ``bits_per_weight`` values are arithmetic (block layout) and trustworthy;
its ``quality_prior`` values are priors and every one of them carries ``measured=False``.

Pure stdlib, no network, no I/O beyond reading JSON files the caller names.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple, Union

from forgeloop.fleet import quant as _quant_registry
from forgeloop.fleet.feasibility import usable_ram_bytes, usable_vram_bytes
from forgeloop.fleet.types import FleetError, HardwareProfile, QuantProfile
from forgeloop.fleet.util import clamp

__all__ = [
    "CatalogError",
    "CAPABILITY_AXES", "QUANT_LADDER", "USE_CASES", "USE_CASE_ALIASES",
    "CONFIDENCE_DISCOUNT", "DEFAULT_QUANT_HINT",
    "CatalogEntry", "Catalog", "MemoryBudget",
    "load", "builtin_catalog_path", "user_catalog_path", "fleet_home",
    "quant_by_name", "resolve_use_cases", "capability_score", "usable_memory_bytes",
    "gguf_overhead_factor", "weights_bytes_for",
]


class CatalogError(FleetError):
    """Catalog could not be loaded, parsed or validated.

    Always names the offending row (by ``id`` when the row has one, by index when it does not) and
    the offending field, because the only useful response to a bad catalog is editing the exact line
    that is wrong."""


# =============================================================================================
# The capability axes
#
# Ten axes, fixed and closed. Fixed because a weight vector over a moving set of keys is not a
# weight vector; closed because a typo'd axis in a user's overlay ("instruction-following") must be
# a loud validation error rather than a silently-zero contribution to every score.
# =============================================================================================
CAPABILITY_AXES: Tuple[str, ...] = (
    "reasoning",               # multi-step deduction, planning, holding a chain of constraints
    "coding",                  # writing and repairing code; the axis ForgeLoop itself cares most about
    "math",                    # symbolic and numeric problem solving
    "knowledge",               # breadth of memorised world facts (scales hard with parameter count)
    "writing",                 # prose quality, voice, style control
    "instruction_following",   # doing what was asked, in the format asked, without drifting
    "tool_use",                # emitting well-formed tool/function calls and using the results
    "vision",                  # image understanding; 0.0 for every text-only model
    "long_context",            # staying coherent and retrieving accurately deep into a long window
    "speed_efficiency",        # architectural disposition toward cheap tokens (see note below)
)

# ``speed_efficiency`` is the one axis that is not about answer quality. It expresses how cheap this
# model's tokens are *by construction* — small active-parameter count, small KV, no mandatory
# chain-of-thought preamble — and it exists so the "low_latency" use case can express a preference
# that survives even on a machine fast enough that everything is comfortably interactive. It is NOT
# a substitute for the recommender's predicted tokens/second: that is computed from this machine's
# real memory bandwidth, and it is what actually decides whether a model is usable here.

_CAPABILITY_AXIS_SET = frozenset(CAPABILITY_AXES)


# =============================================================================================
# Quantization ladder
#
# Ordered by quality, best first. This is the ladder the recommender walks DOWNWARD: start at the
# largest format that fits and stop at the first that does.
#
# ``bits_per_weight`` is arithmetic and is NOT written here: it comes from
# :mod:`forgeloop.fleet.quant`, the one module that owns what a format costs per weight. It is the
# EFFECTIVE file rate (what a real GGUF of that format weighs), not the block-layout rate, and the
# two differ a lot for the mixed formats.
#
# This ladder used to carry its own copy, and the copy said Q2_K was 2.63 bpw — the block-layout
# number. A real Q2_K file lands near 3.35, because the mix keeps enough tensors at Q4_K/Q6_K that
# the "2-bit" name is a misnomer; that 27% gap is the entire reason the IQ2 family exists. Since
# this ladder is what ``Catalog.fits`` screens with, the copy told users a 70B fit in 23 GB when it
# needs 29 — a greenlight for a download that cannot run, which is the specific failure this package
# exists to prevent.
#
# ``quality_prior`` IS written here and is the untrustworthy half: a hand-set belief about retained
# quality relative to the fp16 original, encoding the ORDERING that the llama.cpp community
# consistently reports (k-quants degrade gracefully to ~4 bits, fall off below 3, and are noticeably
# damaged at 2). Every row therefore carries ``measured=False``; none of these numbers is an
# evaluation result, and any output that ranks on them must present them as assumptions.
#
# Rows are ordered by SIZE, largest first, because that is the order the recommender walks when it
# needs bytes back. Quality is very nearly monotone in that order but NOT exactly: Q2_K is both
# bigger and worse than IQ3_XXS. Such a rung is DOMINATED and can never be the right answer to
# "make it smaller", which is why :func:`_ladder_ceiling` skips it rather than why the ladder
# pretends it does not happen.
# =============================================================================================
#: (name, quality prior, note). Bits-per-weight and family come from :mod:`forgeloop.fleet.quant`.
_LADDER_ROWS: Tuple[Tuple[str, float, str], ...] = (
    ("F16", 1.00, "Unquantized reference. Rarely worth it locally: 2x the bytes per token of Q8_0 "
                  "for a difference few tasks show."),
    ("Q8_0", 0.995, "Effectively lossless in practice; the honest 'quality is not the constraint' "
                    "choice."),
    ("Q6_K", 0.99, "The usual stopping point when memory is plentiful."),
    ("Q5_K_M", 0.98, "Middle rung; rarely the deciding factor either way."),
    ("Q4_K_M", 0.96, "The community default: the best quality-per-byte knee for most models and "
                     "the hint used by coarse screens."),
    ("IQ4_XS", 0.95, "Importance-matrix 4-bit; buys ~12% of the bytes back for a small quality "
                     "cost, at slower prompt processing on CPU."),
    ("Q3_K_M", 0.90, "The quality floor we will choose voluntarily. Below this the fleet prefers a "
                     "shorter context or a smaller model."),
    ("Q2_K", 0.74, "Last resort, and a misnomer: the mix lands near 3.35 bpw, so it is BIGGER than "
                   "IQ3_XXS while also being worse. Reachable by name; never chosen by the ladder "
                   "walk, which has no reason to pick a rung that is dominated on both axes."),
    ("IQ3_XXS", 0.84, "Salvage rung: only when nothing above it fits."),
)

QUANT_LADDER: Tuple[QuantProfile, ...] = tuple(
    replace(_quant_registry.get(name), quality_prior=prior, measured=False, notes=note)
    for name, prior, note in _LADDER_ROWS
)

#: Quants at or above this prior are chosen willingly; below it, the fleet first tries a shorter
#: context and a smaller model, and only then falls back (see ``recommend._pick_config``).
QUALITY_FLOOR_PRIOR: float = 0.90

#: The quant a coarse screen assumes when the caller has no opinion. Q4_K_M because it is what the
#: overwhelming majority of local GGUF users actually run.
DEFAULT_QUANT_HINT: str = "Q4_K_M"

_QUANT_BY_NAME: Dict[str, QuantProfile] = {q.name.upper(): q for q in QUANT_LADDER}


def quant_by_name(name: str) -> QuantProfile:
    """Look a quantization up by name, case-insensitively. Raises :class:`CatalogError` if unknown.

    Raises rather than defaulting: a typo'd quant hint that silently became Q4_K_M would produce a
    plausible-looking recommendation for a configuration the user never asked for."""
    key = str(name).strip().upper()
    if key not in _QUANT_BY_NAME:
        raise CatalogError(
            f"unknown quantization {name!r}; known: {', '.join(q.name for q in QUANT_LADDER)}")
    return _QUANT_BY_NAME[key]


# =============================================================================================
# On-disk size model
# =============================================================================================
# A GGUF is bigger than ``params x bits_per_weight / 8``. Token embedding and output tensors are
# routinely stored at a HIGHER precision than the body of the model, plus there is metadata and
# per-block scale/min overhead the nominal bits-per-weight figure does not capture. That surcharge is
# tiny for a 70B (the embeddings are a rounding error) and large for a 0.5B (they are a big fraction
# of the whole model), so a single flat factor would be wrong at one end or the other.
#
# These three tiers are a COARSE PRIOR, not a measurement, and they exist only so the recommender can
# say something about a file it has not seen. When the hub stage supplies a real file size, that
# number is used instead and the caveat text changes from "estimated" to the actual size.
_OVERHEAD_TIERS: Tuple[Tuple[int, float], ...] = (
    (2_000_000_000, 1.18),   # < 2B  : embeddings dominate; the file routinely runs ~15-20% over
    (8_000_000_000, 1.07),   # < 8B  : still noticeable
    (0, 1.035),              # >= 8B : metadata and scales only
)


def gguf_overhead_factor(params_total: int) -> float:
    """Multiplier from nominal quantized weight bytes to expected on-disk GGUF size (a PRIOR)."""
    n = int(params_total)
    for threshold, factor in _OVERHEAD_TIERS:
        if threshold and n < threshold:
            return factor
    return _OVERHEAD_TIERS[-1][1]


def weights_bytes_for(params_total: int, quant: Union[str, QuantProfile]) -> int:
    """Estimated on-disk/resident byte size of ``params_total`` weights at ``quant``.

    ``params x bits / 8`` (arithmetic) times :func:`gguf_overhead_factor` (a prior). Uses the TOTAL
    parameter count even for mixture-of-experts models: every expert has to be somewhere, and MoE's
    advantage is in bytes READ per token, not bytes stored."""
    q = quant if isinstance(quant, QuantProfile) else quant_by_name(quant)
    nominal = float(params_total) * float(q.bits_per_weight) / 8.0
    return int(nominal * gguf_overhead_factor(params_total))


# =============================================================================================
# Use cases — the product's taste, written down
#
# Each entry maps a user-facing task to the capability axes that task actually depends on. The
# weights are a statement of opinion and they are the thing a user should argue with; they are
# normalized before use, so what matters is the RATIOS, not that a row sums to 1.
# =============================================================================================
USE_CASES: Dict[str, Dict[str, float]] = {
    # The default when the user says nothing. Broad and unopinionated: whether the answer is
    # correct, whether it did what was asked, whether it reads well. Coding and maths get token
    # weight so a specialist is not actively punished, but neither can carry a model on its own.
    "general": {"instruction_following": 0.25, "reasoning": 0.20, "knowledge": 0.20,
                "writing": 0.20, "coding": 0.05, "math": 0.05, "tool_use": 0.05},

    # Helping with schoolwork is mostly maths and step-by-step reasoning, and it is unusually
    # sensitive to instruction following ("show your working", "don't just give the answer").
    # Knowledge matters less than people assume: the facts are in the textbook in front of them.
    "homework": {"math": 0.35, "reasoning": 0.30, "instruction_following": 0.20,
                 "knowledge": 0.10, "writing": 0.05},

    # Prose. Voice and fluency dominate, knowledge supports it (a writer that invents the wrong
    # century is not writing well), and technical axes are irrelevant.
    "writing": {"writing": 0.50, "knowledge": 0.20, "instruction_following": 0.20,
                "reasoning": 0.10},

    # Writing and fixing code. Coding dominates but cannot be the only term: a large part of real
    # coding is reasoning about a system, and a model that ignores the requested format wastes the
    # rest. Weighted heavily enough that a code-specialised fine-tune beats a stronger generalist —
    # which is the entire reason to carry specialist rows — but not so heavily that a specialist
    # which cannot follow an instruction wins anyway.
    "coding": {"coding": 0.55, "reasoning": 0.20, "instruction_following": 0.15,
               "tool_use": 0.05, "math": 0.05},

    # Maths proper. Reasoning is nearly as heavy as maths itself because the failure mode is a lost
    # thread, not a forgotten identity.
    "math": {"math": 0.55, "reasoning": 0.35, "instruction_following": 0.10},

    # Reading around a subject. Knowledge and reasoning lead; long_context is weighted because
    # research means holding several sources at once.
    "research": {"knowledge": 0.35, "reasoning": 0.30, "long_context": 0.20, "writing": 0.10,
                 "instruction_following": 0.05},

    # Images. Vision is weighted so heavily that a text-only model (vision = 0.0) is effectively
    # excluded — which is correct: it cannot do the task at all, and no amount of reasoning fixes
    # that.
    "vision": {"vision": 0.60, "instruction_following": 0.15, "knowledge": 0.15, "reasoning": 0.10},

    # Long reports, contracts, whole codebases pasted in. The axis that decides this is whether the
    # model still retrieves accurately at depth, not how clever it is at the top of the window.
    "long_documents": {"long_context": 0.45, "knowledge": 0.20, "reasoning": 0.15, "writing": 0.10,
                       "instruction_following": 0.10},

    # Character and collaborative fiction. Prose plus staying in the frame it was given.
    "roleplay": {"writing": 0.50, "instruction_following": 0.25, "knowledge": 0.15,
                 "reasoning": 0.10},

    # Function calling as the primary job. Instruction following is weighted second because a
    # malformed argument object fails exactly as hard as a wrong tool choice.
    "tool_use": {"tool_use": 0.50, "instruction_following": 0.25, "reasoning": 0.15,
                 "coding": 0.10},

    # ForgeLoop's own use case: an agent that edits a repo, runs the tests and reacts. Coding still
    # leads, but tool_use is weighted nearly as heavily as coding is in plain "coding", because an
    # agent that writes beautiful code and cannot call the test runner produces nothing. A little
    # long_context for the repo it has to hold in its head.
    "agentic_coding": {"coding": 0.35, "tool_use": 0.25, "instruction_following": 0.20,
                       "reasoning": 0.15, "long_context": 0.05},

    # "I want it to feel instant." The only use case that leans on speed_efficiency, and it still
    # weights instruction_following heavily: a fast model that ignores the request is not fast, it
    # is quickly useless.
    "low_latency": {"speed_efficiency": 0.55, "instruction_following": 0.25, "coding": 0.10,
                    "reasoning": 0.10},
}

# Synonyms callers actually type, plus the labels ``UserPreference.use_cases`` uses in the fleet
# contract (``code``, ``chat``, ``tools``). Mapped rather than added as real use cases so there is
# exactly one definition of each weight vector.
USE_CASE_ALIASES: Dict[str, str] = {
    "chat": "general", "assistant": "general", "default": "general",
    "code": "coding", "programming": "coding", "dev": "coding",
    "agent": "agentic_coding", "agentic": "agentic_coding", "swe": "agentic_coding",
    "tools": "tool_use", "function_calling": "tool_use", "tool-use": "tool_use",
    "creative": "writing", "prose": "writing",
    "study": "homework", "school": "homework", "tutoring": "homework",
    "images": "vision", "multimodal": "vision",
    "docs": "long_documents", "documents": "long_documents", "long-documents": "long_documents",
    "rag": "research", "search": "research",
    "fast": "low_latency", "speed": "low_latency", "latency": "low_latency",
    "low-latency": "low_latency",
}

#: Bounded discount applied to a row's score for being poorly characterised. A row with
#: ``confidence=0`` scores 10% below an identical row with ``confidence=1``. Deliberately small: it
#: settles ties between comparable rows, and cannot flip a decision where one model is genuinely
#: much better suited than another.
CONFIDENCE_DISCOUNT: float = 0.10


def resolve_use_cases(spec: Any) -> Dict[str, float]:
    """Turn whatever the caller passed into a normalized weight vector over :data:`CAPABILITY_AXES`.

    Accepts, in increasing order of specificity:

    * ``None`` / empty            -> ``general``
    * ``"coding"``                -> that use case
    * ``["coding", "tool_use"]``  -> those use cases, equally weighted
    * ``{"coding": 3, "writing": 1}`` -> those use cases in that ratio

    Each label resolves in a fixed order: an exact :data:`USE_CASES` key, then
    :data:`USE_CASE_ALIASES`, then — and this is the useful escape hatch — a raw CAPABILITY AXIS
    name, which means "weight this axis and nothing else" (so ``"reasoning"`` is a legal request even
    though it is not a use case). Anything else raises :class:`CatalogError`; a silently-ignored
    label would produce a confident recommendation for a request we did not understand.

    Non-positive, NaN and infinite weights are dropped (matching
    ``UserPreference.normalized_use_cases``). The returned vector sums to 1.0 and is deterministic:
    labels are processed in the caller's order and axes are emitted in :data:`CAPABILITY_AXES`
    order."""
    pairs: List[Tuple[str, float]] = []
    if spec is None:
        pairs = [("general", 1.0)]
    elif isinstance(spec, str):
        pairs = [(spec, 1.0)]
    elif isinstance(spec, Mapping):
        for k, v in spec.items():
            try:
                w = float(v)
            except (TypeError, ValueError):
                continue
            if w > 0.0 and w == w and w != float("inf"):
                pairs.append((str(k), w))
    elif isinstance(spec, Iterable):
        pairs = [(str(k), 1.0) for k in spec]
    else:
        raise CatalogError(
            f"use cases: expected a string, a sequence or a mapping, got {type(spec).__name__}")
    if not pairs:
        pairs = [("general", 1.0)]

    weights: Dict[str, float] = {axis: 0.0 for axis in CAPABILITY_AXES}
    total_in = 0.0
    for label, w in pairs:
        vector = _use_case_vector(label)
        total_in += w
        for axis, aw in vector.items():
            weights[axis] += w * aw
    total = sum(weights.values())
    if total <= 0.0 or total_in <= 0.0:  # every listed use case had all-zero weights: fall back
        return _use_case_vector("general")
    return {axis: weights[axis] / total for axis in CAPABILITY_AXES}


def _use_case_vector(label: str) -> Dict[str, float]:
    """One label -> a normalized axis vector. See :func:`resolve_use_cases` for the resolution order."""
    key = str(label).strip().lower().replace(" ", "_")
    canonical = key if key in USE_CASES else USE_CASE_ALIASES.get(key)
    if canonical is not None:
        raw = USE_CASES[canonical]
    elif key in _CAPABILITY_AXIS_SET:
        raw = {key: 1.0}
    else:
        known = ", ".join(sorted(USE_CASES))
        raise CatalogError(f"unknown use case {label!r}; known use cases: {known} "
                           f"(a bare capability axis is also accepted: {', '.join(CAPABILITY_AXES)})")
    total = sum(float(v) for v in raw.values())
    if total <= 0.0:
        raise CatalogError(f"use case {canonical or key!r} has non-positive total weight")
    return {axis: float(raw.get(axis, 0.0)) / total for axis in CAPABILITY_AXES}


# =============================================================================================
# Records
# =============================================================================================
@dataclass(frozen=True)
class CatalogEntry:
    """One model row. Frozen: a catalog is a value, and a merge produces a new one.

    ``params_active`` equals ``params_total`` for dense models and is much smaller for MoE. That
    single distinction is why a 235B model can be the right answer on a CPU-only box with enough
    RAM: capacity scales with the total, but the bytes read per token scale with the active count.

    ``capability`` is a complete map over :data:`CAPABILITY_AXES` — validation guarantees every axis
    is present and in ``[0, 1]``, so consumers never need a ``.get(axis, 0.0)``.

    ``source`` records which file the row came from (the shipped catalog, a user overlay, or
    ``"inline"`` for rows built in code/tests). It is not part of the schema; it is set by the
    loader so that ``forgeloop fleet recommend`` can tell a user which of their files won."""

    id: str
    display_name: str
    hf_repo: str
    gguf_repos: Tuple[str, ...]
    params_total: int
    params_active: int
    kind: str
    context_native: int
    license: str
    released: str
    family: str
    capability: Dict[str, float]
    evidence: str
    confidence: float
    tags: Tuple[str, ...] = ()
    notes: str = ""
    source: str = "inline"

    @property
    def is_moe(self) -> bool:
        """True for a mixture-of-experts row (declared ``kind`` or an active count below the total)."""
        return self.kind == "moe" or int(self.params_active) < int(self.params_total)

    @property
    def active_fraction(self) -> float:
        """Fraction of the weights read per token: 1.0 for dense, ``active/total`` for MoE.

        This is the multiplier on bytes-per-token, and therefore on decode speed. It is NOT a
        multiplier on footprint — all the experts still have to be resident or paged."""
        total = int(self.params_total)
        if total <= 0:
            return 1.0
        return clamp(float(self.params_active) / float(total), 0.0, 1.0)

    @property
    def params_billions(self) -> float:
        """Total parameters in billions, for display and size-tier logic."""
        return float(self.params_total) / 1e9

    @property
    def is_non_commercial(self) -> bool:
        """True when the licence string advertises a non-commercial restriction.

        A string test, not a legal opinion: it exists so the recommender can attach a caveat and the
        user can go read the actual licence. Rows are expected to spell the restriction out in the
        ``license`` field (e.g. ``"mnpl-0.1 (non-commercial)"``)."""
        text = self.license.lower()
        return "non-commercial" in text or "noncommercial" in text or "-nc" in text

    def weights_bytes(self, quant: Union[str, QuantProfile] = DEFAULT_QUANT_HINT) -> int:
        """Estimated resident/on-disk size of this model's weights at ``quant`` (see
        :func:`weights_bytes_for` — arithmetic times a documented overhead PRIOR)."""
        return weights_bytes_for(self.params_total, quant)

    def haystack(self) -> str:
        """The lowercase text :meth:`Catalog.search` matches against."""
        return " ".join([self.id, self.display_name, self.family, self.hf_repo, self.kind,
                         " ".join(self.tags), " ".join(self.gguf_repos)]).lower()

    def to_dict(self) -> Dict[str, Any]:
        """Schema-shaped plain data (``source`` excluded — it is loader bookkeeping, not schema)."""
        return {
            "id": self.id,
            "display_name": self.display_name,
            "hf_repo": self.hf_repo,
            "gguf_repos": list(self.gguf_repos),
            "params_total": self.params_total,
            "params_active": self.params_active,
            "kind": self.kind,
            "context_native": self.context_native,
            "license": self.license,
            "released": self.released,
            "family": self.family,
            "tags": list(self.tags),
            "capability": dict(self.capability),
            "evidence": self.evidence,
            "confidence": self.confidence,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class MemoryBudget:
    """How many bytes of each pool the fleet is willing to spend on a model.

    Not "how much the machine has" — how much it may USE. The difference is the headroom policy
    documented on :func:`usable_memory_bytes`. ``unified`` marks Apple Silicon and iGPUs, where the
    two pools are the same silicon and must never be summed."""

    vram_bytes: int = 0
    ram_bytes: int = 0
    unified: bool = False

    @property
    def total_bytes(self) -> int:
        """Total spendable bytes. Safe to sum because ``usable_memory_bytes`` already collapsed the
        unified case into ``ram_bytes`` with ``vram_bytes = 0``."""
        return int(self.vram_bytes) + int(self.ram_bytes)


# Headroom policy: ONE OWNER, and it is not this module.
#
# :mod:`forgeloop.fleet.feasibility` decides how much of a machine the fleet may spend, and
# :func:`usable_memory_bytes` now asks it rather than re-deriving the answer.
#
# This module used to carry its own rule (a 512 MiB VRAM reserve, a 1 GiB RAM reserve, and
# proportional caps). It was close to feasibility's, which is exactly what made it dangerous: on a
# Windows box with a 6 GB card the two disagreed by 512 MiB of VRAM and ~3 GB of RAM, because
# feasibility charges a documented extra allowance for WDDM's VRAM residency and for a desktop
# session's resident baseline and this module did not. The recommender ran on the looser budget and
# the planner on the tighter one, so `fleet recommend` could hand a user a model, a context length
# and a "try it" command that `fleet plan` then refused — the specific failure of handing somebody a
# configuration that cannot load. A near-duplicate of a safety margin is worse than no duplicate.
#
# The unified-memory collapse stays here, because it is about the SHAPE of the budget rather than
# its size: feasibility reports the two pools separately, and on Apple Silicon / an iGPU they are
# the same silicon and must never be summed.


def usable_memory_bytes(hardware: HardwareProfile) -> MemoryBudget:
    """How much VRAM and RAM the fleet may spend on this machine.

    A thin shape-adapter over :func:`forgeloop.fleet.feasibility.usable_vram_bytes` and
    :func:`~forgeloop.fleet.feasibility.usable_ram_bytes`, which own the margin policy: prefer the
    AVAILABLE figure when detection produced one (it respects the browser and the game the user
    already has running), fall back to the total, then subtract a flat-plus-proportional margin and
    the platform allowance. Delegating rather than re-deriving is the point — see the block comment
    above for the failure the second copy caused.

    Unified memory (Apple Silicon, iGPUs) collapses to a single pool reported in ``ram_bytes`` with
    ``vram_bytes = 0`` and ``unified=True``. Summing a unified GPU's "VRAM" with system RAM would
    double-count the same DRAM and produce a budget twice the size of the machine — the single worst
    failure this function can have, since it turns "won't fit" into "will fit" for exactly the models
    a laptop cannot run.

    Returns zeros rather than raising on a machine where nothing was detected; a zero budget means
    every candidate is infeasible, which is the honest answer to "what can I run?" when we do not
    know what the machine is."""
    ram = max(0, int(usable_ram_bytes(hardware)))

    gpus = [g for g in hardware.gpus if int(g.vram_total_bytes) > 0]
    if not gpus:
        return MemoryBudget(vram_bytes=0, ram_bytes=ram, unified=False)
    if any(g.unified_memory for g in gpus):
        return MemoryBudget(vram_bytes=0, ram_bytes=ram, unified=True)
    return MemoryBudget(vram_bytes=max(0, int(usable_vram_bytes(hardware))),
                        ram_bytes=ram, unified=False)


# =============================================================================================
# Scoring
# =============================================================================================
def capability_score(entry: CatalogEntry, use_cases: Any = None) -> float:
    """How well ``entry`` is believed to suit ``use_cases``, in ``[0, 1]``.

    The weighted average of the entry's capability axes under the vector
    :func:`resolve_use_cases` produces, discounted for how well characterised the row is:

        ``score = sum(w_axis * capability[axis]) * (1 - CONFIDENCE_DISCOUNT * (1 - confidence))``

    The weight vector is normalized, so the raw average is already in ``[0, 1]`` and scores are
    comparable across use cases. The confidence term is a BOUNDED multiplier — at most a 10% haircut
    — which is the whole design: it decides ties between rows we believe are equally good, and it
    cannot rescue or sink a row whose capability gap is real. An unbounded confidence weighting would
    quietly turn "we have not looked at this model much" into "this model is bad", which is a
    different claim and not one the catalog is entitled to make.

    Deterministic and side-effect free; raises :class:`CatalogError` only for an unknown use case."""
    weights = resolve_use_cases(use_cases)
    raw = 0.0
    for axis, w in weights.items():
        if w:
            raw += w * clamp(float(entry.capability.get(axis, 0.0)), 0.0, 1.0)
    conf = clamp(float(entry.confidence), 0.0, 1.0)
    return clamp(raw * (1.0 - CONFIDENCE_DISCOUNT * (1.0 - conf)), 0.0, 1.0)


# =============================================================================================
# Validation
# =============================================================================================
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_RELEASED_RE = re.compile(r"^\d{4}-\d{2}(-\d{2})?$")
_KINDS = ("dense", "moe")

_REQUIRED_FIELDS = ("id", "display_name", "hf_repo", "gguf_repos", "params_total", "params_active",
                    "kind", "context_native", "license", "released", "family", "capability",
                    "evidence", "confidence")
_OPTIONAL_FIELDS = ("tags", "notes")


def _fail(where: str, field_name: str, message: str) -> "CatalogError":
    """Build the one error shape this module raises: ``<where>: field '<field>' <message>``."""
    return CatalogError(f"{where}: field {field_name!r} {message}")


def _as_int(raw: Any, where: str, name: str, *, minimum: int = 0) -> int:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise _fail(where, name, f"must be a number (got {type(raw).__name__} {raw!r})")
    value = int(raw)
    if value != float(raw):
        raise _fail(where, name, f"must be a whole number (got {raw!r})")
    if value < minimum:
        raise _fail(where, name, f"must be >= {minimum} (got {value})")
    return value


def _as_unit_float(raw: Any, where: str, name: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise _fail(where, name, f"must be a number in [0, 1] (got {type(raw).__name__} {raw!r})")
    value = float(raw)
    if not (value == value) or value < 0.0 or value > 1.0:
        raise _fail(where, name, f"must be a number in [0, 1] (got {raw!r})")
    return value


def _as_str(raw: Any, where: str, name: str, *, allow_empty: bool = False) -> str:
    if not isinstance(raw, str):
        raise _fail(where, name, f"must be a string (got {type(raw).__name__} {raw!r})")
    value = raw.strip()
    if not value and not allow_empty:
        raise _fail(where, name, "must be a non-empty string")
    return value


def _validate_row(raw: Any, index: int, source: str) -> CatalogEntry:
    """Validate one plain-data row into a :class:`CatalogEntry`.

    The error message always identifies the row by id when there is one and by index when there is
    not, and always names the field — the two things needed to go fix the file."""
    label = f"{source}[{index}]"
    if not isinstance(raw, dict):
        raise CatalogError(f"{label}: expected an object, got {type(raw).__name__}")

    raw_id = raw.get("id")
    where = f"{label} {raw_id!r}" if isinstance(raw_id, str) and raw_id.strip() else label

    unknown = sorted(set(raw) - set(_REQUIRED_FIELDS) - set(_OPTIONAL_FIELDS))
    if unknown:
        raise CatalogError(
            f"{where}: unknown field(s) {unknown}; known fields: "
            f"{sorted(_REQUIRED_FIELDS + _OPTIONAL_FIELDS)}")
    missing = [f for f in _REQUIRED_FIELDS if f not in raw]
    if missing:
        raise CatalogError(f"{where}: missing required field(s) {missing}")

    entry_id = _as_str(raw["id"], where, "id")
    if not _ID_RE.match(entry_id):
        raise _fail(where, "id",
                    "must be lowercase and match [a-z0-9][a-z0-9._-]* (ids appear in CLI arguments "
                    f"and cache paths; got {entry_id!r})")

    kind = _as_str(raw["kind"], where, "kind")
    if kind not in _KINDS:
        raise _fail(where, "kind", f"must be one of {list(_KINDS)} (got {kind!r})")

    released = _as_str(raw["released"], where, "released")
    if not _RELEASED_RE.match(released):
        raise _fail(where, "released", f"must be YYYY-MM or YYYY-MM-DD (got {released!r})")

    repos_raw = raw["gguf_repos"]
    if not isinstance(repos_raw, list) or not repos_raw:
        raise _fail(where, "gguf_repos", "must be a non-empty list of repo id strings")
    gguf_repos = tuple(_as_str(r, where, f"gguf_repos[{i}]") for i, r in enumerate(repos_raw))

    params_total = _as_int(raw["params_total"], where, "params_total", minimum=1)
    params_active = _as_int(raw["params_active"], where, "params_active", minimum=1)
    if params_active > params_total:
        raise _fail(where, "params_active",
                    f"must be <= params_total ({params_active} > {params_total})")
    if kind == "dense" and params_active != params_total:
        raise _fail(where, "params_active",
                    f"must equal params_total for a dense model ({params_active} != {params_total}); "
                    "set kind='moe' if only some parameters are active per token")

    cap_raw = raw["capability"]
    if not isinstance(cap_raw, dict):
        raise _fail(where, "capability",
                    f"must be an object mapping capability axes to numbers in [0, 1] "
                    f"(got {type(cap_raw).__name__})")
    extra_axes = sorted(set(cap_raw) - _CAPABILITY_AXIS_SET)
    if extra_axes:
        raise _fail(where, "capability",
                    f"has unknown axis/axes {extra_axes}; known axes: {list(CAPABILITY_AXES)}")
    capability: Dict[str, float] = {}
    for axis in CAPABILITY_AXES:
        if axis not in cap_raw:
            raise _fail(where, f"capability.{axis}",
                        "is required (every row must score every axis; use 0.0 for 'cannot do this "
                        "at all', which is the correct value for 'vision' on a text-only model)")
        capability[axis] = _as_unit_float(cap_raw[axis], where, f"capability.{axis}")

    evidence = _as_str(raw["evidence"], where, "evidence")
    if len(evidence) < 20:
        raise _fail(where, "evidence",
                    "must explain where these numbers came from (a row that cannot say how it was "
                    "scored does not load; see data/fleet/README.md)")

    tags_raw = raw.get("tags", [])
    if not isinstance(tags_raw, list):
        raise _fail(where, "tags", f"must be a list of strings (got {type(tags_raw).__name__})")

    return CatalogEntry(
        id=entry_id,
        display_name=_as_str(raw["display_name"], where, "display_name"),
        hf_repo=_as_str(raw["hf_repo"], where, "hf_repo"),
        gguf_repos=gguf_repos,
        params_total=params_total,
        params_active=params_active,
        kind=kind,
        context_native=_as_int(raw["context_native"], where, "context_native", minimum=256),
        license=_as_str(raw["license"], where, "license"),
        released=released,
        family=_as_str(raw["family"], where, "family"),
        capability=capability,
        evidence=evidence,
        confidence=_as_unit_float(raw["confidence"], where, "confidence"),
        tags=tuple(_as_str(t, where, f"tags[{i}]") for i, t in enumerate(tags_raw)),
        notes=_as_str(raw.get("notes", ""), where, "notes", allow_empty=True),
        source=source,
    )


def _parse_document(data: Any, source: str) -> List[CatalogEntry]:
    """Validate a whole catalog document: either a bare list of rows or ``{"models": [...]}``."""
    if isinstance(data, dict):
        rows = data.get("models")
        if rows is None:
            raise CatalogError(f"{source}: object form must have a 'models' array "
                               f"(keys present: {sorted(data)})")
    else:
        rows = data
    if not isinstance(rows, list):
        raise CatalogError(f"{source}: expected a list of model rows, got {type(rows).__name__}")
    entries = [_validate_row(row, i, source) for i, row in enumerate(rows)]
    seen: Dict[str, int] = {}
    for i, e in enumerate(entries):
        if e.id in seen:
            raise CatalogError(
                f"{source}[{i}] {e.id!r}: duplicate id (already defined at index {seen[e.id]}); "
                "ids must be unique within one file — use a user overlay to REPLACE a shipped row")
        seen[e.id] = i
    return entries


# =============================================================================================
# The catalog
# =============================================================================================
@dataclass(frozen=True)
class Catalog:
    """An immutable, ordered collection of :class:`CatalogEntry`, keyed by id.

    Order is file order (then overlay order), and every query returns results in a deterministic
    order derived from it — the recommender's output must not depend on dict iteration luck."""

    entries: Tuple[CatalogEntry, ...] = ()
    sources: Tuple[str, ...] = ()

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self):
        return iter(self.entries)

    def __contains__(self, model_id: object) -> bool:
        return str(model_id).strip().lower() in {e.id for e in self.entries}

    def all(self) -> List[CatalogEntry]:
        """Every entry, in catalog order. A fresh list — callers may sort it in place."""
        return list(self.entries)

    def ids(self) -> List[str]:
        """Every entry id, in catalog order."""
        return [e.id for e in self.entries]

    def get(self, model_id: str) -> CatalogEntry:
        """Look up one entry by id (case-insensitive).

        Raises :class:`CatalogError` naming near-misses rather than returning ``None``: at every call
        site a missing id is a user typo or a stale config, and both are better served by a message
        than by an exception three frames later."""
        key = str(model_id).strip().lower()
        for e in self.entries:
            if e.id == key:
                return e
        near = [e.id for e in self.entries if key and (key in e.id or e.id in key)]
        hint = f"; did you mean: {', '.join(near[:5])}" if near else ""
        raise CatalogError(f"no model with id {model_id!r} in the catalog ({len(self.entries)} "
                           f"entries){hint}")

    def find(self, model_id: str) -> Optional[CatalogEntry]:
        """:meth:`get` without the exception — ``None`` when the id is unknown."""
        key = str(model_id).strip().lower()
        for e in self.entries:
            if e.id == key:
                return e
        return None

    def by_family(self) -> Dict[str, List[CatalogEntry]]:
        """Entries grouped by ``family``, families in first-appearance order, members in catalog
        order. For presenting the catalog as a browsable tree rather than a flat list of thirty rows.

        No command consumes this yet — ``forgeloop fleet recommend`` prints a ranked shortlist, not
        a tree. Kept because it is the natural shape for that view and is covered by tests."""
        grouped: Dict[str, List[CatalogEntry]] = {}
        for e in self.entries:
            grouped.setdefault(e.family, []).append(e)
        return grouped

    def search(self, text: str) -> List[CatalogEntry]:
        """Free-text search over id, display name, family, repos, kind and tags.

        Every whitespace-separated token must match somewhere in the row (AND, not OR) — with a
        thirty-row catalog, OR matches everything and helps nobody. Results are ranked exact id >
        id prefix > id substring > everything else, ties broken by catalog order, so the output is
        stable across runs. An empty query returns everything."""
        query = str(text).strip().lower()
        if not query:
            return self.all()
        tokens = query.split()
        scored: List[Tuple[int, int, CatalogEntry]] = []
        for pos, e in enumerate(self.entries):
            hay = e.haystack()
            if not all(t in hay for t in tokens):
                continue
            if e.id == query:
                rank = 0
            elif e.id.startswith(query):
                rank = 1
            elif query in e.id:
                rank = 2
            elif query in e.display_name.lower():
                rank = 3
            else:
                rank = 4
            scored.append((rank, pos, e))
        return [e for _, _, e in sorted(scored, key=lambda t: (t[0], t[1]))]

    def fits(self, hardware: HardwareProfile,
             quant_hint: Union[str, QuantProfile] = DEFAULT_QUANT_HINT) -> List[CatalogEntry]:
        """Entries whose weights at ``quant_hint`` plausibly fit this machine's memory.

        A COARSE PREFILTER, and deliberately generous: weights at the hinted bits-per-weight plus a
        flat :data:`FITS_RUNTIME_ALLOWANCE` for KV cache, activations and the runtime process,
        compared against the whole spendable budget (VRAM + RAM, or the single unified pool). It
        knows nothing about the requested context length, the KV dtype, or whether an offload split
        is actually possible — which is why the recommender re-decides feasibility per candidate with
        the real estimator, and why this method exists only to keep obviously-hopeless rows out of
        listings and out of the expensive loop.

        A model excluded here definitely does not fit; a model included here MIGHT."""
        budget = usable_memory_bytes(hardware).total_bytes
        if budget <= 0:
            return []
        q = quant_hint if isinstance(quant_hint, QuantProfile) else quant_by_name(quant_hint)
        out: List[CatalogEntry] = []
        for e in self.entries:
            need = int(e.weights_bytes(q) * (1.0 + FITS_RUNTIME_ALLOWANCE))
            if need <= budget:
                out.append(e)
        return out

    def merge(self, entries: Any, *, source: str = "merge") -> "Catalog":
        """Return a NEW catalog with ``entries`` overlaid: same id REPLACES, new id APPENDS.

        Accepts another :class:`Catalog`, an iterable of :class:`CatalogEntry`, or an iterable of
        plain dicts (validated through the same schema as a file, so an overlay cannot smuggle in a
        row the shipped catalog would have rejected).

        Replacement keeps the ORIGINAL POSITION of the row it replaces, so a user overlay that tunes
        one row does not reshuffle the listing. New rows append in the order given. The result is a
        new value; the receiver is unchanged, which is what makes it safe to hold a shipped catalog
        as a module-level cache and hand overlays to individual callers."""
        incoming = _coerce_entries(entries, source)
        merged: List[CatalogEntry] = list(self.entries)
        index = {e.id: i for i, e in enumerate(merged)}
        for e in incoming:
            if e.id in index:
                merged[index[e.id]] = e
            else:
                index[e.id] = len(merged)
                merged.append(e)
        new_sources = tuple(self.sources) + tuple(
            s for s in dict.fromkeys(e.source for e in incoming) if s not in self.sources)
        return Catalog(entries=tuple(merged), sources=new_sources)


#: Flat allowance added on top of weight bytes by :meth:`Catalog.fits` to stand in for KV cache,
#: activations and the runtime process. A PRIOR, and a loose one: at a 4 K context it is comfortably
#: conservative for a 7B and slightly optimistic for a 70B at 32 K. The screen is meant to be
#: generous; the estimator decides.
FITS_RUNTIME_ALLOWANCE: float = 0.25


def _coerce_entries(entries: Any, source: str) -> List[CatalogEntry]:
    """Normalize a Catalog / entry iterable / dict iterable into a validated entry list."""
    if isinstance(entries, Catalog):
        return list(entries.entries)
    if isinstance(entries, (CatalogEntry, dict)):
        entries = [entries]
    items = list(entries)
    out: List[CatalogEntry] = []
    for i, item in enumerate(items):
        if isinstance(item, CatalogEntry):
            out.append(item if item.source != "inline" else replace(item, source=source))
        elif isinstance(item, dict):
            out.append(_validate_row(item, i, source))
        else:
            raise CatalogError(
                f"{source}[{i}]: expected a CatalogEntry or a plain dict, got {type(item).__name__}")
    return out


# =============================================================================================
# Locating catalog files
# =============================================================================================
def fleet_home() -> Path:
    """The fleet cache root, as owned by :func:`forgeloop.fleet.cache.cache_root`.

    Everything the fleet writes on a user's machine lives under here — downloaded weights, benchmark
    caches, autotuned configs — and so does the optional user catalog overlay. There is exactly ONE
    implementation of that layout (``$FORGELOOP_HOME/fleet``, else ``%LOCALAPPDATA%\\forgeloop\\fleet``
    on Windows, ``~/Library/Application Support/forgeloop/fleet`` on macOS, ``$XDG_DATA_HOME`` or
    ``~/.forgeloop/fleet`` otherwise) and it lives in :mod:`forgeloop.fleet.cache`. This function is
    a thin alias so the catalog overlay is found in the same directory the rest of the fleet writes
    to — a second, subtly different rule here would silently split a user's state in two on Windows
    and macOS, and their ``models.json`` overrides would appear to be ignored.

    Imported at call time, not module scope, purely to keep the import graph acyclic-by-construction;
    ``cache`` imports only ``types`` and ``util``, so this can never fail. Reads the environment at
    call time, so a test can point ``FORGELOOP_HOME`` at a tmp_path without reloading anything. Does
    NOT create the directory: reading a catalog must not have the side effect of scattering
    directories."""
    from forgeloop.fleet.cache import cache_root

    return cache_root()


def user_catalog_path() -> Path:
    """Where a user's own catalog overlay lives: ``<fleet home>/models.json``."""
    return fleet_home() / "models.json"


def builtin_catalog_path() -> Path:
    """Locate the shipped ``data/fleet/models.json``.

    Two candidates, in order: the repo checkout (``<repo>/data/fleet/models.json``, which is where it
    lives during development and in an editable install) and a copy packaged inside the package
    itself (``forgeloop/fleet/data/models.json``) for the day this is shipped as a wheel. Raises
    :class:`CatalogError` listing both paths if neither exists, because "the catalog is missing" with
    no indication of where it was looked for is an unactionable error."""
    here = Path(__file__).resolve()
    candidates = [
        here.parents[2] / "data" / "fleet" / "models.json",   # <repo>/data/fleet/models.json
        here.parent / "data" / "models.json",                 # packaged copy, if one is ever added
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise CatalogError(
        "the shipped model catalog was not found; looked in: "
        + ", ".join(str(c) for c in candidates))


def load(path: Optional[Union[str, Path]] = None, *,
         include_user: bool = True,
         user_path: Optional[Union[str, Path]] = None) -> Catalog:
    """Load and validate a catalog, optionally overlaid with the user's own file.

    ``path`` defaults to the shipped :func:`builtin_catalog_path`. ``user_path`` defaults to
    :func:`user_catalog_path` and is applied only when it exists — a missing overlay is the normal
    case, not an error. Set ``include_user=False`` for a hermetic load (tests, and any code path
    that must reason about the shipped catalog specifically).

    Every row in both files is validated: a malformed user overlay fails loudly rather than
    poisoning the shipped rows. Errors name the file, the row and the field.

    Raises :class:`CatalogError` for a missing file, invalid JSON, or any schema violation."""
    base_path = Path(path) if path is not None else builtin_catalog_path()
    catalog = Catalog(entries=tuple(_load_file(base_path)), sources=(str(base_path),))
    if include_user:
        overlay = Path(user_path) if user_path is not None else user_catalog_path()
        if overlay.is_file():
            catalog = catalog.merge(_load_file(overlay), source=str(overlay))
    return catalog


def _load_file(path: Path) -> List[CatalogEntry]:
    """Read + parse + validate one catalog file. Every failure becomes a :class:`CatalogError`."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise CatalogError(f"catalog file not found: {path}") from exc
    except OSError as exc:
        raise CatalogError(f"catalog file could not be read: {path} ({exc})") from exc
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise CatalogError(f"catalog file is not valid JSON: {path} ({exc})") from exc
    return _parse_document(data, str(path))
