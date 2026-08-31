"""Fleet planning — the deterministic spine that turns a model reference into ONE configuration.

Every other module in :mod:`forgeloop.fleet` answers one question about one stage. This file is the
only place that knows the ORDER, and the order is the product::

    reference ──parse──▶ HubRef ──resolve──▶ ModelFile[]  ──inspect──▶ ModelProfile
                                                                          │
      Candidate[] ◀──screen── InferenceConfig[] ◀──generate──────────────┘
           │                        (memory.estimate + feasibility.check per config)
           └──predict──▶ PerfPrediction ──rank──▶ Plan(chosen, alternatives, rejected)

**The mechanism.** :func:`plan` is a pure function of five injectable inputs — a reference string, a
:class:`~forgeloop.fleet.types.HardwareProfile`, a :class:`~forgeloop.fleet.types.UserPreference`, a
hub client and a :class:`~forgeloop.fleet.types.RuntimeProfile`. Given the same five it always
returns the same :class:`Plan`: the candidate generator, the memory model, the predictor and the
ranker are each individually deterministic and nothing here adds a clock, a random tiebreak or an
environment read that is not passed in. That is what makes "why did ForgeLoop pick that?" an
answerable question — the whole decision is reproducible from the four records the plan carries.

**Why the rejected candidates are a first-class output.** A planner that returns only its winner is
unfalsifiable. The interesting question when a user disagrees with the plan is almost never "what
did you pick" but "why did you not pick the bigger one", and the answer is a specific number: the
configuration was 3.2 GB over the graphics card's usable capacity. So :attr:`Plan.rejected` keeps
every configuration the feasibility gate dropped, each one still carrying the
:class:`~forgeloop.fleet.types.Feasibility` record that dropped it, and :meth:`Plan.advanced` prints
them. The cost is memory for a few dozen small dataclasses; the benefit is that the planner can be
argued with.

**Two audiences, two renderings.** :meth:`Plan.summary` is for somebody who has never heard of a KV
cache: it names no format, no flag and no acronym, and it says "estimated" out loud on every number
that came from arithmetic rather than from a stopwatch. :meth:`Plan.advanced` is for somebody
debugging a bad plan: every knob of the chosen :class:`~forgeloop.fleet.types.InferenceConfig`, the
full memory arithmetic term by term, the predictor's own list of assumptions, and the rejected
candidates with their reasons. Neither is a summary of the other — they are different documents.

**Failure is a Plan, not an exception.** :func:`plan` never propagates an exception to its caller.
A model that does not exist, a hub that 404s, a machine too small for anything in the repo, a GGUF
whose header is corrupt — each becomes a :class:`Plan` with ``ok=False``, a plain-language
:attr:`Plan.error`, the :attr:`Plan.stage` it died in, and a :attr:`Plan.next_step` naming the one
thing the user should do about it. The CLI's job is then to print, not to catch. The one thing this
buys that a try/except at the call site would not: a *failed* plan still carries the hardware
profile and whatever model facts were resolved before the failure, which is exactly the context a
bug report needs.

**Honest limitations — what is estimated here and what is measured.**

* Nothing in this file measures performance. ``decode_tps``/``prefill_tps``/``ttft_s`` on the
  chosen candidate come from :mod:`forgeloop.fleet.predict`'s analytic bandwidth model and carry
  ``basis="analytic"``. They are labelled "estimated" in both renderings, and
  :mod:`forgeloop.fleet.autotune` is what replaces them with measurements.
* Memory is arithmetic too. It is *good* arithmetic — the KV term is exact given the architecture,
  and the weight term is a real file size whenever the repo listing or the local file gave us one —
  but the compute buffer and the backend overhead are priors, and :meth:`Plan.advanced` says which
  is which via the ``weights_from_file_size`` flag the memory model sets.
* Model inspection degrades in three documented steps: a GGUF header (authoritative), a
  ``config.json`` (architecture authoritative, parameter count derived), or the model NAME (a
  guess about a marketing string). :attr:`ModelProfile.source` records which one ran and both
  renderings print it; a plan built on a name-derived profile says so in its first paragraph.
* The plan is a *pre-launch* judgement. It cannot know that a driver will refuse an allocation it
  has room for, that another process will take the card between planning and launching, or that
  this llama.cpp build has a bug with this architecture. :mod:`forgeloop.fleet.recovery` owns that
  world, and :mod:`forgeloop.fleet.session` is what wires the two together.

PURE STDLIB. Importing this module runs no detection, opens no socket and spawns no process.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from forgeloop.fleet import candidates as candidates_mod
from forgeloop.fleet import feasibility as feasibility_mod
from forgeloop.fleet import gguf as gguf_mod
from forgeloop.fleet import hub as hub_mod
from forgeloop.fleet import inspect as inspect_mod
from forgeloop.fleet import memory as memory_mod
from forgeloop.fleet import predict as predict_mod
from forgeloop.fleet import quant as quant_mod
from forgeloop.fleet import rank as rank_mod
from forgeloop.fleet.hub import HubRef
from forgeloop.fleet.types import (
    Candidate,
    ExecutionMode,
    Feasibility,
    FleetError,
    HardwareProfile,
    InferenceConfig,
    MemoryEstimate,
    ModelFile,
    ModelProfile,
    PerfPrediction,
    Profile,
    RuntimeProfile,
    UserPreference,
)
from forgeloop.fleet.util import fmt_bytes, fmt_tps, pct

__all__ = [
    "DEFAULT_RUNTIME",
    "MAX_ALTERNATIVES",
    "MAX_REJECTED",
    "Plan",
    "adopt",
    "chosen_header",
    "header_for",
    "plan",
]

#: The runtime the planner assumes when the caller names none. llama.cpp is the only adapter that
#: is implemented (see :mod:`forgeloop.fleet.runtimes`), so this is a statement of fact, not a
#: preference: planning for a stub adapter would produce candidates nothing can launch.
DEFAULT_RUNTIME: str = "llama.cpp"

#: How many runners-up :attr:`Plan.alternatives` keeps. The ranker returns everything; a plan that
#: carried all of it would make ``advanced()`` unreadable and the JSON form enormous. Six is enough
#: to show the shape of the trade-off (a bigger format, a longer context, a CPU fallback) without
#: turning the output into a table nobody reads.
MAX_ALTERNATIVES: int = 6

#: How many rejected candidates are kept, ordered by how CLOSE they came to fitting. The near
#: misses are the informative ones — "the next size up was 1.4 GB over" tells a user whether more
#: RAM would change the answer, while the twentieth rejection at 40 GB over tells them nothing.
MAX_REJECTED: int = 12

#: Prompt length the plan's time-to-first-token estimate assumes, in tokens. A coding agent's first
#: turn carries a system prompt, a task and some file context; ~1k tokens is a plausible middle for
#: that shape. It is a PRIOR, not a measurement, and it only moves ``ttft_s`` — never the ranking.
PLAN_PROMPT_TOKENS: int = 1024

#: Pool name -> the words a person who does not know the acronym would use. Used only by
#: :meth:`Plan.summary`; :meth:`Plan.advanced` prints the pool names as the rest of the fleet
#: spells them, because its reader is grepping for "VRAM".
_POOL_WORDS: Dict[str, str] = {
    "vram": "graphics-card memory",
    "ram": "system memory",
    "unified": "memory (shared between the processor and the graphics chip)",
    "disk": "free disk space",
}

_GGUF_EXT = ".gguf"


# =============================================================================================
# The Plan record
# =============================================================================================
@dataclass
class Plan:
    """The complete, inspectable output of one planning run — success or failure.

    A ``Plan`` is a *record of a decision*, not a handle to anything: it holds no process, no
    socket and no open file, it is safe to keep, log or serialize, and building one has no side
    effects. :mod:`forgeloop.fleet.session` is what turns one into a running server.

    ``ok`` is defined as "a configuration was produced", and it is exactly the negation of
    ``error``: the pipeline either returns something launchable or says why it could not. There is
    no third state, and in particular there is no "here is a config but it might not work" — a
    configuration that did not clear :func:`forgeloop.fleet.feasibility.check` is in ``rejected``.

    The four context fields (``hardware``, ``model``, ``runtime``, ``pref``) are populated as far as
    the pipeline got before it stopped, which is why they are present on failed plans too. A plan
    that died in ``resolve`` still knows what machine it was planning for."""

    #: The reference the user typed, verbatim.
    reference: str = ""
    #: The parsed form, or ``None`` when parsing itself failed.
    ref: Optional[HubRef] = None
    hardware: HardwareProfile = field(default_factory=HardwareProfile)
    model: ModelProfile = field(default_factory=ModelProfile)
    runtime: RuntimeProfile = field(default_factory=RuntimeProfile)
    pref: UserPreference = field(default_factory=UserPreference)
    #: Every whole-model file the reference resolved to, one entry per quantization (shard sets
    #: already collapsed by :func:`forgeloop.fleet.hub.group_files`).
    model_files: List[ModelFile] = field(default_factory=list)

    #: The winner, or ``None`` on a failed plan.
    chosen: Optional[Candidate] = None
    #: Runners-up, best first, capped at :data:`MAX_ALTERNATIVES`.
    alternatives: List[Candidate] = field(default_factory=list)
    #: Configurations the feasibility gate dropped, closest-to-fitting first, capped at
    #: :data:`MAX_REJECTED`. Each keeps the :class:`Feasibility` that dropped it.
    rejected: List[Candidate] = field(default_factory=list)

    #: Things the reader should know that are not errors — a heuristic profile, a missing runtime,
    #: a quantization the reference asked for that the repo does not ship.
    notes: List[str] = field(default_factory=list)
    #: Empty on success. On failure, one plain sentence naming what went wrong.
    error: str = ""
    #: Empty on success. On failure, the one thing to try next.
    next_step: str = ""
    #: The stage that produced this plan: ``parse``, ``resolve``, ``inspect``, ``generate``,
    #: ``screen``, ``rank`` or ``done``.
    stage: str = ""
    #: Whether the run was forbidden from touching the network.
    offline: bool = False

    # -- derived ------------------------------------------------------------------------------
    @property
    def ok(self) -> bool:
        """True when a launchable configuration was produced."""
        return self.chosen is not None and not self.error

    @property
    def config(self) -> Optional[InferenceConfig]:
        """The chosen :class:`InferenceConfig`, or ``None`` on a failed plan."""
        return self.chosen.config if self.chosen is not None else None

    @property
    def estimate(self) -> MemoryEstimate:
        """The chosen candidate's memory estimate (an empty one on a failed plan)."""
        return self.chosen.estimate if self.chosen is not None else MemoryEstimate()

    @property
    def chosen_model(self) -> ModelProfile:
        """The model profile **of the format that was chosen** — not the repo-level one.

        ``self.model`` describes the repo through whichever file's header was read, and for a repo
        that publishes many quantizations that is normally the LARGEST one: on
        ``unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF`` it carries ``quant="BF16"`` and
        ``weights_bytes=61.1 GB`` while the chosen configuration is a 18.6 GB Q4_K_M. Every
        candidate is sized against its own profile inside :func:`_screen` (see :func:`_model_for`),
        so the plan's printed arithmetic has always been right; what was NOT right was every caller
        outside this module that reached for ``plan.model`` and handed it to
        :func:`forgeloop.fleet.memory.estimate`. On the 30B that produced a 53 GB resident set for a
        configuration whose real one is 16.6 GB — a 3.2x error, in the direction that makes
        :mod:`forgeloop.fleet.residency` call a launchable placement impossible and
        :mod:`forgeloop.fleet.promptcache` refuse a slot that fits.

        Falls back to ``self.model`` on a failed plan, where there is no chosen format to describe.
        """
        if self.chosen is not None and self.chosen.model is not None:
            return self.chosen.model
        return self.model

    @property
    def prediction(self) -> PerfPrediction:
        """The chosen candidate's predicted performance (an empty one on a failed plan)."""
        return self.chosen.prediction if self.chosen is not None else PerfPrediction()

    @property
    def display_name(self) -> str:
        """A model name safe to show a non-expert: no file extension, no format tag, no shard suffix.

        Repos are named ``bartowski/Qwen_Qwen3-8B-GGUF`` and files are named
        ``Qwen_Qwen3-8B-Q4_K_M-00001-of-00002.gguf``. Both spellings leak the two acronyms
        :meth:`summary` promises not to use, so the display name strips them. It is cosmetic and
        lossy on purpose: :meth:`advanced` prints the real repo id and the real filename."""
        return _display_name(self.model, self.ref, self.reference)

    @property
    def download_bytes(self) -> int:
        """Bytes that would REALLY have to be fetched, or 0 if local/unknown.

        Sums the listing sizes of the files belonging to the chosen quantization, **skipping any
        that are already on this disk**. It is 0 for a local reference (nothing to fetch) and 0 when
        the listing carried no sizes — never a guess, because "5 GB" and "we do not know" must not
        print the same.

        The already-present check is not decoration. Without it a plan for a model sitting in the
        fleet's own cache still printed "First-time setup 2.3 GB to download, once", and ``serve``
        asked the user to consent to a download that :func:`forgeloop.fleet.session.ensure_model`
        was going to skip anyway. The launcher was right and the number was wrong, which is the more
        dangerous way round: the user is being asked to approve a cost that is not real.

        Touching the filesystem inside a property is a deliberate trade. It is two ``stat`` calls
        per file, it is the same lookup the launcher performs
        (:func:`forgeloop.fleet.cache.find_local_model`, one implementation, not a second copy that
        can disagree with it), and the alternative — a number computed once at plan time — goes
        stale the moment a download finishes."""
        if self.chosen is None:
            return 0
        if self.ref is not None and self.ref.is_local:
            return 0
        from forgeloop.fleet.cache import find_local_model

        want = _quant_of(self.chosen.config.model_path, self.chosen.model)
        repo = (self.ref.repo_id if self.ref is not None else "") or self.model.repo_id
        total = 0
        for f in self.model_files:
            if _quant_of(f.filename, None, f.quant) != want:
                continue
            try:
                if find_local_model(f.repo_id or repo, f.filename) is not None:
                    continue
            except Exception:  # noqa: BLE001 - an unreadable cache means "assume it is not here"
                pass
            total += max(0, int(f.size_bytes))
        return total

    def to_dict(self) -> Dict[str, Any]:
        """A JSON-safe view — for ``forgeloop fleet plan --json`` and for logging a decision."""
        from forgeloop.fleet.types import dc_to_dict  # local: keeps the module import graph flat

        return {
            "reference": self.reference,
            "ok": self.ok,
            "stage": self.stage,
            "error": self.error,
            "next_step": self.next_step,
            "offline": self.offline,
            "display_name": self.display_name,
            "model": self.model.to_dict(),
            "runtime": dc_to_dict(self.runtime),
            "config": self.chosen.config.to_dict() if self.chosen else None,
            "estimate": dc_to_dict(self.estimate),
            "prediction": dc_to_dict(self.prediction),
            "download_bytes": self.download_bytes,
            "alternatives": [dc_to_dict(c) for c in self.alternatives],
            "rejected": [
                {"config": c.config.to_dict(), "reason": c.feasibility.reason,
                 "short_by_bytes": max(0, -int(c.feasibility.margin_bytes))}
                for c in self.rejected
            ],
            "notes": list(self.notes),
        }

    # -- renderings ---------------------------------------------------------------------------
    def summary(self) -> str:
        """The plan in plain language, for a reader who knows none of the jargon.

        Deliberate constraints, because this is the text most users will ever see: no acronym
        (VRAM, KV, GGUF, TTFT), no format name (``Q4_K_M``), no flag name, no unit that needs
        decoding — and the word "estimated" attached to every number that came out of arithmetic
        rather than off a stopwatch. Where the fleet says "graphics-card memory" the reader may
        think "the memory on my graphics card", and that is the intended reading.

        A failed plan renders here too: what went wrong, and the one thing to try."""
        name = self.display_name or "this model"
        if not self.ok:
            lines = [f"ForgeLoop cannot run {name} on this machine."]
            if self.error:
                lines += ["", f"  What went wrong   {self.error}"]
            if self.next_step:
                lines += [f"  What to try       {self.next_step}"]
            for note in self.notes:
                lines.append(f"  Also              {note}")
            return "\n".join(lines)

        assert self.chosen is not None  # `ok` guarantees it; assert documents that for readers
        cfg = self.chosen.config
        est = self.chosen.estimate
        pred = self.chosen.prediction

        # An honest headline. With no server installed the plan is a forecast, not a promise, and
        # the difference is worth one clause.
        headline = (
            f"ForgeLoop will run {name} on this machine."
            if self.runtime.available else
            f"ForgeLoop will run {name} on this machine, once the local server is installed."
        )
        lines = [headline, ""]
        lines.append(f"  Where it runs     {_placement_words(cfg, self.hardware)}")
        # "(estimated, not yet measured)" states the PROVENANCE of the number. For an
        # expert-offload placement it is not enough, because ForgeLoop knows the MAGNITUDE of its
        # own error there and it is large: measured 2.08 tok/s where this arithmetic predicted
        # about 15. Printing "about 14 tokens a second" to somebody who will get two, with only a
        # provenance label between them, sets an expectation the machine cannot meet — and this is
        # the view a non-expert reads. The `--advanced` view has carried the caveat all along; the
        # default one now carries a short version of it.
        speed_note = (
            "" if cfg.mode != ExecutionMode.MOE_STREAM else
            " - but for this kind of split ForgeLoop's estimate has measured several times too "
            "optimistic, so expect noticeably less"
        )
        lines.append(
            f"  How fast          {_speed_words(pred.decode_tps)} once it starts answering "
            f"(estimated, not yet measured{speed_note})"
        )
        lines.append(
            f"  How much it       {cfg.context:,} tokens of conversation at a time"
        )
        lines.append("    keeps in view")
        lines.append(f"  Memory it needs   {_memory_words(est, self.hardware)} (estimated)")
        if self.download_bytes > 0:
            lines.append(
                f"  First-time setup  {fmt_bytes(self.download_bytes)} to download, once"
            )
        elif self.ref is not None and self.ref.is_local:
            lines.append("  First-time setup  nothing to download — the file is already here")

        why = _plain_reasons(self.chosen, self.hardware)
        if why:
            lines += ["", "Why this one:"]
            lines += [f"  - {w}" for w in why]

        soft = [n for n in self.notes if n]
        if soft:
            lines += ["", "Worth knowing:"]
            lines += [f"  - {n}" for n in soft]
        return "\n".join(lines)

    def advanced(self) -> str:
        """Every knob and the full memory arithmetic — for debugging a plan you disagree with.

        Five blocks: the resolved inputs (with the provenance of the model profile), the chosen
        configuration field by field, the memory estimate term by term with its pool split, the
        performance prediction with the predictor's own assumption list, and then the alternatives
        and the rejected candidates with the reason each was dropped.

        This is the rendering that uses the fleet's own vocabulary — VRAM, KV cache, GGUF,
        gpu_layers, bits per weight — because its reader is looking for exactly those words."""
        out: List[str] = []
        out.append(f"reference        {self.reference}")
        if self.ref is not None:
            out.append(
                f"resolved         kind={self.ref.kind} repo={self.ref.repo_id or '-'} "
                f"file={self.ref.filename or '-'} revision={self.ref.revision or '-'} "
                f"quant={self.ref.quant or 'unconstrained'}"
            )
        out.append(f"stage            {self.stage}   offline={self.offline}")
        out.append(f"profile          {_profile_name(self.pref)}")
        out.append(
            f"runtime          {self.runtime.name or '-'} {self.runtime.version or ''} "
            f"available={self.runtime.available} "
            f"features={','.join(sorted(self.runtime.features)) or '-'}"
        )
        out.append(f"model source     {inspect_mod.describe_source(self.model)}")
        out.append(
            f"model            {self.model.repo_id or self.model.name or '-'} "
            f"arch={self.model.architecture or '?'} kind={self.model.kind} "
            f"params_total={self.model.params_total:,} params_active={self.model.params_active:,}"
        )
        out.append(
            f"architecture     layers={self.model.n_layers} n_embd={self.model.n_embd} "
            f"heads={self.model.n_heads} kv_heads={self.model.n_kv_heads} "
            f"head_dim={self.model.kv_head_dim} vocab={self.model.vocab_size} "
            f"context_native={self.model.context_native}"
        )
        quants = candidates_mod.available_quants(self.model_files)
        out.append(f"quantizations    {', '.join(quants) if quants else '-'} "
                   f"({len(self.model_files)} whole-model GGUF file(s) listed)")
        scheme = _quant_scheme_line(self)
        if scheme:
            out.append(scheme)

        if self.error:
            out += ["", f"ERROR ({self.stage})   {self.error}"]
            if self.next_step:
                out.append(f"NEXT STEP        {self.next_step}")

        if self.chosen is not None:
            out += ["", "-- chosen configuration ------------------------------------------------"]
            out.append(_config_block(self.chosen.config))
            out += ["", "-- memory arithmetic (ESTIMATED) ---------------------------------------"]
            out.append(_memory_block(self.chosen.estimate, self.hardware,
                                     self.chosen.feasibility))
            out += ["", "-- predicted performance (ESTIMATED, basis=analytic) -------------------"]
            out.append(_prediction_block(self.chosen.prediction))
            if self.chosen.reasons:
                out += ["", "-- why it won ----------------------------------------------------------"]
                out += [f"  {r}" for r in self.chosen.reasons]

        if self.alternatives:
            out += ["", "-- alternatives (ranked) -----------------------------------------------"]
            for i, alt in enumerate(self.alternatives, start=2):
                out.append(f"  {i}. {_candidate_line(alt)}")

        if self.rejected:
            out += ["", "-- rejected (closest first) --------------------------------------------"]
            for cand in self.rejected:
                short = max(0, -int(cand.feasibility.margin_bytes))
                reason = cand.feasibility.reason or "rejected"
                # `feasibility._shortfall_reason` already ends in "short by N" for every memory
                # refusal, so appending it here printed "short by 63.1 MB short by 63.1 MB". The
                # suffix is for the refusals that do NOT state a size (a runtime or format rule).
                gap = "" if (not short or "short by" in reason) else f" short by {fmt_bytes(short)}"
                out.append(f"  x {_candidate_line(cand, with_score=False)}")
                out.append(f"      {reason}{gap}")

        if self.notes:
            out += ["", "-- notes ---------------------------------------------------------------"]
            out += [f"  {n}" for n in self.notes]
        return "\n".join(out)


# =============================================================================================
# The pipeline
# =============================================================================================
#: What a caller may hand us as ``runtime``: an already-detected profile, an adapter object with a
#: ``detect()`` method, a registered adapter name, or ``None`` to detect the default.
RuntimeLike = Union[RuntimeProfile, str, Any, None]

#: A ``fetch_range(url, start, length) -> bytes`` for remote GGUF header reads. Injected so the
#: whole pipeline runs with zero sockets in the test suite.
FetchRange = Callable[[str, int, int], bytes]


def plan(
    reference: str,
    *,
    hardware: Optional[HardwareProfile] = None,
    pref: Optional[UserPreference] = None,
    hub: Optional[Any] = None,
    runtime: RuntimeLike = None,
    offline: bool = False,
    fetch_range: Optional[FetchRange] = None,
    revision: Optional[str] = None,
) -> Plan:
    """Resolve ``reference`` to the best configuration this machine can run. Never raises.

    Every input is injectable, so the entire pipeline runs offline, without a GPU and without a
    model file: pass a ``hardware`` profile loaded from JSON, a ``hub`` object exposing the two
    methods used here (:meth:`~forgeloop.fleet.hub.HubClient.get_quantizations` and
    :meth:`~forgeloop.fleet.hub.HubClient.resolve_url`), a ``runtime`` profile, and a
    ``fetch_range`` that serves bytes from a fixture. Nothing is looked up in the environment
    except the offline switch, and that only to make ``offline=True`` sticky rather than
    overridable.

    ``hardware=None`` runs :func:`forgeloop.fleet.hardware.detect` (quick mode: no bandwidth
    probes), which is the only default that touches the machine. ``pref=None`` is a BALANCED
    preference. ``runtime=None`` detects :data:`DEFAULT_RUNTIME`, and a runtime that is not
    installed produces a NOTE rather than a failure — planning for a machine before installing the
    server is a legitimate thing to want.

    ``offline`` (or ``FORGELOOP_OFFLINE`` in the environment) forbids the network. A repo
    reference then resolves out of the local Hugging Face cache and the fleet's own model
    directory, and fails with a plain explanation if it is not there.

    Returns a :class:`Plan` in every case. See the module docstring for why failures are values."""
    p = Plan(
        reference=str(reference or ""),
        pref=pref if pref is not None else UserPreference(),
        offline=bool(offline) or _env_offline(),
        stage="parse",
    )
    try:
        return _run(p, hardware=hardware, hub=hub, runtime=runtime, fetch_range=fetch_range,
                    revision=revision)
    except FleetError as exc:  # a stage said no, with a message written for a human
        return _fail(p, str(exc), _advice_for(p.stage))
    except Exception as exc:  # noqa: BLE001 - the top of the pipeline must be total
        # An unexpected exception is a bug in the fleet, not a user error. It still must not
        # escape: the caller is a CLI, and a traceback is not a plan. The type name is kept
        # because it is the single most useful token in the eventual bug report.
        return _fail(
            p,
            f"the planner hit an unexpected {type(exc).__name__}: {exc}",
            "this looks like a bug in ForgeLoop rather than a problem with your machine — "
            "re-run with `forgeloop fleet plan --advanced` and include that output in the report",
        )


def _run(
    p: Plan,
    *,
    hardware: Optional[HardwareProfile],
    hub: Optional[Any],
    runtime: RuntimeLike,
    fetch_range: Optional[FetchRange],
    revision: Optional[str],
) -> Plan:
    """The pipeline proper. Raises :class:`FleetError`; :func:`plan` is what makes it total."""
    # -- 1. parse -----------------------------------------------------------------------------
    p.ref = hub_mod.parse_reference(p.reference)

    # -- 2. hardware --------------------------------------------------------------------------
    p.stage = "hardware"
    p.hardware = hardware if hardware is not None else _detect_hardware()

    # -- 3. runtime ---------------------------------------------------------------------------
    p.stage = "runtime"
    p.runtime = _runtime_profile(runtime)
    if not p.runtime.available:
        p.notes.append(
            f"the {p.runtime.name or DEFAULT_RUNTIME} server was not found on this machine — "
            "this plan says what WOULD run; installing it is what makes it launchable"
            + (f" ({p.runtime.notes})" if p.runtime.notes else "")
        )

    # -- 4. resolve + 5. inspect --------------------------------------------------------------
    p.stage = "resolve"
    p.model_files, header_source = _resolve_files(p, hub=hub, revision=revision)
    p.stage = "inspect"
    p.model = _inspect_model(p, hub=hub, fetch_range=fetch_range, header_source=header_source)
    if not inspect_mod.is_authoritative(p.model):
        p.notes.append(
            "the model's shape was guessed from its name, not read from the model itself, so "
            "the memory and speed figures below are rougher than usual"
        )

    # -- 6. generate --------------------------------------------------------------------------
    p.stage = "generate"
    configs = candidates_mod.generate(p.model_files, p.model, p.hardware, p.pref, p.runtime)

    # -- 7. screen: estimate + feasibility ----------------------------------------------------
    p.stage = "screen"
    feasible, rejected = _screen(configs, p)
    p.rejected = _closest_first(rejected)[:MAX_REJECTED]

    if not feasible:
        return _fail(p, *_nothing_fits(p, configs, rejected))

    # -- 8. predict + 9. rank -----------------------------------------------------------------
    p.stage = "rank"
    feasible = _drop_dominated_moe_hybrids(feasible, p)
    scored = rank_mod.rank(feasible, p.pref)
    p.chosen = scored[0]
    p.alternatives = list(scored[1:1 + MAX_ALTERNATIVES])
    p.stage = "done"
    return p


# =============================================================================================
# Stage 2/3 — hardware and runtime
# =============================================================================================
def _detect_hardware() -> HardwareProfile:
    """Detect this machine, in quick mode. Imported lazily: detection is the one expensive import."""
    from forgeloop.fleet import hardware as hardware_mod

    return hardware_mod.detect(quick=True)


def _runtime_profile(runtime: RuntimeLike) -> RuntimeProfile:
    """Normalize the ``runtime`` argument to a :class:`RuntimeProfile`, detecting when asked.

    Accepts what a caller naturally has: an already-detected profile (tests, a cached detection),
    an adapter instance, an adapter NAME, or ``None``. A detection that raises degrades to an
    ``available=False`` profile carrying the error — an uninstallable runtime must not take down
    planning, because the plan is still the right answer to "what would run here"."""
    if isinstance(runtime, RuntimeProfile):
        return runtime
    detect = getattr(runtime, "detect", None)
    if callable(detect):  # an adapter instance
        try:
            return detect()
        except Exception as exc:  # noqa: BLE001 - detection is best-effort by contract
            name = getattr(runtime, "name", "") or DEFAULT_RUNTIME
            return RuntimeProfile(name=name, available=False, notes=f"detection failed: {exc}")

    name = runtime if isinstance(runtime, str) and runtime else DEFAULT_RUNTIME
    try:
        from forgeloop.fleet.runtimes import base as runtimes_base

        return runtimes_base.get_adapter(name).detect()
    except Exception as exc:  # noqa: BLE001 - a missing adapter is a note, not a crash
        return RuntimeProfile(name=name, available=False, notes=f"detection failed: {exc}")


# =============================================================================================
# Stage 4 — resolve the reference to concrete whole-model files
# =============================================================================================
#: What :func:`_resolve_files` hands the inspector so it knows how to read a header: either a local
#: path to open, or a (repo_id, filename, revision) triple to range-request.
HeaderSource = Union[Path, Tuple[str, str, str], None]


def _resolve_files(p: Plan, *, hub: Optional[Any],
                   revision: Optional[str]) -> Tuple[List[ModelFile], HeaderSource]:
    """Turn the parsed reference into whole-model :class:`ModelFile` records.

    "Whole-model" is the load-bearing word: a sharded model is one entry pointing at shard 1 with
    the SUM of the shard sizes, courtesy of :func:`forgeloop.fleet.hub.group_files`. Every later
    stage sizes candidates off ``size_bytes``, and a per-shard listing would tell the planner a
    70B Q4_K_M is 25 GB when it is 42 GB — the exact error that produces a plan which OOMs."""
    ref = p.ref
    assert ref is not None
    if ref.kind == "local_file":
        return _resolve_local_file(ref)
    if ref.kind == "local_dir":
        return _resolve_local_dir(ref)
    return _resolve_repo(p, hub=hub, revision=revision)


def _resolve_local_file(ref: HubRef) -> Tuple[List[ModelFile], HeaderSource]:
    path = Path(str(ref.path or ref.filename or ""))
    if not path.is_file():
        raise FleetError(f"there is no file at {path}")
    size = path.stat().st_size
    if size <= 0:
        raise FleetError(f"{path} is empty")
    files = _local_model_files([path])
    return files, path


def _resolve_local_dir(ref: HubRef) -> Tuple[List[ModelFile], HeaderSource]:
    root = Path(str(ref.path or ""))
    if not root.is_dir():
        raise FleetError(f"there is no directory at {root}")
    found = sorted(q for q in root.rglob("*") if q.is_file() and q.suffix.lower() == _GGUF_EXT)
    if not found:
        raise FleetError(f"{root} contains no .gguf files")
    files = _local_model_files(found)
    first = files[0]
    return files, Path(first.filename)


def _local_model_files(paths: Sequence[Path]) -> List[ModelFile]:
    """Local paths -> grouped whole-model entries. ``filename`` stays an ABSOLUTE path.

    Keeping the absolute path in ``filename`` is deliberate: the candidate generator copies it
    straight into ``InferenceConfig.model_path``, and for a local reference there is nothing left
    to resolve — the session can launch the plan without consulting a cache or a hub."""
    raw = [
        ModelFile(
            repo_id="",
            filename=str(q),
            size_bytes=q.stat().st_size,
            quant=quant_mod.parse_quant(q.name),
            shard_index=quant_mod.parse_shard(q.name)[0],
            shard_total=quant_mod.parse_shard(q.name)[1],
        )
        for q in paths
    ]
    grouped = hub_mod.group_files(raw)
    out: List[ModelFile] = []
    for entries in grouped.values():
        out.extend(entries)
    return out


def _resolve_repo(p: Plan, *, hub: Optional[Any],
                  revision: Optional[str]) -> Tuple[List[ModelFile], HeaderSource]:
    """Resolve a Hub repo (or one file inside one) to whole-model entries.

    Offline, this becomes a pure cache lookup: the local Hugging Face snapshot tree and the
    fleet's own model directory are scanned for ``.gguf`` files belonging to the repo. That path
    is what makes ``FORGELOOP_OFFLINE=1 forgeloop fleet plan <repo>`` work on a plane for a model
    the user already has, instead of failing at the first socket."""
    ref = p.ref
    assert ref is not None
    rev = revision or ref.revision or "main"

    if p.offline:
        files = _cached_repo_files(ref.repo_id)
        if not files:
            raise FleetError(
                f"ForgeLoop is in offline mode and {ref.repo_id} is not in the local cache"
            )
        p.notes.append("offline mode: planning against the copy already on this machine")
        files = _restrict(files, ref, p)
        return files, Path(files[0].filename)

    client = hub if hub is not None else hub_mod.HubClient()
    groups = client.get_quantizations(ref.repo_id, rev)
    files: List[ModelFile] = []
    for entries in groups.values():
        files.extend(entries)
    if not files:
        raise FleetError(
            f"{ref.repo_id} has no GGUF files — ForgeLoop's local fleet can only serve GGUF today"
        )
    files = _restrict(files, ref, p)
    head = _header_file(files)
    return files, (ref.repo_id, head.filename, rev)


def _header_file(files: Sequence[ModelFile]) -> ModelFile:
    """Which listed file's header to read for the repo-level profile: prefer an UNSHARDED one.

    ``group_files`` collapses a shard set to one entry pointing at shard 1 with the SUM of the shard
    sizes, which is exactly right for sizing and exactly wrong for reading a header: shard 1's tensor
    table lists only shard 1's tensors. Taking ``files[0]`` therefore paired a whole-model byte count
    with a partial parameter count, and on
    ``unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF`` — whose first listed file is a two-shard BF16 —
    that produced ``params_total = 24.8B`` for a 30.5B model, an 19% undercount, plus a
    bits-per-weight of 19.7 for a format that is 16 by definition. Everything derived from the
    parameter count inherited it: the MoE active/total share the predictor prints, the
    active-parameter algebra the expert split falls back to, and the size ceiling
    :mod:`forgeloop.fleet.speculative` screens draft models against.

    So: the first entry that is not part of a shard set, and ``files[0]`` only when every candidate
    is sharded (in which case the undercount is unavoidable from a header alone and the other rungs
    of each ladder take over). Order is otherwise preserved, so this changes nothing for the
    single-file repos that are the common case."""
    for f in files:
        if int(getattr(f, "shard_total", 0) or 0) <= 1:
            return f
    return files[0]


def _restrict(files: List[ModelFile], ref: HubRef, p: Plan) -> List[ModelFile]:
    """Narrow the listing when the reference named a file or a quantization.

    A reference that names something the repo does not ship is a NOTE plus the full listing, not a
    failure: the user asked for ``:Q4_K_M`` from a repo that only has ``Q4_K_S``, and the useful
    response is to plan with what exists and say so."""
    if ref.filename:
        want_stem = quant_mod.strip_shard_suffix(ref.filename)
        exact = [f for f in files if quant_mod.strip_shard_suffix(f.filename) == want_stem]
        if exact:
            return exact
        p.notes.append(
            f"{ref.filename} is not in {ref.repo_id} — planning against everything the repo does "
            "ship instead"
        )
    if ref.quant:
        want = candidates_mod.normalize_quant(ref.quant)
        picked = [f for f in files if _quant_of(f.filename, None, f.quant) == want]
        if picked:
            return picked
        available = ", ".join(candidates_mod.available_quants(files)) or "none"
        p.notes.append(
            f"{ref.quant} is not published in {ref.repo_id} (it has: {available}) — ForgeLoop "
            "chose from what is there"
        )
    return files


def _cached_repo_files(repo_id: str) -> List[ModelFile]:
    """Whole-model entries for ``repo_id`` from local caches only. Never touches the network."""
    from forgeloop.fleet import cache as cache_mod

    roots: List[Path] = []
    try:
        roots.extend(cache_mod.hf_snapshot_dirs(repo_id))
    except Exception:  # noqa: BLE001 - an unreadable cache is an empty cache
        pass
    try:
        roots.append(cache_mod.models_dir() / cache_mod.hf_repo_dirname(repo_id))
    except Exception:  # noqa: BLE001
        pass

    found: List[Path] = []
    for root in roots:
        try:
            if root.is_dir():
                found.extend(q for q in root.rglob("*")
                             if q.is_file() and q.suffix.lower() == _GGUF_EXT)
        except OSError:
            continue
    if not found:
        return []
    out = _local_model_files(sorted(set(found)))
    for f in out:
        f.repo_id = repo_id
    return out


# =============================================================================================
# Stage 5 — inspect the model
# =============================================================================================
def _inspect_model(
    p: Plan,
    *,
    hub: Optional[Any],
    fetch_range: Optional[FetchRange],
    header_source: HeaderSource,
) -> ModelProfile:
    """Build the best :class:`ModelProfile` available, degrading through three documented levels.

    1. **The GGUF header** — authoritative. Read in full from a local file, or by ONE HTTP range
       request against the remote file (the header lives at offset 0, so a few MiB answers every
       question the planner has about a model nobody has downloaded).
    2. **``config.json``** — architecture stated, parameter count derived. Reached when a repo
       carries model metadata but the header read failed (an old mirror with no range support, a
       file whose header exceeds the ladder).
    3. **The name** — a guess about a marketing string, ``source="heuristic"``.

    Each fallback is recorded as a note, because the difference between level 1 and level 3 is the
    difference between a memory figure good to a few percent and one that could be out by 2x."""
    ref = p.ref
    assert ref is not None
    repo_id = ref.repo_id or ""

    header, why = _read_header(p, header_source=header_source, fetch_range=fetch_range, hub=hub)
    if header is not None:
        file_size = _representative_size(p.model_files, header_source)
        profile = inspect_mod.profile_from_gguf(header, repo_id=repo_id, file_size=file_size)
        if not profile.name:
            profile = replace(profile, name=_stem_of(header_source, ref, p.reference))
        return profile
    if why:
        p.notes.append(why)

    config_json = _config_json(p, hub=hub)
    if config_json is not None:
        profile = inspect_mod.profile_from_hf_config(config_json, repo_id=repo_id)
        if profile.n_layers > 0:
            p.notes.append(
                "the model's shape came from its config.json rather than from the model file; "
                "the parameter count is derived, not counted"
            )
            return replace(profile, quant=_dominant_quant(p.model_files),
                           name=profile.name or _stem_of(header_source, ref, p.reference))

    name = _stem_of(header_source, ref, p.reference)
    profile = inspect_mod.profile_from_name(name)
    return replace(profile, repo_id=repo_id, name=name,
                   quant=profile.quant or _dominant_quant(p.model_files))


def _read_header(
    p: Plan,
    *,
    header_source: HeaderSource,
    fetch_range: Optional[FetchRange],
    hub: Optional[Any],
) -> Tuple[Optional[gguf_mod.GGUFHeader], str]:
    """Read the GGUF header, returning ``(header, why_not)``. Never raises.

    A failed header read is not fatal — there are two fallbacks — so this returns the reason as
    text instead of an exception, and the reason ends up in :attr:`Plan.notes` where the user can
    see that the numbers below are one provenance level weaker than usual."""
    if header_source is None:
        return None, ""
    if isinstance(header_source, Path):
        try:
            return gguf_mod.read_header(header_source, file_size=header_source.stat().st_size), ""
        except Exception as exc:  # noqa: BLE001 - a bad header degrades, it does not crash
            return None, f"could not read the model file's header ({exc})"

    repo_id, filename, revision = header_source
    if p.offline:
        return None, ""
    try:
        url = _client(hub).resolve_url(repo_id, filename, revision)
        return gguf_mod.read_header_from_url(url, fetch_range), ""
    except Exception as exc:  # noqa: BLE001
        return None, (
            f"could not read {filename}'s header from the hub ({exc}); ForgeLoop fell back to "
            "less precise information about the model"
        )


def _client(hub: Optional[Any]) -> Any:
    """The hub client to use — the injected one, or a default. Constructing one opens no socket."""
    return hub if hub is not None else hub_mod.HubClient()


def _config_json(p: Plan, *, hub: Optional[Any]) -> Optional[Dict[str, Any]]:
    """The repo's ``config.json``-shaped metadata, or ``None``. Best-effort, never raises.

    The Hub's model-info payload embeds a ``config`` object for most repos, which is where this
    looks; ForgeLoop does not fetch ``config.json`` itself, because a GGUF repo usually does not
    have one and the extra round trip would be spent to learn that."""
    ref = p.ref
    if ref is None or not ref.repo_id or p.offline:
        return None
    getter = getattr(_client(hub), "get_model", None)
    if not callable(getter):
        return None
    try:
        info = getter(ref.repo_id)
    except Exception:  # noqa: BLE001 - metadata is a bonus, not a requirement
        return None
    if not isinstance(info, dict):
        return None
    cfg = info.get("config")
    return cfg if isinstance(cfg, dict) and cfg else None


def _representative_size(files: Sequence[ModelFile], header_source: HeaderSource) -> Optional[int]:
    """Total bytes of the file the header came from (shards summed), or ``None``.

    Passed to :func:`forgeloop.fleet.inspect.profile_from_gguf` as its ``file_size``, so
    ``ModelProfile.weights_bytes`` is a real size rather than a tensor-table sum. For a sharded
    model this MUST be the whole set — the grouped entry already is."""
    if isinstance(header_source, Path):
        target = str(header_source)
        for f in files:
            if f.filename == target:
                return int(f.size_bytes) or None
        return None
    if isinstance(header_source, tuple):
        _, filename, _ = header_source
        for f in files:
            if f.filename == filename:
                return int(f.size_bytes) or None
    return None


def _dominant_quant(files: Sequence[ModelFile]) -> str:
    """The best-quality quantization present, as the profile's nominal one, or ``""``.

    Only used on the fallback paths, where nothing read a header. It matters because
    :func:`forgeloop.fleet.memory.estimate` reads ``ModelProfile.quant``; the per-candidate
    profiles built in :func:`_screen` override it anyway, so this is a default, not a decision."""
    quants = candidates_mod.available_quants(files)
    return quants[0] if quants else ""


def _stem_of(header_source: HeaderSource, ref: HubRef, reference: str) -> str:
    """A model NAME to hand the heuristic profiler: the filename stem, or the repo id's tail."""
    if isinstance(header_source, Path):
        return quant_mod.strip_shard_suffix(header_source.name)
    if ref.filename:
        return quant_mod.strip_shard_suffix(ref.filename)
    if ref.repo_id:
        return ref.repo_id.split("/")[-1]
    return str(reference or "")


# =============================================================================================
# Stage 7 — screen: memory estimate + hard feasibility
# =============================================================================================
def _screen(configs: Sequence[InferenceConfig], p: Plan) -> Tuple[List[Candidate], List[Candidate]]:
    """Size and gate every configuration. Returns ``(feasible, rejected)``, order preserved.

    Two things happen per config, and the first is easy to get wrong:

    **A per-candidate model profile.** :func:`forgeloop.fleet.memory.estimate` reads the weight
    size and the quantization off the ``ModelProfile``, not off the ``InferenceConfig`` — so
    sizing a Q4_K_M candidate against the profile built from a Q8_0 header would overstate every
    candidate by 2x. Each candidate therefore gets its own profile, carrying its own quant, and
    carrying a real ``weights_bytes`` ONLY when the repo listing gave us one. When the size was
    computed from ``params x bits_per_weight`` it is left at 0 so the memory model derives it
    itself and flags it as derived — an estimate must not be laundered into a file size.

    **The runtime's own veto.** ``adapter.supports()`` lives behind :class:`RuntimeProfile` here
    (the profile's feature set is what :func:`forgeloop.fleet.feasibility.check` consults), so a
    build without ``--cache-type-k`` rejects the quantized-KV candidates rather than launching
    them into an OOM at four times the budgeted cache size.

    Predictions are computed for the survivors only. Predicting a configuration that cannot start
    is wasted arithmetic, and a predicted tok/s next to "does not fit" reads as a promise."""
    feasible: List[Candidate] = []
    rejected: List[Candidate] = []
    # One header read per distinct model file, reused across the candidates that share it. When the
    # file is already downloaded this turns the expert/non-expert split from an estimate over
    # parameter counts into a sum over the file's own tensor table — the difference between 893 MiB
    # and 957 MiB of GPU-resident trunk on the 30B, against plans whose stated headroom is smaller
    # than that gap.
    headers: Dict[str, Any] = {}
    for cfg in configs:
        model = _model_for(cfg, p)
        try:
            est = memory_mod.estimate(model, cfg, p.hardware,
                                      header=header_for(cfg, p, headers))
        except FleetError as exc:
            rejected.append(Candidate(
                config=cfg, model=model, estimate=MemoryEstimate(),
                feasibility=Feasibility(False, f"cannot be sized: {exc}", 0),
                reasons=[f"cannot be sized: {exc}"],
            ))
            continue
        verdict = feasibility_mod.check(model, cfg, p.hardware, est, runtime=_gate_runtime(p))
        cand = Candidate(
            config=cfg, model=model, estimate=est, feasibility=verdict,
            quality_prior=candidates_mod.quant_profile(model.quant).quality_prior,
        )
        if verdict.feasible:
            cand.prediction = predict_mod.predict(
                model, cfg, p.hardware, est, prompt_tokens=PLAN_PROMPT_TOKENS
            )
            feasible.append(cand)
        else:
            cand.reasons = [verdict.reason] if verdict.reason else ["does not fit"]
            rejected.append(cand)
    return feasible, rejected


def _drop_dominated_moe_hybrids(feasible: List[Candidate], p: Plan) -> List[Candidate]:
    """Remove layer-fraction hybrids for a MoE when an expert-offload candidate is also feasible.

    **The measurement this exists for.** Qwen3-Coder-30B-A3B-Instruct Q4_K_M on an RTX 2060, one
    binary, one file, back-to-back, read from llama-server's own ``timings`` block (ctx 8192,
    KV f16, flash-attn on, a 1072-token prompt):

    ============================================  ==============  ===============
    placement                                     decode (tok/s)  prefill (tok/s)
    ============================================  ==============  ===============
    ``--n-cpu-moe 42 --no-mmap`` (expert offload)  2.08            231.6
    ``-ngl 11/48`` layer-fraction hybrid, mapped   0.489           0.57
    ============================================  ==============  ===============

    **4.3x on decode and 400x on prefill**, in favour of expert offload — and the layer-fraction
    hybrid's ``--no-mmap`` form is not in that table because it does not load at all here (it asks
    the host for one contiguous multi-gigabyte buffer). :mod:`forgeloop.fleet.predict` scored the
    two within 1% of each other and preferred the slower one, because it models neither llama.cpp's
    CPU expert path nor memory pressure — it says so itself, and defers the second to
    :mod:`forgeloop.fleet.residency`. So the ranker was choosing, reproducibly, the configuration
    that is four times slower to generate and hundreds of times slower to read a prompt.

    **Why this is a dominance rule and not a fitted constant.** The two placements spend the same
    VRAM; what differs is WHICH bytes they spend it on. Expert offload keeps the entire non-expert
    trunk — every layer's attention, norms and router — on the device and moves only routed
    experts to the host. A layer fraction moves whole layers, attention included, and on a MoE the
    attention is the part that is read on every token for every layer, while any individual expert
    is read only when it is routed to. At equal device occupancy the expert-offload split therefore
    puts strictly more per-token-critical weight on the GPU. That is an architectural statement
    about the two placements, not a coefficient chosen to fit the table above; the measurement
    tells us the size of the effect, not its direction.

    Deliberately narrow, because a dominance claim that is wrong costs the user their best option:

    * MoE targets only — for a dense model there is no expert/trunk distinction and ``-ngl`` is the
      only lever there is.
    * Only when an expert-offload candidate is ACTUALLY FEASIBLE. If none survived the screen the
      hybrids are the whole search and every one of them is kept.
    * Only ``HYBRID`` candidates that leave layers on the host are dropped. A full-GPU candidate is
      untouched (it is strictly better than both), and so is ``CPU_RAM`` on a machine with no card.
    * Never returns empty.

    The dropped candidates stay out of ``rejected``: they are not infeasible, they are dominated,
    and listing them under "did not fit" would say something false about them."""
    if not p.model.is_moe or len(feasible) <= 1:
        return feasible
    # `cpu_moe_layers` returns None for "no expert-offload flag" and an int for one — including 0,
    # which is an explicit `--n-cpu-moe 0` ("solve the placement; nothing needed to move"). Testing
    # truthiness instead of `is not None` would read that 0 as "no expert offload" and is exactly
    # the confusion the function's own docstring warns about.
    def _offloads(cand: Candidate) -> bool:
        layers = int(cand.config.layers_total) or int(p.model.n_layers)
        return memory_mod.cpu_moe_layers(cand.config, layers) is not None

    if not any(_offloads(c) for c in feasible):
        return feasible
    kept = [
        c for c in feasible
        if not (
            c.config.mode == ExecutionMode.HYBRID
            and int(c.config.gpu_layers) < (int(c.config.layers_total) or int(p.model.n_layers))
            and not _offloads(c)
        )
    ]
    if not kept:
        return feasible
    if len(kept) < len(feasible):
        p.notes.append(
            f"{len(feasible) - len(kept)} configuration(s) that split this mixture-of-experts by "
            "whole layers were set aside: keeping the experts in system memory and the rest of "
            "the model on the card uses the same graphics memory for the part that is read on "
            "every token, and measured 4x faster at generating and far faster at reading a "
            "prompt on the machine this was developed on"
        )
    return kept


def _gate_runtime(p: Plan) -> Optional[RuntimeProfile]:
    """The runtime profile the feasibility gate should see — or ``None`` when it is not installed.

    :func:`forgeloop.fleet.feasibility.check` correctly rejects EVERY configuration when the
    runtime reports ``available=False``: at launch time that is exactly right, because nothing can
    start. At PLAN time it is the wrong answer to the wrong question. "What would this machine
    run?" is a question people ask *before* installing a server — to decide whether to install one,
    or whether to buy a card — and answering it with "nothing, you have no server" is useless.

    So an unavailable runtime is withheld from the gate and reported as a note instead, and
    :meth:`Plan.summary` says "once the server is installed" rather than claiming it will run now.
    Nothing is lost on the capability side: :func:`forgeloop.fleet.candidates.generate` already
    consults the same profile's feature set, so a runtime we know nothing about generates the
    conservative candidates (no flash attention, no quantized KV) either way."""
    return p.runtime if p.runtime.available else None


def _model_for(cfg: InferenceConfig, p: Plan) -> ModelProfile:
    """The model profile as seen by ONE candidate — same architecture, that candidate's format."""
    q = _quant_of(cfg.model_path, p.model)
    if not q:
        return p.model
    size, from_listing = candidates_mod.weights_bytes_for_quant(p.model_files, p.model, q)
    return replace(p.model, quant=q, weights_bytes=int(size) if from_listing else 0)


def _closest_first(rejected: Sequence[Candidate]) -> List[Candidate]:
    """Rejected candidates ordered by how close they came to fitting, then by config key.

    ``margin_bytes`` is negative for an infeasible candidate, so "closest" is "largest margin".
    The config-key tiebreak makes the order total and identical across processes — a rejected list
    that shuffled between runs would make a diff of two plans unreadable."""
    return sorted(
        rejected,
        key=lambda c: (-int(c.feasibility.margin_bytes), c.config.key()),
    )


def _nothing_fits(p: Plan, configs: Sequence[InferenceConfig],
                  rejected: Sequence[Candidate]) -> Tuple[str, str]:
    """The (error, next_step) pair for a machine that cannot run this model at all.

    Two different situations reach here and they need different sentences. If the generator
    emitted nothing, no quantization in the repo even screened as plausible — the model is simply
    too big for this machine. If it emitted candidates and all of them were rejected, we know the
    exact shortfall of the closest one, and that number is the most actionable thing we can say:
    it tells the user whether a smaller format, a shorter conversation window or more memory is
    the lever."""
    # NOTE: the sentences returned here are rendered by BOTH `summary()` and `advanced()`, so they
    # must obey the plain-language rule — no format names, no acronyms. `advanced()` prints the
    # published quantizations on its own line, where the vocabulary belongs.
    published = len(candidates_mod.available_quants(p.model_files))
    if not configs or not rejected:
        how_many = (f"none of the {published} versions published fit" if published
                    else "it has no files ForgeLoop can run")
        return (
            f"{p.display_name} is too large for this machine — {how_many}",
            "pick a smaller model — `forgeloop fleet recommend` lists the ones that fit here",
        )
    best = _closest_first(rejected)[0]
    short = max(0, -int(best.feasibility.margin_bytes))
    pool = feasibility_mod.binding_pool(best.model, best.config, p.hardware)
    if short <= 0 or pool is None:
        # Not a memory shortfall — the gate rejected on a runtime or format rule, and its own
        # sentence is better than anything we could reconstruct from bytes we do not have.
        return (
            best.feasibility.reason or "no configuration could be launched on this machine",
            _advice_for("screen"),
        )
    where = _POOL_WORDS.get(pool, pool)
    return (
        f"the closest configuration is {fmt_bytes(short)} over this machine's {where}",
        _advice_for_pool(pool, p),
    )


def _advice_for_pool(pool: str, p: Plan) -> str:
    """The single most useful next step for the pool that ran out."""
    if pool == "disk":
        return "free up disk space, or point FORGELOOP_HOME at a drive that has room"
    if pool in ("ram", "unified"):
        return (
            "try a smaller model (`forgeloop fleet recommend`), or close other applications and "
            "plan again"
        )
    if p.pref.allow_extreme:
        return "try a smaller model — `forgeloop fleet recommend` lists the ones that fit here"
    return (
        "try a smaller model (`forgeloop fleet recommend`), or allow the slow "
        "stream-from-disk mode if you only need it to run at all"
    )


def _advice_for(stage: str) -> str:
    """The generic next step for a stage that failed without a more specific one."""
    return {
        "parse": "check the reference — ForgeLoop accepts `owner/repo`, `owner/repo:Q4_K_M`, a "
                 "huggingface.co URL, or a path to a .gguf file",
        "hardware": "re-run with `--advanced` to see how far detection got",
        "runtime": "install a llama.cpp server, or point FORGELOOP_LLAMA_SERVER at one",
        "resolve": "check the model reference and, if you are offline, that the model is already "
                   "downloaded",
        "inspect": "the model file may be truncated or corrupt — re-download it",
        "generate": "pick a smaller model — `forgeloop fleet recommend` lists the ones that fit",
        "screen": "pick a smaller model — `forgeloop fleet recommend` lists the ones that fit",
    }.get(stage, "re-run with `--advanced` for the full detail")


def _fail(p: Plan, error: str, next_step: str) -> Plan:
    """Stamp a failure onto the plan and return it. The plan keeps everything resolved so far."""
    p.error = error
    p.next_step = next_step
    p.chosen = None
    return p


def _env_offline() -> bool:
    """Is offline mode set in the environment? Read at call time, like the rest of the fleet."""
    return os.environ.get("FORGELOOP_OFFLINE", "").strip().lower() in {"1", "true", "yes", "on"}


# =============================================================================================
# Rendering helpers
# =============================================================================================
def _quant_of(filename: str, model: Optional[ModelProfile], declared: Optional[str] = None) -> str:
    """This file's quantization, canonical and lowercase, or ``""``.

    Order: what the listing declared, then the filename (shard suffix stripped first, LAST match
    wins because model names contain digits), then the model profile. The profile is last on
    purpose — it describes the file a header was read from, which is not necessarily this one."""
    if declared:
        got = candidates_mod.normalize_quant(declared)
        if got:
            return got
    parsed = quant_mod.parse_quant(str(filename or ""))
    if parsed:
        return candidates_mod.normalize_quant(parsed)
    if model is not None and model.quant:
        return candidates_mod.normalize_quant(model.quant)
    return ""


def _quant_scheme_line(p: "Plan") -> str:
    """``--advanced``'s line about which quantization RECIPE the chosen file appears to use.

    The one production call path into :mod:`forgeloop.fleet.quantpref`, and it is deliberately a
    narrow one: the module's **detection** is surfaced, its **quality multiplier is not applied to
    anything**. Those are two different claims and only the first is supportable today.

    * Detection is evidence-based and conservative — filename markers, then an ``imatrix.dat``
      sibling in the repo listing, then the model card, in that precedence, with contradictory
      evidence at the winning level resolving to ``unknown`` rather than to the flattering reading.
      Telling a user "this file's name says it is an unsloth dynamic quant" is repeating a fact
      about the filename, and the line says exactly that much.
    * The multiplier is a PRIOR (:data:`forgeloop.fleet.quantpref.SCHEME_GAIN`) that this repository
      has never evaluated a single quantization pair against. Feeding it to the ranker would let an
      unevaluated prior decide which multi-gigabyte file a user downloads, which is a bigger claim
      than the evidence carries. So the line names the multiplier that WOULD apply and says it is
      not applied, which is both the honest report and the thing that makes it obvious the day
      somebody does measure it.

    Returns ``""`` — the line is omitted entirely — when there is no chosen file, when detection
    comes back ``unknown`` (the common case, and printing "we could not tell" as its own line is
    noise), or when anything at all goes wrong. Never raises: this is a decoration on a debug view.
    """
    if p.chosen is None:
        return ""
    try:
        from forgeloop.fleet import quantpref as quantpref_mod

        name = Path(str(p.chosen.config.model_path or "")).name
        if not name:
            return ""
        detection = quantpref_mod.detect_scheme_detail(name, list(p.model_files))
        if detection.scheme is quantpref_mod.QuantScheme.UNKNOWN:
            return ""
        quant = _quant_of(p.chosen.config.model_path, p.chosen.model)
        try:
            _multiplier, sentence = quantpref_mod.quality_adjustment(quant, detection.scheme)
        except KeyError:
            # `quality_adjustment` refuses a quantization name that is not in `quant.py`'s ladder,
            # deliberately, rather than degrading to 1.0. That refusal is reachable in production
            # and this is where it lands: publisher mixes such as unsloth's `UD-Q4_K_XL` — exactly
            # the files whose scheme this module exists to recognise — are not rungs of the ladder,
            # so their bits per weight is unknown and no adjustment can be computed for them. The
            # detection is still worth printing; the missing half is named rather than hidden.
            sentence = (
                f"no multiplier can be computed: {quant or 'this file'} is a publisher mix rather "
                f"than a rung of ForgeLoop's quantization ladder, so its bits per weight — which "
                f"the adjustment scales by — is not known."
            )
    except Exception:  # noqa: BLE001 - a decoration must never break the view it decorates
        return ""
    why = "; ".join(str(r) for r in detection.reasons if str(r).strip())
    return (
        f"quant scheme     {detection.scheme.value} (from the {detection.basis}"
        + (f": {why}" if why else "")
        + f") -- {sentence} NOT APPLIED to ranking: candidates are still ordered by bits per "
          f"weight alone, because no quantization pair has been evaluated by this repository"
    )


def adopt(p: "Plan", config: InferenceConfig) -> List[str]:
    """Make ``config`` the plan's chosen configuration, **re-sized, re-gated and re-predicted**.

    Returns lines the caller should show; empty when nothing changed.

    **The defect this closes.** ``fleet serve`` replaces the planned configuration with the Batch-15
    lever chain's output immediately before launching (``made.chosen.config = chain.config``), and
    ``fleet plan`` did not — so the two commands disagreed about what would run. On the development
    machine ``fleet plan`` printed ``--n-cpu-moe 42`` with the KV cache on the card while the lever
    block underneath it said ``no_kv_offload APPLIED``, and ``fleet serve`` then launched
    ``--n-cpu-moe 40 --no-kv-offload``: a different placement, a different VRAM split, and a
    different memory table from the one the user had just read and consented to. Assigning the
    config alone was also not enough on either path, because ``estimate``, ``feasibility`` and
    ``prediction`` all hang off the same :class:`Candidate` and would have kept describing the
    configuration that was replaced.

    Re-running the screen for one configuration is the whole implementation, and it is deliberately
    the SAME screen: :func:`_model_for`, :func:`forgeloop.fleet.memory.estimate`,
    :func:`forgeloop.fleet.feasibility.check` and :func:`forgeloop.fleet.predict.predict`, in that
    order, so an adopted configuration cannot be sized by a path the ranked ones were not.

    **An adopted configuration that does not fit is refused, not launched.** The lever modules
    screen their own output and are stricter than :func:`_screen`, so this is a belt-and-braces
    check rather than an expected outcome — but "the lever chain proposed something infeasible"
    must end with the plan's own configuration intact and a line saying so, never with a launch."""
    if p.chosen is None or config is None:
        return []
    if config.key() == p.chosen.config.key():
        return []
    model = _model_for(config, p)
    try:
        est = memory_mod.estimate(model, config, p.hardware, header=header_for(config, p))
    except FleetError as exc:
        return [f"ForgeLoop kept the planned configuration: the adjusted one could not be "
                f"sized ({exc})"]
    verdict = feasibility_mod.check(model, config, p.hardware, est, runtime=_gate_runtime(p))
    if not verdict.feasible:
        return [f"ForgeLoop kept the planned configuration: the adjusted one does not fit "
                f"({verdict.reason or 'does not fit'})"]
    cand = Candidate(
        config=config, model=model, estimate=est, feasibility=verdict,
        quality_prior=candidates_mod.quant_profile(model.quant).quality_prior,
    )
    cand.prediction = predict_mod.predict(
        model, config, p.hardware, est, prompt_tokens=PLAN_PROMPT_TOKENS
    )
    p.chosen = cand
    return []


def chosen_header(p: "Plan") -> Optional[Any]:
    """The GGUF header **of the file this plan will actually launch**, when it is already on disk.

    ``None`` for anything else, and every one of the ways it can be ``None`` is ordinary: the plan
    failed, the model has not been downloaded yet, the file is not GGUF, the header will not parse.
    Callers treat it as a bonus, never as a requirement — :func:`forgeloop.fleet.placement.
    expert_bytes_detailed` has three rungs below the tensor table and says which one it used.

    **Why this is not ``p.model``'s header.** :func:`_resolve_files` reads ONE header per reference,
    from ``files[0]`` — the first entry the hub listed, which on a multi-quant repo is normally the
    largest file and on ``unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF`` is a *sharded BF16*. Its
    tensor table describes neither the right format nor (being shard 1 of 2) the whole model. That
    header is the right input for architecture questions — layer count, head counts, vocabulary,
    which do not vary between a repo's files — and the wrong input for the one question
    :mod:`forgeloop.fleet.placement` asks, which is how many BYTES of this exact file are routed
    experts. Reading the chosen file's own header is what turns that estimate into a measurement:
    on the 30B it moves the non-expert trunk from 754 MB (estimated) to 997 MB (read), and the trunk
    is the part that has to fit in VRAM.

    :func:`forgeloop.fleet.placement._header_describes` is a second, independent guard on the same
    hazard, so a caller that hands the wrong header to the splitter anyway still gets the estimated
    ladder rather than a nonsense split.

    Never networks: :func:`forgeloop.fleet.cache.find_local_model` is a two-directory lookup, and a
    local reference is used verbatim."""
    if p.chosen is None:
        return None
    return header_for(p.chosen.config, p)


def header_for(config: InferenceConfig, p: "Plan",
               memo: Optional[Dict[str, Any]] = None) -> Optional[Any]:
    """The GGUF header of ``config``'s own model file when it is on this disk, else ``None``.

    ``memo`` is an optional ``{model_path: header-or-None}`` cache. :func:`_screen` passes one
    because it calls this once per candidate and a plan's candidates share a handful of files
    between them; without it the same header would be re-read up to sixty times.

    See :func:`chosen_header` for why the header must be the CANDIDATE's file rather than the one
    the repo-level profile came from."""
    from forgeloop.fleet import cache as cache_mod

    raw = str(getattr(config, "model_path", "") or "").strip()
    if not raw:
        return None
    if memo is not None and raw in memo:
        return memo[raw]

    header = None
    path = Path(raw)
    if not path.is_file():
        repo_id = str((p.ref.repo_id if p.ref is not None else "") or p.model.repo_id or "")
        try:
            found = cache_mod.find_local_model(repo_id, path.name)
        except Exception:  # noqa: BLE001 - an unreadable cache is a miss, never a failure
            found = None
        path = Path(found) if found is not None else None
    if path is not None:
        try:
            header = gguf_mod.read_header(path, file_size=path.stat().st_size)
        except Exception:  # noqa: BLE001 - a header that will not parse is simply not available
            header = None
    if memo is not None:
        memo[raw] = header
    return header


def _display_name(model: ModelProfile, ref: Optional[HubRef], reference: str) -> str:
    """A model name with the acronyms and the format tag removed. Cosmetic, lossy, on purpose."""
    raw = model.name or ""
    if not raw and ref is not None:
        raw = ref.repo_id.split("/")[-1] if ref.repo_id else Path(str(ref.path or "")).name
    if not raw:
        raw = str(reference or "").split("/")[-1]
    stem = quant_mod.strip_shard_suffix(raw)
    if stem.lower().endswith(_GGUF_EXT):
        stem = stem[: -len(_GGUF_EXT)]
    q = quant_mod.parse_quant(stem)
    if q:
        for sep in ("-", "_", "."):
            token = f"{sep}{q}"
            idx = stem.lower().rfind(token.lower())
            if idx >= 0:
                stem = stem[:idx] + stem[idx + len(token):]
                break
    for suffix in ("-GGUF", "_GGUF", ".GGUF", "-gguf", "_gguf"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    return stem.strip("-_. ") or "this model"


def _placement_words(cfg: InferenceConfig, hardware: HardwareProfile) -> str:
    """Where the model runs, said without naming an execution mode or a layer count."""
    gpu = hardware.primary_gpu
    card = gpu.name if gpu is not None and gpu.name else "your graphics card"
    mode = cfg.mode if isinstance(cfg.mode, ExecutionMode) else ExecutionMode(str(cfg.mode))
    if mode == ExecutionMode.FULL_GPU:
        return f"entirely on {card} — the fast case"
    if mode == ExecutionMode.CPU_RAM:
        return "on the processor, using system memory — slower, but it always works"
    if mode == ExecutionMode.HYBRID:
        total = max(1, int(cfg.layers_total or 1))
        share = pct(min(1.0, max(0.0, int(cfg.gpu_layers) / total)))
        return f"mostly on {card} ({share} of it), the rest on the processor"
    if mode == ExecutionMode.MOE_STREAM:
        # MOE_STREAM covers two genuinely different arrangements and this sentence used to
        # describe only the older one. With an expert-placement flag the specialist layers are
        # RESIDENT in system memory — nothing is read from disk at all — and telling the user
        # their model is streaming off the drive when it is not is both alarming and false. The
        # flag is what distinguishes them, so the flag is what this reads.
        layers_total = int(cfg.layers_total or 0)
        if memory_mod.cpu_moe_layers(cfg, layers_total) is not None:
            return (
                f"on {card} for the parts every word needs, with the model's specialist "
                "sections kept in system memory"
            )
        return (
            f"on {card} for the parts used every time, reading the rest from disk as needed — "
            "this is the slow-but-it-runs case"
        )
    return "reading the model from disk as it goes — this works, but it is slow"


def _speed_words(tps: float) -> str:
    """Decode rate as a phrase, without the ``tok/s`` abbreviation :meth:`Plan.summary` avoids.

    Below one token a second the rate is reported as seconds PER token, because "0.4 tokens a
    second" reads as a rounding artifact while "about 2.5 seconds per word-piece" reads as the
    warning it is."""
    try:
        rate = float(tps)
    except (TypeError, ValueError):
        return "at an unknown speed"
    if not (rate > 0) or rate != rate:
        return "at a speed ForgeLoop could not estimate"
    if rate < 1.0:
        return f"about {1.0 / rate:.1f} seconds for each token it writes"
    return f"about {rate:.0f} tokens a second"


#: Below this share of total demand a pool is left out of :func:`_memory_words`. A full-GPU plan
#: still charges ~200 MB of host process to RAM, and naming it next to 8 GB of graphics memory
#: makes a reader hunt for a number that does not matter. It is still in ``advanced()`` in full.
_MEMORY_NOISE_FRACTION: float = 0.05


def _memory_words(est: MemoryEstimate, hardware: HardwareProfile) -> str:
    """The memory demand in one clause, naming the pools in words rather than acronyms."""
    floor = int(max(0, est.total_bytes) * _MEMORY_NOISE_FRACTION)
    parts: List[str] = []
    if est.vram_bytes > floor:
        total = hardware.total_vram_bytes
        of = f" of {fmt_bytes(total)}" if total else ""
        parts.append(f"{fmt_bytes(est.vram_bytes)}{of} on the graphics card")
    if est.ram_bytes > floor:
        total = hardware.memory.total_bytes
        of = f" of {fmt_bytes(total)}" if total else ""
        parts.append(f"{fmt_bytes(est.ram_bytes)}{of} of system memory")
    if est.disk_bytes > floor:
        parts.append(f"{fmt_bytes(est.disk_bytes)} read from disk as it runs")
    return ", ".join(parts) or "not enough information to say"


def _plain_reasons(cand: Candidate, hardware: HardwareProfile) -> List[str]:
    """Two or three jargon-free sentences about why this candidate won.

    Not :func:`forgeloop.fleet.rank.reasons_for` — that copy is excellent and names formats and
    pools, which is exactly what :meth:`Plan.summary` promises not to do. The ranker's own reasons
    are printed by :meth:`Plan.advanced`, where the vocabulary is welcome."""
    out: List[str] = []
    mode = cand.config.mode
    mode = mode if isinstance(mode, ExecutionMode) else ExecutionMode(str(mode))
    if mode == ExecutionMode.FULL_GPU:
        out.append("the whole model fits on the graphics card, which is the fastest way to run it")
    elif mode == ExecutionMode.HYBRID:
        out.append(
            "as much of the model as will fit is on the graphics card; the rest runs on the "
            "processor"
        )
    elif mode == ExecutionMode.CPU_RAM:
        out.append(
            "this machine has no graphics card ForgeLoop can use for this model, so it runs on "
            "the processor"
            if not hardware.gpus else
            "the model is too big for the graphics card, so it runs on the processor instead"
        )
    elif mode == ExecutionMode.MOE_STREAM and memory_mod.cpu_moe_layers(
            cand.config, int(cand.config.layers_total or 0)) is not None:
        # This is now a chosen arrangement rather than a last resort, and saying "nothing else
        # fitted" about it is wrong twice over: other things did fit, and this one was picked
        # because it is faster, not because it was all that was left.
        out.append(
            "the parts of the model that every word needs are on the graphics card, and the "
            "specialist sections that only some words need are in system memory — which is what "
            "lets a model this size run on a card this size")
    else:
        out.append("nothing else fitted, so ForgeLoop chose the option that runs at all")

    margin = int(cand.feasibility.margin_bytes)
    if margin > 0:
        out.append(f"it leaves {fmt_bytes(margin)} spare, so other programs still have room")
    if cand.config.context and cand.model.context_native:
        if cand.config.context >= cand.model.context_native:
            out.append("it keeps as much conversation in view as the model was built for")
    return out


def _profile_name(pref: UserPreference) -> str:
    p = pref.profile if isinstance(pref.profile, Profile) else Profile(str(pref.profile))
    ctx = f", context target {pref.context_target}" if pref.context_target else ""
    return f"{p.value}{ctx}, allow_extreme={pref.allow_extreme}"


def _config_block(cfg: InferenceConfig) -> str:
    """Every knob of the chosen configuration, one per line. This is the debugging surface."""
    mode = cfg.mode if isinstance(cfg.mode, ExecutionMode) else ExecutionMode(str(cfg.mode))
    rows = [
        ("runtime", cfg.runtime),
        ("model_path", cfg.model_path),
        ("mode", mode.value),
        ("context", f"{cfg.context}"),
        ("gpu_layers", f"{cfg.gpu_layers} of {cfg.layers_total}"),
        ("tensor_split", ", ".join(f"{s:g}" for s in cfg.tensor_split) or "-"),
        ("cache_type_k", cfg.cache_type_k),
        ("cache_type_v", cfg.cache_type_v),
        ("batch / ubatch", f"{cfg.batch} / {cfg.ubatch}"),
        ("threads", f"{cfg.threads}" if cfg.threads else "auto"),
        ("flash_attn", str(cfg.flash_attn)),
        ("mmap / mlock", f"{cfg.mmap} / {cfg.mlock}"),
        ("draft_model", cfg.draft_model or "-"),
        ("host:port", f"{cfg.host}:{cfg.port}"),
        ("extra", ", ".join(f"{k}={v}" for k, v in sorted(cfg.extra.items())) or "-"),
        ("config key", cfg.key()),
    ]
    return "\n".join(f"  {k:<16}{v}" for k, v in rows)


def _memory_block(est: MemoryEstimate, hardware: HardwareProfile, verdict: Feasibility) -> str:
    """The memory arithmetic, term by term, then the pool split and the headroom.

    ``weights_from_file_size`` is printed as an explicit provenance line rather than folded into
    the weights row, because it is the single most important qualifier on this whole block: a
    weight figure derived from ``params x bits_per_weight`` can be several percent out, and a
    reader comparing this estimate against what the runtime actually allocated needs to know
    which of the two they are looking at."""
    b = est.breakdown
    measured = bool(b.get("weights_from_file_size"))
    lines = [
        f"  weights          {fmt_bytes(est.weights_bytes):>10}   "
        f"({'real file size' if measured else 'DERIVED from params x bits/weight — an estimate'})",
        f"  KV cache         {fmt_bytes(est.kv_bytes):>10}   "
        f"(K {fmt_bytes(b.get('kv_k', 0))} + V {fmt_bytes(b.get('kv_v', 0))})",
        f"  compute buffer   {fmt_bytes(est.compute_bytes):>10}   (prior: scales with ubatch x context)",
        f"  runtime overhead {fmt_bytes(est.runtime_bytes):>10}   (prior: per-backend context)",
        f"  {'-' * 62}",
        f"  total            {fmt_bytes(est.total_bytes):>10}",
        "",
        f"  in VRAM          {fmt_bytes(est.vram_bytes):>10}   of {fmt_bytes(hardware.total_vram_bytes)} total",
        f"  in RAM           {fmt_bytes(est.ram_bytes):>10}   of {fmt_bytes(hardware.memory.total_bytes)} total",
        f"  from disk        {fmt_bytes(est.disk_bytes):>10}",
    ]
    if b.get("unified_memory"):
        lines.append("  NOTE             unified memory — VRAM and RAM are one physical pool")
    lines.append("")
    sign = "spare" if verdict.margin_bytes >= 0 else "OVER"
    lines.append(
        f"  feasible={verdict.feasible}  margin {fmt_bytes(abs(verdict.margin_bytes))} {sign}"
        + (f"  ({verdict.reason})" if verdict.reason else "")
    )
    extra = {k: v for k, v in b.items()
             if k not in {"weights_total", "weights_from_file_size", "kv_total", "kv_k", "kv_v",
                          "compute_total", "unified_memory"}}
    if extra:
        lines.append("  terms            " + ", ".join(
            f"{k}={fmt_bytes(v) if v > 4096 else v}" for k, v in sorted(extra.items())
        ))
    return "\n".join(lines)


def _prediction_block(pred: PerfPrediction) -> str:
    lines = [
        f"  decode           {fmt_tps(pred.decode_tps)}",
        f"  prefill          {fmt_tps(pred.prefill_tps)}",
        f"  time to first    {pred.ttft_s:.2f} s at a {PLAN_PROMPT_TOKENS}-token prompt",
        f"  basis            {pred.basis}   confidence {pct(pred.confidence)}",
    ]
    if pred.notes:
        lines.append("  assumptions:")
        lines += [f"    - {n}" for n in pred.notes]
    return "\n".join(lines)


def _candidate_line(cand: Candidate, *, with_score: bool = True) -> str:
    cfg = cand.config
    mode = cfg.mode if isinstance(cfg.mode, ExecutionMode) else ExecutionMode(str(cfg.mode))
    quant = _quant_of(cfg.model_path, cand.model) or "?"
    # `threads` and the expert-placement flag are both part of a candidate's identity, and leaving
    # them out made the advanced view print rows that were byte-identical but described different
    # servers: the thread ladder proposes `physical` and `physical - 1` (a difference neither the
    # predictor nor the ranker models, so the two score the same and sort adjacently), and expert
    # offload lives entirely in `extra`. A list with visually duplicated lines reads as a bug in
    # the search rather than as two configurations for the benchmark to separate.
    placement = "".join(
        f" {k}={v}" if v else f" {k}"
        for k, v in sorted(cfg.extra.items())
    )
    head = (
        f"{quant:<8} ctx={cfg.context:<6} ngl={cfg.gpu_layers}/{cfg.layers_total or '?'} "
        f"kv={cfg.cache_type_k}/{cfg.cache_type_v} b={cfg.batch}/{cfg.ubatch} "
        f"th={cfg.threads} mmap={'y' if cfg.mmap else 'n'} "
        f"mode={mode.value}{placement}"
    )
    if not with_score:
        return head
    return (
        f"{head}  score={cand.score:.3f}  "
        f"{fmt_tps(cand.prediction.decode_tps)} decode (est)  "
        f"{fmt_bytes(cand.estimate.total_bytes)} total"
    )
