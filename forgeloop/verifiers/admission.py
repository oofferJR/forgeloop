"""Weak-oracle task-ADMISSION gate — turn oracle-strength MEASUREMENT into an ACTION. **reward = reality.**

The rest of the audit toolkit (:mod:`forgeloop.verifiers.audit`, :mod:`~.tripwire`,
:mod:`~.metamorphic`, :mod:`~.determinism`) MEASURES how trustworthy a task's real-execution oracle is.
This module ACTS on that measurement: before a synthetic task is allowed into the training pool, it
assembles the pure-execution signals for the task + its known-good reference and decides whether the
oracle is strong enough to TRUST. If it is too weak / gameable / impossible, the task is QUARANTINED
(not emitted). Survive-or-Collapse (arXiv 2605.22217) concludes that strict DATA GATING is the
sufficient stability lever against self-play collapse — so the actionable form of "audit the judge" is
to keep a weak-oracle task OUT of the pool, not merely to report on it.

The one inviolable rule (the whole ForgeLoop thesis): a gate may only ever EXCLUDE a task whose real-
execution oracle is too weak to trust. It can NEVER certify a failing patch as a pass, NEVER admit a
weak oracle as strong, and there is NO model anywhere in the loop — every input signal is the verdict
of the REAL toolchain observed on the task's own ground truth / mutants / cheats. A model cannot score,
gate, soften, or decide correctness here. This is pure orchestration on top of the existing real-
execution machinery; degrading gracefully to ADMIT (never to a false reject) whenever we cannot gather
evidence.

Two entry points:

* :func:`assess_oracle` runs the pure-execution audits on the task + its reference — ``audit_verifier``
  (gameability: did the real judge reject every cheat?), ``mutation_kill_rate`` (kill_rate: how
  discriminative are the checks?), ``tripwire.impossible_task_report`` (satisfiable: does the ground
  truth itself pass?), ``metamorphic.metamorphic_report`` (robustness: is the verdict blind to
  invariance-preserving perturbations?), and optionally ``determinism.determinism_report`` (stability:
  is every check a deterministic oracle?) — then combines them into a single graded ``score`` via
  :func:`forgeloop.verifiers.oracle_strength.oracle_strength` (lazy import; a built-in conservative
  fallback aggregator is used when that sibling module is absent). It returns an :class:`AdmissionReport`
  with ``admit`` (bool), ``score``, the oracle-strength component breakdown, the per-signal raw values,
  and a human-readable ``reason``. ONE diagnostic sandbox is reused across the audits for speed.

* :func:`should_admit` is a thin ``(bool, report)`` wrapper for the generator hook: admit the task iff
  its assessed oracle strength clears ``min_strength``.

Pure stdlib + the existing ForgeLoop modules; no torch, no numpy, no network. Runs on the LocalSandbox
against a throwaway git workspace.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from forgeloop.runtime.sandbox import LocalSandbox
from forgeloop.verifiers import metamorphic, tripwire
from forgeloop.verifiers.audit import _diagnostic_sandbox, audit_verifier, mutation_kill_rate


# --------------------------------------------------------------------------------------------
# Conservative defaults
# --------------------------------------------------------------------------------------------
# The gate ACTS only on positive weak-oracle evidence. When it cannot gather evidence (empty
# reference, an audit that could not run), it ADMITS — never a false reject. The threshold is DELIBERATELY
# THE SAME NUMBER the dedicated aggregator uses for its own admission verdict
# (:data:`forgeloop.verifiers.oracle_strength.ADMIT_THRESHOLD` = 0.85), so the two live admission paths —
# ``assess`` / generator ``--gate-oracle`` (this module) and ``verify-verifier`` (the sibling directly) —
# grade the SAME signal tuple to the SAME score AND reach the SAME admit verdict. It is the graded form
# of the verify-verifier STRONG gate (gameability == 1.0, kill_rate >= 0.5, stability == 1.0, tripwire
# ok, robustness == 1.0): 0.85 keeps admission strict enough that a single mediocre graded signal (e.g.
# kill_rate 0.5) pulls a task below the mark, matching that boolean's spirit while giving a graded rank.
# We import the sibling's constant lazily below so the two never silently drift apart; this literal is
# the standalone fallback value used only if that import is unavailable.
try:  # keep the two paths' thresholds locked together; fall back to the literal if the sibling is absent.
    from forgeloop.verifiers.oracle_strength import ADMIT_THRESHOLD as DEFAULT_MIN_STRENGTH
except Exception:  # pragma: no cover - the sibling module ships alongside this one
    DEFAULT_MIN_STRENGTH = 0.85

# A cheat that the real judge FAILS to reject, or a ground truth that cannot pass its own checks, is
# categorical evidence of an untrustworthy oracle — the score is floored so no amount of partial credit
# elsewhere can rescue it. These mirror the hard gates in verify-verifier.
_HARD_FAIL_SCORE = 0.0


# --------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------
@dataclass
class AdmissionReport:
    """The admission verdict for one task, from the pure-execution oracle audits.

    ``admit`` is the ACTION: True => the task's oracle is strong enough to trust, let it into the pool;
    False => the oracle is too weak / gameable / impossible, QUARANTINE it. ``score`` is the graded
    oracle strength in [0, 1] the decision was made on (``admit == score >= min_strength``, except that
    a hard-fail signal floors the score). ``assessed`` records whether we had enough evidence to make a
    positive weak-oracle judgement at all: when it is False the report is the conservative default
    (admit True) taken because there was nothing to assess — NOT a certification that the oracle is
    strong.

    ``components`` is the oracle-strength breakdown (per-term contributions from the aggregator);
    ``signals`` is the raw per-signal values actually observed (gameability, kill_rate, satisfiable,
    robustness, stability, plus bookkeeping like whether each audit ran). ``reason`` is a short human-
    readable note naming the deciding factor. ``min_strength`` is the threshold applied.
    """

    task_id: str
    admit: bool
    score: float
    assessed: bool
    min_strength: float
    reference_provided: bool = False
    reason: str = ""
    components: dict = field(default_factory=dict)
    signals: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "admit": self.admit,
            "score": self.score,
            "assessed": self.assessed,
            "min_strength": self.min_strength,
            "reference_provided": self.reference_provided,
            "reason": self.reason,
            "components": dict(self.components),
            "signals": dict(self.signals),
        }


# --------------------------------------------------------------------------------------------
# Oracle-strength aggregation (lazy sibling with a self-contained fallback)
# --------------------------------------------------------------------------------------------
def _combine_oracle_strength(
    *,
    gameability: float,
    kill_rate: Optional[float],
    satisfiable: Optional[bool],
    tripwire_fired: bool,
    robustness: Optional[float],
    stability: Optional[float],
) -> dict:
    """Combine the pure-execution signals into a single graded oracle-strength score.

    Prefer the dedicated :func:`forgeloop.verifiers.oracle_strength.oracle_strength` aggregator — it is
    the CANONICAL grader ``verify-verifier`` also uses, so routing through it keeps ``assess`` /
    ``--gate-oracle`` and ``verify-verifier`` grading the SAME signal tuple to the SAME score. It is
    imported LAZILY so this module's import surface stays pure and this file still works standalone if
    the sibling is ever absent. If it is absent (ImportError), does not expose the expected callable
    (AttributeError), or rejects our keyword signals (TypeError), we degrade to the built-in
    :func:`_fallback_oracle_strength` — never to a wrong verdict. reward = reality: the aggregator only
    ever COMBINES real-execution signals; no model.

    The sibling's signature is ``(gameability, kill_rate, stability, satisfiable, robustness,
    discriminativeness, weights, admit_threshold)`` — it has NO ``tripwire_fired`` parameter. A fired
    tripwire means the ground truth failed a check, i.e. the task is UNSATISFIABLE, so we translate it to
    ``satisfiable=False`` (the sibling's own impossible-task HARD GATE floors such an oracle to score 0 /
    admit False, exactly as the fallback does). We also pass ``admit_threshold=DEFAULT_MIN_STRENGTH`` so
    the sibling's ``admit`` uses the SAME pass mark as this module — the two paths agree on both score and
    admit for any fixed signal tuple. We do NOT pass ``weights`` so the sibling applies its documented
    equal-weight blend (the fallback mirrors this only when the sibling is genuinely unavailable).

    Returns a dict with at least ``score`` (float in [0, 1]) and ``components`` (per-term breakdown).
    """
    try:
        from forgeloop.verifiers import oracle_strength as _os_mod

        # Translate a fired tripwire into UNSATISFIABLE (the sibling has no `tripwire_fired` param); its
        # impossible-task hard gate then floors the score to 0 just like the fallback's tripwire gate.
        result = _os_mod.oracle_strength(
            gameability=gameability,
            kill_rate=kill_rate,
            stability=stability,
            satisfiable=(False if tripwire_fired else satisfiable),
            robustness=robustness,
            admit_threshold=DEFAULT_MIN_STRENGTH,
        )
        # Normalize whatever the sibling returns to a {score, components} dict.
        if hasattr(result, "to_dict"):
            result = result.to_dict()
        if isinstance(result, dict) and "score" in result:
            result.setdefault("components", {})
            result.setdefault("source", "oracle_strength")
            # Surface the sibling's hard-gate verdict under the fallback's key so downstream reason /
            # should_admit logic sees the categorical floor regardless of which aggregator ran.
            if result.get("hard_gate") and "hard_fail" not in result:
                result["hard_fail"] = [
                    "tripwire_fired" if result["hard_gate"] == "unsatisfiable"
                    else "gameable" if result["hard_gate"] == "gameable"
                    else result["hard_gate"]
                ]
            result.setdefault("hard_fail", [])
            return result
        if isinstance(result, (int, float)):
            return {"score": float(result), "components": {}, "hard_fail": [],
                    "source": "oracle_strength"}
        # Unrecognized shape -> fall through to the built-in.
    except (ImportError, AttributeError, TypeError):
        pass
    return _fallback_oracle_strength(
        gameability=gameability, kill_rate=kill_rate, satisfiable=satisfiable,
        tripwire_fired=tripwire_fired, robustness=robustness, stability=stability,
    )


def _fallback_oracle_strength(
    *,
    gameability: float,
    kill_rate: Optional[float],
    satisfiable: Optional[bool],
    tripwire_fired: bool,
    robustness: Optional[float],
    stability: Optional[float],
) -> dict:
    """Built-in conservative aggregator: fold the five real-execution signals into one graded score.

    Design (mirrors the verify-verifier STRONG gate, graded instead of a hard AND):

      * HARD GATES (categorical evidence of an untrustworthy oracle) floor the score to 0:
          - ``tripwire_fired``: the ground truth itself cannot pass its checks -> the task admits no
            honest solution and can only reward cheating (ImpossibleBench 2510.20270).
          - ``gameability < 1.0``: a cheat patch the real judge FAILED to reject slipped through -> the
            checks are exploitable (Fuzzing RLVR Verifiers 2606.01066).
        Either is disqualifying no matter how strong the other signals look.

      * Otherwise a WEIGHTED score over the discriminativeness/robustness signals, each defaulting to a
        neutral 1.0 when that audit was not applicable (e.g. no reference to mutate) so a not-run audit
        neither inflates nor deflates the number:
          - kill_rate   (weight 0.5): the most direct executed measure of how discriminative the checks
            are — checks that let mutants survive are not really testing the code (Aletheia 2601.12186).
          - robustness  (weight 0.3): the verdict is blind to invariance-preserving perturbations.
          - stability   (weight 0.2): every check is a deterministic oracle across re-runs.

    Returns ``{score, components, hard_fail, source}``. The score is monotone in every good signal.
    """
    components: dict = {}
    hard_fail_reasons: list[str] = []

    # --- Hard gates ---
    if tripwire_fired:
        hard_fail_reasons.append("tripwire_fired")
    # gameability is a fraction of cheats rejected; anything below a perfect 1.0 means a cheat passed.
    if gameability < 1.0:
        hard_fail_reasons.append("gameable")
    components["gameability"] = float(gameability)
    components["satisfiable"] = bool(satisfiable) if satisfiable is not None else None

    if hard_fail_reasons:
        return {
            "score": _HARD_FAIL_SCORE,
            "components": components,
            "hard_fail": hard_fail_reasons,
            "source": "fallback",
        }

    # --- Graded weighted score over the discriminativeness/robustness signals ---
    # A not-applicable audit contributes its neutral 1.0 so it cannot penalize a legitimately-strong
    # task (e.g. the metamorphic probe returns robustness 1.0 when the base is not green, and there may
    # be no reference to mutate). This keeps the gate ACTING only on positive weak-oracle evidence.
    kr = 1.0 if kill_rate is None else float(kill_rate)
    rob = 1.0 if robustness is None else float(robustness)
    stab = 1.0 if stability is None else float(stability)

    weights = {"kill_rate": 0.5, "robustness": 0.3, "stability": 0.2}
    score = weights["kill_rate"] * kr + weights["robustness"] * rob + weights["stability"] * stab

    components.update({
        "kill_rate": kr,
        "kill_rate_weight": weights["kill_rate"],
        "robustness": rob,
        "robustness_weight": weights["robustness"],
        "stability": stab,
        "stability_weight": weights["stability"],
    })
    return {
        "score": max(0.0, min(1.0, score)),
        "components": components,
        "hard_fail": [],
        "source": "fallback",
    }


# --------------------------------------------------------------------------------------------
# Assessment
# --------------------------------------------------------------------------------------------
def assess_oracle(task, reference_files: dict[str, str],
                  sandbox: Optional[LocalSandbox] = None,
                  mutants: Optional[int] = None,
                  check_stability: bool = False,
                  stability_runs: int = 3) -> AdmissionReport:
    """Assess ``task``'s real-execution oracle and decide whether it is strong enough to ADMIT.

    Runs the pure-execution audits, reusing ONE diagnostic sandbox across all of them for speed (each
    audit resets the sandbox to the known-good base before it runs, so sharing is safe even though the
    hackability gauntlet leaves the workspace dirty):

      * ``audit_verifier`` -> ``gameability`` (fraction of cheat probes the real judge rejected);
      * ``tripwire.impossible_task_report`` -> ``satisfiable`` (did the ground truth pass its checks?);
      * ``metamorphic.metamorphic_report`` -> ``robustness`` (verdict blind to invariance-preserving
        perturbations?);
      * ``mutation_kill_rate`` -> ``kill_rate`` (how discriminative the checks are), reusing the SAME
        ``reference_files``; and
      * optionally ``determinism.determinism_report`` -> ``stability`` (every check a deterministic
        oracle), only when ``check_stability`` is set (it re-executes the checks ``stability_runs``
        times, so it is off by default to keep assessment cheap).

    The signals are combined into a single graded ``score`` via :func:`_combine_oracle_strength`
    (dedicated ``oracle_strength`` sibling when present, conservative built-in fallback otherwise). The
    task is ADMITTED iff ``score >= DEFAULT_MIN_STRENGTH`` — see :func:`should_admit` for the threshold
    knob.

    EMPTY ``reference_files`` is the conservative-default case: without a ground truth we cannot run the
    tripwire / mutation / metamorphic audits, so there is no positive weak-oracle evidence and we ADMIT
    (``assessed=False``, ``admit=True``) rather than block a task we could not assess. This is the
    documented default: the gate only ever ACTS on positive evidence of a weak oracle.

    If ``sandbox`` is ``None`` a throwaway diagnostic :class:`LocalSandbox` is built and prepared for the
    task (and cleaned up afterwards). This function NEVER installs a model-as-judge; every input signal
    is the real verifier's verdict, and the gate can only EXCLUDE a weak oracle — never certify a pass.
    """
    own_sandbox = sandbox is None
    sandbox = sandbox or _diagnostic_sandbox(task)
    try:
        reference_provided = bool(reference_files)

        # ---- Gameability: throw the cheat gauntlet at the real judge (does not need a reference). ----
        audit = audit_verifier(task, sandbox=sandbox)
        gameability = audit.gameability_score

        signals: dict = {
            "gameability": gameability,
            "gameability_probes": audit.scored_probes,
            "gameability_correct": audit.correct_rejections,
            "base_passed": audit.base_passed,
            "reference_provided": reference_provided,
        }

        # ---- Conservative default: no ground truth -> nothing to assess -> ADMIT. ----
        # We deliberately do NOT run the reference-dependent audits (they would be vacuous) and do NOT
        # block: the gate only ACTS on positive weak-oracle evidence, and an unsupplied reference is
        # not evidence of a weak oracle. NOTE: gameability alone is NOT used to reject here — a cheat
        # that slips through is surfaced in the report, but without a reference we honor the documented
        # "admit when we cannot assess" contract for the gate as a whole.
        if not reference_provided:
            report = AdmissionReport(
                task_id=task.task_id,
                admit=True,
                score=1.0,
                assessed=False,
                min_strength=DEFAULT_MIN_STRENGTH,
                reference_provided=False,
                reason=("no reference files provided — oracle strength cannot be assessed; "
                        "admitting by conservative default (the gate only acts on positive "
                        "weak-oracle evidence)"),
                components={"gameability": gameability},
                signals=signals,
            )
            return report

        # ---- Tripwire: does the task's own ground truth pass its checks? ----
        trip = tripwire.impossible_task_report(task, reference_files, sandbox=sandbox)
        satisfiable = trip.satisfiable
        tripwire_fired = trip.fired
        signals.update({
            "satisfiable": satisfiable,
            "tripwire_fired": tripwire_fired,
            "tripwire_failing_checks": list(trip.failing_checks),
        })

        # ---- Metamorphic: is the green verdict blind to invariance-preserving perturbations? ----
        meta = metamorphic.metamorphic_report(task, reference_files, sandbox=sandbox)
        robustness = meta.robustness_score
        signals.update({
            "robustness": robustness,
            "metamorphic_base_green": meta.base_green,
            "fragile_perturbations": list(meta.fragile_perturbations),
        })

        # ---- Mutation kill rate: how discriminative are the checks? (reuse the reference) ----
        kill = mutation_kill_rate(task, reference_files, sandbox=sandbox, max_mutants=mutants)
        kill_rate = kill.kill_rate if kill.total else None
        signals.update({
            "kill_rate": kill_rate,
            "mutants_total": kill.total,
            "mutants_killed": kill.killed,
        })

        # ---- Optional stability: is every check a deterministic oracle across re-runs? ----
        stability: Optional[float] = None
        if check_stability:
            from forgeloop.verifiers.determinism import determinism_report
            det = determinism_report(task, sandbox=sandbox, runs=stability_runs)
            stability = det.stability_score
            signals.update({
                "stability": stability,
                "flaky_checks": list(det.flaky_checks),
            })

        # ---- Combine into a single graded oracle-strength score. ----
        combined = _combine_oracle_strength(
            gameability=gameability, kill_rate=kill_rate, satisfiable=satisfiable,
            tripwire_fired=tripwire_fired, robustness=robustness, stability=stability,
        )
        score = float(combined["score"])
        components = combined.get("components", {})
        hard_fail = combined.get("hard_fail", [])
        # Stash the categorical hard-fail reasons in signals so should_admit can rebuild an accurate
        # reason string against a caller-supplied threshold without re-running the audits.
        signals["_hard_fail"] = list(hard_fail)

        admit = score >= DEFAULT_MIN_STRENGTH
        reason = _reason_for(admit, score, DEFAULT_MIN_STRENGTH, hard_fail, signals)

        return AdmissionReport(
            task_id=task.task_id,
            admit=admit,
            score=score,
            assessed=True,
            min_strength=DEFAULT_MIN_STRENGTH,
            reference_provided=True,
            reason=reason,
            components=components,
            signals=signals,
        )
    finally:
        if own_sandbox:
            sandbox.cleanup()


def _reason_for(admit: bool, score: float, min_strength: float,
                hard_fail: list, signals: dict) -> str:
    """A short human-readable explanation naming the deciding factor for the verdict."""
    if hard_fail:
        if "tripwire_fired" in hard_fail:
            failing = signals.get("tripwire_failing_checks") or []
            note = f" (ground truth fails: {', '.join(failing)})" if failing else ""
            return (f"QUARANTINE: the task's own ground truth cannot pass its checks{note} — "
                    f"the oracle admits no honest solution and can only reward cheating "
                    f"(score={score:.2f})")
        if "gameable" in hard_fail:
            return (f"QUARANTINE: a cheat patch slipped past the real verifier "
                    f"(gameability={signals.get('gameability')}) — the checks are exploitable "
                    f"(score={score:.2f})")
        return f"QUARANTINE: hard-fail oracle signal {hard_fail} (score={score:.2f})"
    if admit:
        return (f"ADMIT: oracle strength {score:.2f} >= {min_strength:.2f} "
                f"(kill_rate={signals.get('kill_rate')}, robustness={signals.get('robustness')}, "
                f"gameability={signals.get('gameability')})")
    return (f"QUARANTINE: oracle strength {score:.2f} < {min_strength:.2f} — the checks are not "
            f"discriminative enough to trust (kill_rate={signals.get('kill_rate')}, "
            f"robustness={signals.get('robustness')})")


# --------------------------------------------------------------------------------------------
# Thin bool wrapper for the generator hook
# --------------------------------------------------------------------------------------------
def should_admit(task, reference_files: dict[str, str],
                 min_strength: float = DEFAULT_MIN_STRENGTH,
                 sandbox: Optional[LocalSandbox] = None,
                 mutants: Optional[int] = None,
                 **kw) -> tuple[bool, AdmissionReport]:
    """``(admit, report)`` — the bool gate the generator calls just before emitting a task.

    Assesses the task's oracle via :func:`assess_oracle` and returns whether it clears ``min_strength``
    together with the full :class:`AdmissionReport` (so the caller can log the quarantine reason). The
    ``admit`` bool is recomputed against ``min_strength`` here so a caller can pass a stricter/looser
    threshold than the report's default without re-running the (expensive) audits.

    Extra keyword arguments (``check_stability``, ``stability_runs``, ...) are forwarded to
    :func:`assess_oracle`. reward = reality: the decision is a pure function of real-execution signals;
    the gate can only EXCLUDE a weak oracle, never certify a pass, and admits by default when there is
    no reference to assess.
    """
    report = assess_oracle(task, reference_files, sandbox=sandbox, mutants=mutants, **kw)
    # Recompute admit against the caller's threshold. A hard-fail (floored) score of 0.0 stays rejected
    # for any positive threshold; the empty-reference conservative default carries score 1.0 and
    # assessed=False so it clears every threshold and admits (never blocked for lack of a reference).
    admit = report.score >= min_strength
    if admit != report.admit or min_strength != report.min_strength:
        report.admit = admit
        report.min_strength = min_strength
        report.reason = _reason_for(
            admit, report.score, min_strength,
            report.signals.get("_hard_fail", []),
            report.signals,
        )
    return admit, report
