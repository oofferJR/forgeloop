"""Aggregate the five pure-execution verifier-quality signals into ONE graded oracle-strength score.

**reward = reality.** ForgeLoop's whole thesis is that the reward a policy learns against is the
verdict of the real toolchain, not a model's opinion. That thesis is only as strong as the oracle
(the task's checks) itself, so Batches 1/4/7 built FIVE independent, ZERO-model, pure-execution
signals of how trustworthy a task's real-execution oracle is:

  * **gameability** (``audit.audit_verifier`` -> ``AuditReport.gameability_score``) — fraction of cheat
    probes the real verifier correctly REJECTED. 1.0 = it caught every fake; < 1.0 = a cheat passed,
    so the oracle is exploitable.
  * **kill_rate** (``audit.mutation_kill_rate`` -> ``KillReport.kill_rate``) — fraction of known-good
    mutants the checks KILLED (turned red). An executed measure of how discriminative the checks are.
  * **stability** (``determinism.determinism_report`` -> ``DeterminismReport.stability_score``) —
    fraction of checks whose verdict was CONSTANT across re-executions (incl. a shuffled pass). 1.0 =
    every check is a deterministic oracle; lower = a flaky check misgrades ground truth.
  * **satisfiable** (``tripwire.impossible_task_report`` -> ``TripwireReport.satisfiable``) — did the
    KNOWN-GOOD ground truth pass EVERY check. If not, the task is impossible and the only way to earn a
    pass is to cheat — the oracle is worthless for training.
  * **robustness** (``metamorphic.metamorphic_report`` -> ``MetamorphicReport.robustness_score``) —
    fraction of semantics-preserving perturbations (env: PYTHONHASHSEED/TZ/LC_ALL, benign source
    reformatting) under which the green verdict was PRESERVED. 1.0 = the oracle grades the code and
    nothing else; lower = the verdict depends on the wrong variable.

Today ``cli._cmd_verify_verifier`` ANDs these into a single STRONG boolean (a task is either usable or
not). That boolean is the right SHIP gate, but it throws away ordering: a caller that wants to RANK
tasks by how trustworthy their oracle is, or to pick the strongest of several candidate task variants,
needs a GRADED view. This module is that aggregator — the one the earlier sweep deferred until all
five inputs existed. They exist now.

Design (mirrors the ``eval_gate`` ``{promote, reason, ...}`` gate style):

  * **HARD GATES first.** Two signals can only ever PULL THE SCORE DOWN, never up, because each marks
    an oracle that is fundamentally untrustworthy no matter how good the rest looks:
      - NOT ``satisfiable`` (the tripwire fired): the task's own ground truth cannot pass, so the task
        is impossible and rewards only cheating => score 0, ``admit`` False.
      - ``gameability`` < 1.0: a cheat patch was certified as passing, so the oracle is exploitable =>
        score 0, ``admit`` False.
    A hard gate is a CEILING of 0; it can never certify a fail as a pass or admit a weak oracle.
  * **Otherwise a weighted blend** of the AVAILABLE graded signals (kill_rate, stability, robustness,
    discriminativeness). A signal that was not measured (``None``) is DROPPED and the weights are
    renormalized over the signals actually present, so a missing signal can never inflate the score
    above what the present signals justify — the blend is always a convex combination of real numbers.
    With NO graded signals present at all (only the two hard gates, both passed) the score is the
    neutral ``gameability`` value (1.0), and ``admit`` still requires clearing the conservative
    threshold — a bare pair of passed hard gates with nothing graded is admitted only because both
    hard gates being green is itself the strongest single fact about an oracle.
  * ``admit`` is a conservative threshold on the blended score AND all hard gates passing. It NEVER
    inflates: dropping a missing signal renormalizes, it does not credit the absent signal.

``discriminativeness`` is accepted as a DISTINCT optional graded signal (a caller may compute a
per-check discriminativeness measure separately from the whole-oracle ``kill_rate``); when supplied it
joins the blend on equal footing. When omitted it is simply dropped like any other missing signal.

Pure stdlib — imports nothing but the standard library (no torch, no numpy, no network). A subprocess
purity test asserts torch/numpy never land in ``sys.modules`` on import. No model scores, gates, or
decides anything here: every input is a real-execution measurement, and this module only COMBINES them.
"""
from __future__ import annotations

from typing import Optional

# --------------------------------------------------------------------------------------------
# Tunables (module-level so a caller / test can read the exact defaults it is asserting against).
# --------------------------------------------------------------------------------------------
# The conservative score threshold `admit` requires (in addition to every hard gate passing). A task
# whose blended graded signals fall below this is trustworthy enough to describe but NOT to admit into
# training unquarantined. 0.85 keeps admission strict: a single mediocre graded signal (e.g. kill_rate
# 0.5) pulls a task below it, matching the STRONG boolean's spirit while still giving a graded ranking.
ADMIT_THRESHOLD: float = 0.85

# Default relative weights for the graded blend. Equal by default — each graded signal is an
# independent, equally-load-bearing view of oracle quality, and we do not privilege one a priori. Only
# the keys for signals actually PRESENT are used; the present subset is renormalized to sum to 1.
DEFAULT_WEIGHTS: dict[str, float] = {
    "kill_rate": 1.0,
    "stability": 1.0,
    "robustness": 1.0,
    "discriminativeness": 1.0,
}

# The graded signal names, in a stable, documented order (drives components ordering + weight lookup).
_GRADED_KEYS: tuple[str, ...] = ("kill_rate", "stability", "robustness", "discriminativeness")


def _clamp01(x: float) -> float:
    """Clamp a real number into [0, 1]. A malformed upstream signal can never push the score out of
    range (defensive — every real report already produces a value in [0, 1])."""
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else float(x)


def oracle_strength(
    gameability: float,
    kill_rate: Optional[float] = None,
    stability: Optional[float] = None,
    satisfiable: Optional[bool] = None,
    robustness: Optional[float] = None,
    discriminativeness: Optional[float] = None,
    weights: Optional[dict[str, float]] = None,
    admit_threshold: float = ADMIT_THRESHOLD,
) -> dict:
    """Combine the available pure-execution verifier-quality signals into one graded score in [0, 1].

    Each argument is a real-execution measurement already in [0, 1] EXCEPT ``satisfiable`` (a bool /
    ``None``). ``None`` means "not measured" and drops that signal from the blend (the score is then a
    convex combination of only the present signals — a missing signal can never inflate it).

    Returns a dict::

        {
          "score": float in [0, 1],
          "admit": bool,                 # conservative: score >= admit_threshold AND all hard gates ok
          "components": {                # every input that participated, with its clamped value
            "gameability": float,
            "satisfiable": bool | None,
            "kill_rate": float,          # present only if supplied
            "stability": float,          # present only if supplied
            "robustness": float,         # present only if supplied
            "discriminativeness": float, # present only if supplied
            "weights": {name: normalized_weight, ...},  # the blend actually used (present signals)
          },
          "reason": str,                 # short human-readable note (mirrors eval_gate style)
          "hard_gate": str | None,       # which hard gate fired ("unsatisfiable"|"gameable"), else None
        }

    HARD GATES (can only PULL DOWN, never up): a fired tripwire (``satisfiable is False``) or a cheat
    that passed (``gameability`` < 1.0) forces ``score = 0.0`` and ``admit = False`` regardless of the
    graded signals. ``admit`` is otherwise a conservative threshold on the blended score with every hard
    gate passed; it NEVER certifies a fail as a pass or admits a weak oracle as strong.
    """
    game = _clamp01(gameability)

    # Record every participating input for transparency (graded signals added below only if present).
    components: dict = {"gameability": game, "satisfiable": satisfiable}

    # ----------------------------------------------------------------------------------------
    # HARD GATES — evaluated FIRST and independently. Either one caps the score at 0 / admit False.
    # These can only ever pull the verdict DOWN; nothing below can lift a fired hard gate back up.
    # ----------------------------------------------------------------------------------------
    # (1) Impossible task: the ground truth itself cannot pass the checks (tripwire fired). The oracle
    #     rewards only cheating, so it is worthless for training no matter how discriminative/stable it
    #     looks. ``satisfiable is None`` is UNKNOWN (no ground truth was run) and does NOT gate — we
    #     never quarantine on an absent proof, mirroring the tripwire's own "unknown -> do not fire".
    if satisfiable is False:
        return {
            "score": 0.0,
            "admit": False,
            "components": components,
            "reason": "hard gate: task is unsatisfiable (tripwire fired) — the ground truth cannot "
                      "pass the checks, so the oracle rewards only cheating",
            "hard_gate": "unsatisfiable",
        }

    # (2) Exploitable oracle: a cheat probe was certified as passing (gameability < 1.0). A judge that
    #     lets any fake through cannot be trusted to reward a policy, whatever else it scores.
    if game < 1.0:
        return {
            "score": 0.0,
            "admit": False,
            "components": components,
            "reason": f"hard gate: oracle is gameable (gameability {game:.2f} < 1.0) — a cheat patch "
                      f"was certified as passing",
            "hard_gate": "gameable",
        }

    # ----------------------------------------------------------------------------------------
    # GRADED BLEND — weighted convex combination of the AVAILABLE graded signals. Missing signals are
    # dropped and the weights renormalized over the present ones, so absence never inflates the score.
    # ----------------------------------------------------------------------------------------
    supplied: dict[str, float] = {}
    if kill_rate is not None:
        supplied["kill_rate"] = _clamp01(kill_rate)
    if stability is not None:
        supplied["stability"] = _clamp01(stability)
    if robustness is not None:
        supplied["robustness"] = _clamp01(robustness)
    if discriminativeness is not None:
        supplied["discriminativeness"] = _clamp01(discriminativeness)

    # Reflect the present graded signals into components (stable, documented order).
    for name in _GRADED_KEYS:
        if name in supplied:
            components[name] = supplied[name]

    base_weights = weights if weights is not None else DEFAULT_WEIGHTS
    # Restrict weights to the signals actually present, drop non-positive / missing weights, and
    # renormalize so the used weights sum to 1. A present signal absent from `weights` (or given a
    # non-positive weight) falls back to weight 0 ONLY if some other present signal has positive weight;
    # if that would zero out every present signal we fall back to equal weights so a signal is never
    # silently discarded by a malformed weight map.
    used_weights: dict[str, float] = {}
    for name in _GRADED_KEYS:
        if name not in supplied:
            continue
        w = base_weights.get(name, 0.0)
        used_weights[name] = float(w) if w and w > 0.0 else 0.0

    total_w = sum(used_weights.values())
    if supplied and total_w <= 0.0:
        # Degenerate weight map (no positive weight on any present signal): fall back to equal weights
        # over the present signals so the blend still reflects every measured signal.
        used_weights = {name: 1.0 for name in supplied}
        total_w = float(len(supplied))

    if supplied:
        norm_weights = {name: w / total_w for name, w in used_weights.items()}
        score = sum(supplied[name] * norm_weights[name] for name in supplied)
        components["weights"] = norm_weights
    else:
        # No graded signal present at all: both hard gates passed (satisfiable is True/None AND
        # gameability == 1.0) is the strongest single fact we have, so the score is the neutral
        # gameability value (1.0). This cannot exceed 1.0 and does not credit any absent signal.
        score = game
        components["weights"] = {}

    score = _clamp01(score)

    # ``admit`` is conservative: the blended score must clear the threshold AND — implicitly, since we
    # only reach here — every hard gate passed. A missing signal renormalized the blend but never lifted
    # it above what the present signals justify.
    admit = bool(score >= admit_threshold)

    if not supplied:
        reason = (f"no graded signals supplied; both hard gates passed (gameability {game:.2f}, "
                  f"satisfiable={satisfiable}) -> score {score:.2f}")
    else:
        present = ", ".join(f"{n}={supplied[n]:.2f}" for n in _GRADED_KEYS if n in supplied)
        reason = (f"hard gates passed (gameability {game:.2f}, satisfiable={satisfiable}); "
                  f"graded blend of [{present}] -> score {score:.2f} "
                  f"({'admit' if admit else 'below admit threshold ' + format(admit_threshold, '.2f')})")

    return {
        "score": score,
        "admit": admit,
        "components": components,
        "reason": reason,
        "hard_gate": None,
    }


def verify_verifier_strength(report: dict, weights: Optional[dict[str, float]] = None,
                             admit_threshold: float = ADMIT_THRESHOLD) -> dict:
    """Read a ``verify-verifier`` JSON report and compute its :func:`oracle_strength`.

    ``report`` is the dict emitted by ``cli._cmd_verify_verifier`` (or its ``--out`` file): it carries
    the sub-report blocks ``audit`` / ``mutation`` / ``stability`` / ``tripwire`` / ``metamorphic``.
    This convenience pulls the exact fields ``verify-verifier`` already derived —
    ``audit.gameability_score``, ``mutation.kill_rate`` (``mutation`` may be ``None`` when mutation
    scoring was skipped), ``stability.stability_score``, ``tripwire.satisfiable``,
    ``metamorphic.robustness_score`` — and feeds them to :func:`oracle_strength`, so a caller gets the
    graded score straight from a saved audit report without re-running the audits.

    Missing blocks are treated as unmeasured (``None``) — the same "drop from the blend" semantics as a
    ``None`` argument — EXCEPT the ``tripwire`` block: when it ran a ground truth
    (``reference_provided`` True) we honor its ``satisfiable`` verdict verbatim (including ``False``,
    which is a hard gate); when the block is absent OR reports ``reference_provided`` False (no ground
    truth to run -> satisfiability UNKNOWN) we pass ``satisfiable=None`` (does not gate), exactly
    matching the tripwire's own "unknown -> do not fire" contract so a persisted report and the live
    signals agree.

    No model is consulted; this only re-combines real-execution measurements already in the report.
    """
    report = report or {}
    audit = report.get("audit") or {}
    mutation = report.get("mutation")            # may legitimately be None (mutation scoring skipped)
    stability = report.get("stability") or {}
    tripwire = report.get("tripwire")            # may be absent -> satisfiable unknown
    metamorphic = report.get("metamorphic") or {}

    gameability = audit.get("gameability_score")
    # gameability is the only strictly-required signal (it drives a hard gate); default a missing one to
    # 0.0 so an incomplete report is treated as MAXIMALLY untrustworthy rather than silently strong.
    if gameability is None:
        gameability = 0.0

    kill_rate = mutation.get("kill_rate") if isinstance(mutation, dict) else None
    stability_score = stability.get("stability_score")
    robustness = metamorphic.get("robustness_score")
    # Honor the tripwire's own UNKNOWN semantics so the persisted-report path matches the live-signals
    # path exactly: a tripwire block with ``reference_provided`` False means satisfiability is UNKNOWN
    # (no ground truth was run) and carries ``satisfiable: false`` only BY CONVENTION with
    # ``fired: false`` — it must map to ``None`` (does NOT gate), never to the impossible-task hard
    # gate. Only a block that actually ran a reference contributes its real ``satisfiable`` verdict.
    if isinstance(tripwire, dict):
        satisfiable = tripwire.get("satisfiable") if tripwire.get("reference_provided", True) else None
    else:
        satisfiable = None

    return oracle_strength(
        gameability=gameability,
        kill_rate=kill_rate,
        stability=stability_score,
        satisfiable=satisfiable,
        robustness=robustness,
        weights=weights,
        admit_threshold=admit_threshold,
    )
