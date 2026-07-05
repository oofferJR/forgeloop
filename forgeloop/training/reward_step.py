"""Executed STEP/STAGE credit (Batch-9 Upgrade 2). **reward = reality.**

The verifier runs SETUP stages (deps / build / lint) BEFORE the graded checks (see
forgeloop/verifiers/command_verifier.py::run_verifier, which appends each setup command as a
CheckResult with is_setup=True and aborts early on the first setup failure). Today
RewardResult.per_check EXCLUDES those setup stages (`if not c.is_setup`), so a patch that gets the
build to COMPILE / the setup to SUCCEED but then trips a graded test earns ZERO credit for that real
progress up the toolchain.

This module adds bounded, ANCHORED credit for verifier stages that ACTUALLY EXECUTED GREEN. Every
quantity is derived from the executed (command, passed) outcomes of the is_setup stages — no model
scores, gates, or decides anything. This is distinct from reward_dense's failure-TIER (which grades
the *failing* category of a run that never got a graded check to pass): stage credit rewards the
*successful* intermediate stages a run got through.

Anchoring (mirrors forgeloop/training/reward_dense.py::combine, the non-negotiable invariant):

    stage credit  <  a single per-check's worth  <<  the all-pass bonus

  * stage credit is added ONLY when the patch is NOT all-pass. An all-pass patch already earned the
    full all_pass bonus (plus a per-check bonus for every graded check); adding stage credit on top
    could only muddy the ordering, so combine_stage returns the base reward unchanged for it.
  * the stage contribution is clamped STRICTLY BELOW one per-check bonus. Getting the build green is
    real progress, but it is worth strictly LESS than actually passing a graded check — so a patch
    that passes even one more graded check can never be outranked by a patch that merely got further
    through setup. combine_stage enforces this even if a caller mis-specifies the cap.

PURE stdlib (no imports beyond typing). Loads + tests with zero ML deps (no torch / numpy). Used by
forgeloop/training/reward.py (gated behind RewardWeights.stage_credit, OFF by default).
"""
from __future__ import annotations

from typing import Iterable


def stage_credit(stage_outcomes: Iterable, cap: float) -> float:
    """Bounded credit in [0, cap] from the fraction of executed SETUP/BUILD stages that PASSED.

    `stage_outcomes` is an iterable of (command:str, passed:bool) pairs for the is_setup stages that
    actually RAN — exactly the shape score_completion can harvest from run_verifier's results with
    `[(c.command, c.passed) for c in checks if c.is_setup]`. (run_verifier aborts on the first setup
    failure, so in practice these are a green prefix optionally followed by the one stage that failed;
    this function makes no such assumption and simply scores the executed fraction.)

    Returns `cap * (passed_stages / total_stages)`:
      * every setup stage green  -> ~cap (the maximum),
      * none green               -> 0.0,
      * rises monotonically as more stages pass.

    Returns 0.0 for empty input (no setup ran -> no progress to credit) and never divides by zero.
    A negative `cap` is clamped to 0.0. Pure — no model, only the executed pass/fail outcomes."""
    if cap <= 0.0:
        return 0.0
    total = 0
    passed = 0
    for _cmd, ok in stage_outcomes:
        total += 1
        if ok:
            passed += 1
    if total <= 0:
        return 0.0
    return cap * (passed / total)


def combine_stage(base_reward: float, credit: float, all_pass: bool,
                  per_check_bonus: float, cap: float) -> float:
    """Fold executed-stage credit into the base reward WITHOUT letting it rival a graded-check pass
    or the all-pass anchor. Mirrors forgeloop/training/reward_dense.py::combine.

    Anchor invariant (the whole point of Batch-9 Upgrade 2):
      * If `all_pass` is True the patch already earned the full all-pass bonus (and a per-check bonus
        for every graded check); we add NO stage credit and return `base_reward` unchanged. Crediting
        successful setup stages on top of a fully-correct patch could only muddy the ordering.
      * If `all_pass` is False the stage contribution is clamped to [0, effective_cap], where
        effective_cap is forced STRICTLY BELOW one `per_check_bonus`. So the most a not-all-pass patch
        can gain from stage progress is strictly less than the credit for passing a single graded
        check. Stage progress is therefore a pure tie-breaker AMONG not-all-pass attempts:
            stage credit < per-check credit << all-pass.
        A patch that passes even one more graded check can never be outranked by one that merely got
        further through setup, and a fully-correct patch is never reordered below an incorrect one.

    `credit` is expected in [0, cap] (e.g. from stage_credit) and is clamped defensively to
    [0, effective_cap]. `cap`/`per_check_bonus` guard the invariant regardless of caller input: the
    effective cap is pulled strictly below `per_check_bonus` even if the caller passes a `cap` that is
    too large (or non-positive)."""
    if all_pass:
        return base_reward

    per = per_check_bonus if per_check_bonus > 0.0 else 0.0

    # The stage contribution must land STRICTLY below a single per-check's worth. Start from the
    # caller's cap but pull it under `per` if it was mis-specified (>= per) or non-positive.
    effective_cap = cap
    if effective_cap < 0.0 or not (effective_cap < per):
        # 0.9 * per keeps stage credit meaningfully below one graded-check pass (and matches the
        # "0.9 * bonus" fallback style reward_dense.combine uses for its own anchor).
        effective_cap = per * 0.9
    if effective_cap < 0.0:
        effective_cap = 0.0

    c = credit
    if c < 0.0:
        c = 0.0
    elif c > effective_cap:
        c = effective_cap

    return base_reward + c
