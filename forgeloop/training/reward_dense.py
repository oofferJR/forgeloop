"""Execution-derived DENSE partial credit + failure tiers (Batch-2 Upgrade P).

**reward = reality.** Every quantity here is computed from what ACTUALLY EXECUTED in the disposable
sandbox — per-check pass/fail vectors, empirical group pass-rates, and the executed failure
category. No model ever scores anything in this module.

Two grounded ideas, both anchored to the binary all-pass so dense credit can NEVER outrank
end-to-end correctness:

  * VeRPO (2601.03525) — dense partial credit must be ANCHORED to the binary all-pass outcome.
    We give weighted partial credit for the checks a patch actually passed, but `combine()` caps
    that dense contribution STRICTLY below the all-pass bonus. A partially-passing patch can never
    score as high as one that passes everything.

  * EGCA (2603.16158) — failure-tiered credit comes straight from the EXECUTED failure category.
    A patch that compiles and merely trips a test assertion got much closer to correct than one
    that failed to parse/compile at all, so it earns a slightly larger (still tiny, still anchored)
    graded credit. The tier is read off `classify_failure`'s executed label, never guessed.

Difficulty weighting (harder checks weigh more) uses the empirical per-check pass-rate measured
across the sampled GRPO group: a check almost everyone fails is more informative, so passing it is
worth more (w = exp(-alpha * rho)).

PURE stdlib (only `math`). Loads + tests with zero ML deps. Used by forgeloop/training/reward.py
(gated behind RewardWeights.dense, OFF by default) and forgeloop/training/train_grpo.py.
"""
from __future__ import annotations

import math
from typing import Iterable, Optional

# --- Failure tiers (EGCA): graded credit by EXECUTED failure category ----------------------------
#
# Ordering intuition, worst -> closest-to-correct:
#   couldn't even parse/compile  <  broke a constraint/typing/lint  <  ran but a test assertion failed
#
# Higher tier == the failing attempt got FURTHER through the real toolchain, so it earns a slightly
# larger graded credit. These are the executed `classify_failure` ftypes (command_verifier._SIGNATURES
# plus reward.classify_failure's category names). Anything unmapped falls to tier 0 (no assumption).
#
# tier -> ordinal rank (0 = worst). failure_tier_bonus scales this into a small credit in [0, 1).
FAILURE_TIER: dict[str, int] = {
    # --- worst: never got off the ground (parse / compile / import) ---
    "parse": 0,
    "syntax_error": 0,
    "compile": 0,
    "rust_compile_error": 0,
    "build_error": 0,
    "import_error": 0,
    # --- middle: it built/loaded but violated a constraint (types, borrow, lint, lifetimes) ---
    "type_error": 1,
    "type_check_error": 1,
    "name_error": 1,
    "value_error": 1,
    "rust_borrow_checker": 1,
    "rust_lifetime": 1,
    "lint": 1,
    "lint_error": 1,
    "constraint": 1,
    # --- closest to correct: it ran and only a behavioral check/assertion failed ---
    "runtime_panic": 2,
    "test": 3,
    "test_failure": 3,
    "logic": 3,
    "assertion": 3,
    # timeout: it was executing real work but never finished — treat as "ran" tier, below tests.
    "timeout": 2,
}

# Number of distinct tiers (0..MAX). Used to normalize the bonus into [0, 1).
_TIER_MAX = 3

# The largest fraction of a single check's worth that a failure-tier bonus may ever contribute.
# Kept small so tier credit is a nudge, never a substitute for passing checks — and combine()
# still caps the WHOLE dense term below the all-pass anchor on top of this.
_TIER_BONUS_CEIL = 0.5


def failure_tier_bonus(ftype: Optional[str], ceil: float = _TIER_BONUS_CEIL) -> float:
    """Graded credit in [0, ceil] reflecting how far a FAILING attempt got, from its EXECUTED
    failure category. parse/compile -> 0.0 (got nowhere); a failed test assertion -> the max
    (ran, only behavior was wrong). Unknown/None -> 0.0 (make no assumption).

    This is monotonic in FAILURE_TIER: assertion/test-failure credit > compile-failure credit.
    Purely a function of the executed `classify_failure` label — no model involved."""
    if not ftype:
        return 0.0
    tier = FAILURE_TIER.get(ftype)
    if tier is None:
        return 0.0
    if _TIER_MAX <= 0:
        return 0.0
    return ceil * (tier / _TIER_MAX)


# --- Difficulty weights: harder checks (lower empirical pass-rate) weigh more --------------------


def difficulty_weights(group_pass_rates: dict, alpha: float = 2.0,
                       normalize: bool = True) -> dict:
    """Map each check command -> a difficulty weight from its empirical pass-rate `rho` in [0, 1].

    `group_pass_rates` is {command: rho} where rho is the fraction of the sampled GRPO group's
    completions in which that check actually PASSED (measured from the real per-check pass/fail
    vectors). A harder check (lower rho) is more informative, so passing it is worth more:

        w = exp(-alpha * rho)

    rho=1 (everyone passes) -> smallest weight; rho=0 (nobody passes) -> largest weight (=1.0).
    Larger alpha sharpens the emphasis on hard checks. When `normalize`, weights are L1-normalized
    so they sum to 1 (a convex combination — makes dense_partial_credit a clean weighted fraction).
    Returns {} for empty input."""
    weights: dict = {}
    for cmd, rho in group_pass_rates.items():
        r = 0.0 if rho is None else float(rho)
        if r < 0.0:
            r = 0.0
        elif r > 1.0:
            r = 1.0
        weights[cmd] = math.exp(-alpha * r)

    if normalize:
        total = math.fsum(weights.values())
        if total > 0.0:
            weights = {cmd: w / total for cmd, w in weights.items()}
    return weights


# --- Dense partial credit: weighted fraction of PASSED checks (executed) -------------------------


def dense_partial_credit(per_check: Iterable, weights: Optional[dict] = None) -> float:
    """Weighted fraction of checks that PASSED, purely from the executed per-check vector.

    `per_check` is the shared contract: an iterable of (command:str, passed:bool) pairs for every
    non-setup check that ran (visible AND hidden), exactly as RewardResult.per_check carries it.

    Returns sum(weights of passed checks) / sum(weights of all checks), in [0, 1]. With `weights`
    None every check weighs 1 (uniform -> plain pass fraction). A check missing from `weights`
    defaults to weight 1.0 so an unseen command still counts. Returns 0.0 when nothing ran.

    Invariant: the result is 1.0 IFF every check passed, and 0.0 when none pass. It rises
    monotonically as more checks pass."""
    total_w = 0.0
    passed_w = 0.0
    for cmd, passed in per_check:
        w = 1.0 if weights is None else float(weights.get(cmd, 1.0))
        if w < 0.0:
            w = 0.0
        total_w += w
        if passed:
            passed_w += w
    if total_w <= 0.0:
        return 0.0
    return passed_w / total_w


# --- Anchoring: fold the dense term in BELOW the binary all-pass bonus ---------------------------


def combine(base_reward: float, dense_term: float, all_pass: bool,
            all_pass_bonus: float, dense_cap: float) -> float:
    """Fold a dense partial-credit term into the base reward WITHOUT ever letting it rival the
    binary all-pass anchor (VeRPO).

    Anchor invariant (the whole point of Upgrade P):
      * If `all_pass` is True the patch already earned the full `all_pass_bonus`; we add NO dense
        credit (a fully-correct patch needs no partial credit, and adding it could only muddy the
        ordering). Returns `base_reward` unchanged.
      * If `all_pass` is False the dense contribution is clamped to the range [0, dense_cap], and
        `dense_cap` is required to be STRICTLY LESS THAN `all_pass_bonus`. So the most a partially
        passing patch can gain here (dense_cap) is strictly below what an all-pass patch gets
        (all_pass_bonus). A partial pass can therefore NEVER score as high as an end-to-end pass on
        the margin this term controls.

    `dense_term` is expected in [0, 1] (e.g. dense_partial_credit, optionally plus a small
    failure_tier_bonus). It is clamped defensively. `dense_cap` is clamped below `all_pass_bonus`
    if a caller passes something too large, so the invariant holds regardless of caller input."""
    if all_pass:
        return base_reward

    # Enforce the anchor: the dense contribution can never reach the all-pass bonus.
    safe_cap = dense_cap
    if not (safe_cap < all_pass_bonus):
        # Pull strictly below the anchor even if the caller mis-specified the cap.
        safe_cap = all_pass_bonus * 0.9 if all_pass_bonus > 0 else 0.0
    if safe_cap < 0.0:
        safe_cap = 0.0

    d = dense_term
    if d < 0.0:
        d = 0.0
    elif d > 1.0:
        d = 1.0

    return base_reward + safe_cap * d
