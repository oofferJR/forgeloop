"""Test-difficulty-TIERED dense reward from EMPIRICAL per-check pass-rates (MiMo, arXiv:2505.07608).

**reward = reality.** MiMo's insight: within one task, not all tests are equal — a check that
almost every attempt passes carries far less signal than one that almost every attempt fails.
MiMo therefore tiers a task's tests by difficulty and pays more for passing the hard tier. The
crucial grounding requirement (baked in here per the 2026-07 vet): difficulty is NEVER estimated
from a single trajectory and NEVER by a model — it is the per-(task, check) pass-rate REDUCED
OVER MANY LOGGED ATTEMPTS, i.e. real executed pass/fail vectors (the exact `RewardResult.per_check`
shape reward.py already records). No model scores anything in this module.

Scheme (the SOFT variant, deliberately — MiMo's STRICT variant gates a tier's credit on clearing
every easier tier, which starves gradient early; SOFT instead splits each tier's credit equally
among that tier's checks and simply sums the shares of the checks that PASSED):

  * `build_tiers(attempt_records, ...)`: reduce logged attempts into per-task empirical pass-rates,
    bucket each check into `n_tiers` equal-width hardness bins (hardness = 1 - pass_rate), give
    each non-empty tier a credit budget proportional to its hardness rank, split that budget
    equally among the tier's checks, and L1-normalize so the MAXIMUM possible sum over all of a
    task's checks is exactly 1.0. Cold start: a task with fewer than `min_attempts` logged attempts
    yields {} (the caller falls back to today's flat per-check credit — never a guess). Checks
    flagged FLAKY by the Batch-4 detector are excluded via `exclude_checks` (a flaky check's
    pass-rate is noise, not difficulty).

  * `testdiff_credit(per_check, tiers, cap)`: sum of the tier weights of the checks that actually
    PASSED in THIS attempt's executed per_check vector, scaled by `cap` and clamped to [0, cap].

  * `combine_testdiff(...)`: folds the credit in ANCHORED — mirrors reward_dense.combine exactly:
    an all-pass patch is returned unchanged (it already earned the all_pass bonus; tiered credit
    could only muddy the ordering), and a not-all-pass patch's contribution is clamped STRICTLY
    below the all_pass anchor regardless of caller input, so a partial pass can NEVER rival an
    end-to-end pass on the margin this term controls.

Operational contract (documented, enforced by the caller): tiers are recomputed on a SCHEDULE
(e.g. once per epoch / every K steps) from the accumulated attempt log — NOT per-step. Per-step
recomputation would let a single trajectory move its own difficulty estimate, which is exactly
the failure mode the many-attempts reduce exists to prevent.

OFF by default: gated behind `RewardWeights.testdiff = False` (integrator wiring); when off,
reward.py behavior is byte-identical. The total contribution is bounded by `testdiff_cap`
(default mirrors dense_cap = 1.8 << all_pass 10.0).

Batch-11 AUDIT (arXiv:2605.02944 — raw pass-rate partial credit does NOT reliably beat binary
rewards in critic-free RL; the mechanism is group-level gradient CANCELLATION: two partial-pass
completions with CROSSED pass patterns earning equal reward pull conflicting gradient directions
with equal force). Where this module stands against that finding: (1) the all_pass anchor is
preserved — combine_testdiff keeps every partial contribution strictly below it, so the dominant
gradient toward FULL correctness survives (the binary-anchor property the paper finds robust);
(2) tiered UNEQUAL weights mean crossed patterns rarely tie exactly, unlike flat pass-count credit
— but two same-tier crossed checks DO still tie, so the exposure is reduced, not eliminated;
(3) the measurable signature is countable per group via cancel_audit.cancellation_report (gated
behind cfg.shaping_audit) — a persistently high cancel_suspect_fraction on a run using this term
is the empirical cue to fall back to the binary-anchored default or the VeRPO-calibrated dense
mode (verpo.py), whose density calibration is the correction 2605.02944's failure mode calls for.

PURE stdlib (only `math`). Loads + tests with zero ML deps (no torch/numpy at import).
"""
from __future__ import annotations

import math
from typing import Iterable, Optional

# Default cap for the whole tiered contribution — mirrors RewardWeights.dense_cap (1.8), i.e.
# 0.9 * per_check, STRICTLY below all_pass=10.0. The integrator exposes this as
# RewardWeights.testdiff_cap; combine_testdiff re-clamps below the anchor regardless.
TESTDIFF_CAP_DEFAULT = 1.8

# Default number of logged attempts a task must accrue before tiers are trusted. Below this,
# build_tiers yields {} for the task and the caller keeps today's flat per-check credit.
MIN_ATTEMPTS_DEFAULT = 8


def _clamp01(x: float) -> float:
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x


def build_tiers(attempt_records: Iterable[dict], n_tiers: int = 3,
                min_attempts: int = MIN_ATTEMPTS_DEFAULT,
                exclude_checks: Optional[set] = None) -> dict:
    """Reduce logged attempts into per-task {check_name: tier_weight} maps (the SOFT scheme).

    `attempt_records` is an iterable of rows {"task_id": str, "per_check": [(name, passed), ...]}
    — one row per scored attempt, carrying the executed per-check vector exactly as
    RewardResult.per_check records it. This is a REDUCE over many logged attempts (per the vet):
    difficulty is the empirical per-(task, check) pass-rate across ALL of that task's rows, never
    read off a single trajectory.

    Returns {task_id: {check_name: weight}}. For each task:

      * COLD START: fewer than `min_attempts` rows -> that task maps to {} (caller falls back to
        flat per-check credit; we never tier on thin evidence).
      * Checks in `exclude_checks` (the Batch-4 flaky detector's output, wired by the caller) are
        dropped entirely — a flaky check's pass-rate measures noise, not difficulty.
      * Each surviving check's hardness = 1 - pass_rate is bucketed into `n_tiers` equal-width
        bins (bin index min(n_tiers-1, floor(hardness * n_tiers)); higher bin = harder).
      * Each NON-EMPTY tier t gets a credit budget proportional to (t + 1) — harder tier, larger
        budget — and that budget is split EQUALLY among the tier's checks (the SOFT split).
      * Budgets are normalized so the MAX possible sum over all the task's checks (i.e. every
        check passing) is exactly 1.0.

    Every weight is > 0 (even the easiest tier earns something — SOFT, not STRICT) and the harder
    a check's tier, the larger its per-check weight when tier sizes are equal. Returns {} for
    empty input."""
    if n_tiers < 1:
        n_tiers = 1
    excl = exclude_checks or set()

    # ---- reduce: per-task, per-check (passes, attempts) across ALL logged rows ----
    per_task_counts: dict = {}   # task_id -> {check: [passes, attempts]}
    per_task_rows: dict = {}     # task_id -> number of logged attempt rows
    for row in attempt_records:
        task_id = row.get("task_id")
        if task_id is None:
            continue
        per_task_rows[task_id] = per_task_rows.get(task_id, 0) + 1
        counts = per_task_counts.setdefault(task_id, {})
        for name, passed in row.get("per_check", ()):
            if name in excl:
                continue
            c = counts.setdefault(name, [0, 0])
            c[1] += 1
            if passed:
                c[0] += 1

    out: dict = {}
    for task_id, counts in per_task_counts.items():
        if per_task_rows.get(task_id, 0) < min_attempts or not counts:
            out[task_id] = {}  # cold start / nothing measurable -> flat fallback upstream
            continue

        # ---- bucket by empirical hardness into equal-width tiers ----
        tier_members: dict = {}  # tier index -> [check, ...]
        for name, (passes, attempts) in counts.items():
            if attempts <= 0:
                continue
            hardness = 1.0 - _clamp01(passes / attempts)
            t = int(hardness * n_tiers)
            if t >= n_tiers:
                t = n_tiers - 1
            tier_members.setdefault(t, []).append(name)

        if not tier_members:
            out[task_id] = {}
            continue

        # ---- SOFT budgets: non-empty tier t gets budget ~ (t+1); normalize so max sum == 1.0 ----
        budget_total = math.fsum(t + 1 for t in tier_members)
        weights: dict = {}
        for t, members in tier_members.items():
            share = (t + 1) / budget_total / len(members)
            for name in members:
                weights[name] = share
        out[task_id] = weights

    return out


def testdiff_credit(per_check: Iterable, tiers: dict, cap: float = TESTDIFF_CAP_DEFAULT) -> float:
    """Tiered credit for THIS attempt: sum of the tier weights of the checks that actually PASSED
    (from the executed `per_check` vector, the shared (command, passed) contract), scaled by `cap`
    and clamped to [0, cap].

    `tiers` is one task's {check_name: weight} map from build_tiers (whose weights sum to <= 1.0
    at maximum). A check absent from `tiers` (new check, excluded flaky, or the {} cold-start map)
    contributes NOTHING here — the flat per-check credit upstream already pays it. In particular
    testdiff_credit(anything, {}, cap) == 0.0, so cold start is a true no-op.

    Result is 1.0*cap IFF every tiered check passed, 0.0 when none did, and rises monotonically
    as more (and harder) checks pass."""
    if cap < 0.0:
        cap = 0.0
    if not tiers:
        return 0.0
    raw = 0.0
    for name, passed in per_check:
        if passed:
            w = tiers.get(name)
            if w is not None and w > 0.0:
                raw += w
    credit = _clamp01(raw) * cap
    if credit < 0.0:
        credit = 0.0
    elif credit > cap:
        credit = cap
    return credit


def combine_testdiff(base_total: float, credit: float, all_pass_anchor: float,
                     all_pass: bool = False) -> float:
    """Fold the tiered credit into the base total WITHOUT ever letting a not-all-pass patch's
    contribution reach the all-pass anchor — the same invariant as reward_dense.combine.

      * `all_pass` True: return `base_total` unchanged. A fully-correct patch already earned the
        full anchor bonus; adding tiered credit could only muddy the ordering.
      * otherwise: the contribution is clamped to [0, safe_cap] where safe_cap is STRICTLY below
        `all_pass_anchor` — enforced here defensively even if the caller passed an oversized
        credit (e.g. a mis-configured testdiff_cap >= all_pass). So the most a partially passing
        patch can gain on this margin is strictly less than what an all-pass patch gets.

    `credit` is expected already capped by testdiff_credit (<= testdiff_cap, default 1.8 << 10.0);
    the strict re-clamp below the anchor makes the inequality hold regardless of caller input."""
    if all_pass:
        return base_total

    c = credit
    if c < 0.0:
        c = 0.0

    # Enforce the anchor: contribution strictly below all_pass_anchor no matter what was passed.
    safe_cap = all_pass_anchor * 0.9 if all_pass_anchor > 0 else 0.0
    if c > safe_cap:
        c = safe_cap

    return base_total + c
