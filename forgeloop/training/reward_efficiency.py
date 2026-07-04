"""Correctness-gated EFFICIENCY reward from measured `duration_s` (Batch-6 Upgrade 1, arxiv 2508.20124).

**reward = reality.** The only quantity here is the REAL measured per-check wall-clock time
(`CheckResult.duration_s`, the value `command_runner` records with `time.monotonic()`). No model
scores, gates, or decides anything. A patch earns a *tiny* speed bonus ONLY when it ALL-PASSES; a
failing patch earns exactly zero efficiency (the correctness gate). Efficiency can therefore never
trade against correctness.

Two grounded, deliberately conservative design choices:

  * GROUP-RELATIVE, RANK-BASED — not absolute seconds. Wall-clock is NOISY (the Batch-4 determinism
    detector exists precisely because timing/order flakiness is real), so an ABSOLUTE seconds->bonus
    map would reward noise. Instead the bonus is a RANK/percentile of this patch's total check time
    WITHIN the all-pass members of its GRPO group: fastest all-pass -> near `cap`, median -> ~`cap/2`,
    slowest -> ~0. A single slow outlier shifts a rank by at most one position, so it cannot dominate
    (unlike a mean/min-ratio map). With <2 all-pass members there is no relative signal at all -> 0.0.

  * ANCHORED strictly BELOW the minimal-diff bonus (mirrors reward_dense.combine). `combine_efficiency`
    clamps the whole efficiency contribution into `[0, cap]` with `cap` forced strictly below
    `minimal_diff_bonus`, so the most a fast all-pass patch can gain (cap) is still less than the
    minimal-diff anchor — and both are already dwarfed by the all-pass bonus. Speed is a tie-breaker
    among already-correct patches, nothing more.

PURE stdlib (only `statistics`/`math` from the standard library). Imports with ZERO ML deps
(purity-tested). Used by forgeloop/training/reward.py (gated behind RewardWeights.efficiency, OFF by
default) and forgeloop/training/train_grpo.py (a second group aggregation alongside the dense one).
"""
from __future__ import annotations

from typing import Iterable, Optional, Sequence

# Default ceiling for the efficiency contribution. Kept strictly below RewardWeights.minimal_diff
# (2.0) so speed can never rival the minimal-diff anchor — combine_efficiency re-enforces this even
# if a caller passes a larger cap.
_EFF_CAP_DEFAULT = 1.5


def _rank_fraction(value: float, group: Sequence[float]) -> float:
    """Map `value` to a rank fraction in [0, 1] within `group`, where SMALLER (faster) -> LARGER.

    This is a midrank/percentile position robust to noise and outliers (an extreme value shifts a
    rank by at most one slot, never rescales the whole axis the way a min/mean ratio would):

        frac = (#members strictly slower than value + 0.5 * #members tied with value) / N

    So the unique fastest member scores near 1.0, the unique slowest near 0.0, and the median ~0.5.
    Ties share the midpoint (deterministic, order-independent). N is len(group); assumes N >= 1.
    A value not itself in `group` is still ranked by comparison (used defensively)."""
    n = len(group)
    if n <= 0:
        return 0.0
    slower = 0  # group members that took MORE time than `value` (value is faster than them)
    tied = 0
    for g in group:
        if g > value:
            slower += 1
        elif g == value:
            tied += 1
    return (slower + 0.5 * tied) / n


def efficiency_bonus(patch_durations: float,
                     group_durations: Iterable[float],
                     cap: float = _EFF_CAP_DEFAULT) -> float:
    """Group-RELATIVE speed bonus in [0, cap] for an ALL-PASS patch, from REAL measured seconds.

    Args:
      patch_durations: this patch's TOTAL real check wall-clock (sum of the non-setup checks'
        `duration_s`). Seconds.
      group_durations: the totals (same units) for the ALL-PASS members of this GRPO group. This
        patch's own total is expected to be one of them, but the mapping does not require it.
      cap: the maximum bonus (the ceiling). Clamped to >= 0.

    Returns a bonus in [0, cap] that is monotonically NON-INCREASING in `patch_durations`: the
    fastest all-pass patch in the group approaches `cap`, the median ~`cap/2`, the slowest ~0.

    Robustness / no-signal contract:
      * The map is RANK-based (see _rank_fraction), so a lone slow outlier cannot dominate the scale.
      * A group with FEWER THAN TWO members (a single all-pass patch, or an empty group) carries NO
        relative information, so the bonus is 0.0 — we never invent a speed signal from one sample.
      * Non-finite or non-positive durations are treated as "no measurement" and contribute 0.0 for
        that comparison; if the group has no usable positive measurement the bonus is 0.0.

    Deterministic and pure — a function only of the measured seconds. No model involved."""
    c = float(cap)
    if c < 0.0:
        c = 0.0
    if c == 0.0:
        return 0.0

    # Keep only finite, non-negative measurements — timing noise or a missing value must not crash
    # or skew the rank. A duration of exactly 0.0 is a legitimate (very fast) measurement and is kept.
    group = [float(g) for g in group_durations
             if g is not None and _is_finite(g) and float(g) >= 0.0]
    if len(group) < 2:
        # Single all-pass member or empty group -> no relative signal (per the contract).
        return 0.0

    if patch_durations is None or not _is_finite(patch_durations) or float(patch_durations) < 0.0:
        # This patch has no usable measurement -> no efficiency claim.
        return 0.0

    frac = _rank_fraction(float(patch_durations), group)  # in [0, 1]; faster -> larger
    bonus = c * frac
    # Numeric guard: keep strictly within [0, cap] regardless of float rounding.
    if bonus < 0.0:
        return 0.0
    if bonus > c:
        return c
    return bonus


def combine_efficiency(base_reward: float, bonus: float, all_pass: bool,
                       minimal_diff_bonus: float, cap: float = _EFF_CAP_DEFAULT) -> float:
    """Fold an efficiency `bonus` into `base_reward` WITHOUT letting it rival the minimal-diff anchor.

    Mirrors reward_dense.combine's anchoring discipline, one level tighter (efficiency is anchored
    below MINIMAL-DIFF, which is itself far below the all-pass bonus):

      * Correctness gate: if `all_pass` is False the patch gets its base reward UNCHANGED (a failing
        patch earns exactly zero efficiency — speed is meaningless on a wrong patch).
      * If `all_pass` is True the efficiency contribution is clamped to `[0, cap]`, and `cap` is
        forced STRICTLY LESS THAN `minimal_diff_bonus`. So the most a fast patch can gain here (cap)
        is strictly below the minimal-diff bonus — and both are dwarfed by the all-pass bonus. Two
        all-pass patches that differ only in speed are ranked by speed; but a faster patch can never
        overtake the reward margin controlled by minimal-diff (let alone all-pass) correctness.

    `bonus` is expected in [0, cap] (as returned by efficiency_bonus) but is clamped defensively.
    `cap` is pulled strictly below `minimal_diff_bonus` if a caller passes something too large, so the
    anchor invariant holds regardless of caller input. `minimal_diff_bonus <= 0` disables the term
    (nothing to anchor below -> add nothing)."""
    if not all_pass:
        return base_reward

    if minimal_diff_bonus <= 0.0:
        # No positive minimal-diff anchor to sit below -> add no efficiency (stay conservative).
        return base_reward

    # Enforce the anchor: the efficiency contribution can never reach the minimal-diff bonus.
    safe_cap = float(cap)
    if not (safe_cap < minimal_diff_bonus):
        # Pull strictly below the anchor even if the caller mis-specified the cap.
        safe_cap = minimal_diff_bonus * 0.9
    if safe_cap < 0.0:
        safe_cap = 0.0

    b = float(bonus)
    if b < 0.0:
        b = 0.0
    elif b > safe_cap:
        b = safe_cap

    return base_reward + b


def _is_finite(x) -> bool:
    """True iff x is a finite real number (not NaN/inf). Pure stdlib."""
    import math

    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def total_check_seconds(check_durations: Optional[Iterable]) -> float:
    """Sum the measured seconds from an iterable of (command, duration_s) pairs (the shape
    RewardResult.check_durations carries). Non-finite / negative entries count as 0.0. Empty or
    None -> 0.0. Convenience for train_grpo's group aggregation; pure stdlib."""
    if not check_durations:
        return 0.0
    total = 0.0
    for item in check_durations:
        try:
            _cmd, dur = item
        except (TypeError, ValueError):
            continue
        if dur is None or not _is_finite(dur):
            continue
        d = float(dur)
        if d > 0.0:
            total += d
    return total
