"""Difficulty-normalized GRPO advantage (Batch-9 Upgrade 4) — weight rare hard-task wins fairly.

**reward = reality.** Every input here is a REAL measurement: the group's empirical pass-rate is the
fraction of the sampled GRPO group whose patches ACTUALLY PASSED end-to-end under the real verifier
(the `RewardResult.passed` verdicts). No model scores, gates, or decides anything — this module only
RESCALES the magnitude of an already-computed, execution-derived reward vector.

The problem it fixes
--------------------
GRPO's advantage is the group-mean-centered reward: ``A_i = r_i - mean(r_group)``. A near-SATURATED
easy group (almost everyone passes) and a HARD group (a rare success) produce very different spreads.
Without normalization the easy groups — where the spread is large but the signal is cheap — dominate
the gradient, and the rare, valuable hard-task successes are washed out. We scale each group's
mean-centered spread by a DIFFICULTY factor read off the measured group pass-rate, so a rare success
on a hard task carries appropriate weight relative to a routine pass on an easy one.

This REUSES the ``reward_dense`` difficulty intuition (``difficulty_weights = exp(-alpha*rho)``:
lower empirical pass-rate ``rho`` == harder == weighs more). Here the same idea scales the GROUP's
advantage magnitude instead of a per-check credit.

Anchoring (why this is safe)
----------------------------
Order-PRESERVING within a group. ``difficulty_normalized`` scales a MEAN-CENTERED spread by a
NON-NEGATIVE, bounded factor and then re-adds the same mean::

    a_i = mean + (r_i - mean) * factor           factor >= 0

Multiplying every centred residual ``(r_i - mean)`` by one shared non-negative scalar cannot reorder
them (it preserves sign and relative magnitude), so the RANKING inside the group is untouched — the
best patch stays best, a fully-correct patch is never pushed below an incorrect one. Only the
MAGNITUDE the group contributes to the gradient changes. The factor is CLAMPED to ``[floor, ceil]``
with ``floor >= 0`` so it can never blow up or invert an ordering (a negative factor would flip the
group, which we forbid). This is a portable CPU approximation of a GPU-native difficulty-scaled
advantage; the true per-token version belongs on the trl>=0.14 GPU box.

Because it only rescales the WITHIN-GROUP spread and preserves order, it composes cleanly with the
other OFF-by-default reward-vector transforms (compact_filter's mask, dapo's soft-overlong penalty):
whatever ranking those leave, this preserves.

PURE stdlib (only ``math``). Loads + tests with zero ML deps (no torch/numpy at import). Consumed by
forgeloop/training/train_grpo.py (gated behind cfg.difficulty_advantage, OFF by default) so with the
flag off the reward vector is byte-identical to today.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence

# --- Difficulty factor bounds ---------------------------------------------------------------------
#
# A HARDER group (lower empirical all-pass rate rho) earns a LARGER multiplier so its rare success is
# not washed out by the easy groups. We anchor the multiplier at 1.0 for a fully-saturated group
# (rho == 1: nothing hard here, leave the spread as-is) and let it grow toward the ceiling as rho
# falls to 0 (an all-fail-but-one group, where a single success is the most valuable signal in the
# batch). The bounds keep it a bounded RESCALE, never a runaway:
#
#   * _FACTOR_FLOOR >= 0 is mandatory — a negative factor would flip the sign of every centred
#     residual and INVERT the within-group ranking, exactly what the anchor forbids. A floor at (or
#     just below) the rho==1 baseline of 1.0 also means the transform never SHRINKS a group's spread
#     below its original magnitude, so it can only ever UP-weight the harder groups.
#   * _FACTOR_CEIL caps how much a single very-hard group can dominate, so one lucky rare success
#     cannot swamp the whole batch's gradient.
_FACTOR_FLOOR: float = 1.0
_FACTOR_CEIL: float = 4.0


def difficulty_factor(group_pass_rate: Optional[float],
                      alpha: float = 1.0,
                      floor: float = _FACTOR_FLOOR,
                      ceil: float = _FACTOR_CEIL) -> float:
    """A bounded multiplier that is LARGER for HARDER groups (lower empirical pass-rate).

    ``group_pass_rate`` (``rho``) is the fraction of the sampled GRPO group whose patches actually
    PASSED end-to-end (measured from the real ``RewardResult.passed`` verdicts), in ``[0, 1]``. Reusing
    the ``reward_dense`` difficulty intuition (``exp(-alpha*rho)``), the factor is::

        factor = exp(alpha * (1 - rho))

    so a fully-SATURATED group (``rho == 1``: everyone passes, nothing hard) gets ``exp(0) == 1.0``
    (a no-op scale), and a maximally-HARD group (``rho == 0``: a lone success) gets ``exp(alpha)`` —
    the largest boost — before clamping. Larger ``alpha`` sharpens the emphasis on hard groups.

    The result is clamped to ``[floor, ceil]`` so it can NEVER blow up and — with ``floor >= 0`` —
    never go negative (a negative factor would invert the group's ranking). ``floor`` is itself
    forced ``>= 0`` defensively. ``None`` / empty pass-rate is treated as fully saturated (a safe
    no-op factor at the ``rho == 1`` baseline, clamped into range). Pure function; no side effects."""
    # Defensive: a floor below 0 could let a caller invert an ordering — forbid it.
    lo = floor if floor >= 0.0 else 0.0
    hi = ceil
    if hi < lo:
        # Degenerate bounds (ceil below floor): collapse to a single stable value, never crash.
        hi = lo

    # None/unknown pass-rate -> treat as saturated (rho = 1): the neutral baseline factor of 1.0.
    rho = 1.0 if group_pass_rate is None else float(group_pass_rate)
    if rho < 0.0:
        rho = 0.0
    elif rho > 1.0:
        rho = 1.0

    factor = math.exp(alpha * (1.0 - rho))

    # Clamp into [lo, hi]: bounded rescale, non-negative, no inversion, no runaway.
    if factor < lo:
        return lo
    if factor > hi:
        return hi
    return factor


def difficulty_normalized(rewards: Sequence[float],
                          group_pass_rate: Optional[float],
                          alpha: float = 1.0,
                          floor: float = _FACTOR_FLOOR,
                          ceil: float = _FACTOR_CEIL) -> List[float]:
    """Scale a group's MEAN-CENTERED rewards by ``difficulty_factor`` and re-add the mean.

    For the group's reward vector ``rewards`` and its measured all-pass rate ``group_pass_rate``::

        mean   = sum(rewards) / len(rewards)
        factor = difficulty_factor(group_pass_rate, alpha, floor, ceil)   # >= 0, bounded
        out_i  = mean + (rewards_i - mean) * factor

    This mirrors GRPO's mean-centered advantage ``A_i = r_i - mean`` (which this trainer computes
    downstream): scaling the centred residual ``(r_i - mean)`` by the shared non-negative ``factor``
    up-weights a HARD group's spread (so its rare success pulls a bigger gradient) while a saturated
    group is left ~unchanged.

    ORDER-PRESERVING within the group: because ``factor >= 0`` is one shared scalar, it cannot change
    the sign or relative magnitude of any pair of residuals — ``argsort(out) == argsort(rewards)``.
    The RANKING is identical; only the MAGNITUDE the group contributes changes. (A fully-correct
    patch, being the group max, stays the max — this can never reorder a correct patch below an
    incorrect one. That end-to-end anchor is owned by the reward itself; this transform merely
    preserves whatever ordering it was handed.)

    Returns a NEW list (never mutates ``rewards``). Safe no-ops that leave the vector byte-identical:
    an EMPTY vector -> ``[]``; a SINGLETON -> unchanged (its residual is 0); a group whose rewards are
    all equal -> unchanged (every residual is 0, so scaling is a no-op) — including a fully-saturated
    group. No division by zero (guarded on ``len``). ``float`` output throughout."""
    vals = [float(r) for r in rewards]
    n = len(vals)
    if n == 0:
        return []
    if n == 1:
        # Singleton: residual is 0, scaling changes nothing. Return a copy unchanged.
        return vals

    factor = difficulty_factor(group_pass_rate, alpha=alpha, floor=floor, ceil=ceil)
    mean = math.fsum(vals) / n
    # out_i = mean + (r_i - mean) * factor. When factor == 1.0 (saturated group) this is exactly r_i.
    return [mean + (v - mean) * factor for v in vals]
