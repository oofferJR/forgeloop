"""Group-level gradient-CANCELLATION audit for partial-credit rewards (arXiv:2605.02944; Batch-11).

**reward = reality** is untouched: this module never scores, gates, or reshapes anything — it is a
report-only monitor over a group's already-executed per-check vectors and final rewards.

The negative result it operationalizes. arXiv:2605.02944 (May 2026) shows that in critic-free RL
(GRPO/RLOO) raw pass-rate partial-credit rewards do NOT reliably beat plain binary rewards, despite
fixing sparsity. The mechanism: two partial-pass completions in the SAME group can embody
CONFLICTING partial solutions — A passes check x and fails y, B passes y and fails x. Pass-count
reward pays them equally, so after mean-centering they carry equal advantage, and the policy
gradient pushes toward BOTH with equal force: conflicting directions that (partially) cancel
instead of compounding toward full correctness.

Where ForgeLoop stands (the Batch-11 audit conclusion, recorded here so the code carries it):

  * The DEFAULT reward (per_check * n_pass + all_pass anchor) IS a pass-count reward among failing
    patches, so within-group crossed pairs are possible. The all_pass anchor (10.0 >> shaping caps)
    preserves the dominant gradient toward FULL correctness — an all-pass patch always outranks
    every partial patch — which is exactly the binary-anchor property 2605.02944 finds robust. The
    exposure is confined to the RELATIVE credit among failing group members.
  * The shaped terms (dense / testdiff) reduce ties by weighting checks unequally (two crossed
    patches rarely earn identical shaped credit), and VeRPO density calibration (verpo.py)
    concentrates the margin on frontier checks — the calibrated scheme 2605.02944's authors point
    to. None of this ELIMINATES conflict pressure; it makes exact cancellation ties rare.

Hence a MONITOR, not a code change: :func:`cancellation_report` measures, per group, how much
crossed-pair conflict actually occurred and how much of it sits at (near-)equal reward — the
cancellation-suspect mass. train_grpo logs it when ``cfg.shaping_audit`` (OFF by default); a high
persistent ``cancel_suspect_fraction`` on a run is the empirical cue to prefer the binary-anchored
default or the calibrated dense mode over flat partial credit for that task mix.

PURE stdlib. Loads + tests with zero ML deps. O(G^2 * C) per group — G is the GRPO group size
(4-16), trivially cheap next to a single sandboxed verifier run.
"""
from __future__ import annotations

import math
from typing import Dict, Sequence

# Two rewards within this tolerance are treated as EQUAL for the cancellation test: after
# mean-centering, equal rewards mean equal advantage — the exact-cancellation case. Kept tiny so
# only true ties (flat pass-count rewards) count; shaped rewards that differ meaningfully don't.
REWARD_TIE_TOL = 1e-9


def is_crossed_pair(per_check_a: Sequence, per_check_b: Sequence) -> bool:
    """True when two completions' executed per-check vectors embody CONFLICTING partial solutions:
    some check passes in A but fails in B, AND some other check passes in B but fails in A.

    `per_check_*` is the shared (command, passed) contract (RewardResult.per_check). Checks are
    matched BY NAME; a check present in only one vector is ignored (nothing to conflict on — the
    verifier ran different suites, which is not this monitor's business). Order-insensitive.
    A vector strictly dominating the other (all shared passes one-sided) is NOT crossed: those two
    pull in a consistent direction."""
    a = {name: bool(p) for name, p in per_check_a}
    a_over_b = False
    b_over_a = False
    for name, p in per_check_b:
        pa = a.get(name)
        if pa is None:
            continue
        pb = bool(p)
        if pa and not pb:
            a_over_b = True
        elif pb and not pa:
            b_over_a = True
        if a_over_b and b_over_a:
            return True
    return False


def cancellation_report(per_checks: Sequence[Sequence], rewards: Sequence[float],
                        tie_tol: float = REWARD_TIE_TOL) -> Dict:
    """Per-group cancellation audit over executed per-check vectors + final rewards.

    ``per_checks[i]`` is completion i's (command, passed) vector; ``rewards[i]`` its final scalar
    reward — parallel sequences (ValueError on length mismatch: a misaligned group must not be
    silently zipped short, same contract as icepop_mask).

    Counted over all unordered pairs:

      * ``n_pairs``            — total pairs examined,
      * ``n_crossed``          — pairs with conflicting partial solutions (is_crossed_pair),
      * ``n_cancel_suspect``   — crossed pairs whose rewards are ~EQUAL (|r_i - r_j| <= tie_tol):
                                 equal reward -> equal mean-centered advantage -> the two gradient
                                 directions push with equal force in conflict. This is the
                                 arXiv:2605.02944 cancellation signature, made countable.
      * ``crossed_fraction`` / ``cancel_suspect_fraction`` — the above over n_pairs (0.0 when the
                                 group has < 2 members).

    A crossed pair at DIFFERENT rewards is conflict the reward already arbitrates (the higher-paid
    direction wins on margin) — reported in n_crossed but not suspect. Report-only; never mutates;
    never raises on data (non-finite rewards simply never tie)."""
    if len(per_checks) != len(rewards):
        raise ValueError(
            f"cancellation_report: len(per_checks)={len(per_checks)} != len(rewards)={len(rewards)}")
    n = len(rewards)
    n_pairs = 0
    n_crossed = 0
    n_suspect = 0
    for i in range(n):
        for j in range(i + 1, n):
            n_pairs += 1
            if not is_crossed_pair(per_checks[i], per_checks[j]):
                continue
            n_crossed += 1
            ri, rj = float(rewards[i]), float(rewards[j])
            if math.isfinite(ri) and math.isfinite(rj) and abs(ri - rj) <= tie_tol:
                n_suspect += 1
    return {
        "n_members": n,
        "n_pairs": n_pairs,
        "n_crossed": n_crossed,
        "n_cancel_suspect": n_suspect,
        "crossed_fraction": (n_crossed / n_pairs) if n_pairs else 0.0,
        "cancel_suspect_fraction": (n_suspect / n_pairs) if n_pairs else 0.0,
    }
