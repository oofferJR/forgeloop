"""OFFLINE unit tests for the correctness-gated EFFICIENCY reward (Batch-6 Upgrade 1).

PURE stdlib target: forgeloop/training/reward_efficiency.py imports only `statistics`/`math`, so
these tests run with ZERO ML deps (no torch/numpy). We test the math DIRECTLY over synthetic
per-candidate durations — the exact shape train_grpo's group aggregation carries at runtime (a list
of total real check-seconds across the ALL-PASS members of a GRPO group).

What we prove (all grounded in real measured `duration_s`):
  * efficiency_bonus is group-RELATIVE and rank-based: a FASTER all-pass patch scores strictly higher
    than a SLOWER one; fastest -> near cap, median -> ~cap/2, slowest -> ~0; monotonic in duration.
  * a single slow OUTLIER does not dominate (rank-based robustness).
  * a single all-pass member (or empty group) yields 0.0 (no relative signal).
  * combine_efficiency is CORRECTNESS-GATED: a non-all-pass patch gets its base reward unchanged
    (zero efficiency), and an all-pass patch's efficiency contribution is ALWAYS strictly below the
    minimal_diff bonus — even at maximum bonus and even with a degenerate oversized cap (the anchor
    invariant, mirroring test_reward_dense's all-pass-anchor test).
  * end-to-end ordering: a fully-correct minimal-diff patch always beats the fastest all-pass patch
    on the margin efficiency controls (efficiency never rivals minimal-diff, let alone all-pass).
  * import boundary: importing reward_efficiency does NOT drag in torch.

Runnable as `python tests/test_reward_efficiency.py` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.training import reward_efficiency  # noqa: E402
from forgeloop.training.reward_efficiency import (  # noqa: E402
    combine_efficiency,
    efficiency_bonus,
    total_check_seconds,
)


def test_import_is_pure_stdlib_no_torch():
    """reward_efficiency must be importable with zero ML deps — importing it must not drag in torch.

    Checked in a FRESH interpreter so the result is independent of whatever another test in the same
    pytest process may have already imported (e.g. test_hf_local pulls in torch). A clean subprocess
    is the honest test of the purity contract: it imports ONLY reward_efficiency and asserts
    torch/numpy never landed in that process's sys.modules."""
    import subprocess

    probe = (
        "import sys; "
        "from forgeloop.training import reward_efficiency; "
        "assert 'torch' not in sys.modules, 'reward_efficiency import pulled in torch (must be pure stdlib)'; "
        "assert 'numpy' not in sys.modules, 'reward_efficiency import pulled in numpy (must be pure stdlib)'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "reward_efficiency import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def test_faster_all_pass_scores_higher_and_is_monotonic():
    """Group-relative: within the all-pass group, less time -> more bonus (strictly), monotonically."""
    cap = 1.5
    group = [1.0, 2.0, 3.0, 4.0, 5.0]  # five all-pass candidates' total check seconds

    fastest = efficiency_bonus(1.0, group, cap)
    mid = efficiency_bonus(3.0, group, cap)
    slowest = efficiency_bonus(5.0, group, cap)

    # fastest earns the most, slowest the least, and it is monotone across the group.
    bonuses = [efficiency_bonus(d, group, cap) for d in group]
    assert bonuses == sorted(bonuses, reverse=True), bonuses  # non-increasing as duration rises
    assert fastest > mid > slowest, (fastest, mid, slowest)

    # every bonus stays within [0, cap].
    for b in bonuses:
        assert 0.0 <= b <= cap, b

    # fastest is near the cap, the median is around cap/2, the slowest near 0 (rank endpoints).
    assert fastest > 0.75 * cap, fastest
    assert abs(mid - cap / 2) < 1e-9, mid          # exact median rank on an odd, symmetric group
    assert slowest < 0.25 * cap, slowest
    print("PASS test_faster_all_pass_scores_higher_and_is_monotonic")


def test_single_slow_outlier_does_not_dominate():
    """Rank-based robustness: one huge outlier shifts the fast patch's bonus by at most one rank slot.

    The mapping must NOT rescale to the outlier (a min/mean-ratio map would crush every other bonus
    toward 0 when one candidate is 1000x slower). We compare the fastest patch's bonus in a tight
    group vs the same group with a wild outlier appended: it should barely move."""
    cap = 1.5
    tight = [1.0, 1.1, 1.2, 1.3]
    with_outlier = tight + [10_000.0]  # one absurdly slow all-pass candidate

    fast_tight = efficiency_bonus(1.0, tight, cap)
    fast_outlier = efficiency_bonus(1.0, with_outlier, cap)

    # The fastest patch is still (essentially) the fastest; its bonus stays high in both, and the
    # change is bounded by ~one rank slot's worth (cap / N), nowhere near a collapse to 0.
    assert fast_tight > 0.7 * cap and fast_outlier > 0.7 * cap, (fast_tight, fast_outlier)
    assert abs(fast_tight - fast_outlier) <= cap / len(tight) + 1e-9, (fast_tight, fast_outlier)

    # And the outlier itself lands at the bottom (rank ~0), not off-scale.
    assert efficiency_bonus(10_000.0, with_outlier, cap) < 0.25 * cap
    print("PASS test_single_slow_outlier_does_not_dominate")


def test_single_or_empty_group_gives_zero():
    """A single all-pass member or an empty group carries no relative signal -> 0.0."""
    assert efficiency_bonus(1.0, [1.0], 1.5) == 0.0          # single member (even itself)
    assert efficiency_bonus(1.0, [], 1.5) == 0.0             # empty group
    assert efficiency_bonus(2.0, [2.0], 1.5) == 0.0
    # a group that reduces to <2 usable members after dropping junk also yields 0.
    assert efficiency_bonus(1.0, [float("nan"), -1.0, None], 1.5) == 0.0  # type: ignore[list-item]
    # cap<=0 disables the term entirely.
    assert efficiency_bonus(1.0, [1.0, 2.0, 3.0], 0.0) == 0.0
    print("PASS test_single_or_empty_group_gives_zero")


def test_failing_patch_gets_zero_efficiency_correctness_gate():
    """The correctness gate: a non-all-pass patch's reward is returned UNCHANGED (zero efficiency)."""
    minimal_diff = 2.0
    cap = 1.5
    base = 7.5

    # Even with the maximum possible bonus, a failing patch gains nothing.
    got = combine_efficiency(base, cap, all_pass=False,
                             minimal_diff_bonus=minimal_diff, cap=cap)
    assert got == base, got

    # And an all-pass patch with a real bonus DOES gain (sanity: the gate is the only thing off).
    got_pass = combine_efficiency(base, cap, all_pass=True,
                                  minimal_diff_bonus=minimal_diff, cap=cap)
    assert got_pass > base, got_pass
    print("PASS test_failing_patch_gets_zero_efficiency_correctness_gate")


def test_efficiency_contribution_is_strictly_below_minimal_diff():
    """The anchor: an all-pass patch's efficiency contribution is ALWAYS strictly below minimal_diff.

    Worst case: maximum bonus (fastest in the group) AND a degenerate oversized cap. The added
    contribution must still be < minimal_diff_bonus (mirrors test_reward_dense's anchor invariant)."""
    minimal_diff = 2.0
    base = 100.0

    # The strongest legitimate bonus is the cap itself (fastest patch). It must sit below the anchor.
    cap = 1.5
    strongest = combine_efficiency(base, cap, all_pass=True,
                                   minimal_diff_bonus=minimal_diff, cap=cap)
    contribution = strongest - base
    assert 0.0 <= contribution <= cap, contribution
    assert contribution < minimal_diff, (contribution, minimal_diff)

    # A degenerate caller passing bonus AND cap far too large still cannot breach the anchor.
    breached = combine_efficiency(base, 999.0, all_pass=True,
                                  minimal_diff_bonus=minimal_diff, cap=999.0)
    assert (breached - base) < minimal_diff, breached - base

    # A non-positive minimal_diff anchor disables the term (nothing to sit below).
    disabled = combine_efficiency(base, 1.0, all_pass=True, minimal_diff_bonus=0.0, cap=1.5)
    assert disabled == base, disabled
    print("PASS test_efficiency_contribution_is_strictly_below_minimal_diff")


def test_minimal_diff_patch_always_beats_fastest_all_pass_on_this_margin():
    """End-to-end ordering: efficiency is only a tie-breaker; it never overturns the real anchors.

    A patch that earned the minimal-diff bonus (already all-pass, tight diff) must out-rank the
    FASTEST all-pass patch that did NOT earn minimal-diff, on the margin efficiency controls."""
    minimal_diff = 2.0
    cap = 1.5
    base = 50.0  # shared all-pass base (all_pass bonus already folded in equally)

    # Patch A: all-pass + minimal-diff bonus, but SLOWEST in the group (efficiency ~0).
    a_base = base + minimal_diff
    reward_a = combine_efficiency(a_base, 0.0, all_pass=True,
                                  minimal_diff_bonus=minimal_diff, cap=cap)
    # Patch B: all-pass, NO minimal-diff bonus, but the fastest -> maximum efficiency (cap).
    reward_b = combine_efficiency(base, cap, all_pass=True,
                                  minimal_diff_bonus=minimal_diff, cap=cap)

    assert reward_a > reward_b, (reward_a, reward_b)  # correctness anchor wins over pure speed
    print("PASS test_minimal_diff_patch_always_beats_fastest_all_pass_on_this_margin")


def test_total_check_seconds_sums_measured_pairs():
    """total_check_seconds sums (command, duration_s) pairs, ignoring junk; empty/None -> 0.0."""
    pairs = [("pytest -q", 1.5), ("mypy", 0.5), ("ruff", 0.0)]
    assert abs(total_check_seconds(pairs) - 2.0) < 1e-12, total_check_seconds(pairs)

    # non-finite / negative / malformed entries are skipped, not fatal.
    junk = [("a", float("nan")), ("b", -3.0), ("c", None), ("d",), ("e", 2.25)]
    assert abs(total_check_seconds(junk) - 2.25) < 1e-12, total_check_seconds(junk)  # type: ignore[list-item]

    assert total_check_seconds([]) == 0.0
    assert total_check_seconds(None) == 0.0
    print("PASS test_total_check_seconds_sums_measured_pairs")


def main() -> int:
    test_import_is_pure_stdlib_no_torch()
    test_faster_all_pass_scores_higher_and_is_monotonic()
    test_single_slow_outlier_does_not_dominate()
    test_single_or_empty_group_gives_zero()
    test_failing_patch_gets_zero_efficiency_correctness_gate()
    test_efficiency_contribution_is_strictly_below_minimal_diff()
    test_minimal_diff_patch_always_beats_fastest_all_pass_on_this_margin()
    test_total_check_seconds_sums_measured_pairs()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
