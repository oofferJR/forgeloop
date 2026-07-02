"""OFFLINE unit tests for execution-derived dense partial credit + failure tiers (Batch-2 P).

PURE stdlib target: forgeloop/training/reward_dense.py imports only `math`, so these tests run with
ZERO ML deps (no torch/numpy). We test the math DIRECTLY over synthetic per-check vectors and
empirical pass-rates — the exact shapes RewardResult.per_check (the shared contract) and
train_grpo's group_pass_rates carry at runtime.

What we prove (all grounded in what "executed"):
  * difficulty_weights: a HARDER check (lower empirical pass-rate rho) gets a HIGHER weight.
  * dense_partial_credit: rises monotonically with more passed checks; is 1.0 IFF all pass, 0.0
    when none pass; respects difficulty weights.
  * combine(): the dense contribution is ALWAYS STRICTLY below the all_pass bonus — even for an
    all-but-one-passing patch at maximum weights (the VeRPO anchor invariant).
  * failure tiers are ordered: assertion/test-failure credit > compile/parse-failure credit (EGCA).
  * import boundary: importing reward_dense does NOT drag in torch.

Runnable as `python tests/test_reward_dense.py` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.training import reward_dense  # noqa: E402
from forgeloop.training.reward_dense import (  # noqa: E402
    FAILURE_TIER,
    combine,
    dense_partial_credit,
    difficulty_weights,
    failure_tier_bonus,
)


def test_import_is_pure_stdlib_no_torch():
    """reward_dense must be importable with zero ML deps — importing it must not drag in torch.

    Checked in a FRESH interpreter so the result is independent of whatever another test in the
    same pytest process may have already imported (e.g. test_hf_local pulls in torch). A clean
    subprocess is the honest test of the purity contract: it imports ONLY reward_dense and asserts
    torch/numpy never landed in that process's sys.modules."""
    import subprocess

    probe = (
        "import sys; "
        "from forgeloop.training import reward_dense; "
        "assert 'torch' not in sys.modules, 'reward_dense import pulled in torch (must be pure stdlib)'; "
        "assert 'numpy' not in sys.modules, 'reward_dense import pulled in numpy (must be pure stdlib)'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "reward_dense import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def test_harder_check_gets_higher_weight():
    """Lower empirical pass-rate (rho) == harder == more informative == larger weight."""
    # cmd_hard: only 10% of the group passed it; cmd_easy: 90% passed it.
    rates = {"cmd_hard": 0.1, "cmd_easy": 0.9, "cmd_mid": 0.5}
    w = difficulty_weights(rates, alpha=2.0)

    assert w["cmd_hard"] > w["cmd_mid"] > w["cmd_easy"], w
    # L1-normalized by default -> weights sum to 1 (a convex combination).
    assert abs(sum(w.values()) - 1.0) < 1e-9, sum(w.values())

    # rho=0 (nobody passed) yields the largest possible raw weight (exp(0)=1) before normalization.
    raw = difficulty_weights({"impossible": 0.0, "trivial": 1.0}, alpha=2.0, normalize=False)
    assert abs(raw["impossible"] - 1.0) < 1e-12, raw
    assert raw["impossible"] > raw["trivial"], raw

    # larger alpha sharpens the emphasis on the hard check (bigger hard/easy ratio).
    lo = difficulty_weights(rates, alpha=1.0, normalize=False)
    hi = difficulty_weights(rates, alpha=4.0, normalize=False)
    assert (hi["cmd_hard"] / hi["cmd_easy"]) > (lo["cmd_hard"] / lo["cmd_easy"]), (lo, hi)

    assert difficulty_weights({}) == {}
    print("PASS test_harder_check_gets_higher_weight")


def test_dense_partial_credit_rises_and_is_one_only_when_all_pass():
    """Uniform (no weights): plain pass fraction, monotonic, 1.0 iff all pass, 0.0 iff none."""
    none_pass = [("a", False), ("b", False), ("c", False)]
    one_pass = [("a", True), ("b", False), ("c", False)]
    two_pass = [("a", True), ("b", True), ("c", False)]
    all_pass = [("a", True), ("b", True), ("c", True)]

    d0 = dense_partial_credit(none_pass)
    d1 = dense_partial_credit(one_pass)
    d2 = dense_partial_credit(two_pass)
    d3 = dense_partial_credit(all_pass)

    assert d0 == 0.0, d0
    assert d3 == 1.0, d3
    assert d0 < d1 < d2 < d3, (d0, d1, d2, d3)
    # 3-check uniform: exactly 1/3, 2/3.
    assert abs(d1 - 1 / 3) < 1e-12 and abs(d2 - 2 / 3) < 1e-12, (d1, d2)

    # nothing executed -> 0.0 (no division by zero).
    assert dense_partial_credit([]) == 0.0
    print("PASS test_dense_partial_credit_rises_and_is_one_only_when_all_pass")


def test_dense_partial_credit_respects_difficulty_weights():
    """Passing the HARD check is worth more than passing the EASY one under difficulty weights."""
    weights = difficulty_weights({"hard": 0.1, "easy": 0.9}, alpha=2.0)

    passed_hard = [("hard", True), ("easy", False)]
    passed_easy = [("hard", False), ("easy", True)]

    d_hard = dense_partial_credit(passed_hard, weights)
    d_easy = dense_partial_credit(passed_easy, weights)
    assert d_hard > d_easy, (d_hard, d_easy)
    # each still strictly between 0 and 1 (only one of two checks passed).
    assert 0.0 < d_easy < d_hard < 1.0, (d_easy, d_hard)

    # a check missing from the weight map defaults to weight 1.0 (still counted).
    d_unseen = dense_partial_credit([("hard", True), ("brand_new", True)], weights)
    assert d_unseen == 1.0, d_unseen  # both passed -> full credit regardless of weights
    print("PASS test_dense_partial_credit_respects_difficulty_weights")


def test_dense_contribution_is_strictly_below_all_pass_bonus():
    """The VeRPO anchor: a partially-passing patch can NEVER gain as much as an all-pass patch.

    Worst case for the invariant: all-but-one check passes AT MAXIMUM difficulty weights, plus a
    full failure-tier bonus. The dense contribution must still be strictly below all_pass_bonus."""
    all_pass_bonus = 10.0
    # dense_cap strictly below the anchor (mirrors RewardWeights.dense_cap = 0.9*per_check-ish).
    dense_cap = 0.9 * 2.0  # 1.8, well below 10.0

    # Ten checks, nine pass, one fails — and give the passed checks the biggest weights so the
    # weighted pass fraction is as close to 1.0 as possible.
    per_check = [(f"c{i}", i < 9) for i in range(10)]  # c0..c8 pass, c9 fails
    # Make the ONLY failing check the "easiest" (highest rho -> lowest weight) so its miss costs
    # the least, pushing the dense fraction to its maximum.
    rates = {f"c{i}": (0.99 if i == 9 else 0.01) for i in range(10)}
    weights = difficulty_weights(rates, alpha=2.0)
    dense = dense_partial_credit(per_check, weights)
    assert dense < 1.0, dense  # not all passed -> strictly below 1

    base = 100.0  # arbitrary base reward
    combined = combine(base, dense, all_pass=False,
                       all_pass_bonus=all_pass_bonus, dense_cap=dense_cap)
    contribution = combined - base
    assert 0.0 <= contribution <= dense_cap, contribution
    assert contribution < all_pass_bonus, (contribution, all_pass_bonus)

    # Even a degenerate caller passing dense_term=1.0 and an OVERSIZED cap can't breach the anchor.
    breached = combine(base, 1.0, all_pass=False,
                       all_pass_bonus=all_pass_bonus, dense_cap=999.0)
    assert (breached - base) < all_pass_bonus, breached - base

    # And an all-pass patch's reward is left byte-for-byte unchanged (no dense added on top).
    unchanged = combine(base, 1.0, all_pass=True,
                        all_pass_bonus=all_pass_bonus, dense_cap=dense_cap)
    assert unchanged == base, unchanged
    print("PASS test_dense_contribution_is_strictly_below_all_pass_bonus")


def test_all_pass_patch_always_beats_any_partial_pass():
    """End-to-end ordering: the anchor guarantees all-pass > any partial-pass on this margin.

    Model a fully-correct patch (base + all_pass_bonus, no dense) vs the strongest possible
    partial-pass (base + max dense). The all-pass patch must win."""
    all_pass_bonus = 10.0
    dense_cap = 1.8
    base = 50.0

    all_pass_reward = combine(base + all_pass_bonus, 0.0, all_pass=True,
                              all_pass_bonus=all_pass_bonus, dense_cap=dense_cap)
    best_partial = combine(base, 1.0, all_pass=False,
                           all_pass_bonus=all_pass_bonus, dense_cap=dense_cap)
    assert all_pass_reward > best_partial, (all_pass_reward, best_partial)
    print("PASS test_all_pass_patch_always_beats_any_partial_pass")


def test_failure_tiers_are_ordered_by_how_close_the_patch_got():
    """EGCA: assertion/test-failure credit > compile/parse-failure credit, from executed category."""
    assertion = failure_tier_bonus("test_failure")
    compile_err = failure_tier_bonus("rust_compile_error")
    parse_err = failure_tier_bonus("parse")
    constraint = failure_tier_bonus("type_error")
    ran = failure_tier_bonus("runtime_panic")

    # a failed test assertion got the FURTHEST -> the most credit.
    assert assertion > constraint > compile_err, (assertion, constraint, compile_err)
    assert compile_err == 0.0 and parse_err == 0.0, (compile_err, parse_err)
    # ran-but-crashed sits above a constraint violation but below a clean test failure.
    assert constraint < ran < assertion, (constraint, ran, assertion)

    # unknown / None make no assumption -> 0.0 (never invents credit for an unclassified failure).
    assert failure_tier_bonus("unknown") == 0.0
    assert failure_tier_bonus(None) == 0.0
    assert failure_tier_bonus("none") == 0.0  # "none" isn't a failure tier

    # every tier bonus stays a small nudge, strictly below a single check's worth (<1.0).
    assert 0.0 <= assertion < 1.0, assertion

    # the mapping is monotonic in its ordinal ranks: higher tier -> >= bonus.
    ordered = sorted(FAILURE_TIER.items(), key=lambda kv: kv[1])
    prev = -1.0
    for ftype, _rank in ordered:
        b = failure_tier_bonus(ftype)
        assert b >= prev - 1e-12, (ftype, b, prev)
        prev = b
    print("PASS test_failure_tiers_are_ordered_by_how_close_the_patch_got")


def main() -> int:
    test_import_is_pure_stdlib_no_torch()
    test_harder_check_gets_higher_weight()
    test_dense_partial_credit_rises_and_is_one_only_when_all_pass()
    test_dense_partial_credit_respects_difficulty_weights()
    test_dense_contribution_is_strictly_below_all_pass_bonus()
    test_all_pass_patch_always_beats_any_partial_pass()
    test_failure_tiers_are_ordered_by_how_close_the_patch_got()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
