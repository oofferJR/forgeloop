"""OFFLINE unit tests for the test-difficulty-tiered dense reward (MiMo, arXiv:2505.07608).

PURE stdlib target: forgeloop/training/reward_testdiff.py imports only `math`, so these tests run
with ZERO ML deps (no torch/numpy). We test the reduce/tier/credit math DIRECTLY over synthetic
attempt histories -- rows of {task_id, per_check: [(name, passed), ...]}, the exact shape
RewardResult.per_check carries at runtime.

What we prove (all grounded in what executed, across MANY logged attempts):
  * build_tiers: difficulty is a REDUCE over the whole history (never one trajectory); a check
    that empirically fails more often lands in a harder tier and earns a LARGER weight; a task's
    weights are normalized so the max possible sum is exactly 1.0 (SOFT scheme).
  * flaky exclusion: checks in exclude_checks get NO weight (noise is not difficulty).
  * cold start: below min_attempts a task maps to {} and testdiff_credit(_, {}, cap) == 0.0.
  * testdiff_credit: monotone in passed checks, clamped to [0, cap], max == cap iff all pass.
  * combine_testdiff: the contribution of a NOT-all-pass patch is ALWAYS STRICTLY below the
    all_pass anchor -- even with an adversarially oversized credit (the anchor invariant,
    mirroring reward_dense.combine).
  * import boundary: importing reward_testdiff does NOT drag in torch/numpy.

Runnable as `python tests/test_reward_testdiff.py` (exits non-zero on failure) and
pytest-discoverable.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.training.reward_testdiff import (  # noqa: E402
    TESTDIFF_CAP_DEFAULT,
    build_tiers,
    combine_testdiff,
)
# Aliased: the real name starts with "test", which pytest would otherwise collect as a test item.
from forgeloop.training.reward_testdiff import testdiff_credit as tiered_credit  # noqa: E402


def _history(task_id: str, n_rows: int, pass_map: dict) -> list:
    """Synthetic attempt log: `pass_map` is {check: n_passes out of n_rows}. Row i marks check c
    passed iff i < pass_map[c] -- a deterministic history with exact empirical pass-rates."""
    rows = []
    for i in range(n_rows):
        per_check = [(name, i < n_pass) for name, n_pass in pass_map.items()]
        rows.append({"task_id": task_id, "per_check": per_check})
    return rows


def test_import_is_pure_stdlib_no_torch():
    """reward_testdiff must be importable with zero ML deps -- checked in a FRESH interpreter so
    the result is independent of what other tests in this pytest process already imported."""
    import subprocess

    probe = (
        "import sys; "
        "from forgeloop.training import reward_testdiff; "
        "assert 'torch' not in sys.modules, 'reward_testdiff import pulled in torch (must be pure stdlib)'; "
        "assert 'numpy' not in sys.modules, 'reward_testdiff import pulled in numpy (must be pure stdlib)'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "reward_testdiff import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def test_tiering_harder_check_gets_larger_weight():
    """A check the history says is HARD (low empirical pass-rate) must out-weigh an EASY one."""
    # 10 logged attempts: 'hard' passed once (rate 0.1), 'mid' 5x (0.5), 'easy' 9x (0.9).
    rows = _history("t1", 10, {"hard": 1, "mid": 5, "easy": 9})
    tiers = build_tiers(rows, n_tiers=3, min_attempts=8)["t1"]

    assert set(tiers) == {"hard", "mid", "easy"}, tiers
    assert tiers["hard"] > tiers["mid"] > tiers["easy"], tiers
    assert all(w > 0.0 for w in tiers.values()), tiers  # SOFT: every tier earns something
    # Normalization: max possible sum (all checks pass) is exactly 1.0.
    assert abs(sum(tiers.values()) - 1.0) < 1e-12, sum(tiers.values())
    print("PASS test_tiering_harder_check_gets_larger_weight")


def test_difficulty_is_a_reduce_over_many_attempts_not_one_trajectory():
    """The tier map must reflect the WHOLE history: adding rows where a check keeps failing must
    move it into a harder tier (i.e., raise its weight relative to a stably-easy check)."""
    early = _history("t1", 8, {"a": 7, "b": 7})  # both look easy after 8 rows
    t_early = build_tiers(early, n_tiers=3, min_attempts=8)["t1"]
    assert abs(t_early["a"] - t_early["b"]) < 1e-12, t_early  # same evidence -> same weight

    # 12 more rows in which 'b' ALWAYS fails while 'a' keeps passing.
    late = early + _history("t1", 12, {"a": 12, "b": 0})
    t_late = build_tiers(late, n_tiers=3, min_attempts=8)["t1"]
    assert t_late["b"] > t_late["a"], t_late  # the accumulated evidence re-tiered 'b' as harder
    print("PASS test_difficulty_is_a_reduce_over_many_attempts_not_one_trajectory")


def test_flaky_checks_are_excluded():
    """Checks flagged flaky (Batch-4 detector output, passed as exclude_checks) get NO weight --
    and the remaining checks still normalize to a max sum of 1.0."""
    rows = _history("t1", 10, {"hard": 1, "easy": 9, "flaky_one": 5})
    tiers = build_tiers(rows, n_tiers=3, min_attempts=8,
                        exclude_checks={"flaky_one"})["t1"]
    assert "flaky_one" not in tiers, tiers
    assert set(tiers) == {"hard", "easy"}, tiers
    assert abs(sum(tiers.values()) - 1.0) < 1e-12, sum(tiers.values())
    # And a passing flaky check earns nothing at credit time either.
    credit_with_flaky = tiered_credit([("flaky_one", True)], tiers, cap=1.8)
    assert credit_with_flaky == 0.0, credit_with_flaky
    print("PASS test_flaky_checks_are_excluded")


def test_cold_start_below_min_attempts():
    """Below min_attempts the task maps to {} and testdiff_credit over {} is 0.0 -- a true no-op
    (the flat per-check fallback happens upstream in reward.py)."""
    rows = _history("cold", 7, {"a": 3, "b": 6})  # 7 < min_attempts=8
    built = build_tiers(rows, n_tiers=3, min_attempts=8)
    assert built["cold"] == {}, built
    assert tiered_credit([("a", True), ("b", True)], {}, cap=1.8) == 0.0

    # Exactly at the threshold, tiers ARE built.
    rows8 = _history("warm", 8, {"a": 3, "b": 6})
    assert build_tiers(rows8, n_tiers=3, min_attempts=8)["warm"] != {}

    # Empty history -> empty map (no tasks at all).
    assert build_tiers([]) == {}
    print("PASS test_cold_start_below_min_attempts")


def test_credit_is_monotone_and_cap_clamped():
    """testdiff_credit rises with more passed checks, hits cap iff all tiered checks pass, and is
    clamped to [0, cap] even against an adversarial weight map."""
    rows = _history("t1", 10, {"hard": 1, "mid": 5, "easy": 9})
    tiers = build_tiers(rows, n_tiers=3, min_attempts=8)["t1"]
    cap = TESTDIFF_CAP_DEFAULT

    none_p = [("hard", False), ("mid", False), ("easy", False)]
    easy_p = [("hard", False), ("mid", False), ("easy", True)]
    hard_p = [("hard", True), ("mid", False), ("easy", False)]
    two_p = [("hard", True), ("mid", True), ("easy", False)]
    all_p = [("hard", True), ("mid", True), ("easy", True)]

    c0 = tiered_credit(none_p, tiers, cap)
    c_easy = tiered_credit(easy_p, tiers, cap)
    c_hard = tiered_credit(hard_p, tiers, cap)
    c2 = tiered_credit(two_p, tiers, cap)
    c3 = tiered_credit(all_p, tiers, cap)

    assert c0 == 0.0, c0
    assert 0.0 < c_easy < c_hard, (c_easy, c_hard)  # passing the HARD check pays more
    assert c_hard < c2 < c3, (c_hard, c2, c3)       # monotone in passed checks
    assert abs(c3 - cap) < 1e-12, (c3, cap)         # all tiered checks pass -> exactly cap

    # Adversarial: weights summing way past 1.0 still clamp to cap; negative cap clamps to 0.
    evil = {"a": 50.0, "b": 50.0}
    assert tiered_credit([("a", True), ("b", True)], evil, cap) == cap
    assert tiered_credit([("a", True)], evil, cap=-3.0) == 0.0
    print("PASS test_credit_is_monotone_and_cap_clamped")


def test_anchor_inequality_partial_pass_never_reaches_all_pass():
    """The anchor invariant (mirrors reward_dense.combine): the WORST-CASE not-all-pass total is
    STRICTLY below what an all-pass patch gets on this margin -- even with an adversarially
    oversized credit -- and an all-pass patch's total is byte-for-byte unchanged."""
    all_pass_anchor = 10.0  # RewardWeights.all_pass
    base = 50.0

    # Best legitimate partial pass: full tiered credit at the default cap (1.8 << 10.0).
    best_partial = combine_testdiff(base, TESTDIFF_CAP_DEFAULT, all_pass_anchor, all_pass=False)
    all_pass_total = combine_testdiff(base + all_pass_anchor, TESTDIFF_CAP_DEFAULT,
                                      all_pass_anchor, all_pass=True)
    assert all_pass_total == base + all_pass_anchor, all_pass_total  # unchanged for all-pass
    assert best_partial < all_pass_total, (best_partial, all_pass_total)
    assert (best_partial - base) < all_pass_anchor, best_partial - base

    # Adversarial: a mis-configured caller hands credit >= the anchor. Still strictly below.
    breached = combine_testdiff(base, 999.0, all_pass_anchor, all_pass=False)
    assert (breached - base) < all_pass_anchor, breached - base
    # Negative credit never subtracts.
    assert combine_testdiff(base, -5.0, all_pass_anchor, all_pass=False) == base
    # Degenerate anchor (0) -> no contribution at all.
    assert combine_testdiff(base, 1.0, 0.0, all_pass=False) == base
    print("PASS test_anchor_inequality_partial_pass_never_reaches_all_pass")


def main() -> int:
    test_import_is_pure_stdlib_no_torch()
    test_tiering_harder_check_gets_larger_weight()
    test_difficulty_is_a_reduce_over_many_attempts_not_one_trajectory()
    test_flaky_checks_are_excluded()
    test_cold_start_below_min_attempts()
    test_credit_is_monotone_and_cap_clamped()
    test_anchor_inequality_partial_pass_never_reaches_all_pass()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
