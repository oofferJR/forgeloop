"""OFFLINE unit tests for executed STEP/STAGE credit (Batch-9 Upgrade 2).

PURE stdlib target: forgeloop/training/reward_step.py imports only `typing`, so these tests run with
ZERO ML deps (no torch / numpy). We test the math DIRECTLY over synthetic setup-stage outcome vectors
— the exact shape score_completion harvests at runtime from run_verifier's is_setup CheckResults
(`[(c.command, c.passed) for c in checks if c.is_setup]`).

What we prove (all grounded in what "executed"):
  * stage_credit: all setup stages green -> ~cap; some green -> in-between; none -> 0.0; rises
    monotonically as more stages pass; empty (no setup ran) -> 0.0; negative cap -> 0.0.
  * combine_stage: adds stage credit ONLY when NOT all-pass; an all-pass patch's reward is left
    byte-for-byte unchanged (no muddying).
  * ANCHOR invariant (mirrors reward_dense): the stage contribution is ALWAYS strictly below a single
    per-check bonus AND strictly below the all-pass bonus — even for an all-setup-green patch at
    maximum credit, and even when a degenerate caller passes an oversized cap.
  * end-to-end ordering: an all-pass patch (base + all_pass) always beats the strongest possible
    stage-only patch (base + max stage credit); and passing one more graded check always beats mere
    extra stage progress.
  * import boundary: importing reward_step does NOT drag in torch / numpy.

Runnable as `python tests/test_reward_step.py` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.training import reward_step  # noqa: E402
from forgeloop.training.reward_step import combine_stage, stage_credit  # noqa: E402


def test_import_is_pure_stdlib_no_torch():
    """reward_step must be importable with zero ML deps — importing it must not drag in torch.

    Checked in a FRESH interpreter so the result is independent of whatever another test in the same
    pytest process may have already imported (e.g. test_hf_local pulls in torch). A clean subprocess
    is the honest test of the purity contract: it imports ONLY reward_step and asserts torch/numpy
    never landed in that process's sys.modules."""
    import subprocess

    probe = (
        "import sys; "
        "from forgeloop.training import reward_step; "
        "assert 'torch' not in sys.modules, 'reward_step import pulled in torch (must be pure stdlib)'; "
        "assert 'numpy' not in sys.modules, 'reward_step import pulled in numpy (must be pure stdlib)'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "reward_step import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def test_stage_credit_all_some_none():
    """all setup green -> ~cap; some green -> in-between; none -> 0.0; monotonic; empty -> 0.0."""
    cap = 1.5
    none_green = [("deps", False), ("build", False), ("lint", False)]
    some_green = [("deps", True), ("build", True), ("lint", False)]
    all_green = [("deps", True), ("build", True), ("lint", True)]

    c_none = stage_credit(none_green, cap)
    c_some = stage_credit(some_green, cap)
    c_all = stage_credit(all_green, cap)

    assert c_none == 0.0, c_none
    assert c_all == cap, c_all                       # all green -> exactly cap (the maximum)
    assert c_none < c_some < c_all, (c_none, c_some, c_all)
    # 3-stage: exactly 2/3 of cap when two pass.
    assert abs(c_some - cap * (2 / 3)) < 1e-12, c_some

    # monotonic as more stages pass (1 -> 2 -> 3 of 3).
    one = stage_credit([("a", True), ("b", False), ("c", False)], cap)
    two = stage_credit([("a", True), ("b", True), ("c", False)], cap)
    assert one < two < c_all, (one, two, c_all)

    # no setup ran -> nothing to credit (no division by zero); negative cap -> 0.0.
    assert stage_credit([], cap) == 0.0
    assert stage_credit(all_green, -1.0) == 0.0
    assert stage_credit(all_green, 0.0) == 0.0
    print("PASS test_stage_credit_all_some_none")


def test_stage_credit_zero_for_all_pass_patch():
    """An all-pass patch gets NO stage credit (no muddying) — combine_stage returns base unchanged.

    Even at MAXIMUM stage credit and with an oversized cap, an all-pass patch's reward is byte-for-
    byte the base reward: a fully-correct patch already earned full credit, so we never add on top."""
    base = 42.0
    per_check = 2.0
    max_credit = stage_credit([("deps", True), ("build", True)], cap=1.5)  # = 1.5 (all green)
    unchanged = combine_stage(base, max_credit, all_pass=True,
                              per_check_bonus=per_check, cap=1.5)
    assert unchanged == base, unchanged
    # even a degenerate oversized cap can't add anything to an all-pass patch.
    unchanged2 = combine_stage(base, 999.0, all_pass=True,
                               per_check_bonus=per_check, cap=999.0)
    assert unchanged2 == base, unchanged2
    print("PASS test_stage_credit_zero_for_all_pass_patch")


def test_stage_contribution_is_strictly_below_one_per_check_and_all_pass():
    """The ANCHOR (mirrors reward_dense): stage credit < a single per-check's worth << all-pass.

    Worst case for the invariant: a not-all-pass patch with EVERY setup stage green (maximum stage
    credit). Its contribution must still be strictly below one per_check bonus (and hence far below
    the all-pass bonus), even when a degenerate caller passes an oversized cap."""
    per_check = 2.0
    all_pass_bonus = 10.0
    # stage_credit_cap chosen strictly below per_check (mirrors the integration default 0.9*per_check).
    cap = 0.9 * per_check  # 1.8 < 2.0

    all_green = [("deps", True), ("build", True), ("lint", True)]
    credit = stage_credit(all_green, cap)            # = cap (all green)
    assert credit == cap, credit

    base = 100.0
    combined = combine_stage(base, credit, all_pass=False,
                             per_check_bonus=per_check, cap=cap)
    contribution = combined - base
    assert 0.0 <= contribution < per_check, (contribution, per_check)     # < one graded check
    assert contribution < all_pass_bonus, (contribution, all_pass_bonus)  # << all-pass

    # Even a degenerate caller passing an OVERSIZED cap (>= per_check) can't breach the anchor:
    # combine_stage pulls the effective cap strictly below per_check regardless.
    breached = combine_stage(base, 999.0, all_pass=False,
                             per_check_bonus=per_check, cap=999.0)
    assert (breached - base) < per_check, breached - base
    assert (breached - base) < all_pass_bonus, breached - base
    print("PASS test_stage_contribution_is_strictly_below_one_per_check_and_all_pass")


def test_more_stages_green_gives_more_credit_but_still_bounded():
    """Among not-all-pass patches, more green setup stages -> more (still-bounded) credit."""
    per_check = 2.0
    cap = 0.9 * per_check
    base = 10.0

    def contrib(outcomes):
        return combine_stage(base, stage_credit(outcomes, cap), all_pass=False,
                             per_check_bonus=per_check, cap=cap) - base

    c0 = contrib([("deps", False), ("build", False)])
    c1 = contrib([("deps", True), ("build", False)])
    c2 = contrib([("deps", True), ("build", True)])
    assert c0 == 0.0, c0
    assert c0 < c1 < c2, (c0, c1, c2)
    assert c2 < per_check, (c2, per_check)  # even fully-green setup stays below one graded check
    print("PASS test_more_stages_green_gives_more_credit_but_still_bounded")


def test_all_pass_beats_any_stage_only_and_extra_check_beats_extra_stage():
    """End-to-end ordering the anchor guarantees.

    (a) A fully-correct patch (base + all_pass) always beats the strongest stage-only patch
        (base + max stage credit).
    (b) Passing ONE MORE graded check (worth per_check) always beats mere extra stage progress
        (worth < per_check), so stage credit can never reorder a more-correct patch below a
        less-correct one."""
    per_check = 2.0
    all_pass_bonus = 10.0
    cap = 0.9 * per_check
    base = 50.0

    # (a) all-pass (no stage credit added) vs best possible stage-only (all setup green, not all-pass).
    all_pass_reward = combine_stage(base + all_pass_bonus, 1.0, all_pass=True,
                                    per_check_bonus=per_check, cap=cap)
    best_stage_only = combine_stage(base, stage_credit(
        [("deps", True), ("build", True), ("lint", True)], cap),
        all_pass=False, per_check_bonus=per_check, cap=cap)
    assert all_pass_reward > best_stage_only, (all_pass_reward, best_stage_only)

    # (b) Two not-all-pass patches: A passed one MORE graded check (base already includes per_check
    # more) but ZERO setup credit; B passed fewer graded checks but has MAX stage credit. A must win.
    a_more_check = combine_stage(base + per_check, 0.0, all_pass=False,
                                 per_check_bonus=per_check, cap=cap)          # +1 graded check, no stage
    b_more_stage = combine_stage(base, stage_credit(
        [("deps", True), ("build", True), ("lint", True)], cap),
        all_pass=False, per_check_bonus=per_check, cap=cap)                   # max stage, one fewer check
    assert a_more_check > b_more_stage, (a_more_check, b_more_stage)
    print("PASS test_all_pass_beats_any_stage_only_and_extra_check_beats_extra_stage")


def test_reward_step_module_surface():
    """Sanity: the two public callables exist with the documented names."""
    assert callable(reward_step.stage_credit)
    assert callable(reward_step.combine_stage)
    print("PASS test_reward_step_module_surface")


def main() -> int:
    test_import_is_pure_stdlib_no_torch()
    test_stage_credit_all_some_none()
    test_stage_credit_zero_for_all_pass_patch()
    test_stage_contribution_is_strictly_below_one_per_check_and_all_pass()
    test_more_stages_green_gives_more_credit_but_still_bounded()
    test_all_pass_beats_any_stage_only_and_extra_check_beats_extra_stage()
    test_reward_step_module_surface()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
