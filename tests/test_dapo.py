"""OFFLINE unit tests for DAPO shaping (arxiv 2503.14476) — forgeloop/training/dapo.py.

PURE stdlib target: dapo imports only the standard library, so these tests run with ZERO ML deps (no
torch/numpy). We test the two DAPO pieces DIRECTLY over synthetic reward vectors + completion texts —
the exact shapes train_grpo builds at runtime (the FINAL reward vector + the completion strings):

  * soft_overlong_penalty: 0 below the overlong-cache window, ramps MONOTONICALLY to 1 at/over the
    budget, and a normal short completion is unpenalized; cache_len<=0 / max<=0 -> 0.0 (inert).
  * apply_soft_overlong: subtracts weight*penalty as a NEW list; weight 0 (or cache_len 0) is a no-op;
    a bounded penalty never turns a correct patch into a loser vs an incorrect one (anchoring).
  * is_degenerate_group: True for all-equal (all-pass / all-fail) groups, False for a mixed group;
    degenerate_fraction over a batch of groups.
  * dapo_grpo_kwargs collects only the SET dapo_* knobs (keyed by GRPOConfig names) and omits unset
    (None) ones -> {} when none set.
  * import boundary: importing dapo does NOT drag in torch.

Runnable as `python tests/test_dapo.py` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.training import dapo  # noqa: E402
from forgeloop.training.dapo import (  # noqa: E402
    apply_soft_overlong,
    dapo_grpo_kwargs,
    degenerate_fraction,
    is_degenerate_group,
    soft_overlong_penalty,
)


def test_import_is_pure_stdlib_no_torch():
    """dapo must be importable with zero ML deps — importing it must not drag in torch.

    Checked in a FRESH interpreter so the result is independent of whatever another test in the same
    pytest process may have already imported. A clean subprocess is the honest test of the purity
    contract: it imports ONLY dapo and asserts torch/numpy never landed in sys.modules."""
    import subprocess

    probe = (
        "import sys; "
        "from forgeloop.training import dapo; "
        "assert 'torch' not in sys.modules, 'dapo import pulled in torch (must be pure stdlib)'; "
        "assert 'numpy' not in sys.modules, 'dapo import pulled in numpy (must be pure stdlib)'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "dapo import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def test_soft_overlong_zero_below_window():
    """The penalty is 0 for any completion at/below the overlong-cache window start (max - cache)."""
    budget, cache = 100, 40  # window is chars 60..100 (char proxy factor 1.0)

    # Comfortably short: well under the window start (60 chars) -> 0.
    assert soft_overlong_penalty("x" * 10, budget, cache) == 0.0
    assert soft_overlong_penalty("x" * 59, budget, cache) == 0.0
    # Exactly AT the window start -> still 0 (penalty begins strictly past it).
    assert soft_overlong_penalty("x" * 60, budget, cache) == 0.0
    # Empty / None text -> 0.
    assert soft_overlong_penalty("", budget, cache) == 0.0
    assert soft_overlong_penalty(None, budget, cache) == 0.0  # type: ignore[arg-type]
    print("PASS test_soft_overlong_zero_below_window")


def test_soft_overlong_ramps_monotonically_to_one():
    """Inside the cache window the penalty ramps monotonically 0->1, saturating at 1 at/over budget."""
    budget, cache = 100, 40  # window start = 60; linear across the 40-char window

    # Midpoint of the window (80 chars) -> 0.5.
    assert abs(soft_overlong_penalty("x" * 80, budget, cache) - 0.5) < 1e-9
    # Quarter (70 chars) -> 0.25; three-quarter (90 chars) -> 0.75.
    assert abs(soft_overlong_penalty("x" * 70, budget, cache) - 0.25) < 1e-9
    assert abs(soft_overlong_penalty("x" * 90, budget, cache) - 0.75) < 1e-9

    # Strictly monotone non-decreasing across the whole length range.
    prev = -1.0
    for n in range(0, 160, 1):
        p = soft_overlong_penalty("x" * n, budget, cache)
        assert 0.0 <= p <= 1.0, (n, p)
        assert p >= prev - 1e-12, ("not monotonic", n, p, prev)
        prev = p

    # At the budget and beyond -> exactly 1.0 (saturates, never exceeds 1).
    assert soft_overlong_penalty("x" * 100, budget, cache) == 1.0
    assert soft_overlong_penalty("x" * 500, budget, cache) == 1.0
    print("PASS test_soft_overlong_ramps_monotonically_to_one")


def test_soft_overlong_inert_when_disabled():
    """cache_len<=0 or max<=0 -> 0.0 (no window to penalize over), even for a very long completion."""
    long_text = "x" * 10_000
    assert soft_overlong_penalty(long_text, max_completion_length=320, cache_len=0) == 0.0
    assert soft_overlong_penalty(long_text, max_completion_length=320, cache_len=-5) == 0.0
    assert soft_overlong_penalty(long_text, max_completion_length=0, cache_len=40) == 0.0
    assert soft_overlong_penalty(long_text, max_completion_length=None, cache_len=40) == 0.0
    assert soft_overlong_penalty(long_text, max_completion_length=-1, cache_len=40) == 0.0
    print("PASS test_soft_overlong_inert_when_disabled")


def test_apply_soft_overlong_subtracts_bounded_penalty():
    """apply_soft_overlong subtracts weight*penalty per completion, returning a NEW list."""
    budget, cache, weight = 100, 40, 2.0
    rewards = [10.0, 10.0, 10.0, 10.0]
    completions = [
        "x" * 10,   # short -> penalty 0     -> reward 10.0
        "x" * 80,   # mid window -> 0.5       -> reward 10 - 2*0.5 = 9.0
        "x" * 100,  # at budget -> 1.0        -> reward 10 - 2*1.0 = 8.0
        "x" * 500,  # over budget -> 1.0      -> reward 8.0
    ]
    out = apply_soft_overlong(rewards, completions, budget, cache, weight)
    assert out == [10.0, 9.0, 8.0, 8.0], out
    # NEW list; input untouched.
    assert rewards == [10.0, 10.0, 10.0, 10.0]
    assert out is not rewards
    print("PASS test_apply_soft_overlong_subtracts_bounded_penalty")


def test_apply_soft_overlong_weight_zero_is_noop():
    """weight<=0 (or cache_len<=0 / max<=0) -> rewards unchanged, returned as a fresh list."""
    rewards = [7.5, -3.0, 2.0]
    completions = ["x" * 500, "x" * 500, "x" * 500]  # all long, would be penalized if active

    for out in (
        apply_soft_overlong(rewards, completions, 100, 40, weight=0.0),
        apply_soft_overlong(rewards, completions, 100, 40, weight=-1.0),
        apply_soft_overlong(rewards, completions, 100, cache_len=0, weight=2.0),
        apply_soft_overlong(rewards, completions, max_completion_length=0, cache_len=40, weight=2.0),
    ):
        assert out == rewards, out
        assert out is not rewards  # fresh copy, not the same object

    # empty inputs -> empty output.
    assert apply_soft_overlong([], [], 100, 40, 1.0) == []
    print("PASS test_apply_soft_overlong_weight_zero_is_noop")


def test_apply_soft_overlong_never_flips_correct_below_incorrect():
    """Anchoring: a bounded penalty (weight below the correctness gap) can't make a correct patch lose.

    Model the reward as an all_pass bonus of 10 for the CORRECT patch vs 0 for an INCORRECT one, with
    the correct completion rambling (long) and the incorrect one short. With weight kept BELOW the gap,
    the correct patch stays strictly ahead even after the maximum (==weight) penalty."""
    budget, cache = 100, 40
    weight = 1.0                       # strictly below the 10.0 all_pass gap (integrator anchors this)
    rewards = [10.0, 0.0]              # [correct-but-long, incorrect-but-short]
    completions = ["x" * 500, "y" * 5]  # correct pays the full penalty; incorrect pays nothing
    out = apply_soft_overlong(rewards, completions, budget, cache, weight)
    assert out == [9.0, 0.0], out
    assert out[0] > out[1], ("penalty must not flip correct below incorrect", out)
    print("PASS test_apply_soft_overlong_never_flips_correct_below_incorrect")


def test_apply_soft_overlong_length_mismatch_raises():
    """A rewards/completions length mismatch raises (a wiring bug can't silently drop penalties)."""
    try:
        apply_soft_overlong([1.0, 2.0], ["x"], 100, 40, 1.0)
        raise AssertionError("expected ValueError for length mismatch")
    except ValueError:
        pass
    print("PASS test_apply_soft_overlong_length_mismatch_raises")


def test_is_degenerate_group():
    """True for all-equal (all-pass / all-fail) groups -> ~zero advantage; False for a mixed group."""
    # All-fail (identical) -> degenerate.
    assert is_degenerate_group([0.0, 0.0, 0.0, 0.0]) is True
    # All-pass (identical high reward) -> degenerate.
    assert is_degenerate_group([10.0, 10.0, 10.0]) is True
    # Within eps of each other -> still degenerate.
    assert is_degenerate_group([1.0, 1.0 + 1e-9, 1.0 - 1e-9]) is True
    # A genuinely MIXED group (some pass, some fail) -> not degenerate; there is advantage to learn.
    assert is_degenerate_group([10.0, 0.0, 10.0, 0.0]) is False
    assert is_degenerate_group([1.0, 1.5]) is False
    # Empty / singleton -> trivially degenerate (no spread).
    assert is_degenerate_group([]) is True
    assert is_degenerate_group([5.0]) is True
    # eps threshold: a spread just above eps is NOT degenerate; just below IS.
    assert is_degenerate_group([0.0, 2e-6], eps=1e-6) is False
    assert is_degenerate_group([0.0, 5e-7], eps=1e-6) is True
    print("PASS test_is_degenerate_group")


def test_degenerate_fraction():
    """Fraction of collapsed groups across a batch; 0.0 for an empty batch."""
    groups = [
        [0.0, 0.0, 0.0],     # degenerate (all-fail)
        [10.0, 0.0, 5.0],    # mixed -> not degenerate
        [7.0, 7.0, 7.0],     # degenerate (all-pass)
        [1.0, 2.0, 3.0],     # mixed -> not degenerate
    ]
    assert abs(degenerate_fraction(groups) - 0.5) < 1e-9  # 2 of 4 collapsed
    # All degenerate -> 1.0; none -> 0.0.
    assert degenerate_fraction([[1.0, 1.0], [2.0, 2.0]]) == 1.0
    assert degenerate_fraction([[1.0, 2.0], [3.0, 5.0]]) == 0.0
    # Empty batch -> 0.0 (nothing collapsed; no divide-by-zero).
    assert degenerate_fraction([]) == 0.0
    print("PASS test_degenerate_fraction")


def test_dynamic_sampling_report_branch_tolerates_empty_vector():
    """REGRESSION (Batch-6 finding): train_grpo._shape's dynamic-sampling report formats
    ``max(totals) - min(totals)`` INSIDE ``if dapo.is_degenerate_group(totals):``. Because
    is_degenerate_group([]) is True (empty == no spread), an EMPTY totals vector would enter the
    branch and crash on max([])/min([]). The trainer guards it with ``if totals and ...``; here we
    reproduce that exact branch condition and assert it (a) NEVER enters for an empty vector (so the
    span is never computed on []), and (b) STILL fires for a genuinely collapsed non-empty group."""
    # is_degenerate_group([]) is True by contract — this is precisely why the naive branch was a trap.
    assert is_degenerate_group([]) is True

    def _report_span(totals):
        """Mirror of train_grpo._shape's guarded log branch: only compute the span when the group is
        both NON-EMPTY and degenerate. Returns the reported span, or None if the branch is skipped."""
        if totals and is_degenerate_group(totals):
            return max(totals) - min(totals)  # this must never run on an empty vector
        return None

    # Empty vector: the guard skips the branch -> no max([])/min([]) -> no crash, returns None.
    assert _report_span([]) is None
    # A real advantage-collapsed (non-empty, all-equal) group: branch fires, span is ~0.
    assert _report_span([5.0, 5.0, 5.0]) == 0.0
    # A mixed (non-degenerate) group: branch is skipped (nothing to resample).
    assert _report_span([10.0, 0.0, 5.0]) is None

    # Bare-metal confirmation that the UNGUARDED formatting would indeed have raised on [].
    try:
        _ = max([]) - min([])
        raise AssertionError("expected max([]) to raise ValueError (proves the guard is load-bearing)")
    except ValueError:
        pass
    print("PASS test_dynamic_sampling_report_branch_tolerates_empty_vector")


class _Cfg:
    """Minimal stand-in for TrainConfig carrying only the dapo_* passthrough fields."""

    def __init__(self, **kw):
        # Defaults mirror the OFF-by-default (None) TrainConfig additions.
        self.dapo_epsilon_low = None
        self.dapo_epsilon_high = None
        for k, v in kw.items():
            setattr(self, k, v)


def test_dapo_grpo_kwargs_omits_unset():
    """Only SET (non-None) knobs are forwarded, keyed by GRPOConfig names; none set -> {}."""
    assert dapo_grpo_kwargs(_Cfg()) == {}

    cfg = _Cfg(dapo_epsilon_high=0.28)
    out = dapo_grpo_kwargs(cfg)
    assert out == {"epsilon_high": 0.28}, out
    # unset knob (epsilon_low) must be absent, not None-valued.
    assert "epsilon" not in out, out

    # both set -> both forwarded under their GRPOConfig names.
    cfg2 = _Cfg(dapo_epsilon_low=0.2, dapo_epsilon_high=0.28)
    out2 = dapo_grpo_kwargs(cfg2)
    assert out2 == {"epsilon": 0.2, "epsilon_high": 0.28}, out2

    # a knob explicitly set to a falsy-but-not-None value (0.0) IS forwarded.
    cfg3 = _Cfg(dapo_epsilon_low=0.0)
    out3 = dapo_grpo_kwargs(cfg3)
    assert out3 == {"epsilon": 0.0}, out3
    print("PASS test_dapo_grpo_kwargs_omits_unset")


def test_dapo_off_is_byte_identical():
    """The additive-safety contract: with the penalty inert the reward vector is unchanged, and an
    all-mixed batch reports 0 degenerate — i.e. nothing about the signal changes when DAPO is off."""
    rewards = [7.5, -5.0, 10.0, 0.0, 2.0]
    completions = ["a", "b", "c", "d", "e"]  # all short -> no penalty even if applied
    # soft_overlong with weight 0 => identical; and with a real weight but short texts => identical.
    assert apply_soft_overlong(rewards, completions, 320, 0, 1.0) == rewards      # cache 0 (inert)
    assert apply_soft_overlong(rewards, completions, 320, 64, 1.0) == rewards     # short texts
    print("PASS test_dapo_off_is_byte_identical")


def main() -> int:
    test_import_is_pure_stdlib_no_torch()
    test_soft_overlong_zero_below_window()
    test_soft_overlong_ramps_monotonically_to_one()
    test_soft_overlong_inert_when_disabled()
    test_apply_soft_overlong_subtracts_bounded_penalty()
    test_apply_soft_overlong_weight_zero_is_noop()
    test_apply_soft_overlong_never_flips_correct_below_incorrect()
    test_apply_soft_overlong_length_mismatch_raises()
    test_is_degenerate_group()
    test_degenerate_fraction()
    test_dynamic_sampling_report_branch_tolerates_empty_vector()
    test_dapo_grpo_kwargs_omits_unset()
    test_dapo_off_is_byte_identical()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
