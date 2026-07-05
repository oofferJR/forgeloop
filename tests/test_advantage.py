"""OFFLINE unit tests for difficulty-normalized GRPO advantage (Batch-9 Upgrade 4).

PURE stdlib target: forgeloop/training/advantage.py imports only `math`, so these tests run with ZERO
ML deps (no torch/numpy). We test the math DIRECTLY over synthetic reward vectors and empirical group
pass-rates — the exact shapes train_grpo's FINAL reward vector and `RewardResult.passed` verdicts carry
at runtime.

What we prove (all grounded in what "executed"):
  * difficulty_factor: a HARDER group (lower empirical all-pass rate rho) gets a LARGER factor than an
    easier one; a fully-saturated group (rho == 1) is the neutral baseline (factor == 1.0); larger
    alpha sharpens the emphasis on hard groups.
  * the factor is CLAMPED to [floor, ceil] (no blow-up) and is ALWAYS >= 0 (no sign flip that could
    invert an ordering).
  * difficulty_normalized PRESERVES within-group ranking (argsort unchanged) while scaling the spread
    (a hard group's magnitude grows; a saturated group is a no-op).
  * a fully-saturated group, an all-equal group, a singleton, an empty group, and a None pass-rate are
    all SAFE no-ops (factor stable, no div-by-zero, vector byte-identical).
  * import boundary: importing advantage does NOT drag in torch.

Runnable as `python tests/test_advantage.py` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.training import advantage  # noqa: E402
from forgeloop.training.advantage import (  # noqa: E402
    difficulty_factor,
    difficulty_normalized,
)


def _argsort(xs):
    """Indices that would sort xs ascending (stable). Small helper — no numpy."""
    return sorted(range(len(xs)), key=lambda i: xs[i])


def test_import_is_pure_stdlib_no_torch():
    """advantage must be importable with zero ML deps — importing it must not drag in torch.

    Checked in a FRESH interpreter so the result is independent of whatever another test in the same
    pytest process may have already imported (e.g. a torch-using test). A clean subprocess is the
    honest test of the purity contract: it imports ONLY advantage and asserts torch/numpy never landed
    in that process's sys.modules."""
    import subprocess

    probe = (
        "import sys; "
        "from forgeloop.training import advantage; "
        "assert 'torch' not in sys.modules, 'advantage import pulled in torch (must be pure stdlib)'; "
        "assert 'numpy' not in sys.modules, 'advantage import pulled in numpy (must be pure stdlib)'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "advantage import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def test_harder_group_gets_larger_factor():
    """Lower empirical all-pass rate (rho) == harder == larger difficulty factor."""
    hard = difficulty_factor(0.1, alpha=1.0)   # only 10% of the group passed -> hard
    mid = difficulty_factor(0.5, alpha=1.0)
    easy = difficulty_factor(0.9, alpha=1.0)   # 90% passed -> easy
    saturated = difficulty_factor(1.0, alpha=1.0)  # everyone passed -> neutral baseline

    assert hard > mid > easy > saturated, (hard, mid, easy, saturated)
    # A fully-saturated group is the neutral baseline: factor == 1.0 (exp(alpha * 0)).
    assert abs(saturated - 1.0) < 1e-12, saturated
    # Every factor is a real up-weight (>= the saturated baseline of 1.0) — never shrinks a group.
    assert hard >= 1.0 and mid >= 1.0 and easy >= 1.0, (hard, mid, easy)
    print("PASS test_harder_group_gets_larger_factor")


def test_larger_alpha_sharpens_emphasis_on_hard_groups():
    """A bigger alpha widens the hard-vs-easy factor gap (before clamping saturates it)."""
    # Use a generous ceil so the clamp doesn't hide the alpha effect on a hard group.
    lo_hard = difficulty_factor(0.2, alpha=0.5, ceil=100.0)
    hi_hard = difficulty_factor(0.2, alpha=2.0, ceil=100.0)
    assert hi_hard > lo_hard, (lo_hard, hi_hard)

    # The hard/easy RATIO grows with alpha too (sharper emphasis on the hard group).
    lo_ratio = difficulty_factor(0.1, alpha=0.5, ceil=1e9) / difficulty_factor(0.9, alpha=0.5, ceil=1e9)
    hi_ratio = difficulty_factor(0.1, alpha=2.0, ceil=1e9) / difficulty_factor(0.9, alpha=2.0, ceil=1e9)
    assert hi_ratio > lo_ratio, (lo_ratio, hi_ratio)
    print("PASS test_larger_alpha_sharpens_emphasis_on_hard_groups")


def test_factor_is_clamped_and_never_negative():
    """The factor is bounded to [floor, ceil] (no blow-up) and always >= 0 (no sign flip)."""
    # A huge alpha on the hardest possible group would explode exp(); the ceil must cap it.
    capped = difficulty_factor(0.0, alpha=50.0, floor=1.0, ceil=4.0)
    assert capped == 4.0, capped  # exp(50) clamped down to ceil

    # An easy group can never fall below the floor.
    floored = difficulty_factor(1.0, alpha=1.0, floor=1.0, ceil=4.0)
    assert floored == 1.0, floored

    # A caller passing a negative floor must still never get a negative factor (would invert order).
    never_neg = difficulty_factor(1.0, alpha=1.0, floor=-5.0, ceil=4.0)
    assert never_neg >= 0.0, never_neg

    # Degenerate bounds (ceil < floor) collapse to a single stable value, never crash / never invert.
    degenerate = difficulty_factor(0.5, alpha=1.0, floor=2.0, ceil=1.0)
    assert degenerate >= 0.0, degenerate

    # Out-of-range rho is clamped into [0,1] (no crash, monotonic at the boundary).
    assert difficulty_factor(1.5, alpha=1.0) == difficulty_factor(1.0, alpha=1.0)
    assert difficulty_factor(-0.3, alpha=1.0) == difficulty_factor(0.0, alpha=1.0)
    print("PASS test_factor_is_clamped_and_never_negative")


def test_difficulty_normalized_preserves_ranking_and_scales_spread():
    """The whole point: RANKING within the group is preserved, only MAGNITUDE (spread) changes.

    A HARD group (low pass-rate) should have its mean-centered spread STRETCHED so its rare success
    pulls a bigger gradient — but the order of candidates must be identical (argsort unchanged)."""
    # A hard group: one clear winner (a rare success) and several low rewards.
    rewards = [1.0, 3.0, 2.0, 12.0, 0.5]
    hard_rho = 0.2  # only 20% passed -> hard -> factor > 1

    out = difficulty_normalized(rewards, hard_rho, alpha=1.0)

    # 1) RANKING preserved: argsort is byte-identical (order-preserving scale).
    assert _argsort(out) == _argsort(rewards), (out, rewards)
    # The winner stays the winner; the loser stays the loser.
    assert out.index(max(out)) == rewards.index(max(rewards))
    assert out.index(min(out)) == rewards.index(min(rewards))

    # 2) MEAN preserved (we re-add the mean after scaling the centred residuals).
    import math as _m
    mean_in = _m.fsum(rewards) / len(rewards)
    mean_out = _m.fsum(out) / len(out)
    assert abs(mean_in - mean_out) < 1e-9, (mean_in, mean_out)

    # 3) SPREAD scaled UP for a hard group (factor > 1): the max-min gap widened.
    factor = advantage.difficulty_factor(hard_rho, alpha=1.0)
    assert factor > 1.0, factor
    spread_in = max(rewards) - min(rewards)
    spread_out = max(out) - min(out)
    assert abs(spread_out - spread_in * factor) < 1e-9, (spread_out, spread_in, factor)
    assert spread_out > spread_in, (spread_out, spread_in)

    # 4) Each centred residual is exactly scaled by `factor` (the advantage magnitude scaling).
    for r_in, r_out in zip(rewards, out):
        assert abs((r_out - mean_out) - (r_in - mean_in) * factor) < 1e-9, (r_in, r_out)
    print("PASS test_difficulty_normalized_preserves_ranking_and_scales_spread")


def test_saturated_group_is_a_no_op():
    """A fully-saturated group (rho == 1) is left ~byte-identical: factor is exactly 1.0."""
    rewards = [2.0, 5.0, 1.0, 9.0]
    out = difficulty_normalized(rewards, 1.0, alpha=1.0)  # everyone passed
    for r_in, r_out in zip(rewards, out):
        assert abs(r_in - r_out) < 1e-12, (r_in, r_out)  # unchanged (factor == 1.0)
    assert _argsort(out) == _argsort(rewards)
    print("PASS test_saturated_group_is_a_no_op")


def test_degenerate_groups_are_safe_no_ops():
    """Empty / singleton / all-equal groups and a None pass-rate never crash and change nothing."""
    # Empty vector -> [] (no div-by-zero on len).
    assert difficulty_normalized([], 0.5) == []

    # Singleton -> unchanged (its residual is 0, nothing to scale).
    assert difficulty_normalized([7.0], 0.0) == [7.0]

    # All-equal group -> every residual is 0, so scaling is a no-op even for a hard rho.
    flat = difficulty_normalized([4.0, 4.0, 4.0], 0.0, alpha=2.0)
    assert flat == [4.0, 4.0, 4.0], flat

    # None pass-rate (unknown) -> treated as saturated (factor 1.0) -> vector unchanged.
    rewards = [1.0, 8.0, 3.0]
    none_out = difficulty_normalized(rewards, None, alpha=1.0)
    for r_in, r_out in zip(rewards, none_out):
        assert abs(r_in - r_out) < 1e-12, (r_in, r_out)
    # And the factor for a None / empty pass-rate is the stable neutral baseline.
    assert abs(difficulty_factor(None) - 1.0) < 1e-12
    print("PASS test_degenerate_groups_are_safe_no_ops")


def test_batch9_module_provenance_labels():
    """Provenance regression: every Batch-9 module docstring must declare 'Batch-9', and must NOT
    carry the stale 'Batch-7'/'Batch-8' mislabels the reviewer flagged.

    All four modules (reward_process, reward_step, resample, advantage) were introduced in Batch 9.
    Their headers previously mislabeled the batch ('Batch-8 Upgrade 4', 'Batch-7 Upgrade 1', a
    batch-agnostic 'Upgrade 2'), which could mislead a future integrator tracing which batch
    introduced an anchor term. This pins the corrected labels so the provenance can't silently drift
    back. Pure-stdlib modules, so this stays torch-free."""
    from forgeloop.training import advantage as _advantage
    from forgeloop.training import resample as _resample
    from forgeloop.training import reward_process as _reward_process
    from forgeloop.training import reward_step as _reward_step

    for mod in (_advantage, _reward_process, _reward_step, _resample):
        doc = mod.__doc__ or ""
        assert "Batch-9" in doc, f"{mod.__name__} docstring must declare Batch-9 provenance: {doc[:80]!r}"
        # The specific stale mislabels must be gone (a bare 'Batch-7'/'Batch-8' in the header).
        assert "Batch-7" not in doc, f"{mod.__name__} still carries stale 'Batch-7' label"
        assert "Batch-8" not in doc, f"{mod.__name__} still carries stale 'Batch-8' label"
    print("PASS test_batch9_module_provenance_labels")


def test_all_pass_patch_never_reordered_below_incorrect():
    """End-to-end anchor preserved: the group MAX (a fully-correct patch) stays the max after scaling.

    The transform is order-preserving, so whatever ordering the reward handed it — with the all-pass
    patch on top — is preserved for ANY difficulty (even the hardest group with the biggest factor)."""
    # An all-fail-but-one hard group: index 2 is the lone fully-correct patch (highest reward).
    rewards = [0.5, 1.0, 20.0, 0.75, 0.6]
    for rho in (0.0, 0.1, 0.5, 0.9, 1.0):
        out = difficulty_normalized(rewards, rho, alpha=2.0)
        assert out.index(max(out)) == 2, (rho, out)          # correct patch still on top
        assert _argsort(out) == _argsort(rewards), (rho, out)  # full order preserved
    print("PASS test_all_pass_patch_never_reordered_below_incorrect")


def main() -> int:
    test_import_is_pure_stdlib_no_torch()
    test_harder_group_gets_larger_factor()
    test_larger_alpha_sharpens_emphasis_on_hard_groups()
    test_factor_is_clamped_and_never_negative()
    test_difficulty_normalized_preserves_ranking_and_scales_spread()
    test_saturated_group_is_a_no_op()
    test_degenerate_groups_are_safe_no_ops()
    test_batch9_module_provenance_labels()
    test_all_pass_patch_never_reordered_below_incorrect()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
