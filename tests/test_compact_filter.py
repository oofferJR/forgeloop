"""OFFLINE unit tests for GRPO++ compact filtering (DeepSWE) — forgeloop/training/compact_filter.py.

PURE stdlib target: compact_filter imports only the standard library, so these tests run with ZERO
ML deps (no torch/numpy). We test the masking decision and the reward-mean substitution DIRECTLY over
synthetic reward vectors / masks / completion texts — the exact shapes train_grpo builds at runtime
from RewardResult.failure_type and the completion strings.

What we prove:
  * should_mask fires on an EXECUTED timeout failure_type and on a budget-TRUNCATED completion, but
    NOT on a normal short completion — and honors mask_timeout / mask_truncated toggles + gave_up.
  * apply_compact_filter: masked (timeout/truncated) samples get the UNMASKED-mean reward (=> their
    mean-centered GRPO advantage is ~0); unmasked samples are untouched; no masks -> unchanged;
    ALL masked -> zeros.
  * deepswe_grpo_kwargs collects only the SET grpo_* knobs (keyed by GRPOConfig names) and omits
    unset (None) ones -> {} when none set.
  * import boundary: importing compact_filter does NOT drag in torch.

Runnable as `python tests/test_compact_filter.py` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.training import compact_filter  # noqa: E402
from forgeloop.training.compact_filter import (  # noqa: E402
    apply_compact_filter,
    deepswe_grpo_kwargs,
    should_mask,
)


def test_import_is_pure_stdlib_no_torch():
    """compact_filter must be importable with zero ML deps — importing it must not drag in torch.

    Checked in a FRESH interpreter so the result is independent of whatever another test in the same
    pytest process may have already imported. A clean subprocess is the honest test of the purity
    contract: it imports ONLY compact_filter and asserts torch/numpy never landed in sys.modules."""
    import subprocess

    probe = (
        "import sys; "
        "from forgeloop.training import compact_filter; "
        "assert 'torch' not in sys.modules, 'compact_filter import pulled in torch (must be pure stdlib)'; "
        "assert 'numpy' not in sys.modules, 'compact_filter import pulled in numpy (must be pure stdlib)'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "compact_filter import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def test_should_mask_fires_on_timeout():
    """An EXECUTED timeout failure_type is uninformative -> masked (reason 'timeout')."""
    masked, reason = should_mask("timeout", "some short completion", max_completion_length=320)
    assert masked is True and reason == "timeout", (masked, reason)

    # honoring the toggle: with mask_timeout=False a timeout is NOT masked on that ground.
    masked_off, reason_off = should_mask("timeout", "short", max_completion_length=320,
                                         mask_timeout=False)
    assert masked_off is False and reason_off == "", (masked_off, reason_off)
    print("PASS test_should_mask_fires_on_timeout")


def test_should_mask_fires_on_truncation_but_not_normal_short():
    """A completion at the generation budget with no terminator is truncated -> masked; a normal
    short, terminated completion is NOT."""
    budget = 64  # token budget; char proxy threshold == 64 chars (factor 1.0)

    # Long, no natural terminator, cut mid-token -> truncated.
    truncated_text = "x" * 200 + " def foo(): retur"  # ends mid-word, well over the char proxy
    masked, reason = should_mask("test_failure", truncated_text, max_completion_length=budget)
    assert masked is True and reason == "truncated", (masked, reason)

    # A NORMAL short completion (well under budget, ends with a natural terminator) -> NOT masked.
    normal = "```python\ndef parse(text):\n    return None\n```"
    m2, r2 = should_mask("test_failure", normal, max_completion_length=budget)
    assert m2 is False and r2 == "", (m2, r2)

    # A LONG but COMPLETE completion (over the char proxy but ends with a closed fence) -> NOT masked.
    long_complete = "x" * 300 + "\n```"
    m3, r3 = should_mask("test_failure", long_complete, max_completion_length=budget)
    assert m3 is False and r3 == "", (m3, r3)

    # honoring the toggle: with mask_truncated=False a truncated completion is NOT masked.
    m4, r4 = should_mask("test_failure", truncated_text, max_completion_length=budget,
                         mask_truncated=False)
    assert m4 is False and r4 == "", (m4, r4)

    # no budget to compare against -> never truncated.
    m5, r5 = should_mask("test_failure", truncated_text, max_completion_length=None)
    assert m5 is False and r5 == "", (m5, r5)
    print("PASS test_should_mask_fires_on_truncation_but_not_normal_short")


def test_should_mask_normal_failure_is_not_masked():
    """A genuinely WRONG (but complete, in-budget) attempt must NOT be masked — it is informative."""
    for ftype in ("test_failure", "rust_compile_error", "type_error", "none", "unknown", None):
        masked, reason = should_mask(ftype, "```\ndef f(): return 1\n```",
                                     max_completion_length=320)
        assert masked is False and reason == "", (ftype, masked, reason)

    # gave_up overrides: an explicit max-steps / gave-up signal masks regardless of failure_type.
    masked, reason = should_mask("test_failure", "short", max_completion_length=320, gave_up=True)
    assert masked is True and reason == "gave_up", (masked, reason)
    print("PASS test_should_mask_normal_failure_is_not_masked")


def test_apply_compact_filter_masked_get_unmasked_mean():
    """Masked (timeout/truncated) samples get the UNMASKED mean -> zero mean-centered advantage."""
    rewards = [10.0, -3.0, 2.0, 8.0]
    masks = [False, True, False, True]  # index 1 (timeout) and 3 (truncated) masked

    out = apply_compact_filter(rewards, masks)
    unmasked_mean = (10.0 + 2.0) / 2  # == 6.0
    assert out == [10.0, unmasked_mean, 2.0, unmasked_mean], out

    # The masked samples now sit at the group's unmasked mean, so their advantage r_i - mean(r) ~ 0
    # only when measured against the unmasked population — verify each masked reward equals that mean.
    for i, m in enumerate(masks):
        if m:
            assert out[i] == unmasked_mean, (i, out[i], unmasked_mean)
        else:
            assert out[i] == rewards[i], (i, out[i], rewards[i])
    print("PASS test_apply_compact_filter_masked_get_unmasked_mean")


def test_apply_compact_filter_no_masks_unchanged():
    """No masks -> the reward vector is returned unchanged (byte-identical values)."""
    rewards = [10.0, -3.0, 2.0, 8.0]
    masks = [False, False, False, False]
    out = apply_compact_filter(rewards, masks)
    assert out == rewards and out is not rewards, out  # equal values, fresh list

    # empty inputs -> empty output.
    assert apply_compact_filter([], []) == []
    print("PASS test_apply_compact_filter_no_masks_unchanged")


def test_apply_compact_filter_all_masked_zeros():
    """ALL masked -> zeros (no unmasked mean; the whole group is uninformative)."""
    rewards = [10.0, -3.0, 2.0]
    masks = [True, True, True]
    out = apply_compact_filter(rewards, masks)
    assert out == [0.0, 0.0, 0.0], out
    print("PASS test_apply_compact_filter_all_masked_zeros")


def test_apply_compact_filter_validation():
    """Bad mode / length mismatch raise (a typo can't silently change behavior)."""
    try:
        apply_compact_filter([1.0, 2.0], [True, False], mode="median")
        raise AssertionError("expected ValueError for unsupported mode")
    except ValueError:
        pass
    try:
        apply_compact_filter([1.0, 2.0], [True])
        raise AssertionError("expected ValueError for length mismatch")
    except ValueError:
        pass
    print("PASS test_apply_compact_filter_validation")


class _Cfg:
    """Minimal stand-in for TrainConfig carrying only the grpo_* passthrough fields."""

    def __init__(self, **kw):
        # Defaults mirror the OFF-by-default (None) TrainConfig additions.
        self.grpo_loss_type = None
        self.grpo_epsilon_high = None
        self.grpo_scale_rewards = None
        self.grpo_beta = None
        self.grpo_mask_truncated_completions = None
        for k, v in kw.items():
            setattr(self, k, v)


def test_deepswe_grpo_kwargs_omits_unset():
    """Only SET (non-None) knobs are forwarded, keyed by GRPOConfig names; none set -> {}."""
    assert deepswe_grpo_kwargs(_Cfg()) == {}

    cfg = _Cfg(grpo_loss_type="dr_grpo", grpo_epsilon_high=0.28,
               grpo_mask_truncated_completions=True)
    out = deepswe_grpo_kwargs(cfg)
    assert out == {
        "loss_type": "dr_grpo",
        "epsilon_high": 0.28,
        "mask_truncated_completions": True,
    }, out
    # unset knobs (scale_rewards, beta) must be absent, not None-valued.
    assert "scale_rewards" not in out and "beta" not in out, out

    # a knob explicitly set to a falsy-but-not-None value (False / 0.0) IS forwarded.
    cfg2 = _Cfg(grpo_scale_rewards=False, grpo_beta=0.0)
    out2 = deepswe_grpo_kwargs(cfg2)
    assert out2 == {"scale_rewards": False, "beta": 0.0}, out2
    print("PASS test_deepswe_grpo_kwargs_omits_unset")


def test_compact_filter_off_is_byte_identical():
    """The additive-safety contract: with NO masks the reward vector is unchanged (what
    cfg.compact_filter=False produces downstream — the filter is simply never applied, but even if
    applied with an all-False mask the vector is identical)."""
    rewards = [7.5, -5.0, 10.0, 0.0, 2.0]
    masks = [False] * len(rewards)
    assert apply_compact_filter(rewards, masks) == rewards
    print("PASS test_compact_filter_off_is_byte_identical")


def main() -> int:
    test_import_is_pure_stdlib_no_torch()
    test_should_mask_fires_on_timeout()
    test_should_mask_fires_on_truncation_but_not_normal_short()
    test_should_mask_normal_failure_is_not_masked()
    test_apply_compact_filter_masked_get_unmasked_mean()
    test_apply_compact_filter_no_masks_unchanged()
    test_apply_compact_filter_all_masked_zeros()
    test_apply_compact_filter_validation()
    test_deepswe_grpo_kwargs_omits_unset()
    test_compact_filter_off_is_byte_identical()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
