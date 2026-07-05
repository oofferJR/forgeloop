"""OFFLINE unit tests for DAPO dynamic-sampling RESAMPLING POLICY (Batch-9 Upgrade 3) — resample.py.

PURE stdlib target: ``resample`` imports only the standard library at import time (its ``dapo`` import
is lazy AND itself pure stdlib), so these tests run with ZERO ML deps (no torch/numpy). We test the
policy DIRECTLY over synthetic batches of GRPO group reward vectors — the exact shape ``train_grpo``
observes at runtime (a list of per-candidate reward vectors, one per prompt/group).

What we prove (all grounded in the executed advantage signal, never a model's opinion):
  * degenerate_group_indices reuses ``dapo.is_degenerate_group``: an all-equal group is flagged, a
    mixed group is not; ordering is ascending/deterministic.
  * resample_plan: degenerate groups are slated for resample; mixed groups are kept; the resample set
    is CAPPED at floor(max_resample_frac * n) and is NEVER the whole batch even when all groups
    collapse; resample+keep partition the batch; degenerate_fraction is correct.
  * empty batch -> a valid empty plan with no division by zero.
  * dapo_dynamic_sampling_kwargs collects only SET knobs (keyed by GRPOConfig names), {} when none.
  * import boundary: importing resample does NOT drag in torch.

Runnable as ``python tests/test_resample.py`` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.training import resample  # noqa: E402
from forgeloop.training.resample import (  # noqa: E402
    dapo_dynamic_sampling_kwargs,
    degenerate_group_indices,
    resample_plan,
)


def test_import_is_pure_stdlib_no_torch():
    """resample must be importable with zero ML deps — importing it must not drag in torch.

    Checked in a FRESH interpreter so the result is independent of whatever another test in the same
    pytest process may have already imported. A clean subprocess is the honest test of the purity
    contract: it imports ONLY resample and asserts torch/numpy never landed in sys.modules. (The
    module's ``dapo`` import is lazy — done inside the functions — and dapo is itself pure stdlib, so
    a bare ``import resample`` stays clean.)"""
    import subprocess

    probe = (
        "import sys; "
        "from forgeloop.training import resample; "
        "assert 'torch' not in sys.modules, 'resample import pulled in torch (must be pure stdlib)'; "
        "assert 'numpy' not in sys.modules, 'resample import pulled in numpy (must be pure stdlib)'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "resample import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def test_degenerate_group_indices_reuses_detection():
    """An all-equal group is flagged (reusing dapo.is_degenerate_group); a mixed group is not."""
    batch = [
        [0.0, 0.0, 0.0],      # 0: all-fail (identical)  -> degenerate
        [10.0, 0.0, 5.0],     # 1: mixed                 -> not
        [7.0, 7.0, 7.0],      # 2: all-pass (identical)  -> degenerate
        [1.0, 2.0],           # 3: mixed                 -> not
        [5.0],                # 4: singleton (no spread) -> degenerate
    ]
    idx = degenerate_group_indices(batch)
    assert idx == [0, 2, 4], idx  # ascending, deterministic
    # eps is honored (delegated to is_degenerate_group): a spread just under eps is degenerate.
    assert degenerate_group_indices([[0.0, 5e-7]], eps=1e-6) == [0]
    assert degenerate_group_indices([[0.0, 2e-6]], eps=1e-6) == []
    # empty batch -> no indices.
    assert degenerate_group_indices([]) == []
    print("PASS test_degenerate_group_indices_reuses_detection")


def test_resample_plan_slates_degenerate_keeps_mixed():
    """Degenerate groups are slated to resample; mixed groups are kept; the two partition the batch."""
    batch = [
        [0.0, 0.0, 0.0],      # 0: degenerate
        [10.0, 0.0, 5.0],     # 1: mixed
        [7.0, 7.0, 7.0],      # 2: degenerate
        [1.0, 2.0, 3.0],      # 3: mixed
    ]
    plan = resample_plan(batch, max_resample_frac=0.5)
    assert plan["n_groups"] == 4, plan
    assert plan["degenerate"] == [0, 2], plan
    # budget = floor(0.5 * 4) = 2, and there are exactly 2 degenerate -> both resampled.
    assert plan["budget"] == 2, plan
    assert plan["resample"] == [0, 2], plan
    # keep == everything not resampled (the two mixed groups).
    assert plan["keep"] == [1, 3], plan
    # resample + keep partition the batch: disjoint, union == range(n).
    assert sorted(plan["resample"] + plan["keep"]) == [0, 1, 2, 3], plan
    assert set(plan["resample"]).isdisjoint(plan["keep"]), plan
    # 2 of 4 collapsed.
    assert abs(plan["degenerate_fraction"] - 0.5) < 1e-12, plan
    print("PASS test_resample_plan_slates_degenerate_keeps_mixed")


def test_resample_set_is_capped_never_whole_batch():
    """Even when EVERY group is degenerate, the resample set is capped at floor(frac*n) < n.

    This is the DAPO budget invariant: dynamic sampling re-draws only a BOUNDED fraction so it can
    never spend the whole batch chasing collapsed prompts."""
    all_degenerate = [[0.0, 0.0, 0.0]] * 6   # every group collapsed
    plan = resample_plan(all_degenerate, max_resample_frac=0.5)
    assert plan["degenerate"] == [0, 1, 2, 3, 4, 5], plan
    assert plan["degenerate_fraction"] == 1.0, plan
    # budget = floor(0.5 * 6) = 3 -> only the first 3 degenerate indices are re-drawn.
    assert plan["budget"] == 3, plan
    assert plan["resample"] == [0, 1, 2], plan
    # The rest are KEPT despite being degenerate — never the whole batch.
    assert plan["keep"] == [3, 4, 5], plan
    assert len(plan["resample"]) < plan["n_groups"], plan

    # A tiny fraction floors to a small (or zero) budget — still bounded, never negative.
    plan_small = resample_plan(all_degenerate, max_resample_frac=0.1)   # floor(0.6) = 0
    assert plan_small["budget"] == 0, plan_small
    assert plan_small["resample"] == [], plan_small
    assert plan_small["keep"] == [0, 1, 2, 3, 4, 5], plan_small

    # frac clamped to [0,1]: >1 caps at n (whole batch allowed ONLY at the explicit clamp ceiling),
    # <0 floors to 0. Neither can produce an out-of-range budget.
    assert resample_plan(all_degenerate, max_resample_frac=5.0)["budget"] == 6
    assert resample_plan(all_degenerate, max_resample_frac=-2.0)["budget"] == 0
    print("PASS test_resample_set_is_capped_never_whole_batch")


def test_resample_plan_frac_default_bounds():
    """With the default max_resample_frac=0.5, a fully-collapsed batch keeps at least half."""
    plan = resample_plan([[1.0, 1.0]] * 4)  # default frac
    assert plan["budget"] == 2, plan             # floor(0.5*4)
    assert plan["resample"] == [0, 1], plan
    assert plan["keep"] == [2, 3], plan
    assert len(plan["keep"]) >= plan["n_groups"] - plan["budget"], plan
    print("PASS test_resample_plan_frac_default_bounds")


def test_single_group_batch_floors_budget_to_zero_but_reports_collapse():
    """Pin the per-group call pattern train_grpo._shape uses: one group per reward-func call.

    train_grpo's dynamic-resample report treats `totals` as a SINGLE-group batch [totals]. For any
    max_resample_frac < 1.0 the budget floors to floor(frac * 1) == 0 — the correct DAPO "never
    re-draw the whole batch" behavior — so `resample` is ALWAYS [] for a size-1 batch. This is why
    the _shape log keys on `degenerate` (which IS populated for a collapsed group) rather than
    `resample` (which needs a batch of >1 group to be non-empty): otherwise a real per-group collapse
    would never be reported. This test pins both facts so the single-group flooring intent is explicit
    and can't silently regress."""
    collapsed = [7.0, 7.0, 7.0]  # one advantage-collapsed group (all candidates tied)
    plan = resample_plan([collapsed], max_resample_frac=0.5)
    assert plan["n_groups"] == 1, plan
    # budget floors to 0 for a size-1 batch at any frac < 1.0 -> resample is empty (never the whole batch).
    assert plan["budget"] == 0, plan
    assert plan["resample"] == [], plan
    # ...but the collapse IS detected: `degenerate` is non-empty, which is what _shape logs on.
    assert plan["degenerate"] == [0], plan
    assert plan["degenerate_fraction"] == 1.0, plan
    assert plan["keep"] == [0], plan  # the sole group is kept, not re-drawn

    # The default frac also floors to 0 for a single group (floor(0.5 * 1) == 0).
    assert resample_plan([collapsed])["resample"] == []
    # A MIXED single group is not degenerate -> nothing to report and nothing to resample.
    mixed = resample_plan([[10.0, 0.0, 5.0]], max_resample_frac=0.5)
    assert mixed["degenerate"] == [] and mixed["resample"] == [], mixed
    # Only max_resample_frac >= 1.0 lets a size-1 batch schedule its (degenerate) group.
    whole = resample_plan([collapsed], max_resample_frac=1.0)
    assert whole["budget"] == 1 and whole["resample"] == [0], whole
    print("PASS test_single_group_batch_floors_budget_to_zero_but_reports_collapse")


def test_resample_plan_no_degenerate_groups():
    """A batch with NO collapsed groups -> empty resample, everything kept, fraction 0."""
    batch = [[10.0, 0.0], [1.0, 2.0, 3.0], [5.0, 6.0]]
    plan = resample_plan(batch, max_resample_frac=0.5)
    assert plan["degenerate"] == [], plan
    assert plan["resample"] == [], plan
    assert plan["keep"] == [0, 1, 2], plan
    assert plan["degenerate_fraction"] == 0.0, plan
    # budget can be nonzero (floor(0.5*3)=1) but there's nothing degenerate to fill it.
    assert plan["budget"] == 1, plan
    print("PASS test_resample_plan_no_degenerate_groups")


def test_resample_plan_empty_batch_no_div_by_zero():
    """Empty batch -> a valid empty plan; degenerate_fraction is 0.0 with no division by zero."""
    plan = resample_plan([], max_resample_frac=0.5)
    assert plan["n_groups"] == 0, plan
    assert plan["degenerate"] == [], plan
    assert plan["resample"] == [], plan
    assert plan["keep"] == [], plan
    assert plan["degenerate_fraction"] == 0.0, plan
    assert plan["budget"] == 0, plan
    # the plan is fully-formed (all documented keys present).
    assert set(plan) == {"n_groups", "degenerate", "resample", "keep",
                         "degenerate_fraction", "budget"}, plan
    print("PASS test_resample_plan_empty_batch_no_div_by_zero")


class _Cfg:
    """Minimal stand-in for TrainConfig carrying only the dynamic-sampling passthrough fields."""

    def __init__(self, **kw):
        # Defaults mirror the OFF-by-default (None) TrainConfig additions.
        self.dynamic_num_generations = None
        self.dynamic_generation_batch_size = None
        self.dynamic_num_iterations = None
        for k, v in kw.items():
            setattr(self, k, v)


def test_dapo_dynamic_sampling_kwargs_omits_unset():
    """Only SET (non-None) knobs are forwarded, keyed by GRPOConfig names; none set -> {}."""
    assert dapo_dynamic_sampling_kwargs(_Cfg()) == {}

    cfg = _Cfg(dynamic_num_generations=16)
    out = dapo_dynamic_sampling_kwargs(cfg)
    assert out == {"num_generations": 16}, out
    # unset knobs must be absent, not None-valued.
    assert "generation_batch_size" not in out and "num_iterations" not in out, out

    # multiple set -> all forwarded under their GRPOConfig names.
    cfg2 = _Cfg(dynamic_num_generations=16, dynamic_generation_batch_size=64,
                dynamic_num_iterations=2)
    out2 = dapo_dynamic_sampling_kwargs(cfg2)
    assert out2 == {"num_generations": 16, "generation_batch_size": 64,
                    "num_iterations": 2}, out2

    # a knob set to a falsy-but-not-None value (0) IS forwarded (mirrors dapo_grpo_kwargs).
    cfg3 = _Cfg(dynamic_num_iterations=0)
    out3 = dapo_dynamic_sampling_kwargs(cfg3)
    assert out3 == {"num_iterations": 0}, out3
    print("PASS test_dapo_dynamic_sampling_kwargs_omits_unset")


def test_dapo_dynamic_sampling_kwargs_tolerates_missing_attrs():
    """A cfg missing the dynamic-sampling fields entirely (e.g. an old TrainConfig) -> {} (getattr
    default None), never AttributeError — strictly additive."""
    class _Bare:
        pass

    assert dapo_dynamic_sampling_kwargs(_Bare()) == {}
    print("PASS test_dapo_dynamic_sampling_kwargs_tolerates_missing_attrs")


def test_plan_matches_standalone_degenerate_fraction():
    """Cross-check: resample_plan's degenerate_fraction equals dapo.degenerate_fraction on the batch.

    Proves the plan reuses the same executed-collapse definition the Batch-6 report already uses (no
    second, drifting notion of 'degenerate')."""
    from forgeloop.training.dapo import degenerate_fraction as dapo_degenerate_fraction

    batch = [[0.0, 0.0, 0.0], [10.0, 0.0, 5.0], [7.0, 7.0, 7.0], [1.0, 2.0, 3.0]]
    plan = resample_plan(batch, max_resample_frac=0.5)
    assert abs(plan["degenerate_fraction"] - dapo_degenerate_fraction(batch)) < 1e-12, (
        plan["degenerate_fraction"], dapo_degenerate_fraction(batch))
    print("PASS test_plan_matches_standalone_degenerate_fraction")


def main() -> int:
    test_import_is_pure_stdlib_no_torch()
    test_degenerate_group_indices_reuses_detection()
    test_resample_plan_slates_degenerate_keeps_mixed()
    test_resample_set_is_capped_never_whole_batch()
    test_resample_plan_frac_default_bounds()
    test_single_group_batch_floors_budget_to_zero_but_reports_collapse()
    test_resample_plan_no_degenerate_groups()
    test_resample_plan_empty_batch_no_div_by_zero()
    test_dapo_dynamic_sampling_kwargs_omits_unset()
    test_dapo_dynamic_sampling_kwargs_tolerates_missing_attrs()
    test_plan_matches_standalone_degenerate_fraction()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
