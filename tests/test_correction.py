"""OFFLINE unit tests for CIPO correction-RL orchestration (Upgrade 1, arxiv 2605.14539).

PURE stdlib target: forgeloop/training/correction.py imports only json/pathlib/typing at module
load, so these tests run with ZERO ML deps (no torch/numpy). We test the orchestration DIRECTLY over
a synthetic repair.jsonl and synthetic per_check vectors — the exact shapes store.export_datasets
writes and RewardResult.per_check (the shared (command, passed) contract) carry at runtime.

What we prove (all grounded in what actually EXECUTED — no model scores anything):
  * build_correction_prompts: yields a correct correction prompt (SFT repair-fold framing) per usable
    row, carries task_id/language/broken_patch/verifier_error/fixed_patch, and SKIPS rows lacking
    both a broken_patch and a verifier_error.
  * regression_penalty: penalizes ONLY passing->failing (a genuine regression); 0 when a failing
    check stays failing, 0 when checks improve/appear, penalty*k for k regressions; matches by cmd.
  * correction_reward_total: base_total MINUS the regression penalty (never rewards a break).
  * correction_dry_run: reports the plan (examples/penalty/base_model/out_dir) and raises ValueError
    on a checks-less rl-task, exactly like grpo_dry_run.
  * import boundary: importing correction does NOT drag in torch/numpy (pure-stdlib purity contract).

Runnable as `python tests/test_correction.py` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.training import correction  # noqa: E402
from forgeloop.training.correction import (  # noqa: E402
    build_correction_prompts,
    correction_dry_run,
    correction_reward_total,
    regression_penalty,
)


@dataclass
class _Cfg:
    """A minimal stand-in for TrainConfig's CIPO-relevant surface (no torch import)."""
    base_model: str = "Qwen/Qwen2.5-Coder-7B-Instruct"
    correction_file: str = "dataset/repair.jsonl"
    cipo_out_dir: str = "models/forgeloop-cipo-lora"
    regression_penalty: float = 4.0


def _seed_repair(path: Path) -> None:
    """Write a synthetic repair.jsonl mirroring store.export_datasets' repair row shape."""
    rows = [
        {  # usable: has broken_patch + verifier_error + fixed_patch
            "task_id": "t1", "language": "python", "kind": "repair",
            "failure_type": "test_failure",
            "broken_patch": "--- a/parser.py\n+++ b/parser.py\n-  return None",
            "verifier_error": "AssertionError: expected 3 got None",
            "fixed_patch": "--- a/parser.py\n+++ b/parser.py\n+  return int(x)",
            "fixed_passed": True,
        },
        {  # usable: error but empty broken_patch (still identifies a failure)
            "task_id": "t2", "language": "rust",
            "broken_patch": "",
            "verifier_error": "error[E0308]: mismatched types",
            "fixed_patch": "fn f() -> i32 { 0 }",
        },
        {  # SKIP: neither a broken_patch nor a verifier_error
            "task_id": "t3", "language": "python",
            "broken_patch": "", "verifier_error": "",
            "fixed_patch": "whatever",
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_import_is_pure_stdlib_no_torch():
    """correction must be importable with zero ML deps — importing it must not drag in torch/numpy.

    Checked in a FRESH interpreter so the result is independent of whatever another test in the same
    pytest process may have already imported. Mirrors tests/test_reward_dense.py's purity probe."""
    import subprocess

    probe = (
        "import sys; "
        "from forgeloop.training import correction; "
        "assert 'torch' not in sys.modules, 'correction import pulled in torch (must be pure stdlib)'; "
        "assert 'numpy' not in sys.modules, 'correction import pulled in numpy (must be pure stdlib)'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "correction import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def test_build_correction_prompts_yields_and_skips():
    """Usable rows -> correction examples with the SFT repair-fold framing; bad rows skipped."""
    with tempfile.TemporaryDirectory() as td:
        rf = Path(td) / "repair.jsonl"
        _seed_repair(rf)

        # via explicit repair_file
        ex = build_correction_prompts(repair_file=rf)
        assert len(ex) == 2, ex  # t3 (no broken_patch and no error) is skipped
        by_id = {e["task_id"]: e for e in ex}
        assert set(by_id) == {"t1", "t2"}, by_id

        e1 = by_id["t1"]
        assert e1["language"] == "python"
        assert e1["broken_patch"].startswith("--- a/parser.py")
        assert e1["verifier_error"] == "AssertionError: expected 3 got None"
        assert e1["fixed_patch"].endswith("return int(x)")
        # the correction prompt reuses build_sft's repair-fold framing verbatim
        assert e1["prompt"].startswith("A patch failed the verifier. Repair it so the checks pass.")
        assert "# Broken patch\n" in e1["prompt"]
        assert "# Verifier error\nAssertionError: expected 3 got None" in e1["prompt"]

        # a row with an error but empty broken patch is still usable (there IS a failure to correct)
        e2 = by_id["t2"]
        assert e2["broken_patch"] == "" and "mismatched types" in e2["prompt"]

        # via dataset_dir (repair.jsonl under the dir) — same result
        ex2 = build_correction_prompts(dataset_dir=td)
        assert {e["task_id"] for e in ex2} == {"t1", "t2"}, ex2

    # a missing file yields no examples (no crash)
    assert build_correction_prompts(repair_file=Path(td) / "gone.jsonl") == []
    print("PASS test_build_correction_prompts_yields_and_skips")


def test_regression_penalty_only_counts_passing_to_failing():
    """A genuine regression is baseline-PASS -> new-FAIL. Nothing else is penalized."""
    penalty = 4.0
    # baseline: a passed, b failed. Match by command string.
    baseline = [("check_a", True), ("check_b", False), ("check_c", True)]

    # No regression: a stays passing, c stays passing (b still failing is NOT a regression).
    same = [("check_a", True), ("check_b", False), ("check_c", True)]
    assert regression_penalty(baseline, same, penalty) == 0.0

    # A failing check that stays failing -> NO penalty.
    b_still_fail = [("check_a", True), ("check_b", False), ("check_c", True)]
    assert regression_penalty(baseline, b_still_fail, penalty) == 0.0

    # Improvement: b flips fail->pass -> NOT a regression, no penalty.
    improved = [("check_a", True), ("check_b", True), ("check_c", True)]
    assert regression_penalty(baseline, improved, penalty) == 0.0

    # ONE regression: a flips pass->fail -> penalty*1.
    one_reg = [("check_a", False), ("check_b", False), ("check_c", True)]
    assert regression_penalty(baseline, one_reg, penalty) == penalty

    # TWO regressions: a AND c flip pass->fail -> penalty*2.
    two_reg = [("check_a", False), ("check_b", True), ("check_c", False)]
    assert regression_penalty(baseline, two_reg, penalty) == 2 * penalty

    # A check DROPPED from the new vector counts as no-longer-passing -> a regression.
    dropped = [("check_a", True)]  # check_c (was passing) is gone
    assert regression_penalty(baseline, dropped, penalty) == penalty

    # A brand-new check in `new` that wasn't in baseline is never a regression (baseline never
    # passed it), regardless of its status.
    new_check = [("check_a", True), ("check_b", False), ("check_c", True), ("check_d", False)]
    assert regression_penalty(baseline, new_check, penalty) == 0.0

    # empty baseline -> nothing could regress -> 0.
    assert regression_penalty([], one_reg, penalty) == 0.0
    # penalty magnitude is used (never negative) even if a caller passes a negative penalty.
    assert regression_penalty(baseline, one_reg, -4.0) == 4.0
    print("PASS test_regression_penalty_only_counts_passing_to_failing")


def test_correction_reward_total_subtracts_regression():
    """correction_reward_total = base_total - regression_penalty (never rewards breaking a check)."""
    baseline = [("a", True), ("b", True)]
    penalty = 4.0

    # No regression -> reward is exactly the base verifier score.
    no_reg = [("a", True), ("b", True)]
    assert correction_reward_total(10.0, baseline, no_reg, penalty) == 10.0

    # One regression -> base minus penalty*1.
    one_reg = [("a", True), ("b", False)]
    assert correction_reward_total(10.0, baseline, one_reg, penalty) == 10.0 - penalty

    # Two regressions -> base minus penalty*2 (can go negative — breaking checks is punished).
    both_reg = [("a", False), ("b", False)]
    assert correction_reward_total(2.0, baseline, both_reg, penalty) == 2.0 - 2 * penalty

    # A repair that breaks a baseline-passing check NEVER beats one that doesn't, at equal base.
    kept = correction_reward_total(10.0, baseline, no_reg, penalty)
    broke = correction_reward_total(10.0, baseline, one_reg, penalty)
    assert kept > broke, (kept, broke)
    print("PASS test_correction_reward_total_subtracts_regression")


def test_correction_dry_run_reports_plan():
    """The torch-free CIPO plan: example count, penalty, base_model, out_dir, and reward note."""
    with tempfile.TemporaryDirectory() as td:
        rf = Path(td) / "repair.jsonl"
        _seed_repair(rf)
        cfg = _Cfg(correction_file=str(rf))

        plan = correction_dry_run(cfg)
        assert plan["mode"] == "cipo-dry-run", plan
        assert plan["correction_examples"] == 2, plan  # t3 skipped
        assert plan["regression_penalty"] == 4.0, plan
        assert plan["base_model"].startswith("Qwen/"), plan
        assert plan["out_dir"] == "models/forgeloop-cipo-lora", plan
        assert "rl_task" not in plan  # no task_file given
        # an explicit dataset_dir wins over cfg.correction_file
        plan_dd = correction_dry_run(_Cfg(correction_file="does/not/exist.jsonl"), dataset_dir=td)
        assert plan_dd["correction_examples"] == 2, plan_dd
    print("PASS test_correction_dry_run_reports_plan")


def test_correction_dry_run_validates_rl_task():
    """With a task_file, validate verifier.checks: a task with checks passes, checks-less raises."""
    with tempfile.TemporaryDirectory() as td:
        rf = Path(td) / "repair.jsonl"
        _seed_repair(rf)
        cfg = _Cfg(correction_file=str(rf))

        good = Path(td) / "good.yaml"
        good.write_text(
            "task_id: good-task\nrepo_url: ./x\nverifier:\n  checks:\n    - python test_x.py\n",
            encoding="utf-8")
        plan = correction_dry_run(cfg, task_file=good)
        assert plan["rl_task"] == "good-task", plan
        assert plan["checks"] == ["python test_x.py"], plan

        bad = Path(td) / "bad.yaml"
        bad.write_text("task_id: no-checks\nrepo_url: ./x\n", encoding="utf-8")
        try:
            correction_dry_run(cfg, task_file=bad)
        except ValueError:
            print("PASS test_correction_dry_run_validates_rl_task")
        else:
            raise AssertionError("expected ValueError for an rl-task with no verifier checks")


def main() -> int:
    test_import_is_pure_stdlib_no_torch()
    test_build_correction_prompts_yields_and_skips()
    test_regression_penalty_only_counts_passing_to_failing()
    test_correction_reward_total_subtracts_regression()
    test_correction_dry_run_reports_plan()
    test_correction_dry_run_validates_rl_task()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
