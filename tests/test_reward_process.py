"""OFFLINE unit tests for execution-derived PROCESS reward (Batch-9 Upgrade 1).

PURE stdlib target: forgeloop/training/reward_process.py imports only `json` + `math`, so these
tests run with ZERO ML deps (no torch/numpy). We drive them over synthetic per-check vectors and a
synthetic runs/<id>/trajectory.json whose shape matches exactly what store.py writes (Attempt.checks
= list of CheckResult dicts {command, exit_code, is_setup, is_hidden}) so the data path is exercised
against the real on-disk contract.

What we prove (all grounded in what "executed"):
  * passed_count counts only NON-SETUP passing checks.
  * progress_delta counts newly-passed MINUS newly-failed (regressed), matched by command.
  * a MONOTONE improving repair chain yields non-decreasing cumulative progress and positive
    per-attempt credit; a REGRESSING attempt gets negative credit.
  * process_credit is ALWAYS strictly below the all-pass anchor (mirrors the reward_dense anchor
    test) — a full-progress attempt at max cap still can't rival passing.
  * attempt 0 -> 0.0 (no predecessor).
  * a synthetic trajectory dir -> build_process_rows yields the expected credited rows; a missing dir
    -> []; both-None -> [].
  * import boundary: importing reward_process does NOT drag in torch (subprocess purity).

Runnable as `python tests/test_reward_process.py` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.training import reward_process  # noqa: E402
from forgeloop.training.reward_process import (  # noqa: E402
    all_pass_anchor,
    build_process_rows,
    passed_count,
    process_credit,
    process_dry_run,
    progress_delta,
)


def test_import_is_pure_stdlib_no_torch():
    """reward_process must be importable with zero ML deps — importing it must not drag in torch.

    Checked in a FRESH interpreter so the result is independent of whatever another test in the same
    pytest process may have already imported. A clean subprocess is the honest test of the purity
    contract (copied from tests/test_reward_dense.py::test_import_is_pure_stdlib_no_torch)."""
    import subprocess

    probe = (
        "import sys; "
        "from forgeloop.training import reward_process; "
        "assert 'torch' not in sys.modules, 'reward_process import pulled in torch (must be pure stdlib)'; "
        "assert 'numpy' not in sys.modules, 'reward_process import pulled in numpy (must be pure stdlib)'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "reward_process import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def test_passed_count_ignores_setup():
    """passed_count counts only NON-SETUP passing checks, over both contract shapes."""
    # (command, passed) tuples (RewardResult.per_check) — no setup notion in the 2-tuple shape.
    assert passed_count([("a", True), ("b", False), ("c", True)]) == 2
    assert passed_count([]) == 0
    assert passed_count([("a", False), ("b", False)]) == 0

    # CheckResult-like dicts: a passing SETUP check must NOT be counted (it is a fixture).
    dicts = [
        {"command": "setup", "exit_code": 0, "is_setup": True},   # passing but setup -> excluded
        {"command": "t1", "exit_code": 0, "is_setup": False},     # passing graded check
        {"command": "t2", "exit_code": 1, "is_setup": False},     # failing graded check
    ]
    assert passed_count(dicts) == 1
    # exit_code-derived passed (no explicit `passed` key), with is_setup=None (serializes as null).
    assert passed_count([{"command": "t1", "exit_code": 0, "is_setup": None}]) == 1
    print("PASS test_passed_count_ignores_setup")


def test_progress_delta_counts_newly_passed_minus_newly_failed():
    """delta = (# checks that went fail->pass) minus (# checks that went pass->fail), by command."""
    prev = [("a", False), ("b", False), ("c", True)]
    # a: fail->pass (+1); b: still failing (0); c: pass->fail REGRESSION (-1). net 0.
    cur_mixed = [("a", True), ("b", False), ("c", False)]
    assert progress_delta(prev, cur_mixed) == 0

    # pure progress: two newly passing, none broken.
    assert progress_delta([("a", False), ("b", False)], [("a", True), ("b", True)]) == 2
    # pure regression: one broken, none gained.
    assert progress_delta([("a", True), ("b", True)], [("a", True), ("b", False)]) == -1
    # no change.
    assert progress_delta([("a", True)], [("a", True)]) == 0
    # for a fixed check set, delta == passed_count(cur) - passed_count(prev).
    p = [("a", True), ("b", False), ("c", False)]
    c = [("a", True), ("b", True), ("c", True)]
    assert progress_delta(p, c) == passed_count(c) - passed_count(p) == 2

    # a check that first APPEARS already passing is progress; one that vanishes after passing regresses.
    assert progress_delta([("a", True)], [("a", True), ("b", True)]) == 1
    assert progress_delta([("a", True), ("b", True)], [("a", True)]) == -1
    print("PASS test_progress_delta_counts_newly_passed_minus_newly_failed")


def test_monotone_improving_chain_gives_positive_credit_and_rising_progress():
    """An improving repair chain: each attempt passes MORE checks -> positive per-attempt credit and
    non-decreasing cumulative passed-count."""
    # 3 checks. attempt0 passes 0, attempt1 passes 1, attempt2 passes 2, attempt3 passes all 3.
    chain = [
        [("a", False), ("b", False), ("c", False)],
        [("a", True), ("b", False), ("c", False)],
        [("a", True), ("b", True), ("c", False)],
        [("a", True), ("b", True), ("c", True)],
    ]
    credits = process_credit(chain, cap=1.5, regression_penalty=1.0)
    assert len(credits) == len(chain)
    assert credits[0] == 0.0, credits  # attempt 0 has no predecessor
    # every subsequent attempt made exactly one more check pass -> strictly positive credit.
    assert all(c > 0.0 for c in credits[1:]), credits
    # cumulative passed-count is non-decreasing along the chain.
    counts = [passed_count(v) for v in chain]
    assert counts == sorted(counts) and counts[-1] == 3, counts
    # each per-attempt credit stays within the cap bound.
    assert all(-1.5 <= c <= 1.5 for c in credits), credits
    print("PASS test_monotone_improving_chain_gives_positive_credit_and_rising_progress")


def test_regressing_attempt_gets_negative_credit():
    """An attempt that BREAKS a previously-passing check earns negative process credit; the
    regression_penalty makes that penalty at least as large in magnitude as equal forward progress."""
    # attempt1 improves (+1), attempt2 regresses (-1 vs attempt1).
    chain = [
        [("a", False), ("b", False)],
        [("a", True), ("b", False)],   # +1 vs prev
        [("a", False), ("b", False)],  # -1 vs prev (broke a)
    ]
    credits = process_credit(chain, cap=1.5, regression_penalty=1.0)
    assert credits[1] > 0.0 and credits[2] < 0.0, credits
    # symmetric penalty at rp=1.0: same |delta|/N -> equal magnitude.
    assert abs(credits[1]) == abs(credits[2]), credits

    # a HIGHER regression_penalty makes the regression strictly harsher (more negative), still clamped.
    harsh = process_credit(chain, cap=1.5, regression_penalty=3.0)
    assert harsh[2] < credits[2] or harsh[2] == -1.5, harsh  # more negative, or clamped at -cap
    assert harsh[2] >= -1.5, harsh  # never breaches -cap
    assert harsh[1] == credits[1], harsh  # the positive side is unaffected by the penalty
    print("PASS test_regressing_attempt_gets_negative_credit")


def test_process_credit_is_strictly_below_all_pass_anchor():
    """The anchor (mirrors reward_dense's VeRPO test): the MOST any attempt's process credit can be
    is `cap`, and `cap` is required strictly below the all-pass outcome bonus. So process progress can
    never rival or exceed passing — it is only a tie-breaker among non-all-pass attempts."""
    anchor = all_pass_anchor()  # 10.0 == RewardWeights.all_pass
    cap = 1.5  # the small default; strictly below the anchor

    # Worst case for the bound: a jump from all-failing to ALL-passing (max possible forward delta).
    chain = [
        [(f"c{i}", False) for i in range(8)],
        [(f"c{i}", True) for i in range(8)],
    ]
    credits = process_credit(chain, cap=cap, regression_penalty=1.0)
    max_credit = max(credits)
    assert max_credit <= cap, (max_credit, cap)
    # THE ANCHOR INVARIANT: the biggest process credit is strictly below the all-pass bonus.
    assert max_credit < anchor, (max_credit, anchor)

    # And the worst regression at a large regression_penalty still cannot exceed the cap in magnitude,
    # so |credit| < anchor on both sides — process credit can never reorder a correct patch below one.
    worst = process_credit(
        [[(f"c{i}", True) for i in range(8)], [(f"c{i}", False) for i in range(8)]],
        cap=cap, regression_penalty=100.0)
    assert min(worst) >= -cap, worst
    assert abs(min(worst)) < anchor, (worst, anchor)

    # A pathological oversized cap is still just `cap` here (this module bounds by cap; the trainer/
    # combine is where cap<all_pass is *enforced*) — assert the documented contract: with cap kept
    # below the anchor (the config default), the invariant holds. A caller must keep cap < anchor.
    small = process_credit(chain, cap=0.5, regression_penalty=1.0)
    assert max(small) <= 0.5 < anchor, small
    print("PASS test_process_credit_is_strictly_below_all_pass_anchor")


def test_attempt_zero_is_zero_and_edge_cases():
    """Attempt 0 always 0.0; empty/short inputs never raise; an empty check set -> 0 credit."""
    assert process_credit([]) == []
    assert process_credit([[("a", False)]]) == [0.0]  # single attempt -> only the zero attempt-0
    # two EMPTY vectors -> no checks -> 0 credit (no division by zero).
    assert process_credit([[], []]) == [0.0, 0.0]
    # cap clamped non-negative.
    assert process_credit([[("a", False)], [("a", True)]], cap=-5.0) == [0.0, 0.0]
    print("PASS test_attempt_zero_is_zero_and_edge_cases")


def _seed_trajectory(runs_dir: Path, task_id: str = "python-empty-input") -> None:
    """Write a synthetic runs/<id>/trajectory.json with the EXACT shape store.py::save_run emits:
    an improving 2-attempt repair chain (attempt 0 fails the check, attempt 1 passes it). `is_hidden`
    is serialized as null (as real runs do) to exercise the None-tolerant reader."""
    run_dir = runs_dir / task_id / "run1"
    run_dir.mkdir(parents=True, exist_ok=True)
    traj = {
        "task_id": task_id,
        "status": "failed_then_passed",
        "attempts": [
            {
                "attempt_id": "a0", "index": 0, "model": "mock", "agent_role": "coder",
                "patch": "--- broken ---", "verdict": "failed", "failure_type": "test_failure",
                "checks": [
                    # a passing SETUP fixture that must be ignored, plus the failing graded check.
                    {"command": "pip install -e .", "exit_code": 0, "is_setup": True,
                     "is_hidden": None},
                    {"command": "python test_parser.py", "exit_code": 1, "is_setup": False,
                     "is_hidden": None},
                ],
            },
            {
                "attempt_id": "a1", "index": 1, "model": "mock", "agent_role": "coder",
                "patch": "--- fixed ---", "verdict": "passed", "failure_type": None,
                "checks": [
                    {"command": "pip install -e .", "exit_code": 0, "is_setup": True,
                     "is_hidden": None},
                    {"command": "python test_parser.py", "exit_code": 0, "is_setup": False,
                     "is_hidden": None},
                ],
            },
        ],
    }
    (run_dir / "trajectory.json").write_text(json.dumps(traj, indent=2), encoding="utf-8")


def test_build_process_rows_from_trajectory_dir():
    """A synthetic runs dir with an improving chain -> the expected credited rows (attempt 0 credit 0
    with delta 0; attempt 1 delta +1 and positive credit; setup check excluded from n_checks)."""
    with tempfile.TemporaryDirectory() as td:
        runs = Path(td) / "runs"
        _seed_trajectory(runs)
        rows = build_process_rows(runs_dir=runs, cap=1.5, regression_penalty=1.0)

    assert len(rows) == 2, rows
    r0, r1 = rows
    assert r0["task_id"] == "python-empty-input" and r0["attempt_index"] == 0, r0
    assert r0["progress_delta"] == 0 and r0["process_credit"] == 0.0, r0
    # the setup check is excluded -> exactly one graded check tracked.
    assert r0["n_checks"] == 1 and r0["passed_count"] == 0, r0
    assert r1["attempt_index"] == 1, r1
    assert r1["progress_delta"] == 1, r1                 # the graded check went fail->pass
    assert r1["process_credit"] > 0.0, r1                # positive process credit for real progress
    assert r1["n_checks"] == 1 and r1["passed_count"] == 1, r1
    assert r1["verdict"] == "passed", r1
    assert r1.get("patch") == "--- fixed ---", r1        # patch carried through
    print("PASS test_build_process_rows_from_trajectory_dir")


def test_build_process_rows_from_repair_jsonl():
    """The COARSE fallback: a dataset dir with repair.jsonl -> one credited fixed-side row per
    recovered pair (delta +1 and positive credit when fixed_passed)."""
    with tempfile.TemporaryDirectory() as td:
        dd = Path(td) / "dataset"
        dd.mkdir(parents=True, exist_ok=True)
        (dd / "repair.jsonl").write_text("\n".join(json.dumps(r) for r in [
            {"task_id": "t1", "kind": "repair", "failure_type": "test_failure",
             "broken_patch": "b", "verifier_error": "AssertionError",
             "fixed_patch": "f", "fixed_passed": True},
            {"task_id": "t2", "kind": "repair", "failure_type": "type_error",
             "broken_patch": "b2", "verifier_error": "TypeError",
             "fixed_patch": "f2", "fixed_passed": False},  # fix did NOT verify -> no progress
        ]) + "\n", encoding="utf-8")
        rows = build_process_rows(dataset_dir=dd, cap=1.5, regression_penalty=1.0)

    assert len(rows) == 2, rows
    by_task = {r["task_id"]: r for r in rows}
    assert by_task["t1"]["progress_delta"] == 1 and by_task["t1"]["process_credit"] > 0.0, rows
    assert by_task["t1"]["source"] == "repair" and by_task["t1"].get("patch") == "f", rows
    # a non-verifying fix recovered nothing -> delta 0, credit 0.
    assert by_task["t2"]["progress_delta"] == 0 and by_task["t2"]["process_credit"] == 0.0, rows
    print("PASS test_build_process_rows_from_repair_jsonl")


def test_missing_dir_and_both_none_return_empty():
    """build_process_rows never raises on a missing dir -> []; both-None -> [] (nothing to read)."""
    assert build_process_rows(runs_dir="does/not/exist") == []
    assert build_process_rows(dataset_dir="also/missing") == []
    assert build_process_rows(dataset_dir="x", runs_dir="y") == []
    assert build_process_rows() == []  # both None
    print("PASS test_missing_dir_and_both_none_return_empty")


def test_process_dry_run_plan():
    """process_dry_run returns a torch-free plan with row/traj counts, credit stats, and the anchor
    (so the anchor invariant max|credit| < all_pass_anchor is auditable straight from the plan)."""
    with tempfile.TemporaryDirectory() as td:
        runs = Path(td) / "runs"
        _seed_trajectory(runs)

        class _Cfg:
            process_cap = 1.5
            process_regression_penalty = 2.0

        plan = process_dry_run(_Cfg(), runs_dir=runs)

    assert plan["mode"] == "process-dry-run", plan
    assert plan["n_rows"] == 2 and plan["n_trajectories"] == 1, plan
    assert plan["n_progress_rows"] == 1, plan  # exactly one attempt moved the check vector
    assert plan["cap"] == 1.5 and plan["regression_penalty"] == 2.0, plan
    assert plan["all_pass_anchor"] == all_pass_anchor() == 10.0, plan
    # the anchor invariant, straight from the plan: the largest credit is strictly below the anchor.
    assert plan["credit_stats"]["max"] < plan["all_pass_anchor"], plan
    assert plan["credit_stats"]["max"] <= plan["cap"], plan

    # a None cfg still yields a valid plan on default cap; a missing runs dir -> zero rows.
    empty = process_dry_run(None, runs_dir="nope/missing")
    assert empty["n_rows"] == 0 and empty["n_trajectories"] == 0, empty
    assert empty["credit_stats"] == {"min": 0.0, "max": 0.0, "mean": 0.0}, empty
    print("PASS test_process_dry_run_plan")


def main() -> int:
    test_import_is_pure_stdlib_no_torch()
    test_passed_count_ignores_setup()
    test_progress_delta_counts_newly_passed_minus_newly_failed()
    test_monotone_improving_chain_gives_positive_credit_and_rising_progress()
    test_regressing_attempt_gets_negative_credit()
    test_process_credit_is_strictly_below_all_pass_anchor()
    test_attempt_zero_is_zero_and_edge_cases()
    test_build_process_rows_from_trajectory_dir()
    test_build_process_rows_from_repair_jsonl()
    test_missing_dir_and_both_none_return_empty()
    test_process_dry_run_plan()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
