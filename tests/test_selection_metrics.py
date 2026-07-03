"""OFFLINE tests for the selection-lift measurement axis (reward = reality; PURE stdlib core).

Two layers, both grounded in what ACTUALLY EXECUTED:

  1. SYNTHETIC (no sandbox): drive forgeloop/training/selection_metrics.py directly over hand-built
     per-task verdict vectors — the exact shape the bench harness records (each candidate's REAL
     executed pass/fail + the selector's chosen index). We prove:
       * per_task_record computes pass@1 (first candidate), oracle (ANY candidate), selector_solved
         (the pick), and sample_cost = N;
       * selection_efficiency is the recovered fraction of the oracle-over-pass@1 headroom, is 1.0 at
         a perfect selector, 0.0 at a pass@1-equal selector, negative for a harmful one, and None
         ("n/a") when oracle == pass@1 (the zero-denominator guard);
       * earns_cost flags a selector that does NOT beat pass@1 at equal budget.

  2. REAL MINI END-TO-END (LocalSandbox over examples/sample_repo_python): run the bench harness with a
     scripted MockProvider whose N candidates have KNOWN pass/fail, through the REAL verifier, and
     assert the rolled-up report matches the ground truth (oracle solves, the execution selector
     recovers the passing candidate, and it earns its cost over an all-but-one-failing sample set).

  3. PURITY: importing selection_metrics must not drag in torch/numpy (the pure-stdlib contract).

Runnable as `python tests/test_selection_metrics.py` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.training import selection_metrics  # noqa: E402
from forgeloop.training.selection_metrics import (  # noqa: E402
    aggregate_selection_report,
    per_task_record,
    selection_efficiency,
)

SEED = ROOT / "examples" / "sample_repo_python"

# A correct patch (guards empty input) and a wrong one (always None) over the sample repo's verifier.
_CORRECT = json.dumps({"files": {"parser.py":
    "def parse(text):\n    if not text:\n        return None\n    return int(text.split(\",\")[0])\n"}})
_WRONG = json.dumps({"files": {"parser.py": "def parse(text):\n    return None\n"}})
# A no-op (does not change parser.py meaningfully -> still fails the verifier) — another distinct fail.
_WRONG2 = json.dumps({"files": {"parser.py": "def parse(text):\n    return 0\n"}})


# --------------------------------------------------------------------------------------------------
# Layer 1 — synthetic per-task records
# --------------------------------------------------------------------------------------------------

def test_per_task_record_pass_at_1_oracle_and_selector():
    """pass@1 = first candidate; oracle = ANY candidate; selector = the chosen index; cost = N."""
    # candidate 0 FAILS, candidate 2 PASSES -> pass@1 False, oracle True. Selector picks the winner (2).
    rec = per_task_record([False, False, True], selected_index=2, task_id="t1")
    assert rec["pass_at_1"] is False, rec
    assert rec["oracle"] is True, rec
    assert rec["selector_solved"] is True, rec
    assert rec["sample_cost"] == 3, rec
    assert rec["n_candidates"] == 3 and rec["selected_index"] == 2, rec

    # A selector that picks a FAILING candidate (index 0) despite a passing one existing (index 2):
    # oracle stays True but the selector did NOT recover it.
    bad = per_task_record([False, False, True], selected_index=0, task_id="t1")
    assert bad["oracle"] is True and bad["selector_solved"] is False, bad

    # First candidate already passes -> pass@1 True (the free single-shot win).
    easy = per_task_record([True, False], selected_index=0)
    assert easy["pass_at_1"] is True and easy["oracle"] is True, easy

    # Abstain / out-of-range pick -> selector solved nothing (honest reading), oracle unaffected.
    abstain = per_task_record([False, True], selected_index=-1)
    assert abstain["oracle"] is True and abstain["selector_solved"] is False, abstain
    oob = per_task_record([True], selected_index=5)
    assert oob["selector_solved"] is False, oob

    # Empty candidate list -> nothing solved anywhere, zero cost.
    empty = per_task_record([], selected_index=0)
    assert empty["pass_at_1"] is False and empty["oracle"] is False, empty
    assert empty["sample_cost"] == 0 and empty["selector_solved"] is False, empty
    print("PASS test_per_task_record_pass_at_1_oracle_and_selector")


def test_selection_efficiency_ratio_and_zero_denominator_guard():
    """efficiency = (selector - pass@1) / (oracle - pass@1), guarded when oracle == pass@1."""
    # Perfect selector: recovers the whole headroom -> 1.0.
    assert selection_efficiency(0.8, 0.3, 0.8) == 1.0
    # Pass@1-equal selector: recovers none of the headroom -> 0.0.
    assert selection_efficiency(0.3, 0.3, 0.8) == 0.0
    # Halfway: recovered half the gap -> 0.5.
    assert abs(selection_efficiency(0.55, 0.3, 0.8) - 0.5) < 1e-12
    # Harmful selector (worse than the first sample): negative efficiency.
    assert selection_efficiency(0.2, 0.3, 0.8) < 0.0

    # Zero-denominator guard: oracle == pass@1 -> no headroom -> None (rendered "n/a").
    assert selection_efficiency(0.5, 0.5, 0.5) is None
    assert selection_efficiency(1.0, 1.0, 1.0) is None
    assert selection_efficiency(0.0, 0.0, 0.0) is None
    print("PASS test_selection_efficiency_ratio_and_zero_denominator_guard")


def test_aggregate_report_earns_cost_flag_and_efficiency():
    """A selector that beats pass@1 at equal budget earns_cost=True; one that ties earns_cost=False."""
    # 4 tasks. First candidate fails on tasks A,B,C (pass@1 = 1/4); a passing candidate exists on
    # A,B,C,D (oracle = 4/4). A GOOD selector recovers the passing candidate on every solvable task.
    good = [
        per_task_record([False, True], 1, "A"),   # pass@1 F, oracle T, selector T
        per_task_record([False, True], 1, "B"),   # pass@1 F, oracle T, selector T
        per_task_record([False, True], 1, "C"),   # pass@1 F, oracle T, selector T
        per_task_record([True, False], 0, "D"),   # pass@1 T, oracle T, selector T
    ]
    rep = aggregate_selection_report(good)
    assert rep["total"] == 4, rep
    assert abs(rep["pass_at_1_rate"] - 0.25) < 1e-9, rep
    assert abs(rep["oracle_rate"] - 1.0) < 1e-9, rep
    assert abs(rep["selector_rate"] - 1.0) < 1e-9, rep
    assert rep["selection_efficiency"] == 1.0, rep          # recovered the full headroom
    assert rep["earns_cost"] is True, rep
    assert rep["total_sample_cost"] == 8 and rep["avg_sample_cost"] == 2.0, rep  # 4 tasks * N=2
    assert abs(rep["headroom"] - 0.75) < 1e-9, rep

    # A LAZY selector that always takes the first candidate: selector_rate == pass@1 -> earns_cost False.
    lazy = [
        per_task_record([False, True], 0, "A"),   # picks the FAILING first sample
        per_task_record([False, True], 0, "B"),
        per_task_record([False, True], 0, "C"),
        per_task_record([True, False], 0, "D"),
    ]
    lrep = aggregate_selection_report(lazy)
    assert abs(lrep["selector_rate"] - lrep["pass_at_1_rate"]) < 1e-9, lrep
    assert lrep["selection_efficiency"] == 0.0, lrep
    assert lrep["earns_cost"] is False, lrep  # spent N samples, matched the free first one -> not earned
    print("PASS test_aggregate_report_earns_cost_flag_and_efficiency")


def test_aggregate_report_zero_headroom_is_na_not_a_crash():
    """When oracle == pass@1 on every task there is no headroom -> efficiency 'n/a', no divide-by-zero."""
    # First candidate already solves every solvable task -> oracle == pass@1.
    recs = [
        per_task_record([True, False], 0, "A"),   # pass@1 T, oracle T
        per_task_record([False, False], -1, "B"),  # pass@1 F, oracle F (unsolvable)
    ]
    rep = aggregate_selection_report(recs)
    assert abs(rep["oracle_rate"] - rep["pass_at_1_rate"]) < 1e-9, rep
    assert rep["selection_efficiency"] is None, rep
    assert rep["selection_efficiency_str"] == "n/a", rep
    # selector matched pass@1 exactly here -> did not strictly beat it -> earns_cost False.
    assert rep["earns_cost"] is False, rep

    # Empty task set: all-zero rates, efficiency n/a, earns_cost False (no crash).
    empty = aggregate_selection_report([])
    assert empty["total"] == 0 and empty["selection_efficiency_str"] == "n/a", empty
    assert empty["earns_cost"] is False, empty
    print("PASS test_aggregate_report_zero_headroom_is_na_not_a_crash")


# --------------------------------------------------------------------------------------------------
# Layer 2 — REAL mini end-to-end over examples/sample_repo_python (LocalSandbox, real verifier)
# --------------------------------------------------------------------------------------------------

def _task():
    from forgeloop.schemas.task import Task, VerifierSpec
    return Task(
        task_id="sel-bench-task",
        repo_url=str(SEED),
        language="python",
        allowed_paths=["parser.py"],
        forbidden_paths=["test_parser.py"],
        verifier=VerifierSpec(checks=["python test_parser.py"]),
        sandbox="local",
    )


def _scripted_provider(candidate_texts):
    """A MockProvider whose n complete() calls return the given candidate JSON strings in order.

    MockProvider takes response DICTS (it json.dumps them itself); our candidate_texts are already
    JSON strings, so parse them back to dicts first so MockProvider re-emits identical text."""
    from forgeloop.providers.mock import MockProvider
    return MockProvider([json.loads(t) for t in candidate_texts])


def test_real_selection_bench_execution_axis_earns_cost():
    """End-to-end: 3 candidates (2 fail, 1 correct) over the REAL verifier. Oracle solves; the
    execution selector recovers the correct one; pass@1 (a failing first sample) does NOT — so the
    selector strictly beats pass@1 and earns its cost. Every verdict is a real verifier execution."""
    from forgeloop.bench_select import run_selection_bench

    with tempfile.TemporaryDirectory() as td:
        task = _task()
        # First sample FAILS, third is CORRECT -> pass@1 fails, oracle passes, execution selector wins.
        provider = _scripted_provider([_WRONG, _WRONG2, _CORRECT])
        report = run_selection_bench([task], n=3, select_mode="execution", provider=provider,
                                     run_dir_root=Path(td), log=lambda m: None)

        assert report["total"] == 1, report
        assert report["n"] == 3 and report["select_mode"] == "execution", report
        t = report["tasks"][0]
        assert t["pass_at_1"] is False, t          # the first scripted sample really fails the verifier
        assert t["oracle"] is True, t              # the correct candidate really passes
        assert t["selector_solved"] is True, t     # execution ranking recovered the passing candidate
        assert t["sample_cost"] == 3, t

        assert report["pass_at_1_rate"] == 0.0, report
        assert report["oracle_rate"] == 1.0, report
        assert report["selector_rate"] == 1.0, report
        assert report["selection_efficiency"] == 1.0, report  # recovered the full headroom
        assert report["earns_cost"] is True, report
    print("PASS test_real_selection_bench_execution_axis_earns_cost")


def test_real_selection_bench_all_fail_has_no_headroom():
    """If every candidate FAILS the real verifier, oracle == pass@1 == 0 -> no headroom, efficiency
    'n/a', earns_cost False. The selector can never fake a green that reality did not produce."""
    from forgeloop.bench_select import run_selection_bench

    with tempfile.TemporaryDirectory() as td:
        task = _task()
        provider = _scripted_provider([_WRONG, _WRONG2])  # both fail
        report = run_selection_bench([task], n=2, select_mode="execution", provider=provider,
                                     run_dir_root=Path(td), log=lambda m: None)
        t = report["tasks"][0]
        assert t["oracle"] is False and t["pass_at_1"] is False, t
        assert t["selector_solved"] is False, t
        assert report["oracle_rate"] == 0.0 and report["pass_at_1_rate"] == 0.0, report
        assert report["selection_efficiency"] is None, report
        assert report["selection_efficiency_str"] == "n/a", report
        assert report["earns_cost"] is False, report
    print("PASS test_real_selection_bench_all_fail_has_no_headroom")


def test_real_selection_bench_signature_axis_recovers_passing_candidate():
    """The SIGNATURE selector clusters on the executed per-check signature and picks from the all-passed
    cluster; over a real verifier it recovers the correct candidate exactly like the execution axis."""
    from forgeloop.bench_select import run_selection_bench

    with tempfile.TemporaryDirectory() as td:
        task = _task()
        provider = _scripted_provider([_WRONG, _CORRECT])  # pass@1 fails, oracle passes
        report = run_selection_bench([task], n=2, select_mode="signature", provider=provider,
                                     run_dir_root=Path(td), log=lambda m: None)
        assert report["select_mode"] == "signature", report
        t = report["tasks"][0]
        assert t["pass_at_1"] is False and t["oracle"] is True, t
        assert t["selector_solved"] is True, t  # signature picked the all-passed candidate
        assert report["earns_cost"] is True, report
    print("PASS test_real_selection_bench_signature_axis_recovers_passing_candidate")


# --------------------------------------------------------------------------------------------------
# Layer 3 — purity
# --------------------------------------------------------------------------------------------------

def test_import_is_pure_stdlib_no_torch():
    """selection_metrics must import with ZERO ML deps — no torch, no numpy dragged in.

    Checked in a FRESH interpreter so the result is independent of whatever another test in the same
    pytest process may already have imported (copied from tests/test_reward_dense.py)."""
    import subprocess

    probe = (
        "import sys; "
        "from forgeloop.training import selection_metrics; "
        "assert 'torch' not in sys.modules, 'selection_metrics import pulled in torch (must be pure stdlib)'; "
        "assert 'numpy' not in sys.modules, 'selection_metrics import pulled in numpy (must be pure stdlib)'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "selection_metrics import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def main() -> int:
    test_import_is_pure_stdlib_no_torch()
    test_per_task_record_pass_at_1_oracle_and_selector()
    test_selection_efficiency_ratio_and_zero_denominator_guard()
    test_aggregate_report_earns_cost_flag_and_efficiency()
    test_aggregate_report_zero_headroom_is_na_not_a_crash()
    test_real_selection_bench_execution_axis_earns_cost()
    test_real_selection_bench_all_fail_has_no_headroom()
    test_real_selection_bench_signature_axis_recovers_passing_candidate()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
