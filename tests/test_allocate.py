"""OFFLINE tests for ADAPTIVE test-time compute allocation (Snell 2408.03314).

PURE-stdlib target: forgeloop/training/allocate.py's allocation math imports only `math` (+ the
pure curriculum.frontier_weight), so the arithmetic runs with ZERO ML deps. We prove the SELECTION
LOGIC over controlled pass-rates (no diverse LLM needed on the dev box) and then run one mini
end-to-end over a real LocalSandbox with synthetic candidate patches — every candidate scored by the
REAL verifier, never a model.

What we prove (all grounded in EXECUTED pass-rates):
  * allocate_budget: a FRONTIER task (rho~0.5) draws strictly MORE of the remaining budget than a
    SATURATED (rho==1) or DEAD (rho==0) task; every task keeps >= n0 (its probe floor); total spent
    <= total_budget; degenerate all-saturated / all-dead cases force-feed no extra (everyone floors).
  * dead_floor: lifts a dead task above a saturated one (optional exploration), still below frontier.
  * run_allocated_bench: a real-LocalSandbox end-to-end where a frontier task (candidate provider
    yields a wrong-then-correct mix) gets a bigger allocation than a saturated task (always correct)
    and both are SOLVED by the real verifier; samples_spent <= total_budget; the fixed-k comparison
    is reported at the same total spend.
  * import boundary: importing allocate does NOT drag in torch/numpy.

Runnable as `python tests/test_allocate.py` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.schemas.task import Task, VerifierSpec  # noqa: E402
from forgeloop.training.allocate import allocate_budget, run_allocated_bench  # noqa: E402

SEED = ROOT / "examples" / "sample_repo_python"

# A correct patch (guards empty input) and a wrong one (crashes on ""), same shape as test_select.py.
_CORRECT = json.dumps({"files": {"parser.py":
    "def parse(text):\n    if not text:\n        return None\n    return int(text.split(\",\")[0])\n"}})
_WRONG = json.dumps({"files": {"parser.py": "def parse(text):\n    return None\n"}})


def test_import_is_pure_stdlib_no_torch():
    """allocate's math core must import with zero ML deps — importing it must not drag in torch.

    Checked in a FRESH interpreter so the result is independent of whatever another test in the same
    pytest process may have already imported. Imports ONLY allocate and asserts torch/numpy never
    landed in that process's sys.modules (the run_allocated_bench heavy imports are lazy)."""
    import subprocess

    probe = (
        "import sys; "
        "from forgeloop.training import allocate; "
        "assert 'torch' not in sys.modules, 'allocate import pulled in torch (must be pure stdlib)'; "
        "assert 'numpy' not in sys.modules, 'allocate import pulled in numpy (must be pure stdlib)'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "allocate import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def test_frontier_task_gets_more_of_remaining_budget():
    """The core Snell claim: with spare budget, a frontier task outdraws saturated/dead ones."""
    rates = {"frontier": 0.5, "saturated": 1.0, "dead": 0.0}
    n0 = 2
    total = 30  # 3 tasks * n0=6 probe; 24 spare to distribute
    alloc = allocate_budget(rates, total_budget=total, n0=n0)

    # Every task keeps at least its probe floor.
    assert all(v >= n0 for v in alloc.values()), alloc
    # Total spent never exceeds the budget.
    assert sum(alloc.values()) <= total, (sum(alloc.values()), total)
    # The frontier task (rho=0.5, max informativeness) draws strictly more than either saturated or
    # dead (both have frontier_weight 0 -> only the probe floor).
    assert alloc["frontier"] > alloc["saturated"], alloc
    assert alloc["frontier"] > alloc["dead"], alloc
    # Saturated & dead, having zero weight, keep exactly n0 (no spare force-fed onto them).
    assert alloc["saturated"] == n0, alloc
    assert alloc["dead"] == n0, alloc
    # Essentially all the spare landed on the sole frontier task.
    assert alloc["frontier"] == total - n0 * 2, alloc  # 30 - 2*2 = 26
    print("PASS test_frontier_task_gets_more_of_remaining_budget")


def test_more_informative_frontier_outdraws_a_less_informative_one():
    """Among two frontier tasks, the one nearer rho=0.5 (more informative) gets more samples."""
    rates = {"near_half": 0.5, "near_edge": 0.9}  # 4*.5*.5=1.0  vs  4*.9*.1=0.36
    alloc = allocate_budget(rates, total_budget=100, n0=2)
    assert alloc["near_half"] > alloc["near_edge"], alloc
    assert sum(alloc.values()) <= 100
    print("PASS test_more_informative_frontier_outdraws_a_less_informative_one")


def test_all_saturated_and_all_dead_force_feed_no_extra():
    """Degenerate cases: no learnable frontier -> everyone keeps the floor, spare untouched."""
    n0 = 3
    all_sat = allocate_budget({"a": 1.0, "b": 1.0}, total_budget=50, n0=n0)
    assert all(v == n0 for v in all_sat.values()), all_sat
    assert sum(all_sat.values()) == n0 * 2, all_sat  # spare not force-fed onto uninformative tasks

    all_dead = allocate_budget({"a": 0.0, "b": 0.0}, total_budget=50, n0=n0)
    assert all(v == n0 for v in all_dead.values()), all_dead

    # dead_floor lets dead tasks draw a sliver (exploration) — still below a real frontier task.
    explored = allocate_budget({"dead": 0.0, "frontier": 0.5}, total_budget=40, n0=2,
                               dead_floor=0.1)
    assert explored["dead"] > 2, explored          # got some exploration budget
    assert explored["frontier"] > explored["dead"], explored  # frontier still dominates
    assert sum(explored.values()) <= 40
    print("PASS test_all_saturated_and_all_dead_force_feed_no_extra")


def test_budget_too_small_returns_probe_floor_and_respects_cap():
    """If the budget can't cover the floors, every task still gets its floor; max_per_task caps."""
    empty = allocate_budget({}, total_budget=100, n0=2)
    assert empty == {}, empty

    tiny = allocate_budget({"a": 0.5, "b": 0.5}, total_budget=1, n0=2)  # floor 2 each > budget
    assert tiny == {"a": 2, "b": 2}, tiny  # can't spend fewer than the probe count

    capped = allocate_budget({"f": 0.5, "s": 1.0}, total_budget=1000, n0=2, max_per_task=5)
    assert all(v <= 5 for v in capped.values()), capped
    assert capped["f"] == 5, capped  # frontier hits the ceiling
    print("PASS test_budget_too_small_returns_probe_floor_and_respects_cap")


def test_min_per_task_never_overspends_budget_on_its_own():
    """REGRESSION (Batch-5 finding #2): a caller-supplied min_per_task must NOT push sum > budget.

    Previously floor=max(min_per_task, n0) was applied unconditionally, so
    allocate_budget({'a':0.5,'b':0.5}, total_budget=3, n0=1, min_per_task=4) returned {'a':4,'b':4}
    (sum 8 > 3), silently breaking the documented "total spent <= total_budget" invariant. min_per_task
    is now clamped to what the budget affords per task (total_budget // T) — never below n0 — so the
    floors always fit whenever the budget covers the probes (n0*T <= total_budget)."""
    # The exact case the reviewer probed: budget 3, 2 tasks, n0 1, min_per_task 4 (too big to fit).
    alloc = allocate_budget({"a": 0.5, "b": 0.5}, total_budget=3, n0=1, min_per_task=4)
    assert sum(alloc.values()) <= 3, alloc            # invariant now HOLDS (was 8 > 3)
    assert all(v >= 1 for v in alloc.values()), alloc  # never below the probe count n0

    # When the budget DOES cover the requested floor, min_per_task is honored in full.
    roomy = allocate_budget({"a": 0.5, "b": 0.5}, total_budget=100, n0=1, min_per_task=10)
    assert all(v >= 10 for v in roomy.values()), roomy   # floor respected because budget affords it
    assert sum(roomy.values()) <= 100, roomy

    # min_per_task is never allowed to drop BELOW the probe count n0 (that count was really spent).
    below = allocate_budget({"a": 0.5, "b": 0.5}, total_budget=100, n0=5, min_per_task=1)
    assert all(v >= 5 for v in below.values()), below

    # The honest n0-overspend path is unchanged: with NO min_per_task and a budget below n0*T, every
    # task still gets its probe count n0 even though the sum exceeds the (too-small) budget — that is
    # the probe cost the caller already paid, and the invariant is explicitly scoped to budget>=n0*T.
    probed = allocate_budget({"a": 0.5, "b": 0.5}, total_budget=1, n0=2)
    assert probed == {"a": 2, "b": 2}, probed
    print("PASS test_min_per_task_never_overspends_budget_on_its_own")


# --- Mini real-LocalSandbox end-to-end (synthetic candidates, REAL verifier) ---------------------

def _task(task_id: str) -> Task:
    return Task(
        task_id=task_id,
        repo_url=str(SEED),
        language="python",
        allowed_paths=["parser.py"],
        forbidden_paths=["test_parser.py"],
        verifier=VerifierSpec(checks=["python test_parser.py"]),
        sandbox="local",
    )


class _ScriptedCandidates:
    """A model-free candidate provider: per task_id, cycle a scripted list of completion strings.

    Emulates a diverse LLM's samples with CONTROLLED patches so the SELECTION LOGIC is tested on the
    dev box (no real LLM available). Every returned string is a real patch the REAL verifier scores.
    """

    def __init__(self, scripts: dict):
        self._scripts = scripts

    def __call__(self, task, n):
        seq = self._scripts[task.task_id]
        return [seq[i % len(seq)] for i in range(n)]


def test_run_allocated_bench_end_to_end_real_sandbox():
    """Real LocalSandbox, real verifier, synthetic candidates. A frontier task (wrong-then-correct
    mix) draws more budget than a saturated task (always correct); both end up SOLVED; total spent
    stays within budget; the fixed-k comparison is reported."""
    scripts = {
        # saturated: every probe candidate is correct -> rho=1.0 -> keeps only its probe floor.
        "sat-task": [_CORRECT, _CORRECT],
        # frontier: alternates wrong/correct -> ~0.5 pass-rate at the probe -> draws the spare.
        "front-task": [_WRONG, _CORRECT, _WRONG, _CORRECT, _WRONG, _CORRECT],
    }
    provider = _ScriptedCandidates(scripts)
    task_files = [_task("sat-task"), _task("front-task")]

    with tempfile.TemporaryDirectory() as td:
        report = run_allocated_bench(
            task_files, candidate_provider=provider, total_budget=12, n0=2,
            run_dir_root=Path(td) / "runs", log=lambda m: None,
        )

    assert report["total"] == 2, report
    by_id = {r["task_id"]: r for r in report["tasks"]}

    # Executed pass-rates came out as expected from the probe round.
    assert by_id["sat-task"]["pass_rate_probe"] == 1.0, by_id["sat-task"]
    assert 0.0 < by_id["front-task"]["pass_rate_probe"] < 1.0, by_id["front-task"]

    # The frontier task was allocated MORE real executions than the saturated one.
    assert by_id["front-task"]["allocated"] > by_id["sat-task"]["allocated"], report["allocated"]
    # Saturated keeps only its probe floor (weight 0).
    assert by_id["sat-task"]["allocated"] == 2, by_id["sat-task"]

    # Both tasks are SOLVED by the REAL verifier (saturated in-probe, frontier within its budget).
    assert by_id["sat-task"]["solved"] is True, by_id["sat-task"]
    assert by_id["sat-task"]["solved_in_probe"] is True, by_id["sat-task"]
    assert by_id["front-task"]["solved"] is True, by_id["front-task"]

    # Budget is respected and the comparison block is present & consistent.
    assert report["samples_spent_total"] <= report["total_budget"], report
    assert report["solved_total"] == 2, report
    comp = report["comparison"]
    assert comp["allocated"]["solved"] == report["solved_total"], comp
    assert comp["allocated"]["samples"] == report["samples_spent_total"], comp
    assert comp["fixed_k"]["k"] == report["total_budget"] // report["total"], comp

    # The report round-trips as JSON (json-serializable contract).
    json.dumps(report)
    print("PASS test_run_allocated_bench_end_to_end_real_sandbox")


class _CountingCandidates:
    """Wrap a candidate provider and total every completion string it hands out (== 1 real execution
    downstream). Lets a test assert exactly how many real executions a bench performed."""

    def __init__(self, inner):
        self._inner = inner
        self.total_produced = 0

    def __call__(self, task, n):
        out = list(self._inner(task, n))
        self.total_produced += len(out)
        return out


def test_fixed_k_comparison_cost_is_explicit_and_skippable():
    """REGRESSION (Batch-5 finding #1): the fixed-k baseline is a SECOND real-execution pool run on
    top of the adaptive spend (~2x total), so its cost must be VISIBLE in the report, and there must
    be an OFF-switch that runs only the adaptive half.

    We count every candidate produced (each == one real execution scored by the REAL verifier):
      * default: comparison.fixed_k.samples > 0 and total real executions
        == samples_spent_total + comparison.fixed_k.samples  (the honest ~2x, now documented);
      * skip_fixed_k_comparison=True: comparison.fixed_k is {skipped:True, samples:0}, NO fixed-k
        execution is performed, and total real executions == samples_spent_total (the advertised N).
    Reward=reality is untouched either way — the winner/verdicts still come from the real verifier."""
    scripts = {
        "sat-task": [_CORRECT, _CORRECT],
        "front-task": [_WRONG, _CORRECT, _WRONG, _CORRECT, _WRONG, _CORRECT],
    }
    task_files = [_task("sat-task"), _task("front-task")]

    # --- default: baseline runs; its extra real-execution cost is reported, not hidden. ----------
    counting_default = _CountingCandidates(_ScriptedCandidates(scripts))
    with tempfile.TemporaryDirectory() as td:
        rep = run_allocated_bench(
            task_files, candidate_provider=counting_default, total_budget=12, n0=2,
            run_dir_root=Path(td) / "runs", log=lambda m: None,
        )
    fk = rep["comparison"]["fixed_k"]
    assert fk.get("skipped") is False, fk
    assert fk["samples"] > 0, fk  # the baseline really executed a pool of its own
    # Every produced candidate is one real execution: total == adaptive spend + fixed-k baseline.
    assert counting_default.total_produced == rep["samples_spent_total"] + fk["samples"], (
        counting_default.total_produced, rep["samples_spent_total"], fk["samples"])
    # And that total is ROUGHLY 2x the nominal adaptive budget (the honest cost the docs now state).
    assert counting_default.total_produced > rep["total_budget"], counting_default.total_produced

    # --- skip: adaptive-only; no second pool; total real executions == the advertised budget. -----
    counting_skip = _CountingCandidates(_ScriptedCandidates(scripts))
    with tempfile.TemporaryDirectory() as td:
        rep2 = run_allocated_bench(
            task_files, candidate_provider=counting_skip, total_budget=12, n0=2,
            skip_fixed_k_comparison=True, run_dir_root=Path(td) / "runs", log=lambda m: None,
        )
    fk2 = rep2["comparison"]["fixed_k"]
    assert fk2["skipped"] is True, fk2
    assert fk2["samples"] == 0 and fk2["solved"] is None, fk2
    # NO fixed-k executions happened: everything produced was the adaptive spend only.
    assert counting_skip.total_produced == rep2["samples_spent_total"], (
        counting_skip.total_produced, rep2["samples_spent_total"])
    assert rep2["samples_spent_total"] <= rep2["total_budget"], rep2
    # Off-switch changes ONLY the baseline: the adaptive result (solved + spend) is identical.
    assert rep2["solved_total"] == rep["solved_total"], (rep2["solved_total"], rep["solved_total"])
    assert rep2["samples_spent_total"] == rep["samples_spent_total"], rep2

    # Both reports round-trip as JSON (skipped=True / solved=None are serializable).
    json.dumps(rep)
    json.dumps(rep2)
    print("PASS test_fixed_k_comparison_cost_is_explicit_and_skippable")


def main() -> int:
    test_import_is_pure_stdlib_no_torch()
    test_frontier_task_gets_more_of_remaining_budget()
    test_more_informative_frontier_outdraws_a_less_informative_one()
    test_all_saturated_and_all_dead_force_feed_no_extra()
    test_budget_too_small_returns_probe_floor_and_respects_cap()
    test_min_per_task_never_overspends_budget_on_its_own()
    test_run_allocated_bench_end_to_end_real_sandbox()
    test_fixed_k_comparison_cost_is_explicit_and_skippable()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
