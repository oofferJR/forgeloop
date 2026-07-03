"""OFFLINE unit tests for the frontier curriculum (Upgrade 3).

PURE stdlib target: forgeloop/training/curriculum.py imports only json/math/pathlib, so these tests
run with ZERO ML deps (no torch/numpy). We build SYNTHETIC bench reports — the exact shape
`forgeloop.bench.run_bench` returns ({tasks:[{task_id, runs:[{solved:bool}], solved_any,
solved_first, ...}], k, ...}) — with tasks planted at pass-rates 0.0 / 0.25 / 0.5 / 0.75 / 1.0, and
assert the bucketing, the informativeness weight shape, and the normalized sampling distribution.

What we prove (all grounded in real bench pass@k numbers, no model):
  * task_pass_rate: #solved runs / #runs; falls back to solved_any/solved_first when runs absent.
  * bucket_tasks: rate==0 -> dead, rate==1 -> saturated, strictly-between -> frontier (boundaries).
  * frontier_weight: peaks at 0.5, is 0 at saturated (rate==1), and honors dead_floor at rate==0.
  * frontier_schedule: frontier tasks carry STRICTLY more weight than dead/saturated; normalized
    weights sum to 1; totals + buckets agree.
  * write_schedule round-trips through json.load.
  * import boundary: importing curriculum does NOT drag in torch.

Runnable as `python tests/test_curriculum.py` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.training import curriculum  # noqa: E402
from forgeloop.training.curriculum import (  # noqa: E402
    DEAD,
    FRONTIER,
    SATURATED,
    bucket_tasks,
    frontier_schedule,
    frontier_weight,
    task_pass_rate,
    write_schedule,
)


def _runs(n_solved: int, k: int) -> list:
    """A per-run vector shaped like run_bench's: k entries, n_solved of them solved=True."""
    return [{"solved": i < n_solved, "status": "passed" if i < n_solved else "failed",
             "attempts": 1, "cost_usd": 0.0} for i in range(k)]


def _task(task_id: str, n_solved: int, k: int) -> dict:
    """A bench task record with the same fields run_bench emits."""
    solved_flags = [i < n_solved for i in range(k)]
    return {
        "task_id": task_id,
        "runs": _runs(n_solved, k),
        "solved_any": any(solved_flags),
        "solved_first": bool(solved_flags[0]) if solved_flags else False,
        "avg_attempts": 1.0,
        "avg_cost": 0.0,
    }


def _report_at_rates() -> dict:
    """A synthetic k=4 report with tasks at pass-rates 0.0, 0.25, 0.5, 0.75, 1.0."""
    k = 4
    return {
        "tasks": [
            _task("t_dead", 0, k),      # 0/4 = 0.0   -> dead
            _task("t_low", 1, k),       # 1/4 = 0.25  -> frontier
            _task("t_mid", 2, k),       # 2/4 = 0.5   -> frontier (peak)
            _task("t_high", 3, k),      # 3/4 = 0.75  -> frontier
            _task("t_sat", 4, k),       # 4/4 = 1.0   -> saturated
        ],
        "total": 5,
        "pass_at_1": 0.8,
        "pass_at_k": 0.8,
        "k": k,
        "best_of_n": 1,
        "workers": 1,
    }


def test_task_pass_rate_counts_solved_runs():
    """#solved runs / #runs, clamped to [0,1]; falls back to solved_any/solved_first when no runs."""
    assert task_pass_rate(_task("a", 0, 4), 4) == 0.0
    assert task_pass_rate(_task("a", 1, 4), 4) == 0.25
    assert task_pass_rate(_task("a", 2, 4), 4) == 0.5
    assert task_pass_rate(_task("a", 3, 4), 4) == 0.75
    assert task_pass_rate(_task("a", 4, 4), 4) == 1.0

    # runs count is authoritative even if a passed k differs from len(runs).
    assert task_pass_rate({"runs": _runs(1, 2)}, k=99) == 0.5

    # fallback: no runs -> solved_any (then solved_first) as a coarse 1.0/0.0 estimate.
    assert task_pass_rate({"solved_any": True}) == 1.0
    assert task_pass_rate({"solved_any": False}) == 0.0
    assert task_pass_rate({"solved_first": True}) == 1.0
    assert task_pass_rate({"solved_first": False}) == 0.0
    # empty runs list also falls back.
    assert task_pass_rate({"runs": [], "solved_any": True}) == 1.0
    # nothing to go on -> 0.0 (no crash).
    assert task_pass_rate({}) == 0.0
    print("PASS test_task_pass_rate_counts_solved_runs")


def test_bucket_tasks_boundaries():
    """rate==0 -> dead, rate==1 -> saturated, strictly-between -> frontier (boundary treatment)."""
    buckets = bucket_tasks(_report_at_rates())
    assert buckets[DEAD] == ["t_dead"], buckets
    assert buckets[SATURATED] == ["t_sat"], buckets
    assert buckets[FRONTIER] == ["t_low", "t_mid", "t_high"], buckets

    # every task landed in exactly one bucket; nothing dropped.
    total = sum(len(v) for v in buckets.values())
    assert total == 5, buckets

    # a task with no task_id is keyed by index, not dropped.
    rep = {"tasks": [_task("", 0, 2)], "k": 2}
    rep["tasks"][0].pop("task_id")
    b = bucket_tasks(rep)
    assert b[DEAD] == ["task-0"], b
    print("PASS test_bucket_tasks_boundaries")


def test_bucket_endpoints_are_exact_no_epsilon():
    """REGRESSION (Batch-5 finding #3): _bucket_of uses EXACT endpoint comparisons (no epsilon).

    The docstring previously claimed a 'tiny epsilon absorbs float dust', but the code compares
    exactly (rate <= 0.0 / rate >= 1.0). This pins the exact behavior so nobody 'fixes' the comment by
    adding an epsilon that would silently reclassify a near-boundary frontier task:
      * a task solved on ALL-BUT-ONE run (rate just under 1.0) is FRONTIER, never saturated;
      * a task solved on exactly ONE run (rate just above 0.0) is FRONTIER, never dead;
      * only an EXACT 1.0 is saturated and an EXACT 0.0 is dead;
      * _bucket_of and frontier_weight agree at the endpoints (weight 0 at both dead & saturated).
    """
    from forgeloop.training.curriculum import _bucket_of

    # 99/100 = 0.99 (dust-free but very close to 1.0) must be FRONTIER, not saturated.
    almost_sat = task_pass_rate(_task("x", 99, 100), 100)
    assert almost_sat < 1.0, almost_sat
    assert _bucket_of(almost_sat) == FRONTIER, almost_sat
    assert frontier_weight(almost_sat) > 0.0, almost_sat  # weight agrees: still learnable

    # 1/100 = 0.01 (just above 0) must be FRONTIER, not dead.
    almost_dead = task_pass_rate(_task("y", 1, 100), 100)
    assert almost_dead > 0.0, almost_dead
    assert _bucket_of(almost_dead) == FRONTIER, almost_dead
    assert frontier_weight(almost_dead) > 0.0, almost_dead

    # Exact endpoints: bucket and weight agree (both endpoints carry weight 0 by default).
    assert _bucket_of(0.0) == DEAD and frontier_weight(0.0) == 0.0
    assert _bucket_of(1.0) == SATURATED and frontier_weight(1.0) == 0.0
    # A rate that divides EXACTLY to 1.0 (k/k) is saturated — no epsilon needed, division is exact.
    assert task_pass_rate(_task("z", 7, 7), 7) == 1.0
    assert _bucket_of(task_pass_rate(_task("z", 7, 7), 7)) == SATURATED
    print("PASS test_bucket_endpoints_are_exact_no_epsilon")


def test_frontier_weight_peaks_mid_and_zero_at_saturated():
    """Weight peaks at 0.5, is 0 at rate==1 (saturated), and honors dead_floor at rate==0."""
    w_mid = frontier_weight(0.5)
    w_low = frontier_weight(0.25)
    w_high = frontier_weight(0.75)

    # peak at 0.5 -> exactly 1.0 for 4*r*(1-r).
    assert abs(w_mid - 1.0) < 1e-12, w_mid
    # symmetric bump: 0.25 and 0.75 are equal and strictly below the peak, above 0.
    assert abs(w_low - w_high) < 1e-12, (w_low, w_high)
    assert 0.0 < w_low < w_mid, (w_low, w_mid)
    # 0.25 -> 4*0.25*0.75 = 0.75.
    assert abs(w_low - 0.75) < 1e-12, w_low

    # saturated: exactly 0 (nothing to learn).
    assert frontier_weight(1.0) == 0.0
    # dead: 0 by default, dead_floor when asked (and only at rate==0, never at rate==1).
    assert frontier_weight(0.0) == 0.0
    assert frontier_weight(0.0, dead_floor=0.1) == 0.1
    assert frontier_weight(1.0, dead_floor=0.1) == 0.0  # floor never rescues a saturated task

    # a small dead_floor stays strictly BELOW every interior frontier weight (so frontier wins).
    floor = 0.1
    assert floor < w_low and floor < w_mid and floor < w_high, floor

    # clamps out-of-range input rather than crashing.
    assert frontier_weight(-5.0) == 0.0
    assert frontier_weight(5.0) == 0.0
    print("PASS test_frontier_weight_peaks_mid_and_zero_at_saturated")


def test_frontier_schedule_frontier_outweighs_dead_and_saturated():
    """The core invariant: every frontier task carries STRICTLY more weight than dead/saturated."""
    sched = frontier_schedule(_report_at_rates(), normalize=False)

    by_id = {r["task_id"]: r for r in sched["schedule"]}
    dead_w = by_id["t_dead"]["weight"]
    sat_w = by_id["t_sat"]["weight"]
    frontier_ws = [by_id[t]["weight"] for t in ("t_low", "t_mid", "t_high")]

    assert dead_w == 0.0, dead_w
    assert sat_w == 0.0, sat_w
    for fw in frontier_ws:
        assert fw > dead_w and fw > sat_w, (fw, dead_w, sat_w)
    # the middle task (rate 0.5) is the single most-weighted.
    assert by_id["t_mid"]["weight"] == max(frontier_ws), by_id["t_mid"]

    # buckets + totals agree with the per-task bucket labels.
    assert sched["totals"] == {DEAD: 1, FRONTIER: 3, SATURATED: 1}, sched["totals"]
    assert sched["buckets"][FRONTIER] == ["t_low", "t_mid", "t_high"], sched["buckets"]
    assert sched["k"] == 4, sched
    print("PASS test_frontier_schedule_frontier_outweighs_dead_and_saturated")


def test_frontier_schedule_normalized_sums_to_one():
    """Normalized weights form a sampling distribution: they sum to 1.0 (with dead mass = 0)."""
    sched = frontier_schedule(_report_at_rates(), normalize=True)
    assert sched["normalized"] is True, sched
    total = sum(r["weight"] for r in sched["schedule"])
    assert abs(total - 1.0) < 1e-6, total

    # dead + saturated carry zero mass; all mass is on the frontier.
    by_id = {r["task_id"]: r for r in sched["schedule"]}
    assert by_id["t_dead"]["weight"] == 0.0 and by_id["t_sat"]["weight"] == 0.0, by_id
    frontier_mass = sum(by_id[t]["weight"] for t in ("t_low", "t_mid", "t_high"))
    assert abs(frontier_mass - 1.0) < 1e-6, frontier_mass

    # dead_floor puts a little (still strictly-smaller) mass on dead tasks, and re-normalizes to 1.
    sched2 = frontier_schedule(_report_at_rates(), dead_floor=0.1, normalize=True)
    assert sched2["normalized"] is True
    assert abs(sum(r["weight"] for r in sched2["schedule"]) - 1.0) < 1e-6
    by_id2 = {r["task_id"]: r for r in sched2["schedule"]}
    assert by_id2["t_dead"]["weight"] > 0.0, by_id2          # dead now sampled a little
    assert by_id2["t_sat"]["weight"] == 0.0, by_id2          # saturated still never sampled
    # frontier still dominates: the smallest frontier weight beats the dead weight.
    min_frontier = min(by_id2[t]["weight"] for t in ("t_low", "t_mid", "t_high"))
    assert min_frontier > by_id2["t_dead"]["weight"], (min_frontier, by_id2["t_dead"]["weight"])

    # degenerate: all tasks dead with no floor -> nothing learnable, weights stay 0, normalized False.
    all_dead = {"tasks": [_task("d1", 0, 3), _task("d2", 0, 3)], "k": 3}
    sd = frontier_schedule(all_dead, normalize=True)
    assert sd["normalized"] is False, sd
    assert all(r["weight"] == 0.0 for r in sd["schedule"]), sd
    print("PASS test_frontier_schedule_normalized_sums_to_one")


def test_write_schedule_roundtrips(tmp_path=None):
    """write_schedule writes exactly the returned dict as JSON, and it round-trips through json."""
    if tmp_path is None:
        with tempfile.TemporaryDirectory() as td:
            _write_schedule_roundtrip_body(Path(td))
    else:
        _write_schedule_roundtrip_body(Path(tmp_path))
    print("PASS test_write_schedule_roundtrips")


def _write_schedule_roundtrip_body(base: Path):
    out = base / "nested" / "schedule.json"   # nested to prove parent dirs are created
    sched = write_schedule(_report_at_rates(), out, dead_floor=0.0, normalize=True)
    assert out.exists(), out
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded == sched, "written file must equal the returned schedule"
    assert loaded["normalized"] is True
    assert abs(sum(r["weight"] for r in loaded["schedule"]) - 1.0) < 1e-6


def test_import_is_pure_stdlib_no_torch():
    """curriculum must be importable with zero ML deps — importing it must not drag in torch.

    Checked in a FRESH interpreter (subprocess) so the result is independent of whatever another test
    in the same pytest process may have already imported. It imports ONLY curriculum and asserts
    torch/numpy never landed in that process's sys.modules."""
    import subprocess

    probe = (
        "import sys; "
        "from forgeloop.training import curriculum; "
        "assert 'torch' not in sys.modules, 'curriculum import pulled in torch (must be pure stdlib)'; "
        "assert 'numpy' not in sys.modules, 'curriculum import pulled in numpy (must be pure stdlib)'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "curriculum import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def main() -> int:
    test_task_pass_rate_counts_solved_runs()
    test_bucket_tasks_boundaries()
    test_bucket_endpoints_are_exact_no_epsilon()
    test_frontier_weight_peaks_mid_and_zero_at_saturated()
    test_frontier_schedule_frontier_outweighs_dead_and_saturated()
    test_frontier_schedule_normalized_sums_to_one()
    test_write_schedule_roundtrips()
    test_import_is_pure_stdlib_no_torch()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
