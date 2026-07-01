"""Standalone tests for the BENCH harness — OFFLINE, no torch, no network.

The whole point of bench is to MEASURE reality, so these tests exercise the real
`loop.run_task` path against the scripted offline mock task
`examples/tasks/python_empty_input.yaml`. That task's mock scripts attempt 1 wrong
and attempt 2 correct, so a single run deterministically goes fail -> pass
(status "failed_then_passed", which counts as solved).

Isolation note: `run_task` normally calls `export_datasets(traj, task)` to append rows
to the repo-level dataset/ dir. Benchmarking must NEVER pollute the harvested dataset,
so we monkeypatch `forgeloop.loop.export_datasets` to a no-op that returns empty counts.
`export_datasets` is imported INTO the `forgeloop.loop` namespace, so patching the name
on that module is what the loop actually calls. We also point run_dir_root at a temp dir
so no artifacts land under runs/.

Runnable as `python tests/test_bench.py` (exits non-zero on failure) and
pytest-discoverable."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

# Make the package importable when run as a plain script from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import forgeloop.loop as loop_mod  # noqa: E402
from forgeloop import bench  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TASK = ROOT / "examples" / "tasks" / "python_empty_input.yaml"


def _noop_export(trajectory, task, dataset_dir=None):  # signature-compatible no-op
    return {"sft": 0, "dpo": 0, "repair": 0}


def test_run_bench_k2_offline_mock(monkeypatch):
    """k=2, best_of_n=1, workers=1 over the scripted mock task.

    The mock goes fail->pass every run, so solved_any must be True, and the top-line
    metrics must obey their invariants (pass@k >= pass@1, k echoed as 2, total=1)."""
    monkeypatch.setattr(loop_mod, "export_datasets", _noop_export)

    with tempfile.TemporaryDirectory() as td:
        report = bench.run_bench(
            [TASK], k=2, best_of_n=1, workers=1,
            run_dir_root=Path(td) / "bench", log=lambda m: None,
        )

    assert report["total"] == 1, report
    assert report["k"] == 2, report
    assert report["best_of_n"] == 1, report
    assert report["workers"] == 1, report
    # pass_at_1 is a rate in [0, 1] and pass_at_k can only be >= pass_at_1.
    assert 0.0 <= report["pass_at_1"] <= 1.0, report
    assert report["pass_at_k"] >= report["pass_at_1"], report

    assert len(report["tasks"]) == 1, report
    entry = report["tasks"][0]
    assert entry["task_id"] == "python-empty-input", entry
    # The scripted mock deterministically solves (fail->pass) on every run.
    assert entry["solved_any"] is True, entry
    assert entry["solved_first"] is True, entry
    assert len(entry["runs"]) == 2, entry
    assert all(r["solved"] for r in entry["runs"]), entry
    # And the aggregate reflects that: both rates are 1.0.
    assert report["pass_at_1"] == 1.0, report
    assert report["pass_at_k"] == 1.0, report
    print("PASS test_run_bench_k2_offline_mock")


def test_run_bench_defaults_are_off(monkeypatch):
    """With no flags (k=1, best_of_n=1, workers=1) the harness runs each task once and
    still reports the same solved outcome — defaults are OFF, not a behavior change."""
    monkeypatch.setattr(loop_mod, "export_datasets", _noop_export)

    with tempfile.TemporaryDirectory() as td:
        report = bench.run_bench(
            [TASK], run_dir_root=Path(td) / "bench", log=lambda m: None,
        )

    assert report["k"] == 1 and report["best_of_n"] == 1 and report["workers"] == 1, report
    assert report["total"] == 1, report
    assert len(report["tasks"][0]["runs"]) == 1, report
    assert report["pass_at_1"] == 1.0 and report["pass_at_k"] == 1.0, report
    print("PASS test_run_bench_defaults_are_off")


def test_run_bench_never_exports(monkeypatch):
    """Regression (critical): benchmarking must NEVER harvest into the training dataset. bench
    invokes run_task with export=False, so export_datasets must not fire even once during a run."""
    calls = {"n": 0}

    def _counting_export(trajectory, task, dataset_dir=None):
        calls["n"] += 1
        return {"sft": 0, "dpo": 0, "repair": 0}

    monkeypatch.setattr(loop_mod, "export_datasets", _counting_export)
    with tempfile.TemporaryDirectory() as td:
        bench.run_bench([TASK], k=2, run_dir_root=Path(td) / "bench", log=lambda m: None)
    assert calls["n"] == 0, f"bench harvested {calls['n']} time(s); must be 0 (export=False)"
    print("PASS test_run_bench_never_exports")


def test_run_bench_workers_parallel(monkeypatch):
    """workers>1 fans the k runs across threads and must produce the same result as
    the sequential path (independent whole-run repeats, no shared mutable state)."""
    monkeypatch.setattr(loop_mod, "export_datasets", _noop_export)

    with tempfile.TemporaryDirectory() as td:
        report = bench.run_bench(
            [TASK], k=3, best_of_n=1, workers=3,
            run_dir_root=Path(td) / "bench", log=lambda m: None,
        )

    assert report["workers"] == 3 and report["k"] == 3, report
    entry = report["tasks"][0]
    assert len(entry["runs"]) == 3, entry
    assert entry["solved_any"] is True, entry
    assert report["pass_at_k"] == 1.0, report
    print("PASS test_run_bench_workers_parallel")


# --- tiny monkeypatch shim so this runs without pytest -----------------------

class _MP:
    """Minimal monkeypatch: records setattr targets and restores them on undo()."""

    def __init__(self):
        self._undo = []

    def setattr(self, target, name, value=None):
        self._undo.append((target, name, getattr(target, name)))
        setattr(target, name, value)

    def undo(self):
        for target, name, old in reversed(self._undo):
            setattr(target, name, old)
        self._undo.clear()


def main() -> int:
    for fn in (
        test_run_bench_k2_offline_mock,
        test_run_bench_defaults_are_off,
        test_run_bench_never_exports,
        test_run_bench_workers_parallel,
    ):
        mp = _MP()
        try:
            fn(mp)
        finally:
            mp.undo()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
