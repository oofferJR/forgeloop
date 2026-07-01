"""Standalone tests for forgeloop.parallel — OFFLINE, no torch, no network.

We solve the scripted offline task examples/tasks/python_empty_input.yaml (fail -> pass via its
`mock:` block, sandbox=local, no model download) several times over a thread pool and assert:

  - solve_tasks over 4 copies with workers=3 returns 4 reports, all status "failed_then_passed",
    in INPUT ORDER (the reports line up with the input tasks).
  - workers=1 returns the same report shape as a direct loop.run_task on one task (the sequential
    default path is a transparent pass-through).
  - a task that raises becomes an error report and does NOT sink the batch; the good task beside
    it still solves, and results stay in input order.
  - solved_count counts the accepted tasks.

To avoid polluting the repo's real dataset/ tree, we monkeypatch forgeloop.loop.export_datasets
to a no-op for the duration of each test. run_task calls export_datasets by the name bound in the
loop module, so patching it there stops any dataset/{sft,dpo,repair}.jsonl append while leaving
the rest of the run (git, verifier, trajectory, report) exactly as it is in production.

Every run_dir is a FRESH tempfile.mkdtemp() dir that we rmtree in a finally, so nothing is left
under the repo's runs/ tree and repeat invocations never collide on stale workspaces (git object
files are read-only on Windows; _rmtree chmods them writable before unlinking).

Runnable as `python tests/test_parallel.py` (prints "ALL PASS", exits non-zero on failure) and
pytest-discoverable."""
from __future__ import annotations

import os
import stat
import shutil
import sys
import tempfile
from pathlib import Path

# Make the package importable when run as a plain script from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from forgeloop import loop, parallel  # noqa: E402
from forgeloop.schemas.task import Task  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
TASK_YAML = REPO_ROOT / "examples" / "tasks" / "python_empty_input.yaml"


def _quiet(_msg):
    """Swallow log output so the test stays clean."""


def _no_export(*_a, **_k):
    """Stand-in for export_datasets: returns the same {sft,dpo,repair} counts shape, writes
    nothing to disk, so tests never touch the real dataset/ tree."""
    return {"sft": 0, "dpo": 0, "repair": 0}


def _rmtree(path: Path) -> None:
    """rmtree that survives Windows read-only .git objects (chmod +w then retry the unlink)."""
    def onerr(func, p, _exc):
        try:
            os.chmod(p, stat.S_IWRITE)
            func(p)
        except OSError:
            pass
    if path.exists():
        # onexc (3.12+) with an onerror fallback for older interpreters.
        try:
            shutil.rmtree(path, onexc=onerr)  # type: ignore[call-arg]
        except TypeError:
            shutil.rmtree(path, onerror=lambda f, p, e: onerr(f, p, e))


def _fresh_root() -> Path:
    """A unique, empty run-dir root that lives outside the repo's runs/ tree."""
    return Path(tempfile.mkdtemp(prefix="forgeloop_parallel_"))


def test_parallel_four_tasks_in_order(monkeypatch):
    """4 copies of the offline task, workers=3: all solved, results aligned to input order."""
    monkeypatch.setattr(loop, "export_datasets", _no_export)
    root = _fresh_root()
    try:
        tasks = [str(TASK_YAML)] * 4
        results = parallel.solve_tasks(tasks, workers=3, run_dir_root=root, log=_quiet)

        assert len(results) == 4, f"expected 4 results, got {len(results)}"
        for i, (traj, report) in enumerate(results):
            assert report["status"] == "failed_then_passed", \
                f"task {i}: expected failed_then_passed, got {report['status']}"
            assert report["task_id"] == "python-empty-input"
            # Each task got its own distinct run_dir under the shared root, indexed in input order.
            assert report["run_dir"].endswith(f"python-empty-input-{i}"), \
                f"task {i}: run_dir not indexed in input order: {report['run_dir']}"
            assert traj is not None

        assert parallel.solved_count(results) == 4
        print("PASS test_parallel_four_tasks_in_order")
    finally:
        _rmtree(root)


def test_workers_one_matches_direct_run_task(monkeypatch):
    """workers=1 (the default sequential path) returns the same report shape as a direct
    loop.run_task on the same task."""
    monkeypatch.setattr(loop, "export_datasets", _no_export)
    direct_root = _fresh_root()
    seq_root = _fresh_root()
    try:
        task = Task.from_yaml(TASK_YAML)
        direct_traj, direct_report = loop.run_task(
            task, run_dir=direct_root / "direct", log=_quiet)

        results = parallel.solve_tasks(
            [task], workers=1, run_dir_root=seq_root, log=_quiet)
        assert len(results) == 1
        par_traj, par_report = results[0]

        # Same keys, same status, same attempt count -> the wrapper is a transparent pass-through.
        assert set(par_report.keys()) >= set(direct_report.keys()), \
            f"missing report keys: {set(direct_report.keys()) - set(par_report.keys())}"
        assert par_report["status"] == direct_report["status"] == "failed_then_passed"
        assert par_report["task_id"] == direct_report["task_id"]
        assert par_report["attempts"] == direct_report["attempts"]
        assert par_traj is not None and direct_traj is not None
        assert parallel.solved_count(results) == 1
        print("PASS test_workers_one_matches_direct_run_task")
    finally:
        _rmtree(direct_root)
        _rmtree(seq_root)


def test_error_task_does_not_sink_batch(monkeypatch):
    """A task pointing at a non-existent repo becomes an error report, and the good task beside it
    still solves. Proves one poison task never sinks the batch and results stay in input order."""
    monkeypatch.setattr(loop, "export_datasets", _no_export)
    root = _fresh_root()
    try:
        # A Task pointing at a non-existent repo makes run_task raise inside sandbox.prepare(); the
        # good task must still come back solved, aligned at index 1.
        bad = Task(task_id="bad-task", repo_url="./does_not_exist_xyz", language="python",
                   sandbox="local", verifier={"checks": ["true"]})
        good = Task.from_yaml(TASK_YAML)

        results = parallel.solve_tasks([bad, good], workers=2, run_dir_root=root, log=_quiet)

        assert len(results) == 2
        bad_traj, bad_report = results[0]
        good_traj, good_report = results[1]
        assert bad_report["status"] == "error", f"expected error, got {bad_report['status']}"
        assert bad_traj is None
        assert "error" in bad_report
        assert good_report["status"] == "failed_then_passed"
        assert parallel.solved_count(results) == 1
        print("PASS test_error_task_does_not_sink_batch")
    finally:
        _rmtree(root)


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
        test_parallel_four_tasks_in_order,
        test_workers_one_matches_direct_run_task,
        test_error_task_does_not_sink_batch,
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
