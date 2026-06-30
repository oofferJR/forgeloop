"""Stateful orchestrator test: PLAN -> LOCALIZE -> PATCH -> VERIFY -> DEBUG -> REVIEW.

Drives run_task_stateful on the python seed with per-role mock providers (no network, no API
key). Proves the distinct stages actually ran and the loop still goes fail -> pass.
Runnable as `python tests/test_orchestrator.py`; pytest-discoverable."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.orchestrator import run_task_stateful  # noqa: E402
from forgeloop.schemas.task import Task  # noqa: E402


def test_stateful_run_solves_and_runs_all_stages():
    # repo_url in the task is relative to the project root.
    os.chdir(ROOT)
    task = Task.from_yaml("examples/tasks/python_stateful.yaml")
    traj, report = run_task_stateful(
        task, models_cfg=Path("configs/models.stateful_test.yaml"), log=lambda m: None
    )

    assert report["status"] == "failed_then_passed", report["status"]

    stages = traj.stages
    for required in ("plan", "localize", "debug", "review"):
        assert required in stages, f"stage '{required}' missing from {stages}"
    assert stages.count("patch") >= 2, f"expected >=2 patch stages, got {stages}"

    # distinct-agent evidence: the failing first attempt then a passing second one
    assert len(traj.attempts) == 2, [a.verdict.value for a in traj.attempts]
    assert traj.attempts[0].verdict.value == "failed"
    assert traj.attempts[1].verdict.value == "passed"

    # the stateful path must still produce the same dataset shape as the simple loop
    rows = report["dataset_rows"]
    assert rows["sft"] == 1 and rows["dpo"] == 1 and rows["repair"] == 1, rows

    print(f"PASS test_stateful_run_solves_and_runs_all_stages (stages={stages})")


def main() -> int:
    test_stateful_run_solves_and_runs_all_stages()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
