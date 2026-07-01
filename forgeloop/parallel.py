"""Parallel task solving — run many ForgeLoop tasks concurrently over a thread pool.

Reward = reality. The judge is the real verifier, and the verifier runs the same real tools
whether one task is in flight or a hundred. `run_task` is subprocess/IO-bound (it shells out to
git and to the verifier commands), so the interpreter spends most of its time waiting on the OS,
not holding the GIL. That makes a *thread* pool — not a process pool, no pickling, no fork — the
right tool: threads overlap that wait and give real wall-clock speedup while sharing one process.

The contract with the rest of the system is deliberately narrow, because parallelism must not
change what a task *means*:

  - Each task gets its OWN run_dir, so no two workers write the same trajectory/report tree.
  - The only shared mutable state is the appended dataset/{sft,dpo,repair}.jsonl. Those appends
    are guarded by a module-level lock inside storage.store._append_jsonl (see integration spec),
    so concurrent writers can never interleave a half-written JSON line.
  - Results are returned in INPUT ORDER regardless of completion order, so callers can zip them
    back against their tasks deterministically.
  - A crash in one task is swallowed into an error-shaped report; one poison task never sinks the
    batch. The judge simply records that task as an error, the same as it would sequentially.

Default is workers=1 — a plain sequential loop through `loop.run_task`, byte-for-byte identical
to solving the tasks one at a time by hand. Concurrency is strictly opt-in: with workers unset,
this module is a transparent pass-through.

Pure stdlib + the existing loop. No torch, no transformers — this is orchestration, and it loads
and tests with zero ML dependencies.
"""
from __future__ import annotations

import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Union

from forgeloop.config import RUNS_DIR
from forgeloop.loop import run_task
from forgeloop.schemas.task import Task

TaskLike = Union[Task, str, Path]

# Reports whose status counts as "the judge accepted the fix". Mirrors the status set used by
# loop / eval_gate / continuous so "solved" means the same thing everywhere.
_SOLVED_STATUSES = ("passed", "failed_then_passed")


def _as_task(t: TaskLike) -> Task:
    """Accept a Task or a path to a task YAML; load the YAML lazily so callers can mix both."""
    if isinstance(t, Task):
        return t
    return Task.from_yaml(t)


def _run_dir_for(task: Task, index: int, run_dir_root: Optional[Path]) -> Path:
    """Give every task a distinct run_dir.

    With `run_dir_root` set: <root>/<task_id>-<index>, fully deterministic and collision-free.
    Without it: fall back to the default RUNS_DIR/<task_id>/<timestamp> layout, but append the
    index to the timestamp so two tasks with the same id starting in the same wall-clock second
    (very likely under a thread pool) don't land in the same directory and clobber each other.
    """
    if run_dir_root is not None:
        return Path(run_dir_root) / f"{task.task_id}-{index}"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return RUNS_DIR / task.task_id / f"{stamp}-{index}"


def _error_report(task: Task, run_dir: Path, exc: BaseException) -> tuple[None, dict]:
    """Shape a failed task into an error report so it slots into the results list like any other.

    The trajectory is None (the task never produced one), and the report mirrors the keys a real
    run_task report carries so downstream aggregation (solved_count, eval_gate) never KeyErrors.
    """
    return None, {
        "task_id": task.task_id,
        "status": "error",
        "attempts": 0,
        "language": task.language,
        "verifier": {},
        "final_patch": None,
        "review": None,
        "total_cost_usd": 0.0,
        "dataset_ready": False,
        "dataset_rows": {"sft": 0, "dpo": 0, "repair": 0},
        "run_dir": str(run_dir),
        "error": f"{type(exc).__name__}: {exc}",
    }


def _solve_one(task: Task, models_cfg, best_of_n, run_dir, log):
    """Solve a single task, converting any exception into an error report (never re-raised).

    This is the unit submitted to the pool. Because it swallows exceptions here — not in the
    executor's result() call — the batch keeps its input-order alignment even when a task blows up.
    """
    try:
        return run_task(task, models_cfg=models_cfg, run_dir=run_dir,
                        best_of_n=best_of_n, log=log)
    except BaseException as exc:  # noqa: BLE001 — one poison task must not sink the batch
        log(f"  [parallel] task {task.task_id} raised: {type(exc).__name__}: {exc}")
        log(traceback.format_exc())
        return _error_report(task, run_dir, exc)


def solve_tasks(
    tasks: list[TaskLike],
    models_cfg: Optional[Path] = None,
    workers: int = 1,
    best_of_n: int = 1,
    run_dir_root: Optional[Path] = None,
    log=print,
) -> list[tuple]:
    """Solve `tasks` and return a list of (Trajectory, report) in INPUT ORDER.

    `tasks` is a list of Task objects OR paths to task YAMLs (str/Path -> Task.from_yaml). Each
    task gets its own run_dir (see _run_dir_for). Reports are returned aligned to the input list.

    workers <= 1  -> sequential via loop.run_task, behavior identical to a plain for-loop today.
    workers > 1   -> ThreadPoolExecutor(max_workers=workers); one run_task per task, overlapped.

    A task that raises is recorded as (None, error-report) rather than propagating, so a single
    failure never sinks the whole batch.
    """
    resolved = [_as_task(t) for t in tasks]
    run_dirs = [_run_dir_for(task, i, run_dir_root) for i, task in enumerate(resolved)]

    if workers <= 1:
        # Sequential path: no pool, no threads. This is the default and is byte-for-byte the same
        # work as looping run_task by hand (each call still swallows its own exceptions).
        return [
            _solve_one(task, models_cfg, best_of_n, rd, log)
            for task, rd in zip(resolved, run_dirs)
        ]

    # Parallel path. Submit in order and keep the futures list ordered so results[i] corresponds
    # to tasks[i] no matter which task finishes first. Dataset appends are lock-guarded downstream.
    results: list[Optional[tuple]] = [None] * len(resolved)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(_solve_one, task, models_cfg, best_of_n, rd, log)
            for task, rd in zip(resolved, run_dirs)
        ]
        for i, fut in enumerate(futures):
            # _solve_one never raises, so result() is safe; the try is belt-and-suspenders against
            # an executor-level failure (e.g. the pool itself being torn down).
            try:
                results[i] = fut.result()
            except BaseException as exc:  # noqa: BLE001
                results[i] = _error_report(resolved[i], run_dirs[i], exc)
    return results


def solved_count(results: list[tuple]) -> int:
    """Count results the judge accepted (status passed or failed_then_passed)."""
    n = 0
    for item in results:
        if not item:
            continue
        _traj, report = item
        if report.get("status") in _SOLVED_STATUSES:
            n += 1
    return n
