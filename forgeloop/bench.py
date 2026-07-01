"""BENCH — the evaluation harness that MEASURES every other upgrade.

Thesis of ForgeLoop: reward = reality; the judge is the real verifier. Every other
upgrade in the system — best-of-N selection, a trained verifier, a model router, a
LoRA specialist — is a *claim* about capability. This module is where those claims
are put on trial against the only ground truth we trust: does the task actually go
green under its real verifier, run through the exact same `loop.run_task` path as
production?

It reports the metrics the field already speaks:

  - pass@1     : a task counts if a SINGLE independent run solves it. This is the
                 honest "one shot" number — no retries, no cherry-picking.
  - pass@k     : the task counts if ANY of k independent runs solves it. As k grows
                 this can only rise; the gap over pass@1 is the value of resampling.
  - best-of-N  : threaded straight through to `run_task(best_of_n=...)`. Best-of-N is
                 an *intra-run* lever (sample N candidates, keep the one the verifier
                 likes best) and is orthogonal to k (independent whole-run repeats).
                 Holding k fixed and raising best_of_n isolates the selection lift.

Design constraints (deliberate):
  - PURE ORCHESTRATION. stdlib only. This module imports nothing heavy — no torch,
    no transformers. It loads and tests with zero ML dependencies, so a benchmark can
    be scored on a laptop with only the runtime installed.
  - SELF-CONTAINED concurrency. The optional `workers > 1` fan-out uses this module's
    own `concurrent.futures.ThreadPoolExecutor`; it does NOT import any sibling
    parallel module, so it cannot race a concurrently-authored one.
  - ADDITIVE / OFF BY DEFAULT. With k=1, best_of_n=1, workers=1 the harness runs each
    task exactly once, sequentially, through `run_task`. Benchmarking must NOT pollute the
    training corpus, so every run goes through `run_task(export=False)` — measurement never
    appends to dataset/{sft,dpo,repair}.jsonl — and each run gets its own isolated run dir.

The returned report is a plain json-serializable dict, ready for `--out` or a CI gate.
"""
from __future__ import annotations

import concurrent.futures
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from forgeloop.config import RUNS_DIR
from forgeloop.loop import run_task
from forgeloop.schemas.task import Task

_SOLVED_STATUSES = ("passed", "failed_then_passed")


def _now_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def _run_once(task: Task, models_cfg: Optional[Path], best_of_n: int,
              run_dir: Path, log) -> dict:
    """One independent run of `task` through the real loop. Returns a compact record.

    Every failure mode is captured as an unsolved run rather than crashing the whole
    benchmark: a single task blowing up must not sink the score for the rest of the set
    (the honest reading of an exception is "this run did not solve the task").
    """
    try:
        _traj, report = run_task(task, models_cfg=models_cfg, run_dir=run_dir,
                                 best_of_n=best_of_n, export=False, log=log)
        status = report.get("status", "error")
        return {
            "status": status,
            "solved": status in _SOLVED_STATUSES,
            "attempts": report.get("attempts", 0),
            "cost_usd": report.get("total_cost_usd", 0.0),
        }
    except Exception as exc:  # noqa: BLE001 — a broken run is an unsolved run, not a crash
        log(f"    run error: {exc!r}")
        return {"status": "error", "solved": False, "attempts": 0,
                "cost_usd": 0.0, "error": repr(exc)}


def _bench_one_task(task_file, models_cfg: Optional[Path], k: int, best_of_n: int,
                    workers: int, run_dir_root: Path, log) -> dict:
    """Run a single task k independent times and aggregate its per-task record."""
    task = Task.from_yaml(task_file)
    task_root = run_dir_root / task.task_id
    log(f"  bench {task.task_id}: k={k} best_of_n={best_of_n}")

    def _do(run_index: int) -> dict:
        rd = task_root / f"run{run_index + 1}"
        return _run_once(task, models_cfg, best_of_n, rd, log)

    if workers and workers > 1 and k > 1:
        # Independent whole-run repeats fan out cleanly: each run gets its own run dir,
        # and run_task builds its own sandbox, so there is no shared mutable state.
        runs: list[dict] = [None] * k  # type: ignore[list-item]
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, k)) as ex:
            futs = {ex.submit(_do, i): i for i in range(k)}
            for fut in concurrent.futures.as_completed(futs):
                runs[futs[fut]] = fut.result()
    else:
        runs = [_do(i) for i in range(k)]

    solved_flags = [r["solved"] for r in runs]
    solved_any = any(solved_flags)
    solved_first = bool(solved_flags[0]) if solved_flags else False
    avg_attempts = sum(r["attempts"] for r in runs) / len(runs) if runs else 0.0
    avg_cost = sum(r["cost_usd"] for r in runs) / len(runs) if runs else 0.0

    return {
        "task_id": task.task_id,
        "runs": runs,
        "solved_any": solved_any,
        "solved_first": solved_first,
        "avg_attempts": round(avg_attempts, 3),
        "avg_cost": round(avg_cost, 6),
    }


def run_bench(task_files, models_cfg: Optional[Path] = None, k: int = 1,
              best_of_n: int = 1, workers: int = 1,
              run_dir_root: Optional[Path] = None, log=print) -> dict:
    """Benchmark a task set and report pass@1, pass@k, and best-of-N lift.

    For every task in `task_files`, run `loop.run_task` `k` independent times. A task is:
      - solved@1  if its FIRST run solves it (status in passed / failed_then_passed),
      - solved@k  if ANY of its k runs solves it.
    `best_of_n` is passed straight through to `run_task` (intra-run candidate selection).

    Args:
      task_files:   iterable of task YAML paths.
      models_cfg:   optional models.yaml (defaults to the loop's own resolution).
      k:            independent whole-run repeats per task (>=1). pass@k needs k>1 to differ.
      best_of_n:    candidates sampled per attempt inside each run (>=1; 1 = off).
      workers:      thread fan-out across the k runs of a task (>=1; 1 = sequential).
      run_dir_root: parent dir for per-run artifacts (default: RUNS_DIR/bench-<stamp>).
      log:          line logger (default print).

    Returns a json-serializable dict:
      {tasks: [{task_id, runs, solved_any, solved_first, avg_attempts, avg_cost}, ...],
       total, pass_at_1, pass_at_k, avg_attempts, avg_cost, k, best_of_n, workers}
    """
    k = max(1, int(k))
    best_of_n = max(1, int(best_of_n))
    workers = max(1, int(workers))
    models_cfg = Path(models_cfg) if models_cfg else None
    run_dir_root = Path(run_dir_root) if run_dir_root else (RUNS_DIR / f"bench-{_now_stamp()}")

    task_list = list(task_files)
    tasks: list[dict] = []
    for tf in task_list:
        tasks.append(_bench_one_task(tf, models_cfg, k, best_of_n, workers,
                                     run_dir_root, log))

    total = len(tasks)
    solved_at_1 = sum(1 for t in tasks if t["solved_first"])
    solved_at_k = sum(1 for t in tasks if t["solved_any"])
    avg_attempts = (sum(t["avg_attempts"] for t in tasks) / total) if total else 0.0
    avg_cost = (sum(t["avg_cost"] for t in tasks) / total) if total else 0.0

    return {
        "tasks": tasks,
        "total": total,
        "pass_at_1": round(solved_at_1 / total, 4) if total else 0.0,
        "pass_at_k": round(solved_at_k / total, 4) if total else 0.0,
        "avg_attempts": round(avg_attempts, 3),
        "avg_cost": round(avg_cost, 6),
        "k": k,
        "best_of_n": best_of_n,
        "workers": workers,
    }
