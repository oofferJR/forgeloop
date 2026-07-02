"""Persist trajectories and turn them into training data.

Three dataset products, all derived from real verified runs:
  - sft.jsonl    : (issue + repo context prompt) -> winning patch
  - dpo.jsonl    : same task, chosen (passing) vs rejected (failing) patch
  - repair.jsonl : broken patch + verifier error -> fixed patch
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

from forgeloop.config import DATASET_DIR
from forgeloop.schemas.task import Task
from forgeloop.schemas.trajectory import Trajectory

# Guards concurrent appends to dataset/{sft,dpo,repair}.jsonl when parallel workers solve tasks
# at once (see forgeloop.parallel). Uncontended and effectively free in the sequential default.
_APPEND_LOCK = threading.Lock()


def save_run(trajectory: Trajectory, task: Task, run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "trajectory.json").write_text(
        json.dumps(trajectory.model_dump(), indent=2), encoding="utf-8"
    )
    if trajectory.final_patch:
        (run_dir / "final.diff").write_text(trajectory.final_patch, encoding="utf-8")

    report = build_report(trajectory, task, run_dir)
    (run_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def build_report(trajectory: Trajectory, task: Task, run_dir: Path) -> dict:
    passing = [a for a in trajectory.attempts if a.verdict.value == "passed"]
    return {
        "task_id": trajectory.task_id,
        "status": trajectory.status,
        "attempts": len(trajectory.attempts),
        "language": task.language,
        "verifier": trajectory.verifier_summary(),
        "final_patch": str(run_dir / "final.diff") if trajectory.final_patch else None,
        "review": trajectory.review.model_dump() if trajectory.review else None,
        "total_cost_usd": round(trajectory.total_cost_usd, 6),
        "dataset_ready": bool(passing),
        "run_dir": str(run_dir),
    }


def _append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _APPEND_LOCK:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")


def export_datasets(trajectory: Trajectory, task: Task,
                    dataset_dir: Path | None = None) -> dict[str, int]:
    """Append SFT / DPO / repair rows. Returns counts written per file."""
    dataset_dir = Path(dataset_dir) if dataset_dir else DATASET_DIR
    counts = {"sft": 0, "dpo": 0, "repair": 0}

    attempts = trajectory.attempts
    passing = [a for a in attempts if a.verdict.value == "passed"]
    failing = [a for a in attempts if a.verdict.value == "failed"]

    meta = {"task_id": task.task_id, "language": task.language,
            "task_type": task.task_type.value}

    # --- SFT: the winning trajectory ---
    if passing:
        win = passing[0]
        _append_jsonl(dataset_dir / "sft.jsonl", {
            **meta,
            "kind": "sft",
            "prompt": win.prompt,
            "completion": win.response,
            "patch": win.patch,
            "files_changed": win.files_changed,
        })
        counts["sft"] += 1

    # --- DPO: chosen vs rejected on the same task ---
    if passing and failing:
        _append_jsonl(dataset_dir / "dpo.jsonl", {
            **meta,
            "kind": "dpo",
            "prompt": attempts[0].prompt,  # initial framing of the task
            "chosen": passing[0].response,
            "rejected": failing[0].response,
            "chosen_patch": passing[0].patch,
            "rejected_patch": failing[0].patch,
            "rejected_failure_type": failing[0].failure_type,
        })
        counts["dpo"] += 1

    # --- repair: failing attempt + its error -> the following attempt's patch ---
    for i in range(len(attempts) - 1):
        cur, nxt = attempts[i], attempts[i + 1]
        if cur.verdict.value != "failed":
            continue
        # Only train repair on VISIBLE-check failures. A hidden/held-out check must never leak
        # its command or output into the corpus (that would teach the model the held-out test).
        first_fail = next((c for c in cur.checks
                           if not c.passed and not getattr(c, "is_hidden", False)), None)
        if first_fail is None:
            # The attempt failed only on a hidden check -> no non-leaky repair example to emit.
            continue
        error = ((first_fail.stderr or first_fail.stdout) or "")[-4000:]
        _append_jsonl(dataset_dir / "repair.jsonl", {
            **meta,
            "kind": "repair",
            "failure_type": cur.failure_type,
            "broken_patch": cur.patch,
            "verifier_error": error,
            "fixed_patch": nxt.patch,
            "fixed_passed": nxt.verdict.value == "passed",
        })
        counts["repair"] += 1

    return counts
