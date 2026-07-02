"""A/B evaluation gate — score a provider config over a held-out task set, and decide whether a
challenger (e.g. a freshly-trained LoRA) should be promoted over the incumbent.

The score is grounded in reality (the same run_task / verifier path as everything else): a model
is judged by how many held-out tasks it actually solves, not by a vibe. No torch needed — the
challenger/incumbent are just different model configs."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from forgeloop.loop import run_task
from forgeloop.schemas.task import Task


@dataclass
class EvalResult:
    total: int
    solved: int
    avg_attempts: float
    avg_cost: float

    @property
    def pass_rate(self) -> float:
        return self.solved / self.total if self.total else 0.0

    def as_dict(self) -> dict:
        return {
            "total": self.total,
            "solved": self.solved,
            "pass_rate": round(self.pass_rate, 4),
            "avg_attempts": round(self.avg_attempts, 3),
            "avg_cost": round(self.avg_cost, 6),
        }


def evaluate(task_files, models_cfg: Optional[Path] = None,
             run_dir: Optional[Path] = None, log=print, workers: int = 1) -> EvalResult:
    """Run every task in `task_files` with `models_cfg` and aggregate solve-rate / attempts / cost.

    workers>1 solves the held-out set concurrently over a thread pool (forgeloop.parallel); the
    aggregated metrics are identical to the sequential default (workers=1)."""
    if workers > 1:
        from forgeloop.parallel import solve_tasks

        results = solve_tasks(task_files, models_cfg=models_cfg, workers=workers,
                              run_dir_root=Path(run_dir) if run_dir else None,
                              log=lambda m: None)
        total = len(results)
        solved = attempts = 0
        cost = 0.0
        for tf, (_traj, report) in zip(task_files, results):
            if report["status"] in ("passed", "failed_then_passed"):
                solved += 1
            attempts += report.get("attempts", 0)
            cost += report.get("total_cost_usd", 0.0)
            log(f"  eval {report.get('task_id', Path(tf).stem)}: {report['status']} "
                f"({report.get('attempts', 0)} attempts)")
        return EvalResult(total=total, solved=solved,
                          avg_attempts=(attempts / total if total else 0.0),
                          avg_cost=(cost / total if total else 0.0))
    total = solved = 0
    attempts = 0
    cost = 0.0
    for tf in task_files:
        task = Task.from_yaml(tf)
        rd = (Path(run_dir) / Path(tf).stem) if run_dir else None
        _traj, report = run_task(task, models_cfg=models_cfg, run_dir=rd, log=lambda m: None)
        total += 1
        if report["status"] in ("passed", "failed_then_passed"):
            solved += 1
        attempts += report.get("attempts", 0)
        cost += report.get("total_cost_usd", 0.0)
        log(f"  eval {task.task_id}: {report['status']} ({report.get('attempts', 0)} attempts)")
    return EvalResult(total=total, solved=solved,
                      avg_attempts=(attempts / total if total else 0.0),
                      avg_cost=(cost / total if total else 0.0))


def ab_gate(challenger: EvalResult, incumbent: EvalResult, min_gain: float = 0.0) -> dict:
    """Promote the challenger only if it beats the incumbent on pass-rate (by > min_gain), or ties
    on pass-rate but is cheaper. Returns {promote, reason, challenger, incumbent}."""
    gain = challenger.pass_rate - incumbent.pass_rate
    if gain > min_gain:
        promote, reason = True, (
            f"challenger pass_rate {challenger.pass_rate:.2f} beats incumbent "
            f"{incumbent.pass_rate:.2f} (gain {gain:+.2f} > {min_gain})")
    elif abs(gain) <= 1e-9 and challenger.avg_cost < incumbent.avg_cost:
        promote, reason = True, (
            f"equal pass_rate {challenger.pass_rate:.2f}, challenger cheaper "
            f"({challenger.avg_cost:.6f} < {incumbent.avg_cost:.6f})")
    else:
        promote, reason = False, (
            f"challenger pass_rate {challenger.pass_rate:.2f} did not beat incumbent "
            f"{incumbent.pass_rate:.2f} by the required margin (+{min_gain})")
    return {"promote": promote, "reason": reason,
            "challenger": challenger.as_dict(), "incumbent": incumbent.as_dict()}


def verifier_gate(meta: dict, ece_max: float = 0.15, auc_min: float = 0.65) -> dict:
    """Trust gate for a trained ORM, mirroring ab_gate: refuse to promote/trust an ORM whose
    held-out calibration is poor. Reality still ranks; a badly-calibrated ranker is simply not
    used for tie-breaks. Reads the `calibration` block written by train_verifier.
    Returns {promote, reason, auc, ece}. Missing calibration -> promote False (unknown = untrusted)."""
    cal = (meta or {}).get("calibration") or {}
    auc = cal.get("auc")
    ece = cal.get("ece")
    if auc is None or ece is None:
        return {"promote": False, "reason": "no calibration metrics recorded; ORM not trusted",
                "auc": auc, "ece": ece}
    if ece > ece_max:
        return {"promote": False, "reason": f"ECE {ece:.3f} > {ece_max} (over/under-confident)",
                "auc": auc, "ece": ece}
    if auc < auc_min:
        return {"promote": False, "reason": f"AUC {auc:.3f} < {auc_min} (poor discrimination)",
                "auc": auc, "ece": ece}
    return {"promote": True, "reason": f"AUC {auc:.3f} >= {auc_min}, ECE {ece:.3f} <= {ece_max}",
            "auc": auc, "ece": ece}
