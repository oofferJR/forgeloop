"""CIPO correction-RL orchestration — repair a broken patch, reward = reality (arxiv 2605.14539).

CIPO folds the *repair loop* into the RL objective: each training example is a REAL failed patch
plus the REAL verifier tool output that rejected it. The policy samples a repair; the reward is the
REAL verifier re-executed on that repair — MINUS a **regression penalty** if the repair breaks a
check the broken/baseline patch was already passing. No model ever scores anything: the correction
prompt is built from harvested data, and every reward number comes from what actually EXECUTED.

PURE orchestration — importing this module drags in ZERO ML deps (no torch/numpy at module load).
Any heavy import is lazy, inside a function. Mirrors forgeloop/training/reward.py's purity contract.

Public surface:
  * build_correction_prompts(dataset_dir=None, repair_file=None) -> list[dict]
      Read dataset/repair.jsonl and turn each usable row into a correction/repair example. This is
      the CIPO correction-prompt DATA PATH (reuses format.build_sft's repair-fold framing verbatim).
  * regression_penalty(baseline_per_check, new_per_check, penalty) -> float
      penalty * (# checks that PASSED in baseline but now FAIL) — a genuine regression only.
  * correction_reward_total(base_total, baseline_per_check, new_per_check, penalty) -> float
      the verifier-grounded reward MINUS the regression penalty (additive; never rewards a break).
  * correction_dry_run(cfg, task_file=None, dataset_dir=None) -> dict
      torch-free plan; validates the optional rl-task's verifier.checks like grpo_dry_run.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Optional

# The repair-fold user message, reused VERBATIM from forgeloop.training.format.build_sft so a CIPO
# correction prompt is framed identically to the SFT repair examples the model already trains on.
_REPAIR_PROMPT_HEADER = "A patch failed the verifier. Repair it so the checks pass."


def _read_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file into a list of dicts, skipping blank/undecodable lines. Missing -> []."""
    if not Path(path).exists():
        return []
    rows: list[dict] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _repair_prompt(broken_patch: str, verifier_error: str) -> str:
    """Build the correction user message. Same framing as format.build_sft's repair fold."""
    return (
        f"{_REPAIR_PROMPT_HEADER}\n\n"
        f"# Broken patch\n{broken_patch}\n\n# Verifier error\n{verifier_error}"
    )


def build_correction_prompts(dataset_dir: Optional[Path] = None,
                             repair_file: Optional[Path] = None) -> list[dict]:
    """Read repair.jsonl and turn each usable row into a CIPO correction example.

    Each yielded dict is:
      {task_id, language, prompt, broken_patch, verifier_error, fixed_patch}
    where `prompt` is a repair user message (the SFT repair-fold framing). Rows lacking a
    broken_patch AND a verifier_error are skipped — with neither there is no failure to correct.

    `dataset_dir` defaults to forgeloop.config.DATASET_DIR; `repair_file` overrides the path.
    (DATASET_DIR is imported lazily so this module stays importable with zero side effects.)
    """
    if repair_file is not None:
        path = Path(repair_file)
    else:
        if dataset_dir is not None:
            base = Path(dataset_dir)
        else:
            from forgeloop.config import DATASET_DIR

            base = Path(DATASET_DIR)
        path = base / "repair.jsonl"

    out: list[dict] = []
    for r in _read_jsonl(path):
        broken = r.get("broken_patch") or ""
        error = r.get("verifier_error") or ""
        fixed = r.get("fixed_patch") or ""
        # Need SOMETHING that identifies the failure to correct: a broken patch or its error.
        if not (broken or error):
            continue
        out.append({
            "task_id": r.get("task_id", ""),
            "language": r.get("language", ""),
            "prompt": _repair_prompt(broken, error),
            "broken_patch": broken,
            "verifier_error": error,
            "fixed_patch": fixed,
        })
    return out


def regression_penalty(baseline_per_check: Iterable,
                       new_per_check: Iterable,
                       penalty: float) -> float:
    """penalty * (# checks that PASSED in baseline but FAIL now).

    baseline/new are iterables of (command, passed) — the shape RewardResult.per_check carries. A
    regression is a check the broken/baseline patch was PASSING that the repair now FAILS. A check
    already failing and still failing is NOT a regression (no penalty); a newly-passing check is not
    penalized. Matching is by command string. Return is always >= 0 (penalty is used as magnitude)."""
    baseline_pass = {cmd for cmd, passed in baseline_per_check if passed}
    new_status = {cmd: passed for cmd, passed in new_per_check}
    regressions = sum(1 for cmd in baseline_pass if not new_status.get(cmd, False))
    return abs(penalty) * regressions


def correction_reward_total(base_total: float,
                            baseline_per_check: Iterable,
                            new_per_check: Iterable,
                            penalty: float) -> float:
    """The CIPO reward: verifier-grounded reward MINUS the regression penalty.

    Additive and grounded in what executed: `base_total` is the real score of the repair (from
    reward.score_completion); we subtract penalty*(#regressions) so a repair that breaks a check the
    baseline was passing can never score as if it were free. Never rewards breaking a check."""
    return base_total - regression_penalty(baseline_per_check, new_per_check, penalty)


def correction_dry_run(cfg, task_file: Optional[Path] = None,
                       dataset_dir: Optional[Path] = None) -> dict:
    """Torch-free CIPO plan. Validates the correction data + (optional) rl-task's verifier checks.

    Returns {mode: "cipo-dry-run", correction_examples, regression_penalty, base_model, out_dir,
    rl_task?}. If `task_file` is given, validates it has verifier.checks (raises ValueError if none),
    exactly like grpo_dry_run. The reward is the real verifier; no model scores anything.

    Precedence for the repair data: an explicit `dataset_dir` (its repair.jsonl) wins; otherwise the
    configured `cfg.correction_file` (default 'dataset/repair.jsonl') is used."""
    if dataset_dir is not None:
        examples = build_correction_prompts(dataset_dir=dataset_dir)
    else:
        examples = build_correction_prompts(
            repair_file=getattr(cfg, "correction_file", None))
    plan = {
        "mode": "cipo-dry-run",
        "correction_examples": len(examples),
        "regression_penalty": getattr(cfg, "regression_penalty", 4.0),
        "base_model": getattr(cfg, "base_model", ""),
        "out_dir": getattr(cfg, "cipo_out_dir", "models/forgeloop-cipo-lora"),
        "reward": ("verifier-grounded repair (apply repair -> run checks -> scalar) "
                   "MINUS regression penalty vs the broken patch; training/correction.py"),
    }
    if task_file is not None:
        from forgeloop.schemas.task import Task

        task = Task.from_yaml(task_file)
        if not task.verifier.checks:
            raise ValueError(
                f"RL task '{task.task_id}' has no verifier checks to reward against")
        plan["rl_task"] = task.task_id
        plan["checks"] = list(task.verifier.checks)
    return plan
