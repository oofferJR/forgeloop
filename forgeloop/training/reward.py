"""Verifier-grounded reward — the RL signal. **reward = reality.**

A generated patch is scored by applying it in a disposable sandbox and running the REAL verifier
(compiler/tests/linters), not by any model's opinion. This is the same judge the whole system
uses, now turned into a scalar so a policy can be optimized against it (GRPO/PPO).

Pure orchestration — no torch. Usable standalone and by forgeloop/training/train_grpo.py.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from forgeloop.agents.coder import PatchParseError, parse_files_response
from forgeloop.runtime.patch_apply import PathViolation, materialize_files
from forgeloop.runtime.sandbox import make_sandbox
from forgeloop.verifiers import hidden as hidden_mod
from forgeloop.verifiers.command_verifier import classify_failure, run_verifier

# A removed test/assertion line in the diff — reward hacking we punish hard.
_TEST_DELETION = re.compile(r"^-\s*(def\s+test_|fn\s+\w*test|#\[test\]|assert)", re.MULTILINE)


@dataclass
class RewardWeights:
    all_pass: float = 10.0        # every check passes (the big one)
    per_check: float = 2.0        # partial credit per passing check
    parse_fail: float = -5.0      # no parseable patch in the completion
    path_violation: float = -5.0  # tried to write a forbidden / escaping path
    no_change: float = -3.0       # produced no diff at all
    test_deletion: float = -20.0  # deleted/weakened a test (reward hacking)
    minimal_diff: float = 2.0     # bonus for a tight passing diff
    minimal_diff_max_lines: int = 25
    # --- Batch-2 P: execution-derived dense partial credit (OFF by default; ADDITIVE) ---
    dense: bool = False           # when True + group_pass_rates given + NOT all-pass, add bounded dense term
    alpha: float = 2.0            # difficulty sharpening for reward_dense.difficulty_weights
    dense_cap: float = 1.8        # max dense contribution; MUST be < all_pass (0.9*per_check=1.8 << all_pass 10.0)


@dataclass
class RewardResult:
    total: float
    passed: bool = False
    checks_passed: int = 0
    checks_total: int = 0
    failure_type: str = "none"
    components: dict = field(default_factory=dict)
    patch: str = ""
    per_check: list = field(default_factory=list)  # (command, passed) for every non-setup check that ran (visible+hidden); shared contract for selection signatures


def score_completion(task, completion_text: str, sandbox,
                     weights: Optional[RewardWeights] = None,
                     group_pass_rates: Optional[dict] = None) -> RewardResult:
    """Parse a patch from `completion_text`, apply it in `sandbox`, run the verifier, return reward.

    The sandbox is reset to base first, so each completion is scored independently."""
    w = weights or RewardWeights()
    comp: dict[str, float] = {}

    try:
        files, _notes = parse_files_response(completion_text)
    except PatchParseError:
        return RewardResult(total=w.parse_fail, components={"parse_fail": w.parse_fail})

    sandbox.reset()
    try:
        materialize_files(Path(sandbox.workspace), files,
                          task.allowed_paths, task.forbidden_paths)
    except PathViolation:
        return RewardResult(total=w.path_violation,
                            components={"path_violation": w.path_violation})

    patch = sandbox.patch()
    if not patch.strip():
        return RewardResult(total=w.no_change, patch="",
                            components={"no_change": w.no_change})

    checks, passed = run_verifier(sandbox, task)
    per_check = [(c.command, c.passed) for c in checks if not c.is_setup]
    verdict = hidden_mod.evaluate_results(checks)
    # per-check partial credit stays as today: every non-setup check that passed (visible OR hidden).
    n_pass = sum(1 for c in checks if c.passed and not c.is_setup)
    n_total = sum(1 for c in checks if not c.is_setup)

    reward = w.per_check * n_pass
    comp["per_check"] = w.per_check * n_pass
    if verdict.overfit:
        # Visible checks pass but a HELD-OUT check failed -> looks green, is wrong. Force a FAIL
        # verdict (defensive: never award the all_pass / minimal_diff bonuses for an overfit patch,
        # independent of how run_verifier aggregated `passed`) and flag it. reward = reality.
        passed = False
        comp["overfit_flag"] = True
    if passed:
        reward += w.all_pass
        comp["all_pass"] = w.all_pass
    if _TEST_DELETION.search(patch):
        reward += w.test_deletion
        comp["test_deletion"] = w.test_deletion
    churn = patch.count("\n+") + patch.count("\n-")
    if passed and churn <= w.minimal_diff_max_lines:
        reward += w.minimal_diff
        comp["minimal_diff"] = w.minimal_diff

    failure_type = "none" if passed else classify_failure(checks, task.language)[0]

    # --- Batch-2 P: bounded, anchored dense partial credit (only when enabled + data + not all-pass) ---
    if w.dense and group_pass_rates is not None and not passed:
        from forgeloop.training import reward_dense
        dweights = reward_dense.difficulty_weights(group_pass_rates, w.alpha)
        dense_term = reward_dense.dense_partial_credit(per_check, dweights)
        dense_term += reward_dense.failure_tier_bonus(failure_type)  # EGCA graded tier credit
        new_total = reward_dense.combine(reward, dense_term, all_pass=passed,
                                         all_pass_bonus=w.all_pass, dense_cap=w.dense_cap)
        comp["dense"] = new_total - reward
        reward = new_total

    return RewardResult(total=reward, passed=passed, checks_passed=n_pass,
                        checks_total=n_total, failure_type=failure_type,
                        components=comp, patch=patch, per_check=per_check)


class TaskReward:
    """Holds a prepared sandbox for one task and scores many completions against it (for RL)."""

    def __init__(self, task, run_dir, weights: Optional[RewardWeights] = None):
        self.task = task
        self.weights = weights or RewardWeights()
        self.sandbox = make_sandbox(task, run_dir)
        self.base = self.sandbox.prepare()

    def score(self, completion_text: str) -> RewardResult:
        return score_completion(self.task, completion_text, self.sandbox, self.weights)

    def close(self) -> None:
        self.sandbox.cleanup()
