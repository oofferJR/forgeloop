"""Trajectory schema — the record of one task being attempted. This is the training goldmine."""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class Verdict(str, Enum):
    passed = "passed"
    failed = "failed"
    error = "error"  # the harness itself broke (bad patch parse, sandbox error, ...)


class CheckResult(BaseModel):
    command: str
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    duration_s: float = 0.0
    is_setup: bool = False
    timed_out: bool = False
    is_hidden: bool = False  # a held-out check (invisible to the coder); a hidden failure fails the verdict

    @property
    def passed(self) -> bool:
        return self.exit_code == 0


class Attempt(BaseModel):
    attempt_id: str
    index: int
    model: str
    agent_role: str

    prompt: str = ""
    response: str = ""
    patch: str = ""
    files_changed: list[str] = Field(default_factory=list)
    notes: str = ""

    checks: list[CheckResult] = Field(default_factory=list)
    verdict: Verdict = Verdict.error
    failure_type: Optional[str] = None
    failure_summary: str = ""

    cost_usd: float = 0.0
    created_at: str = ""


class Review(BaseModel):
    score: float = 0.0  # 0..10
    risk: str = "unknown"  # low | medium | high
    summary: str = ""
    flags: list[str] = Field(default_factory=list)


class Trajectory(BaseModel):
    task_id: str
    # pending | passed | failed_then_passed | failed | error
    status: str = "pending"
    attempts: list[Attempt] = Field(default_factory=list)
    final_patch: str = ""
    review: Optional[Review] = None

    total_cost_usd: float = 0.0
    started_at: str = ""
    finished_at: str = ""
    # Orchestration stages executed (stateful path only): plan/localize/patch/debug/review.
    stages: list[str] = Field(default_factory=list)

    def verifier_summary(self) -> dict[str, str]:
        """Compact {command: passed|failed} view of the final attempt's checks."""
        if not self.attempts:
            return {}
        last = self.attempts[-1]
        return {c.command: ("passed" if c.passed else "failed") for c in last.checks}
