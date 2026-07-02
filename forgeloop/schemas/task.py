"""The `Task` — the unit of work the whole system revolves around."""
from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, Field


class TaskType(str, Enum):
    bug_fix = "bug_fix"
    feature = "feature"
    refactor = "refactor"
    test_gen = "test_gen"
    migration = "migration"


class VerifierSpec(BaseModel):
    """Commands the verifier runs. `setup` runs first (a failure aborts the attempt);
    every command in `checks` must exit 0 for the attempt to pass."""

    image: Optional[str] = None  # docker image — used by DockerSandbox
    e2b_template: Optional[str] = None  # E2B template id/alias — used by E2BSandbox (NOT a docker image)
    network: bool = False  # DockerSandbox: opt into network (default --network none)
    setup: list[str] = Field(default_factory=list)
    checks: list[str] = Field(default_factory=list)
    # Held-out checks: run by the REAL toolchain but NEVER serialized into the coder prompt
    # (build_coder_user emits no checks, so these are naturally invisible). A patch that passes
    # `checks` but fails a hidden check is overfit -> counted FAILED. Empty (default) = today.
    hidden_checks: list[str] = Field(default_factory=list)
    # Replace the cloned .git with a fresh single-commit repo before checks run, so upstream
    # history + origin remote cannot be mined for the fix. Default False = full history kept (today).
    seal_history: bool = False


class Limits(BaseModel):
    max_attempts: int = 3
    timeout_seconds: int = 900
    max_cost_usd: float = 2.00


class AgentMap(BaseModel):
    """Maps each role to a model key defined in configs/models.yaml."""

    planner: str = "boss"
    coder: str = "coder"
    debugger: str = "coder"
    reviewer: str = "boss"


class MockScript(BaseModel):
    """Canned responses for the offline MockProvider, consumed in order.

    Each entry mirrors the agent output contract: {"files": {path: contents}, "notes": "..."}.
    Used to script deterministic fail->pass demos without an LLM."""

    responses: list[dict[str, Any]] = Field(default_factory=list)


class Task(BaseModel):
    task_id: str
    repo_url: str  # remote URL (https/git@) OR a local path (relative to CWD or absolute)
    base_commit: str = "HEAD"
    language: str = "python"
    task_type: TaskType = TaskType.bug_fix
    issue_text: str = ""

    allowed_paths: list[str] = Field(default_factory=list)  # empty => all paths writable
    forbidden_paths: list[str] = Field(default_factory=list)

    verifier: VerifierSpec = Field(default_factory=VerifierSpec)
    agents: AgentMap = Field(default_factory=AgentMap)
    limits: Limits = Field(default_factory=Limits)

    sandbox: Literal["local", "docker", "e2b"] = "local"  # validated at parse time
    mock: Optional[MockScript] = None

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Task":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(**data)
