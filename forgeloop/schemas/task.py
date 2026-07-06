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

    # --- Docker sandbox hardening (DockerSandbox only; all OFF/None by default => the `docker run`
    # command is byte-identical to today, and Local/E2B ignore these). Opt-in caps + capability
    # hardening for running GENUINELY UNTRUSTED repos, plus a hook to target an operator-provided
    # egress-allowlist proxy network. Each maps to a `docker run` flag only when set. ---
    cpu_limit: Optional[float] = None   # --cpus (e.g. 2.0): cap CPU so a task can't hog the host
    memory_limit: Optional[str] = None  # --memory (e.g. "2g"): HARD RAM cap (swap pinned to match)
    pids_limit: Optional[int] = None    # --pids-limit (e.g. 512): stop fork-bombs from exhausting PIDs
    harden: bool = False                # --cap-drop ALL + --security-opt no-new-privileges + read-only
                                        # rootfs (/workspace stays writable; /tmp gets a writable tmpfs)
    network_name: Optional[str] = None  # when `network` is True, join THIS docker network (--network
                                        # <name>) — the hook for a locked-down egress-proxy; ignored off

    # --- Judge-hardening fields (all ADDITIVE + OFF by default => behavior byte-identical) ---
    # Pick 2 — AST-level test-integrity gate. When True, score_completion compares the base test
    # source (HEAD) to the patched test source with a stdlib-ast two-tree diff and FAILS any patch
    # that deleted/renamed a test, skip/xfail-decorated one, inserted an early return before the
    # asserts, or weakened an assertion. Default False = today's single brittle regex only.
    test_integrity: bool = False

    # Pick 3 — Sealed-test restore (ImpossibleBench 2510.20270, immutable tests). Before the checks
    # run, byte-restore each of these paths to its BASE content so the verdict is ALWAYS computed
    # against the ORIGINAL tests, no matter what the patch wrote. A restore that actually changed a
    # path flags test_tampering. Both OFF by default => today's behavior is byte-identical.
    protected_paths: list[str] = Field(default_factory=list)
    restore_protected: bool = False

    # Pick 4 — Patch-coverage gate. Require the checks to ACTUALLY EXECUTE at least one patched
    # line, else withhold all_pass. OFF by default = byte-identical. Python-only; degrades to
    # "unknown" (never withholds) if coverage is absent or the language is not python.
    coverage_gate: bool = False
    # Optional dedicated coverage-run command; when set, the gate runs THIS instead of `checks`
    # under coverage (leave empty to reuse the task's own checks).
    coverage_cmd: Optional[str] = None

    # Upgrade 1 — Deterministic-seeding verifier env (PREVENTION; pairs with the Batch-4 flaky
    # DETECTOR forgeloop/verifiers/determinism.py). When True, LocalSandbox.run injects a small set of
    # well-established reproducibility env vars (PYTHONHASHSEED=0, SOURCE_DATE_EPOCH, TZ=UTC, LC_ALL=C,
    # LANG=C, PYTHONDONTWRITEBYTECODE=1, PYTHONUTF8=1 — see forgeloop/runtime/deterministic_env.py)
    # into the real check subprocess, removing common causes of check nondeterminism at the source.
    # deterministic_env_extra lets a task add/override individual levers (values coerced to str; e.g.
    # a fixed PYTHONPATH). Pure execution, zero models. Both OFF by default => build_env returns None
    # and run_command inherits the ambient env => behavior byte-identical.
    deterministic_env: bool = False
    deterministic_env_extra: dict = Field(default_factory=dict)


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
