"""Stateful orchestrator: PLAN -> LOCALIZE -> PATCH -> VERIFY -> DEBUG -> REVIEW -> SAVE.

An OPT-IN alternative to loop.run_task. Instead of the coder doing everything, distinct agents
collaborate: a planner sketches the approach, a navigator (memory retrieval) localizes the
relevant files, the coder patches, the verifier judges, and on failure a debugger writes a
concrete repair note that feeds the next patch. It reuses the same sandbox / verifier / storage /
dataset-export, so trajectories and dataset rows come out identical in shape. `run_task` is
untouched — every existing demo runs the simple path exactly as before.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from forgeloop.agents.coder import CoderAgent, PatchParseError
from forgeloop.agents.context import RepoContext, build_context_with_memory
from forgeloop.agents.debugger import DebuggerAgent
from forgeloop.agents.navigator import RepoNavigatorAgent
from forgeloop.agents.planner import PlannerAgent
from forgeloop.agents.reviewer import heuristic_review
from forgeloop.config import RUNS_DIR
from forgeloop.providers.registry import build_providers
from forgeloop.runtime.patch_apply import PathViolation
from forgeloop.runtime.sandbox import make_sandbox
from forgeloop.schemas.task import Task
from forgeloop.schemas.trajectory import Attempt, Trajectory, Verdict
from forgeloop.storage.store import export_datasets, save_run
from forgeloop.verifiers.command_verifier import classify_failure, run_verifier


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_task_stateful(task: Task, models_cfg: Optional[Path] = None,
                      run_dir: Optional[Path] = None, log=print) -> tuple[Trajectory, dict]:
    if run_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        run_dir = RUNS_DIR / task.task_id / stamp
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    sandbox = make_sandbox(task, run_dir)
    if not sandbox.is_isolated:
        log("  [!] LocalSandbox: commands run on the host (NOT isolated). Trusted tasks only.")
    try:
        return _run_inner(task, sandbox, models_cfg, run_dir, log)
    finally:
        sandbox.cleanup()


def _run_inner(task: Task, sandbox, models_cfg: Optional[Path],
               run_dir: Path, log) -> tuple[Trajectory, dict]:
    base = sandbox.prepare()
    log(f"  base commit: {base[:12]}  [stateful]")

    providers = build_providers(task, models_cfg)
    planner = PlannerAgent(providers["planner"])
    navigator = RepoNavigatorAgent()
    coder = CoderAgent(providers["coder"])
    debugger = DebuggerAgent(providers["debugger"])

    traj = Trajectory(task_id=task.task_id, started_at=_now())

    # --- PLAN ---
    base_context = build_context_with_memory(sandbox, task)
    plan = planner.plan(task, base_context)
    traj.stages.append("plan")
    log(f"  PLAN: {(plan[:90] or '(none)').replace(chr(10), ' ')}")

    # --- LOCALIZE ---
    relevant = navigator.localize(sandbox, task)
    traj.stages.append("localize")
    log(f"  LOCALIZE: {relevant}")

    # Fold the plan + localization into the context the coder sees (the files themselves are
    # already chosen by build_context_with_memory; here we prepend a header for the model).
    header_lines = []
    if plan:
        header_lines.append("# Plan\n" + plan)
    if relevant:
        header_lines.append("# Most relevant files: " + ", ".join(relevant))
    tree = ("\n\n".join(header_lines) + "\n\n" + base_context.tree) if header_lines else base_context.tree
    context = RepoContext(tree=tree, files=base_context.files)

    budget = task.limits.max_cost_usd
    for i in range(task.limits.max_attempts):
        sandbox.reset()

        # --- DEBUG (only after a real failure) ---
        debug_note = ""
        if i > 0 and traj.attempts and traj.attempts[-1].verdict == Verdict.failed:
            debug_note = debugger.diagnose(task, traj.attempts[-1])
            traj.stages.append("debug")
            log(f"  DEBUG: {debug_note[:90].replace(chr(10), ' ')}")

        attempt = Attempt(
            attempt_id=uuid.uuid4().hex[:12], index=i,
            model=getattr(coder.provider, "model", "?"), agent_role="coder", created_at=_now(),
        )

        # --- PATCH ---
        try:
            out = coder.produce(task, context, traj.attempts, debug_note=debug_note)
        except PatchParseError as exc:
            attempt.verdict = Verdict.error
            attempt.failure_type = "patch_parse_error"
            attempt.failure_summary = str(exc)
            traj.attempts.append(attempt)
            traj.stages.append("patch")
            log(f"  attempt {i + 1}: ERROR (could not parse patch)")
            continue
        traj.stages.append("patch")

        attempt.prompt = out.prompt
        attempt.response = out.response.text
        attempt.notes = out.notes
        attempt.cost_usd = out.response.cost_usd
        traj.total_cost_usd += out.response.cost_usd

        try:
            files_changed = sandbox.materialize(out.files)
        except PathViolation as exc:
            attempt.verdict = Verdict.error
            attempt.failure_type = "path_violation"
            attempt.failure_summary = str(exc)
            traj.attempts.append(attempt)
            log(f"  attempt {i + 1}: BLOCKED ({exc})")
            continue

        attempt.files_changed = files_changed
        attempt.patch = sandbox.patch()

        # --- VERIFY ---
        checks, passed = run_verifier(sandbox, task)
        attempt.checks = checks

        if passed:
            attempt.verdict = Verdict.passed
            traj.attempts.append(attempt)
            traj.final_patch = attempt.patch
            # --- REVIEW ---
            traj.review = heuristic_review(attempt.patch, files_changed, task)
            traj.stages.append("review")
            traj.status = "failed_then_passed" if i > 0 else "passed"
            log(f"  attempt {i + 1}: PASS  REVIEW score={traj.review.score} risk={traj.review.risk}")
            break

        attempt.verdict = Verdict.failed
        ftype, summary = classify_failure(checks, task.language)
        attempt.failure_type = ftype
        attempt.failure_summary = summary
        traj.attempts.append(attempt)
        log(f"  attempt {i + 1}: FAIL  [{ftype}] {summary[:100]}")

        if budget and traj.total_cost_usd > budget:
            log(f"  budget exceeded (${traj.total_cost_usd:.2f} > ${budget:.2f}); stopping")
            break

    if traj.status == "pending":
        if all(a.verdict == Verdict.error for a in traj.attempts):
            traj.status = "error"
        else:
            traj.status = "failed"

    traj.finished_at = _now()
    report = save_run(traj, task, run_dir)
    report["dataset_rows"] = export_datasets(traj, task)
    report["stages"] = list(traj.stages)
    return traj, report
