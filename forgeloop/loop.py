"""The ForgeLoop control loop: propose -> verify -> (repair) -> store -> export.

    while attempts remain and budget remains:
        reset workspace to base
        coder proposes a patch (sees prior failures as repair feedback)
        verifier runs the real tools
        pass -> review, stop
        fail -> classify, feed back, retry
    save trajectory + export datasets
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from forgeloop.agents.coder import CoderAgent, PatchParseError
from forgeloop.agents.context import build_context
from forgeloop.agents.reviewer import heuristic_review
from forgeloop.config import RUNS_DIR
from forgeloop.providers.registry import build_providers
from forgeloop.runtime.patch_apply import PathViolation
from forgeloop.runtime.sandbox import make_sandbox
from forgeloop.schemas.task import Task
from forgeloop.schemas.trajectory import Attempt, Trajectory, Verdict
from forgeloop.storage.store import export_datasets, save_run
from forgeloop.training.select import produce_best_of_n
from forgeloop.verifiers.command_verifier import classify_failure, run_verifier


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _run_dir_for(task: Task) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return RUNS_DIR / task.task_id / stamp


def run_task(task: Task, models_cfg: Optional[Path] = None,
             run_dir: Optional[Path] = None, log=print, router=None,
             best_of_n: int = 1, verifier_adapter: Optional[str] = None,
             export: bool = True, select_mode: str = "execution") -> tuple[Trajectory, dict]:
    run_dir = Path(run_dir) if run_dir else _run_dir_for(task)
    run_dir.mkdir(parents=True, exist_ok=True)

    sandbox = make_sandbox(task, run_dir)
    if not sandbox.is_isolated:
        log("  [!] LocalSandbox: commands run on the host (NOT isolated). "
            "Use trusted tasks only.")

    # Everything after the sandbox is created runs under try/finally so an isolated
    # sandbox (e.g. DockerSandbox) is always torn down — even on exception or
    # KeyboardInterrupt — and never leaks a running container.
    try:
        return _run_task_inner(task, sandbox, models_cfg, run_dir, log, router,
                               best_of_n, verifier_adapter, export, select_mode)
    finally:
        sandbox.cleanup()


def _run_task_inner(task: Task, sandbox, models_cfg: Optional[Path],
                    run_dir: Path, log, router=None,
                    best_of_n: int = 1, verifier_adapter: Optional[str] = None,
                    export: bool = True, select_mode: str = "execution") -> tuple[Trajectory, dict]:
    base = sandbox.prepare()
    log(f"  base commit: {base[:12]}")

    providers = build_providers(task, models_cfg)
    coder = CoderAgent(providers["coder"])
    current_key = task.agents.coder  # tracked for the optional model router
    context = build_context(sandbox, task)

    traj = Trajectory(task_id=task.task_id, started_at=_now())
    budget = task.limits.max_cost_usd

    for i in range(task.limits.max_attempts):
        sandbox.reset()

        # Optional model router: pick the coder model for this attempt by signal. Skipped for
        # mock-scripted tasks (routing is a models.yaml concept) and a no-op unless enabled.
        if router is not None and task.mock is None:
            from forgeloop.providers.registry import resolve_provider

            last_ft = traj.attempts[-1].failure_type if traj.attempts else None
            hist = [a.verdict.value for a in traj.attempts]
            key = router.decide(task, i, last_ft, hist)
            if key != current_key:
                try:
                    coder = CoderAgent(resolve_provider(key, models_cfg))
                    current_key = key
                    log(f"  router -> model key '{key}'")
                except Exception as exc:  # noqa: BLE001 — keep the current model on any failure
                    log(f"  router: keeping '{current_key}' ({exc})")

        attempt_id = uuid.uuid4().hex[:12]

        attempt = Attempt(
            attempt_id=attempt_id, index=i, model=getattr(coder.provider, "model", "?"),
            agent_role="coder", created_at=_now(),
        )

        try:
            if best_of_n and best_of_n > 1:
                out = produce_best_of_n(coder, task, context, traj.attempts, sandbox,
                                        n=best_of_n, verifier_adapter=verifier_adapter,
                                        select_mode=select_mode, log=log)
            else:
                out = coder.produce(task, context, traj.attempts)
        except PatchParseError as exc:
            attempt.verdict = Verdict.error
            attempt.failure_type = "patch_parse_error"
            attempt.failure_summary = str(exc)
            traj.attempts.append(attempt)
            log(f"  attempt {i + 1}: ERROR (could not parse patch)")
            continue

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

        checks, passed = run_verifier(sandbox, task)
        attempt.checks = checks

        if passed:
            attempt.verdict = Verdict.passed
            traj.attempts.append(attempt)
            traj.final_patch = attempt.patch
            traj.review = heuristic_review(attempt.patch, files_changed, task)
            traj.status = "failed_then_passed" if i > 0 else "passed"
            log(f"  attempt {i + 1}: PASS  ({len(files_changed)} file(s) changed)")
            break

        attempt.verdict = Verdict.failed
        ftype, summary = classify_failure(checks, task.language)
        attempt.failure_type = ftype
        attempt.failure_summary = summary
        traj.attempts.append(attempt)
        log(f"  attempt {i + 1}: FAIL  [{ftype}] {summary[:120]}")

        if budget and traj.total_cost_usd > budget:
            log(f"  budget exceeded (${traj.total_cost_usd:.2f} > ${budget:.2f}); stopping")
            break
    else:
        pass

    if traj.status == "pending":
        if all(a.verdict == Verdict.error for a in traj.attempts):
            traj.status = "error"
        else:
            traj.status = "failed"

    traj.finished_at = _now()
    report = save_run(traj, task, run_dir)
    # export=False (used by the bench harness) skips harvesting so measurement-only runs never
    # append to dataset/{sft,dpo,repair}.jsonl. Default True preserves the harvesting behavior.
    counts = export_datasets(traj, task) if export else {"sft": 0, "dpo": 0, "repair": 0}
    report["dataset_rows"] = counts
    return traj, report
