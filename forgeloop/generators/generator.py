"""Synthetic task generator (bug injection).

`generate_tasks` turns a PASSING repo into VERIFIED coding tasks:

  1. Prepare a clean workspace from `repo_path` and run the verifier on it. If the
     clean repo does NOT pass, it is not a valid base -> log + abort (returns []).
  2. Enumerate candidate single-site mutations over the repo's source files.
  3. For each candidate: reset the workspace, apply the mutation, run the verifier.
     If the verifier now FAILS, this is a VALID task. Classify the failure and record
     the ground-truth fix (the original file contents).
  4. Emit, per valid task, a self-contained seed repo containing the BUG at
     `out_dir/<task_id>/repo/`, a Task YAML pointing at it, and a `ground_truth.json`
     ({file, original_contents}) so the fix can be evaluated later.

Uses the existing LocalSandbox / git_ops / command_verifier machinery; no Docker, no
network, stdlib + pyyaml + pydantic only.
"""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from forgeloop.generators.mutations import Mutation, mutate_text
from forgeloop.runtime import git_ops
from forgeloop.runtime.sandbox import LocalSandbox
from forgeloop.schemas.task import Limits, Task, VerifierSpec
from forgeloop.verifiers.command_verifier import classify_failure, run_verifier


# Source extensions we are willing to mutate, per language.
_SOURCE_EXTS = {
    "python": {".py"},
    "rust": {".rs"},
}

# Directory/name fragments that mark test code — never mutated, and listed as
# forbidden_paths on emitted tasks so a solver can't "fix" by editing the tests.
_TEST_MARKERS = ("test", "tests")


@dataclass
class GeneratedTask:
    task_id: str
    task_yaml: Path
    seed_repo: Path
    ground_truth: Path
    mutated_file: str
    mutation_name: str
    failure_type: str
    failure_summary: str


@dataclass
class _Plan:
    out_dir: Path
    n: int
    max_candidates: int
    log: object
    valid: list[GeneratedTask] = field(default_factory=list)


def _is_test_path(rel: str) -> bool:
    parts = Path(rel.replace("\\", "/")).parts
    name = parts[-1].lower() if parts else ""
    if name.startswith("test_") or name.endswith("_test.py") or name.endswith("_test.rs"):
        return True
    return any(p.lower() in _TEST_MARKERS for p in parts)


def _discover_sources(workspace: Path, language: str) -> list[str]:
    """Return repo-relative POSIX paths of mutable source files (non-test)."""
    exts = _SOURCE_EXTS.get(language, set())
    out: list[str] = []
    for p in sorted(workspace.rglob("*")):
        if not p.is_file() or p.suffix not in exts:
            continue
        rel = p.relative_to(workspace).as_posix()
        if rel.startswith(".git/") or _is_test_path(rel):
            continue
        out.append(rel)
    return out


def _forbidden_for(workspace: Path, language: str) -> list[str]:
    """Best-effort list of test paths to forbid edits to, drawn from the real tree."""
    forbidden: set[str] = set()
    for p in workspace.rglob("*"):
        if p.is_dir() and p.name.lower() in _TEST_MARKERS:
            forbidden.add(p.relative_to(workspace).as_posix() + "/")
        elif p.is_file() and _is_test_path(p.relative_to(workspace).as_posix()):
            forbidden.add(p.relative_to(workspace).as_posix())
    return sorted(forbidden)


def _make_probe_task(repo_path: str, checks: list[str], language: str,
                     timeout: int = 120) -> Task:
    """A minimal Task used only to drive the sandbox + verifier during generation.

    `timeout` bounds EACH candidate's verifier command, so a single pathological mutation
    (e.g. one that sends the code into an infinite loop) can't hang the whole generation."""
    return Task(
        task_id="__gen_probe__",
        repo_url=repo_path,
        language=language,
        verifier=VerifierSpec(checks=list(checks)),
        # generation must be able to write anywhere in the workspace
        allowed_paths=[],
        forbidden_paths=[],
        limits=Limits(max_attempts=1, timeout_seconds=timeout, max_cost_usd=0.0),
        sandbox="local",
    )


def _write_file(workspace: Path, rel: str, contents: str) -> None:
    dest = (workspace / rel)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(contents, encoding="utf-8")


def _emit_seed_repo(workspace: Path, dest_repo: Path) -> None:
    """Copy the current (mutated) workspace tree into `dest_repo`, minus git/artifacts."""
    if dest_repo.exists():
        shutil.rmtree(dest_repo)
    ignore = shutil.ignore_patterns(
        ".git", "__pycache__", "*.pyc", ".venv", "venv", "env",
        "node_modules", "target", "runs", "dataset", "workspaces",
    )
    shutil.copytree(workspace, dest_repo, ignore=ignore)


def generate_tasks(
    repo_path: str,
    language: str,
    verifier_checks: list[str],
    out_dir: str | Path,
    n: int = 5,
    max_candidates: int = 200,
    candidate_timeout: int = 120,
    emit_mock: bool = True,
    work_root: str | Path | None = None,
    backtranslate: bool = False,
    provider=None,
    include_ast: bool = False,
    gate_oracle: bool = False,
    gate_min_strength: float | None = None,
    log=print,
) -> list[GeneratedTask]:
    """Generate up to `n` verified bug-injection tasks from a passing repo.

    Returns the list of GeneratedTask actually emitted (each one verified to FAIL in
    its buggy seed state). Returns [] if the clean repo does not pass the checks.

    ``gate_oracle`` (OFF by default) turns on the weak-oracle ADMISSION gate
    (:mod:`forgeloop.verifiers.admission`): before a verified task is emitted, its real-execution
    oracle is assessed on the task + its known-good ground truth (the ORIGINAL source), and a task
    whose oracle is too weak / gameable / impossible is QUARANTINED (skipped, not emitted) —
    Survive-or-Collapse (2605.22217): strict data gating is the sufficient stability lever against
    self-play collapse. The gate can only ever EXCLUDE a weak oracle; it never certifies a pass and
    consults no model (every signal is the real toolchain's verdict on the task's own ground
    truth/mutants/cheats). With ``gate_oracle=False`` (the default) NO admission audit runs and task
    emission is BYTE-IDENTICAL to before. ``gate_min_strength`` overrides the admission threshold
    (default: ``admission.DEFAULT_MIN_STRENGTH``).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # A scratch area to hold the disposable verification workspace.
    work_root = Path(work_root) if work_root else out_dir / "_work"
    work_root.mkdir(parents=True, exist_ok=True)

    probe = _make_probe_task(str(repo_path), verifier_checks, language, candidate_timeout)
    sandbox = LocalSandbox(probe, work_root)
    base = sandbox.prepare()
    log(f"  prepared workspace @ base {base[:12]}")

    # Step 1: the clean repo MUST pass, or it is not a valid base.
    sandbox.reset()
    clean_results, clean_passed = run_verifier(sandbox, probe)
    if not clean_passed:
        ftype, summary = classify_failure(clean_results, language)
        log(f"  [skip] clean repo does NOT pass the verifier ({ftype}: {summary[:120]}). "
            "A passing base is required.")
        return []
    log("  clean repo PASSES -> valid base")

    sources = _discover_sources(sandbox.workspace, language)
    if not sources:
        log(f"  [skip] no mutable {language} source files found")
        return []
    log(f"  mutable sources: {sources}")

    forbidden = _forbidden_for(sandbox.workspace, language)

    # Step 2: enumerate candidate mutations across all source files.
    originals: dict[str, str] = {}
    candidates: list[Mutation] = []
    for rel in sources:
        text = (sandbox.workspace / rel).read_text(encoding="utf-8")
        originals[rel] = text
        candidates.extend(mutate_text(text, language, rel, include_ast=include_ast))
    log(f"  {len(candidates)} candidate mutation(s) generated")
    if max_candidates and len(candidates) > max_candidates:
        candidates = candidates[:max_candidates]

    emitted: list[GeneratedTask] = []
    seen_files_done = 0

    # Step 3: for each candidate, apply -> verify -> keep if it now FAILS.
    for idx, mut in enumerate(candidates):
        if len(emitted) >= n:
            break
        sandbox.reset()
        _write_file(sandbox.workspace, mut.file, mut.mutated_text)

        results, passed = run_verifier(sandbox, probe)
        if passed:
            # mutation was harmless (semantically equivalent / uncovered) -> skip
            continue

        ftype, summary = classify_failure(results, language)
        task_id = f"gen-{language}-{mut.name}-{idx:03d}"
        task_dir = out_dir / task_id
        task_dir.mkdir(parents=True, exist_ok=True)

        # Step 4a: emit a seed repo that contains the BUG (current workspace state).
        seed_repo = task_dir / "repo"
        _emit_seed_repo(sandbox.workspace, seed_repo)

        # Step 4b: ground-truth fix = restore the original file contents.
        ground_truth = task_dir / "ground_truth.json"
        ground_truth.write_text(json.dumps({
            "file": mut.file,
            "original_contents": originals[mut.file],
            "mutation": mut.name,
            "description": mut.description,
            "failure_type": ftype,
        }, indent=2), encoding="utf-8")

        # Step 4c: emit the Task YAML pointing at the buggy seed repo.
        if backtranslate:
            # Issue BACK-TRANSLATION: write the issue FROM the executed fail->pass evidence,
            # symptom-first, WITHOUT naming the fix. provider optional (deterministic offline
            # template when None). Lazy import keeps generator's import surface unchanged by default.
            from forgeloop.generators.backtranslate import build_issue
            issue = build_issue(mut.name, ftype, summary, mut.description, mut.file, provider)
        else:
            issue = (
                f"A regression was introduced in {mut.file}. "
                f"The verifier fails: {summary}. "
                f"Find and fix it without changing tests."
            )
        task_obj = {
            "task_id": task_id,
            # Absolute path so the emitted YAML resolves correctly regardless of the CWD it
            # is later run from (git_ops.prepare_workspace expanduser/resolves it anyway).
            "repo_url": _repo_url_for(seed_repo),
            "base_commit": "HEAD",
            "language": language,
            "task_type": "bug_fix",
            "issue_text": issue,
            "allowed_paths": [mut.file],
            "forbidden_paths": forbidden,
            "verifier": {"checks": list(verifier_checks)},
            "limits": {"max_attempts": 3, "timeout_seconds": 600, "max_cost_usd": 0.0},
            "sandbox": "local",
        }
        if emit_mock:
            # Offline mock script makes `forgeloop run` self-contained (no SDK/API key/network):
            # attempt 1 keeps the bug -> the verifier fails (a real rejected sample); attempt 2
            # reverts to the original -> the verifier passes. Net: "failed_then_passed".
            # Pass emit_mock=False (CLI: --no-mock) to have a REAL model solve the task instead.
            task_obj["mock"] = {
                "responses": [
                    {"files": {mut.file: mut.mutated_text},
                     "notes": "Leave the regression in place (intentionally wrong first attempt)."},
                    {"files": {mut.file: originals[mut.file]},
                     "notes": "Revert the regression to the original, passing implementation."},
                ]
            }
        task_yaml = task_dir / "task.yaml"
        task_yaml.write_text(
            yaml.safe_dump(task_obj, sort_keys=False, default_flow_style=False),
            encoding="utf-8",
        )

        # Weak-oracle ADMISSION gate (OFF by default). Assess THIS task's real-execution oracle on its
        # known-good ground truth (the ORIGINAL, passing source) and QUARANTINE it if the oracle is too
        # weak / gameable / impossible — strict data gating against self-play collapse (2605.22217). The
        # gate only ever EXCLUDES; it never certifies a pass and runs no model. When it quarantines, we
        # discard the just-written task_dir so a rejected task leaves no artifact. Lazy import keeps the
        # generator's default import surface (and behavior) byte-identical when gate_oracle is off.
        if gate_oracle:
            from forgeloop.verifiers.admission import DEFAULT_MIN_STRENGTH, should_admit
            _thr = gate_min_strength if gate_min_strength is not None else DEFAULT_MIN_STRENGTH
            emitted_task = Task.from_yaml(task_yaml)
            gate_reference = {mut.file: originals[mut.file]}
            admit, admission = should_admit(emitted_task, gate_reference, min_strength=_thr)
            if not admit:
                log(f"  [quarantine] {task_id} — {admission.reason}")
                shutil.rmtree(task_dir, ignore_errors=True)
                continue

        gt = GeneratedTask(
            task_id=task_id,
            task_yaml=task_yaml,
            seed_repo=seed_repo,
            ground_truth=ground_truth,
            mutated_file=mut.file,
            mutation_name=mut.name,
            failure_type=ftype,
            failure_summary=summary,
        )
        emitted.append(gt)
        log(f"  [valid] {task_id}  ({mut.name} in {mut.file}) -> {ftype}")

    if not emitted:
        log("  no valid tasks produced (no mutation broke the verifier)")
    else:
        log(f"  emitted {len(emitted)} valid task(s) into {out_dir}")
    return emitted


def _repo_url_for(seed_repo: Path) -> str:
    """Emit an ABSOLUTE seed-repo path.

    Earlier this returned a CWD-relative path, which silently broke when the task YAML was
    later run from a different directory than the one it was generated in. An absolute path
    is portable across CWDs (git_ops.prepare_workspace expanduser/resolves it before use);
    the only constraint is that the seed repo itself is not moved on disk.
    """
    return seed_repo.resolve().as_posix()
