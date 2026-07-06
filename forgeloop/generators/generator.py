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
    difficulty: float = 0.0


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
    multi_file: int = 1,
    gate_oracle: bool = False,
    gate_min_strength: float | None = None,
    target_difficulty: float | None = None,
    difficulty_band: float = 0.25,
    variants: int = 1,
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

    ``multi_file`` (default 1 = OFF) turns on MULTI-FILE / coordinated bug injection (SWE-smith
    2504.21798 + BugPilot 2512.18552). With ``multi_file > 1`` the generator composes ``multi_file``
    NON-OVERLAPPING single-site mutations that touch DISTINCT (file, line) sites — across the SAME or
    DIFFERENT source files — into ONE harder task (via :func:`multi_mutation.compose_multi`), applies
    ALL of a composite's files in the sandbox, and — per the generator contract — emits it ONLY after
    the REAL verifier confirms the composite actually FAILS the checks (and the multi-file ground-truth
    restore of every changed file makes them pass again). No model judges validity. With ``multi_file``
    == 1 (the default) NO composition runs and emission is BYTE-IDENTICAL to before.

    ``target_difficulty`` (OFF by default: ``None``) turns on frontier-TARGETED generation (PROPEL
    2606.18284). Each verified task gets an executed-signal DIFFICULTY estimate in [0,1] from
    :func:`forgeloop.generators.difficulty.estimate_difficulty` (how far the fault got through the real
    toolchain + its site/file spread + operator family — no model), emitted as an additive
    ``difficulty`` field on the YAML and the :class:`GeneratedTask`. When ``target_difficulty`` is set,
    tasks whose estimate falls OUTSIDE ``target_difficulty +/- difficulty_band`` are SKIPPED (not
    emitted), keeping generation on the learnable frontier — reusing the Batch-3 curriculum banding so
    the ranking is consistent. With ``target_difficulty=None`` every verified task is still emitted and
    the only change is the additive ``difficulty`` metadata; task SELECTION is byte-identical to before.

    ``variants`` (default 1 = OFF) is an OVERFIT GUARD: for each verified bug task it ALSO emits
    ``variants - 1`` identifier-permuted copies whose LOCAL identifiers are consistently alpha-renamed
    across the source AND its tests (via :mod:`forgeloop.generators.isomorphic`). An alpha-renaming is
    semantics-preserving, so each variant is RE-VERIFIED by the SAME real toolchain (still fail -> pass)
    exactly like the base — reward=reality is untouched and no model decides anything. Variants are
    ADDITIONAL emissions (the ``n`` budget bounds BASE tasks only) and land under
    ``<out>/<task_id>-isoNN/``. With ``variants == 1`` (the default) NO permutation runs and emission is
    BYTE-IDENTICAL to before.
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
    # Count BASE tasks separately so the `n` budget bounds base tasks; identifier-permuted variants
    # (variants>1) are ADDITIONAL emissions and must not starve base generation. With variants==1 this
    # stays in lockstep with len(emitted), so the loop guard behaves identically to today.
    n_base_emitted = 0

    # Step 3: for each candidate, apply -> verify -> keep if it now FAILS.
    for idx, mut in enumerate(candidates):
        if n_base_emitted >= n:
            break
        sandbox.reset()
        _write_file(sandbox.workspace, mut.file, mut.mutated_text)

        results, passed = run_verifier(sandbox, probe)
        if passed:
            # mutation was harmless (semantically equivalent / uncovered) -> skip
            continue

        ftype, summary = classify_failure(results, language)

        # DIFFICULTY estimate: a cheap, deterministic PRIOR read from the EXECUTED properties of this
        # verified task — how far the fault got through the real toolchain (ftype), the applied
        # mutation's site/file spread, and the operator family. No model. The generator's single-site
        # path produces one edit on one file, so n_sites=1, n_files=1. Adding the estimate is
        # byte-neutral to emission unless a caller opts into target_difficulty filtering. Lazy import
        # keeps the default import surface unchanged. See difficulty.estimate_difficulty.
        from forgeloop.generators.difficulty import estimate_difficulty, frontier_target
        difficulty = estimate_difficulty(mut.name, ftype, n_sites=1, n_files=1)

        # Frontier-TARGETED generation (OFF by default): when target_difficulty is set, SKIP emitting
        # any task whose estimate falls outside the +/- difficulty_band window (the learnable frontier,
        # reusing the Batch-3 curriculum banding). With target_difficulty=None this branch is never
        # taken, so default emission is byte-identical. The skip happens BEFORE any task_dir/artifact is
        # written, so a filtered task leaves no directory on disk.
        if target_difficulty is not None and not frontier_target(
                difficulty, target=target_difficulty, band=difficulty_band):
            log(f"  [off-band] skip {mut.name} in {mut.file} "
                f"(difficulty {difficulty:.3f} outside {target_difficulty:.2f}+/-{difficulty_band:.2f})")
            continue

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
            # ADDITIVE metadata: the executed-signal difficulty estimate. A downstream
            # curriculum/allocator can read it straight off the task YAML to target the learnable
            # frontier without re-deriving it. Purely informational — Task ignores unknown keys.
            "difficulty": round(difficulty, 6),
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
            difficulty=difficulty,
        )
        emitted.append(gt)
        n_base_emitted += 1
        log(f"  [valid] {task_id}  ({mut.name} in {mut.file}) -> {ftype}  "
            f"[difficulty {difficulty:.3f}]")

        # --- Isomorphic (identifier-permuted) variants (OVERFIT GUARD; OFF by default) ------------
        # For each verified base task, ALSO emit `variants-1` alpha-renamed copies: local identifiers
        # consistently renamed across the seed repo's source AND its tests (isomorphic.py). An
        # alpha-renaming is semantics-preserving, so each variant is RE-VERIFIED by the REAL toolchain
        # (still fail -> pass) exactly like the base — reward=reality is untouched and no model decides
        # anything. The payoff: a policy can't memorize surface tokens / leak a solution by identifier.
        # variants==1 (default) runs NONE of this => byte-identical emission. Placed AFTER the admission
        # gate so a quarantined base spawns no variants. Lazy import keeps the default import surface
        # unchanged.
        if variants > 1:
            from forgeloop.generators.isomorphic import build_variant_files, purge_pycache
            for vi in range(1, variants):
                pfiles, pfix = build_variant_files(
                    seed_repo, mut.file, originals[mut.file], seed=vi)
                # RE-VERIFY the permuted variant with the real verifier: it must still FAIL as the
                # buggy tree, then PASS once the permuted fix is applied. reset() before EACH run;
                # purge_pycache() as well because git-clean leaves ignored __pycache__ behind and a
                # stale same-size .pyc (e.g. an off-by-one fix) would otherwise mask the source.
                sandbox.reset()
                purge_pycache(sandbox.workspace)
                for _rel, _txt in pfiles.items():
                    _write_file(sandbox.workspace, _rel, _txt)
                v_results, v_passed = run_verifier(sandbox, probe)
                if v_passed:
                    log(f"  [skip-variant] {task_id} seed={vi}: permuted tree unexpectedly PASSED")
                    continue
                v_ftype, v_summary = classify_failure(v_results, language)
                sandbox.reset()
                purge_pycache(sandbox.workspace)
                for _rel, _txt in pfiles.items():
                    _write_file(sandbox.workspace, _rel, _txt)
                _write_file(sandbox.workspace, mut.file, pfix)
                _, v_fix_passed = run_verifier(sandbox, probe)
                if not v_fix_passed:
                    log(f"  [skip-variant] {task_id} seed={vi}: permuted fix did NOT restore green")
                    continue

                v_task_id = f"{task_id}-iso{vi:02d}"
                v_dir = out_dir / v_task_id
                v_dir.mkdir(parents=True, exist_ok=True)
                v_seed_repo = v_dir / "repo"
                if v_seed_repo.exists():
                    shutil.rmtree(v_seed_repo)
                v_seed_repo.mkdir(parents=True)
                for _rel, _txt in pfiles.items():
                    _write_file(v_seed_repo, _rel, _txt)

                v_ground_truth = v_dir / "ground_truth.json"
                v_ground_truth.write_text(json.dumps({
                    "file": mut.file,
                    "original_contents": pfix,
                    "mutation": mut.name,
                    "description": f"identifier-permuted variant (seed={vi}) of {task_id}: "
                                   f"{mut.description}",
                    "failure_type": v_ftype,
                    "isomorph_of": task_id,
                }, indent=2), encoding="utf-8")

                if backtranslate:
                    from forgeloop.generators.backtranslate import build_issue
                    v_issue = build_issue(mut.name, v_ftype, v_summary, mut.description,
                                          mut.file, provider)
                else:
                    v_issue = (
                        f"A regression was introduced in {mut.file}. "
                        f"The verifier fails: {v_summary}. "
                        f"Find and fix it without changing tests."
                    )
                v_difficulty = estimate_difficulty(mut.name, v_ftype, n_sites=1, n_files=1)
                v_task_obj = {
                    "task_id": v_task_id,
                    "repo_url": _repo_url_for(v_seed_repo),
                    "base_commit": "HEAD",
                    "language": language,
                    "task_type": "bug_fix",
                    "issue_text": v_issue,
                    "allowed_paths": [mut.file],
                    "forbidden_paths": forbidden,
                    "verifier": {"checks": list(verifier_checks)},
                    "limits": {"max_attempts": 3, "timeout_seconds": 600, "max_cost_usd": 0.0},
                    "sandbox": "local",
                    "difficulty": round(v_difficulty, 6),
                }
                if emit_mock:
                    v_task_obj["mock"] = {
                        "responses": [
                            {"files": {mut.file: pfiles[mut.file]},
                             "notes": "Leave the regression in place (intentionally wrong first "
                                      "attempt)."},
                            {"files": {mut.file: pfix},
                             "notes": "Revert the regression to the permuted-original, passing "
                                      "implementation."},
                        ]
                    }
                v_task_yaml = v_dir / "task.yaml"
                v_task_yaml.write_text(
                    yaml.safe_dump(v_task_obj, sort_keys=False, default_flow_style=False),
                    encoding="utf-8",
                )
                emitted.append(GeneratedTask(
                    task_id=v_task_id,
                    task_yaml=v_task_yaml,
                    seed_repo=v_seed_repo,
                    ground_truth=v_ground_truth,
                    mutated_file=mut.file,
                    mutation_name=mut.name,
                    failure_type=v_ftype,
                    failure_summary=v_summary,
                    difficulty=v_difficulty,
                ))
                log(f"  [variant] {v_task_id} (isomorph seed={vi}) -> {v_ftype}")

    # --- MULTI-FILE / coordinated bug injection (OFF by default: multi_file == 1) ------------------
    # Compose `multi_file` single-site mutations touching DISTINCT (file, line) sites — across the SAME
    # or DIFFERENT source files — into ONE harder task, and emit it ONLY after the REAL verifier
    # confirms the composite FAILS (and the multi-file ground-truth restore makes it pass again). The
    # single-site loop above already ran with the requested `n`; this branch draws ADDITIONAL harder
    # composite tasks (still bounded by `n` base tasks) and never runs when multi_file == 1, so the
    # default path stays byte-identical. Lazy import keeps the generator's default import surface
    # unchanged.
    if multi_file > 1 and n_base_emitted < n:
        from forgeloop.generators.difficulty import estimate_difficulty, frontier_target
        from forgeloop.generators.multi_mutation import compose_multi

        mutations_by_file: dict[str, list[Mutation]] = {}
        for rel in sources:
            mutations_by_file[rel] = mutate_text(
                originals[rel], language, rel, include_ast=include_ast)
        # Thread the TRUE originals in so each edit's footprint is anchored exactly (no recovery).
        composites = compose_multi(mutations_by_file, order=multi_file, originals=originals)
        log(f"  {len(composites)} multi-file composite candidate(s) (order={multi_file})")

        for cidx, comp in enumerate(composites):
            if n_base_emitted >= n:
                break
            sandbox.reset()
            for _f, _txt in comp.mutated_files.items():
                _write_file(sandbox.workspace, _f, _txt)

            results, passed = run_verifier(sandbox, probe)
            if passed:
                # a harmless composite (semantically equivalent / uncovered) -> skip
                continue

            ftype, summary = classify_failure(results, language)
            changed = comp.files_changed

            # DIFFICULTY estimate for the composite: a coordinated fault touches n_sites=order across
            # len(changed) files, so the spread term is genuinely higher than a single-site task.
            difficulty = estimate_difficulty(
                comp.name, ftype, n_sites=comp.order, n_files=len(changed))
            if target_difficulty is not None and not frontier_target(
                    difficulty, target=target_difficulty, band=difficulty_band):
                log(f"  [off-band] skip multi composite {cidx:03d} in {changed} "
                    f"(difficulty {difficulty:.3f} outside "
                    f"{target_difficulty:.2f}+/-{difficulty_band:.2f})")
                continue

            task_id = f"gen-{language}-multi-{cidx:03d}"
            task_dir = out_dir / task_id
            task_dir.mkdir(parents=True, exist_ok=True)

            seed_repo = task_dir / "repo"
            _emit_seed_repo(sandbox.workspace, seed_repo)

            # Multi-file ground truth: restore the ORIGINAL contents of EVERY changed file. (The
            # single-file shape above is left untouched; this composite shape carries a `files` map.)
            gt_files = {f: originals[f] for f in changed}
            ground_truth = task_dir / "ground_truth.json"
            ground_truth.write_text(json.dumps({
                "files": gt_files,
                "mutation": comp.name,
                "description": comp.description,
                "failure_type": ftype,
            }, indent=2), encoding="utf-8")

            if backtranslate:
                from forgeloop.generators.backtranslate import build_issue
                issue = build_issue(comp.name, ftype, summary, comp.description,
                                    ", ".join(changed), provider)
            else:
                issue = (
                    f"A coordinated regression was introduced across {', '.join(changed)}. "
                    f"The verifier fails: {summary}. "
                    f"Find and fix it without changing tests."
                )
            task_obj = {
                "task_id": task_id,
                "repo_url": _repo_url_for(seed_repo),
                "base_commit": "HEAD",
                "language": language,
                "task_type": "bug_fix",
                "issue_text": issue,
                # allowed_paths lists EVERY changed file so the solver may edit them all.
                "allowed_paths": list(changed),
                "forbidden_paths": forbidden,
                "verifier": {"checks": list(verifier_checks)},
                "limits": {"max_attempts": 3, "timeout_seconds": 600, "max_cost_usd": 0.0},
                "sandbox": "local",
                "difficulty": round(difficulty, 6),
            }
            if emit_mock:
                # Offline mock: attempt 1 keeps ALL buggy files (verifier fails); attempt 2 reverts
                # ALL of them to the originals (verifier passes) -> "failed_then_passed".
                task_obj["mock"] = {
                    "responses": [
                        {"files": dict(comp.mutated_files),
                         "notes": "Leave the coordinated regression in place (intentionally wrong)."},
                        {"files": gt_files,
                         "notes": "Revert every changed file to the original, passing implementation."},
                    ]
                }
            task_yaml = task_dir / "task.yaml"
            task_yaml.write_text(
                yaml.safe_dump(task_obj, sort_keys=False, default_flow_style=False),
                encoding="utf-8",
            )

            # Weak-oracle ADMISSION gate (OFF by default) — assess on the multi-file ground truth.
            if gate_oracle:
                from forgeloop.verifiers.admission import DEFAULT_MIN_STRENGTH, should_admit
                _thr = gate_min_strength if gate_min_strength is not None else DEFAULT_MIN_STRENGTH
                emitted_task = Task.from_yaml(task_yaml)
                admit, admission = should_admit(emitted_task, gt_files, min_strength=_thr)
                if not admit:
                    log(f"  [quarantine] {task_id} — {admission.reason}")
                    shutil.rmtree(task_dir, ignore_errors=True)
                    continue

            gt = GeneratedTask(
                task_id=task_id,
                task_yaml=task_yaml,
                seed_repo=seed_repo,
                ground_truth=ground_truth,
                # GeneratedTask.mutated_file is a single string field; join the changed files so the
                # existing CLI/report rendering keeps working without a schema change.
                mutated_file=", ".join(changed),
                mutation_name=comp.name,
                failure_type=ftype,
                failure_summary=summary,
                difficulty=difficulty,
            )
            emitted.append(gt)
            n_base_emitted += 1
            log(f"  [valid] {task_id}  (order-{multi_file} composite in {changed}) -> {ftype}  "
                f"[difficulty {difficulty:.3f}]")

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
