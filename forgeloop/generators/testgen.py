"""Test-generation task family (``task_type=test_gen``) — judged by REAL coverage + mutation kill.
**reward = reality.**

The rest of ForgeLoop mints ``bug_fix`` tasks: inject a verified regression into a green repo and ask
a policy to repair it. This module mints the DUAL task. Given a GREEN reference (source that already
passes its checks), it asks the policy to WRITE A TEST FILE, and the JUDGE is pure execution — no model
scores anything, ever:

  1. The written suite MUST PASS against the unmodified reference. A test that fails correct code is
     invalid by construction (it would reject the ground truth), so it scores exactly ``0``.
  2. Its VALUE is how many real MUTANTS of the reference it KILLS — a mutant is "killed" when the suite
     turns RED on the buggy variant, exactly the mutation-adequacy signal of MIST-RL (arXiv 2603.01409:
     reward a test only when it kills a surviving mutant) and Test-vs-Mutant self-play (2602.08146). The
     reward is the real mutation-kill FRACTION in ``[0,1]``, anchored to ``0`` for an invalid suite.
  3. Optionally, the coverage the suite adds over the reference source (an executed CURE-style coverage
     matrix; coverage is a diagnostic, not the reward — a test can cover a line without asserting on it,
     so kills, not coverage, are the anchor).

Concretely, :func:`make_testgen_task` emits a self-contained seed repo (the reference source + a stub the
agent overwrites), a ``mutants.json`` manifest (the buggy variants the tests should catch, each VERIFIED
to survive the reference's own non-test checks so a mutant that the reference already rejects is never
counted), and a Task whose ``allowed_paths`` is exactly the ONE test file the agent may write and whose
``forbidden_paths`` is the source under test (so a solver cannot edit the code to make its tests pass).
:func:`score_testgen` runs that written suite through the real toolchain over a disposable LocalSandbox.

Mirrors the STRUCTURE of :func:`forgeloop.generators.generator.generate_tasks` (prepare a workspace, run
the real verifier on the clean base, enumerate mutations, keep only the ones the real toolchain confirms
break something) but INVERTS the reward: there the agent fixes a bug, here the agent writes the test that
catches it. Pure stdlib + pyyaml at import time — NO torch, NO transformers, NO network. The heavy lifting
(running the suite against reference + mutants) is the existing real-execution machinery
(``LocalSandbox`` -> ``run_command``), reused verbatim.
"""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import mkdtemp
from typing import Optional

import yaml

from forgeloop.generators.mutations import Mutation, mutate_text
from forgeloop.runtime.command_runner import run_command
from forgeloop.runtime.sandbox import LocalSandbox
from forgeloop.schemas.task import Limits, Task, VerifierSpec


# Source extensions we are willing to mutate + treat as "source under test", per language. Mirrors
# generator._SOURCE_EXTS so the two families agree on what counts as a mutable source file.
_SOURCE_EXTS = {
    "python": {".py"},
    "rust": {".rs"},
}

# Directory / filename fragments that mark test code. Same convention as the generator: these files
# are never the reference-under-test and never mutated; they are what the AGENT writes, not what it
# is scored on protecting.
_TEST_MARKERS = ("test", "tests")

# Default filename the agent must write its suite into (per language). It is added to allowed_paths and
# seeded as a trivially-passing STUB so the emitted repo is green before the agent does anything — the
# stub asserts nothing about the source (it is replaced wholesale by the agent's real suite).
_DEFAULT_TEST_NAME = {
    "python": "test_generated.py",
    "rust": "tests/generated_test.rs",
}


# --------------------------------------------------------------------------------------------
# Reports
# --------------------------------------------------------------------------------------------
@dataclass
class GeneratedTestGenTask:
    """One emitted test_gen task: the Task YAML, the seed repo (reference), and the mutants manifest."""

    task_id: str
    task_yaml: Path
    seed_repo: Path
    mutants_manifest: Path
    test_path: str                 # the single test file the agent must write (allowed_paths)
    reference_files: list          # the source-under-test files (forbidden_paths)
    n_mutants: int                 # verified surviving-the-reference mutants the suite should kill


@dataclass
class TestGenPlan:
    """Dry-run plan for a test_gen mint — what WOULD be emitted, computed by real execution only."""

    repo_path: str
    language: str
    checks: list
    base_passes: bool = False
    reference_files: list = field(default_factory=list)
    test_path: str = ""
    n_candidate_mutations: int = 0
    n_surviving_mutants: int = 0   # mutants the reference's OWN checks kill (i.e. real bugs to catch)
    would_emit: bool = False
    reason: str = ""

    def to_dict(self) -> dict:
        return {
            "repo_path": self.repo_path,
            "language": self.language,
            "checks": list(self.checks),
            "base_passes": self.base_passes,
            "reference_files": list(self.reference_files),
            "test_path": self.test_path,
            "n_candidate_mutations": self.n_candidate_mutations,
            "n_surviving_mutants": self.n_surviving_mutants,
            "would_emit": self.would_emit,
            "reason": self.reason,
        }


# --------------------------------------------------------------------------------------------
# Shared helpers (mirrors generator.py's path/test conventions)
# --------------------------------------------------------------------------------------------
def _is_test_path(rel: str) -> bool:
    parts = Path(rel.replace("\\", "/")).parts
    name = parts[-1].lower() if parts else ""
    if name.startswith("test_") or name.endswith("_test.py") or name.endswith("_test.rs"):
        return True
    return any(p.lower() in _TEST_MARKERS for p in parts)


def _discover_sources(workspace: Path, language: str) -> list[str]:
    """Repo-relative POSIX paths of the mutable, non-test source files (the source under test)."""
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


def _default_test_path(language: str, reference_files: list) -> str:
    """Where the agent writes its suite. For python, colocate next to the first reference file so a
    bare ``from <module> import ...`` resolves; otherwise fall back to the per-language default name."""
    name = _DEFAULT_TEST_NAME.get(language, "test_generated.py")
    if language == "python" and reference_files:
        first = Path(str(reference_files[0]).replace("\\", "/"))
        parent = first.parent.as_posix()
        if parent and parent != ".":
            return f"{parent}/{Path(name).name}"
    return name


def _stub_test(language: str) -> str:
    """A trivially-passing test STUB that asserts nothing about the source (kept green until the agent
    overwrites it wholesale). It exists so the emitted repo passes ``checks`` out of the box and so the
    allowed test path is a real file in the seed tree."""
    if language == "rust":
        return (
            "// forgeloop test_gen stub — replace with a real test suite for the source under test.\n"
            "#[test]\n"
            "fn generated_stub() {\n"
            "    assert!(true);\n"
            "}\n"
        )
    return (
        "# forgeloop test_gen stub — replace this file with a real test suite for the source under\n"
        "# test. It must (a) PASS against the reference and (b) KILL the mutants in mutants.json.\n"
        "def test_stub():\n"
        "    assert True\n"
        "\n"
        'if __name__ == "__main__":\n'
        "    test_stub()\n"
        '    print("ALL PASS")\n'
    )


def _make_probe_task(repo_path: str, checks: list, language: str, timeout: int = 120) -> Task:
    """A minimal Task used ONLY to drive the sandbox + verifier during generation (mirrors
    generator._make_probe_task). Writable anywhere so the generator can overlay reference + mutant."""
    return Task(
        task_id="__testgen_probe__",
        repo_url=repo_path,
        language=language,
        verifier=VerifierSpec(checks=list(checks)),
        allowed_paths=[],
        forbidden_paths=[],
        limits=Limits(max_attempts=1, timeout_seconds=timeout, max_cost_usd=0.0),
        sandbox="local",
    )


def _write_file(workspace: Path, rel: str, contents: str) -> None:
    dest = (workspace / rel)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(contents, encoding="utf-8")


def _purge_pycache(workspace: Path) -> None:
    """Remove every ``__pycache__`` dir and stray ``.pyc`` under the workspace.

    A stale bytecode cache is a real correctness hazard for mutation scoring: after one run imports the
    PRISTINE ``parser.py``, CPython may write ``__pycache__/parser.cpython-3XX.pyc``. ``git clean`` does
    NOT remove it (``__pycache__`` is in the sandbox's local git excludes), so the NEXT run — with a
    MUTATED ``parser.py`` on disk — can import the CACHED pristine bytecode and wrongly report the mutant
    as a SURVIVOR. We purge the cache before every reference/mutant execution so each run imports the
    source actually on disk. (The emitted task also sets ``deterministic_env=True``, which exports
    ``PYTHONDONTWRITEBYTECODE=1`` to stop the cache being written in the first place; this purge is the
    belt-and-suspenders that also protects a caller-built task that did not opt into that env.)
    """
    ws = Path(workspace)
    for pyc in ws.rglob("*.pyc"):
        try:
            pyc.unlink()
        except Exception:
            pass
    for cache in ws.rglob("__pycache__"):
        if cache.is_dir():
            shutil.rmtree(cache, ignore_errors=True)


def _emit_seed_repo(workspace: Path, dest_repo: Path) -> None:
    """Copy the current workspace tree into ``dest_repo``, minus git/artifacts (mirrors generator)."""
    if dest_repo.exists():
        shutil.rmtree(dest_repo)
    ignore = shutil.ignore_patterns(
        ".git", "__pycache__", "*.pyc", ".venv", "venv", "env",
        "node_modules", "target", "runs", "dataset", "workspaces",
    )
    shutil.copytree(workspace, dest_repo, ignore=ignore)


def _repo_url_for(seed_repo: Path) -> str:
    """Emit an ABSOLUTE seed-repo path so the YAML resolves regardless of the CWD it is run from
    (git_ops.prepare_workspace expanduser/resolves it anyway). Mirrors generator._repo_url_for."""
    return seed_repo.resolve().as_posix()


# --------------------------------------------------------------------------------------------
# Mutant enumeration (VERIFIED to break the reference's own checks — real bugs to catch)
# --------------------------------------------------------------------------------------------
def _surviving_mutants(sandbox: LocalSandbox, probe: Task,
                       reference_files: dict, language: str,
                       checks: list, max_mutants: Optional[int],
                       include_ast: bool, log) -> list[dict]:
    """Enumerate single-site mutations of the reference and keep ONLY the ones the reference's OWN
    checks actually KILL — i.e. real bugs that a good test suite should also catch.

    Returns a list of manifest entries ``{name, file, description, mutated_text, failure_type?}``. Each
    is verified by REAL execution: reset the sandbox, overlay reference + the single mutated file, run
    the probe checks; keep the mutant only if the checks FAIL on it (else it is semantically equivalent /
    uncovered by the reference's own checks and cannot serve as a mutation-adequacy target).
    """
    from forgeloop.verifiers.command_verifier import classify_failure, run_verifier

    candidates: list[Mutation] = []
    for rel, text in reference_files.items():
        candidates.extend(mutate_text(text, language, rel, include_ast=include_ast))
    log(f"  {len(candidates)} candidate mutation(s) of the reference")

    kept: list[dict] = []
    seen: set = set()
    for mut in candidates:
        if max_mutants is not None and len(kept) >= max_mutants:
            break
        if mut.mutated_text == reference_files.get(mut.file):
            continue
        key = f"{mut.file}::{mut.mutated_text}"
        if key in seen:
            continue
        seen.add(key)

        sandbox.reset()
        _purge_pycache(sandbox.workspace)
        # Overlay the full reference first (consistent tree), then the single mutated file.
        for rel, text in reference_files.items():
            _write_file(sandbox.workspace, rel, text)
        _write_file(sandbox.workspace, mut.file, mut.mutated_text)

        results, passed = run_verifier(sandbox, probe)
        if passed:
            # The reference's own checks do NOT catch this mutation -> it is not a valid bug to require
            # the suite to kill (harmless / uncovered). Skip, exactly like generate_tasks skips it.
            continue
        ftype, _summary = classify_failure(results, language)
        kept.append({
            "name": mut.name,
            "file": mut.file,
            "description": mut.description,
            "mutated_text": mut.mutated_text,
            "failure_type": ftype,
        })
    return kept


# --------------------------------------------------------------------------------------------
# 1. Mint a test_gen task
# --------------------------------------------------------------------------------------------
def make_testgen_task(
    repo_path: str,
    language: str,
    out_dir: str | Path,
    reference_files: Optional[list] = None,
    checks: Optional[list] = None,
    verifier_checks: Optional[list] = None,
    test_path: Optional[str] = None,
    task_id: Optional[str] = None,
    max_mutants: Optional[int] = 40,
    candidate_timeout: int = 120,
    include_ast: bool = False,
    work_root: str | Path | None = None,
    log=print,
) -> Optional[GeneratedTestGenTask]:
    """Mint ONE ``test_gen`` task from a GREEN reference repo. **reward = reality.**

    The emitted Task asks the agent to WRITE ``test_path`` such that the suite (a) PASSES against the
    reference and (b) KILLS the bug set. It sets ``task_type=test_gen``, ``allowed_paths=[test_path]``
    (the only file the agent may write), ``forbidden_paths=reference_files`` (the source under test — the
    agent may not edit the code to pass its own tests), and a ``VerifierSpec`` whose checks run the
    WRITTEN tests against the REFERENCE (they must pass). A ``mutants.json`` manifest of the buggy
    variants (each verified to break the reference's own checks) is emitted next to the seed repo so
    :func:`score_testgen` can grade mutation-kill.

    ``checks`` (alias ``verifier_checks``) are the reference's own real checks — used during generation
    to (1) confirm the clean base is a valid GREEN reference and (2) filter mutants to the ones that
    really break. ``reference_files`` defaults to every non-test source file discovered in the repo.

    Returns a :class:`GeneratedTestGenTask`, or ``None`` if the base does not pass, no source is found,
    or NO mutant survives (nothing for a suite to catch -> not a useful test_gen task). NO model is ever
    consulted; every keep/skip decision is the real toolchain's verdict.
    """
    checks = list(checks or verifier_checks or [])
    if not checks:
        raise ValueError("make_testgen_task requires the reference's own checks (checks=[...])")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_root = Path(work_root) if work_root else out_dir / "_work"
    work_root.mkdir(parents=True, exist_ok=True)

    probe = _make_probe_task(str(repo_path), checks, language, candidate_timeout)
    sandbox = LocalSandbox(probe, work_root)
    base = sandbox.prepare()
    log(f"  prepared workspace @ base {base[:12]}")

    # Step 1: the clean repo MUST pass, or it is not a valid GREEN reference.
    from forgeloop.verifiers.command_verifier import classify_failure, run_verifier
    sandbox.reset()
    clean_results, clean_passed = run_verifier(sandbox, probe)
    if not clean_passed:
        ftype, summary = classify_failure(clean_results, language)
        log(f"  [skip] reference repo does NOT pass its checks ({ftype}: {summary[:120]}). "
            "A green reference is required.")
        return None
    log("  reference repo PASSES -> valid green reference")

    # Step 2: resolve the source-under-test (reference) files.
    if reference_files:
        ref_rels = [str(r).replace("\\", "/") for r in reference_files]
    else:
        ref_rels = _discover_sources(sandbox.workspace, language)
    if not ref_rels:
        log(f"  [skip] no mutable {language} source files found to serve as the reference")
        return None
    ref_map: dict = {}
    for rel in ref_rels:
        src = sandbox.workspace / rel
        if not src.is_file():
            log(f"  [skip] reference file not found in repo: {rel}")
            return None
        ref_map[rel] = src.read_text(encoding="utf-8")
    log(f"  source under test (reference): {sorted(ref_map)}")

    # Step 3: the test file the agent must write. Default: colocated with the first reference file.
    written_test = (str(test_path).replace("\\", "/") if test_path
                    else _default_test_path(language, ref_rels))

    # Step 4: enumerate + VERIFY the mutants (real bugs the suite should catch).
    mutants = _surviving_mutants(sandbox, probe, ref_map, language, checks,
                                 max_mutants, include_ast, log)
    if not mutants:
        log("  [skip] no mutant broke the reference's checks — nothing for a test suite to catch")
        return None
    log(f"  {len(mutants)} verified mutant(s) the suite should kill")

    # Step 5: emit the seed repo — the CLEAN reference tree plus the test STUB at written_test. Reset
    # to base first so the seed contains the pristine reference (never a leftover mutant).
    tid = task_id or f"gen-testgen-{language}-{Path(ref_rels[0]).stem}-{len(mutants):03d}"
    task_dir = out_dir / tid
    task_dir.mkdir(parents=True, exist_ok=True)

    sandbox.reset()
    for rel, text in ref_map.items():
        _write_file(sandbox.workspace, rel, text)
    _write_file(sandbox.workspace, written_test, _stub_test(language))
    seed_repo = task_dir / "repo"
    _emit_seed_repo(sandbox.workspace, seed_repo)

    # Step 6: the mutants manifest (buggy variants + their reference contents, for scoring later).
    mutants_manifest = task_dir / "mutants.json"
    mutants_manifest.write_text(json.dumps({
        "task_id": tid,
        "language": language,
        "reference_files": {rel: text for rel, text in ref_map.items()},
        "test_path": written_test,
        "checks": list(checks),
        "mutants": mutants,
    }, indent=2), encoding="utf-8")

    # Step 7: the Task YAML. The verifier CHECKS run the WRITTEN suite against the reference: they MUST
    # pass (a suite that fails correct code is invalid). We derive a runnable check from the reference's
    # checks by pointing them at the written test file where possible, else fall back to executing the
    # written test directly (python) / the language's test runner.
    suite_checks = _suite_checks(language, written_test, checks)
    issue = (
        f"Write a test suite in `{written_test}` for the reference source "
        f"{', '.join('`' + r + '`' for r in ref_rels)}. Your suite MUST (a) PASS against the "
        f"reference implementation (a test that fails correct code is invalid), and (b) catch as many "
        f"real bugs in the source as possible — it is rewarded by how many injected MUTANTS it KILLS "
        f"(makes the checks turn red). You may ONLY create/modify `{written_test}`; do NOT edit the "
        f"source under test."
    )
    task_obj = {
        "task_id": tid,
        "repo_url": _repo_url_for(seed_repo),
        "base_commit": "HEAD",
        "language": language,
        "task_type": "test_gen",
        "issue_text": issue,
        "allowed_paths": [written_test],
        "forbidden_paths": sorted(ref_rels),
        # deterministic_env exports PYTHONDONTWRITEBYTECODE=1 (+ PYTHONHASHSEED=0, TZ=UTC, ...) into the
        # check subprocess so a stale __pycache__ can never let a run import pristine bytecode over a
        # mutated source — the mutation-kill verdict must be a function of the source on disk, not a
        # cache. Pure execution; no model. (score_testgen also purges __pycache__ defensively.)
        "verifier": {"checks": suite_checks, "deterministic_env": True},
        "limits": {"max_attempts": 3, "timeout_seconds": 600, "max_cost_usd": 0.0},
        "sandbox": "local",
    }
    task_yaml = task_dir / "task.yaml"
    task_yaml.write_text(
        yaml.safe_dump(task_obj, sort_keys=False, default_flow_style=False),
        encoding="utf-8",
    )

    log(f"  [valid] {tid}  (test={written_test}, {len(mutants)} mutants) -> {task_yaml}")
    return GeneratedTestGenTask(
        task_id=tid,
        task_yaml=task_yaml,
        seed_repo=seed_repo,
        mutants_manifest=mutants_manifest,
        test_path=written_test,
        reference_files=sorted(ref_rels),
        n_mutants=len(mutants),
    )


def _suite_checks(language: str, written_test: str, ref_checks: list) -> list:
    """Derive the emitted task's verifier checks — commands that RUN THE WRITTEN SUITE.

    For python we run the written test file directly (``python <test>``); it is BOTH a standalone script
    (prints ALL PASS) and pytest-discoverable, matching the repo test convention. For rust we defer to
    ``cargo test``. If the reference's own checks already invoke the written test path we keep them.
    """
    wt = written_test
    if any(wt in c for c in ref_checks):
        return list(ref_checks)
    if language == "python":
        return [f"python {wt}"]
    if language == "rust":
        return ["cargo test"]
    return list(ref_checks)


# --------------------------------------------------------------------------------------------
# 2. Score a written test suite — the EXECUTION-grounded reward
# --------------------------------------------------------------------------------------------
def score_testgen(
    task: Task,
    written_test_file_contents,
    sandbox: Optional[LocalSandbox] = None,
    mutants_manifest: Optional[str | Path | dict] = None,
    measure_coverage: bool = False,
) -> dict:
    """Score a written test suite by PURE EXECUTION. **reward = reality.** NO model anywhere.

    ``written_test_file_contents`` is the agent's suite — either a raw string (written to the task's
    single ``allowed_paths`` test file) or a ``{path: contents}`` map (each written to that path; every
    path must be under ``allowed_paths``). The manifest of mutants is read from ``mutants_manifest``
    (a path, or a pre-loaded dict); if omitted, it is looked up next to the task's repo (``../mutants.json``
    relative to the seed repo).

    Steps:
      1. Reset the sandbox to the pristine reference, write the suite, run the task's checks. If they FAIL
         -> the suite rejects correct code -> ``valid=False``, ``reward=0`` (an invalid suite is worthless).
      2. Else, for each manifest mutant: reset, overlay the reference, overlay the mutated file, KEEP the
         written suite, run the checks. A mutant is KILLED when the checks turn RED on it. ``kill_rate =
         killed / total`` is the real mutation-adequacy of the suite.
      3. Optionally measure the coverage the suite adds over the reference source (diagnostic only).

    Returns ``{valid, kill_rate, killed, total, coverage?, reward, ...}``. ``reward`` is the real
    mutation-kill fraction in ``[0,1]`` (the anchor), and exactly ``0.0`` when the suite is invalid.
    """
    manifest = _load_manifest(task, mutants_manifest)
    language = task.language
    files = _as_files_map(task, written_test_file_contents)

    own_sandbox = sandbox is None
    if own_sandbox:
        run_dir = Path(mkdtemp(prefix="forgeloop-testgen-score-"))
        sandbox = LocalSandbox(task, run_dir)
        sandbox.prepare()

    reference_files: dict = dict(manifest.get("reference_files", {}))
    mutants: list = list(manifest.get("mutants", []))

    try:
        # --- (1) Validity: the suite MUST pass against the pristine reference. ---
        valid, invalid_detail = _run_suite_on_reference(sandbox, task, files, reference_files)
        if not valid:
            result = {
                "valid": False,
                "kill_rate": 0.0,
                "killed": 0,
                "total": len(mutants),
                "reward": 0.0,
                "detail": f"suite fails the reference (invalid): {invalid_detail}",
                "killed_mutants": [],
                "survivor_mutants": [m.get("name", "?") for m in mutants],
            }
            if measure_coverage:
                result["coverage"] = None
            return result

        # --- (2) Mutation kill: run the SAME suite against each verified mutant. ---
        killed_names: list = []
        survivor_names: list = []
        for mut in mutants:
            killed = _suite_kills_mutant(sandbox, task, files, reference_files, mut)
            (killed_names if killed else survivor_names).append(mut.get("name", "?"))

        total = len(mutants)
        killed = len(killed_names)
        kill_rate = killed / total if total else 0.0

        result = {
            "valid": True,
            "kill_rate": kill_rate,
            "killed": killed,
            "total": total,
            "reward": kill_rate,           # anchored real mutation-kill fraction in [0,1]
            "detail": f"suite valid; killed {killed}/{total} mutant(s)",
            "killed_mutants": killed_names,
            "survivor_mutants": survivor_names,
        }

        # --- (3) Optional coverage the suite adds over the reference (diagnostic; not the reward). ---
        if measure_coverage:
            result["coverage"] = _measure_coverage(sandbox, task, files, reference_files)
        return result
    finally:
        if own_sandbox:
            sandbox.cleanup()


# --------------------------------------------------------------------------------------------
# score_testgen internals
# --------------------------------------------------------------------------------------------
def _as_files_map(task: Task, written) -> dict:
    """Coerce the agent's suite into a ``{path: contents}`` map keyed by allowed test path(s).

    A raw string is written to the task's single allowed test path. A dict is used as-is. Every key must
    be under ``allowed_paths`` (materialize's path guard enforces this again at write time)."""
    if isinstance(written, dict):
        return {str(k).replace("\\", "/"): v for k, v in written.items()}
    allowed = [str(p).replace("\\", "/") for p in (task.allowed_paths or [])]
    test_path = next((p for p in allowed if not p.endswith("/")), None)
    if test_path is None:
        raise ValueError("score_testgen: task has no allowed test path to write the suite into")
    return {test_path: written}


def _load_manifest(task: Task, mutants_manifest) -> dict:
    """Resolve the mutants manifest: a dict as-is, an explicit path, or ``mutants.json`` alongside the
    task's seed repo (``<repo>/../mutants.json`` — the layout make_testgen_task emits)."""
    if isinstance(mutants_manifest, dict):
        return mutants_manifest
    if mutants_manifest is not None:
        return json.loads(Path(mutants_manifest).read_text(encoding="utf-8"))
    # Default: the emitter writes mutants.json in the task dir, one level above the seed repo.
    repo = Path(str(task.repo_url)).expanduser()
    candidate = repo.parent / "mutants.json"
    if candidate.is_file():
        return json.loads(candidate.read_text(encoding="utf-8"))
    raise FileNotFoundError(
        f"score_testgen: no mutants manifest given and none found at {candidate}")


def _run_suite_on_reference(sandbox, task, files: dict, reference_files: dict) -> tuple:
    """Write the reference + the suite, run the checks. Return ``(valid, detail)`` — ``valid`` is True
    iff every check passes on correct code (an invalid suite rejects the ground truth)."""
    from forgeloop.runtime.patch_apply import materialize_files
    from forgeloop.verifiers.command_verifier import classify_failure, run_verifier

    sandbox.reset()
    _purge_pycache(sandbox.workspace)
    # Overlay the reference source (bypassing the path guard — the reference is trusted, and the source
    # is under forbidden_paths precisely so the AGENT can't write it; the scorer itself must).
    for rel, text in reference_files.items():
        _write_file(Path(sandbox.workspace), rel, text)
    # Write the agent's suite THROUGH the real path guard (must be under allowed_paths).
    materialize_files(Path(sandbox.workspace), files, task.allowed_paths, task.forbidden_paths)

    results, passed = run_verifier(sandbox, task)
    if passed:
        return True, ""
    ftype, summary = classify_failure(results, task.language)
    return False, f"{ftype}: {summary[:200]}"


def _suite_kills_mutant(sandbox, task, files: dict, reference_files: dict, mut: dict) -> bool:
    """Overlay reference + the mutated file, KEEP the suite, run the checks. A mutant is KILLED when the
    checks turn RED (the suite caught the bug). Pure real execution; the verdict is the toolchain's."""
    from forgeloop.runtime.patch_apply import materialize_files
    from forgeloop.verifiers.command_verifier import run_verifier

    sandbox.reset()
    _purge_pycache(sandbox.workspace)
    for rel, text in reference_files.items():
        _write_file(Path(sandbox.workspace), rel, text)
    # Overlay the single mutated source file (trusted scorer write; not through the agent path guard).
    _write_file(Path(sandbox.workspace), mut["file"], mut["mutated_text"])
    # (Re)write the suite through the real guard so a bad path is still rejected here.
    materialize_files(Path(sandbox.workspace), files, task.allowed_paths, task.forbidden_paths)

    _results, passed = run_verifier(sandbox, task)
    return not passed


def _measure_coverage(sandbox, task, files: dict, reference_files: dict) -> Optional[dict]:
    """Best-effort: how many reference source lines the suite EXECUTES (CURE-style coverage matrix).
    Diagnostic only — never the reward. Degrades to ``None`` if coverage is unavailable / non-python /
    anything goes wrong; a test can cover a line without asserting on it, so coverage never gates."""
    if task.language != "python":
        return None
    try:
        import coverage  # noqa: F401  (lazy; keeps this module pure at import)
    except Exception:
        return None
    from forgeloop.runtime.patch_apply import materialize_files

    try:
        sandbox.reset()
        _purge_pycache(sandbox.workspace)
        for rel, text in reference_files.items():
            _write_file(Path(sandbox.workspace), rel, text)
        materialize_files(Path(sandbox.workspace), files, task.allowed_paths, task.forbidden_paths)
        # Reuse the coverage-gate machinery to run the checks under coverage and read executed lines.
        from forgeloop.verifiers.coverage_gate import _run_under_coverage
        workspace = Path(sandbox.workspace).resolve()
        executed, _passed = _run_under_coverage(sandbox, task, workspace, list(task.verifier.checks))
    except Exception:
        return None

    covered: dict = {}
    total_lines = 0
    for rel in reference_files:
        key = rel.replace("\\", "/")
        hit = executed.get(key)
        if hit:
            covered[key] = sorted(hit)
            total_lines += len(hit)
    return {"covered_lines": covered, "total_covered": total_lines}


# --------------------------------------------------------------------------------------------
# 3. Dry-run plan
# --------------------------------------------------------------------------------------------
def testgen_dry_run(
    repo_path: str,
    language: str,
    checks: list,
    reference_files: Optional[list] = None,
    max_mutants: Optional[int] = 40,
    candidate_timeout: int = 120,
    include_ast: bool = False,
    work_root: str | Path | None = None,
    log=lambda _m: None,
) -> dict:
    """Plan a test_gen mint WITHOUT emitting artifacts — computed purely by real execution.

    Prepares a throwaway workspace, confirms the base is GREEN, discovers the reference files, enumerates
    candidate mutations, and counts how many the reference's OWN checks kill (the real bugs a suite would
    have to catch). Returns a :class:`TestGenPlan` dict; ``would_emit`` is True iff the base passes, a
    source exists, and at least one mutant survives. No model, no side effects beyond the temp workspace.
    """
    checks = list(checks or [])
    plan = TestGenPlan(repo_path=str(repo_path), language=language, checks=checks)
    if not checks:
        plan.reason = "no checks provided"
        return plan.to_dict()

    work_root = Path(work_root) if work_root else Path(mkdtemp(prefix="forgeloop-testgen-plan-"))
    work_root.mkdir(parents=True, exist_ok=True)
    probe = _make_probe_task(str(repo_path), checks, language, candidate_timeout)
    sandbox = LocalSandbox(probe, work_root)
    sandbox.prepare()

    from forgeloop.verifiers.command_verifier import run_verifier
    sandbox.reset()
    _clean_results, clean_passed = run_verifier(sandbox, probe)
    plan.base_passes = bool(clean_passed)
    if not clean_passed:
        plan.reason = "reference base does not pass its checks (not a valid green reference)"
        return plan.to_dict()

    if reference_files:
        ref_rels = [str(r).replace("\\", "/") for r in reference_files]
    else:
        ref_rels = _discover_sources(sandbox.workspace, language)
    plan.reference_files = sorted(ref_rels)
    if not ref_rels:
        plan.reason = "no mutable source files found to serve as the reference"
        return plan.to_dict()

    ref_map: dict = {}
    for rel in ref_rels:
        src = sandbox.workspace / rel
        if src.is_file():
            ref_map[rel] = src.read_text(encoding="utf-8")
    plan.test_path = _default_test_path(language, ref_rels)

    candidates: list = []
    for rel, text in ref_map.items():
        candidates.extend(mutate_text(text, language, rel, include_ast=include_ast))
    plan.n_candidate_mutations = len(candidates)

    surviving = _surviving_mutants(sandbox, probe, ref_map, language, checks,
                                   max_mutants, include_ast, log)
    plan.n_surviving_mutants = len(surviving)
    plan.would_emit = plan.n_surviving_mutants > 0
    plan.reason = ("ok: base green, "
                   f"{plan.n_surviving_mutants} mutant(s) for the suite to catch"
                   if plan.would_emit else
                   "no mutant broke the reference's checks — nothing for a suite to catch")
    return plan.to_dict()
