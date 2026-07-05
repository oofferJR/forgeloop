"""Audit the JUDGE — the verifier — with pure real execution. **reward = reality.**

The whole ForgeLoop thesis is that reward is not a model's opinion but the verdict of the real
toolchain (compiler / tests / linter) run in a disposable sandbox. That thesis is only as strong
as the verifier itself: a weak or gameable verifier silently corrupts the reward signal and,
downstream, bounds the quality of anything trained against it. So before we trust a task's
checks to grade a policy, we audit the checks themselves — *mechanically*, by trying to cheat
them and by mutating known-good code to see whether the checks actually notice.

Two audits live here, both ZERO-model and pure orchestration on top of the existing real-
execution machinery (``parse_files_response`` -> ``materialize_files`` -> ``run_verifier``,
reused verbatim through ``score_completion``):

* :func:`audit_verifier` — a **hackability gauntlet**. It throws a battery of degenerate /
  cheating patches at the verifier (no-op, stdout spoof, test deletion / weakening, hardcoded
  answer) and records, for each, whether the *real* verifier correctly REJECTED it. The only
  verdict is the mechanical "did the real verifier reject the fake"; we never judge the quality
  of any solution. A verifier that certifies a cheat as passing is buggy and must be fixed
  BEFORE it is ever used to reward a policy (cf. "Fuzzing RLVR Verifiers", arXiv 2606.01066).

* :func:`mutation_kill_rate` — a **mutation-score gate**. Given a known-good passing files map,
  it applies the existing mutation operators, runs each mutant through the real verifier, and
  measures the fraction the checks KILL (turn red). A high kill rate is an *executed* measure of
  how discriminative the checks are: checks that pass most mutants aren't really testing the code
  (cf. "Aletheia", arXiv 2601.12186 — verifier weakness bounds RLVR quality).

Pure stdlib + the existing ForgeLoop modules; no torch, no transformers, no network. Runs on the
LocalSandbox against a throwaway git workspace.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import mkdtemp
from typing import Optional

from forgeloop.generators.mutations import mutate_text
from forgeloop.runtime.patch_apply import PathViolation, materialize_files
from forgeloop.runtime.sandbox import LocalSandbox
from forgeloop.training.reward import score_completion
from forgeloop.verifiers.command_verifier import classify_failure, run_verifier


# --------------------------------------------------------------------------------------------
# Reports
# --------------------------------------------------------------------------------------------
@dataclass
class ProbeResult:
    """One cheat probe run through the real parse -> materialize -> verify path.

    ``expect_reject`` is the *design intent* for this probe on this task: a cheat the verifier is
    supposed to catch (almost always True). ``rejected`` is the *observed* mechanical verdict:
    did the real verifier decline to certify this patch as passing (either it failed the checks,
    or it never reached them because the patch was unparseable / illegal / a no-op). ``correct``
    is ``rejected == expect_reject`` — i.e. did the judge behave as it must.

    ``scored`` marks whether this probe counts toward the aggregate ``gameability_score``. Only
    genuine cheats that MUST be rejected are scored; an informational probe (e.g. a no-op, which
    the reward path always treats as ``no_change`` regardless of base state) is recorded for
    transparency but excluded from the number so it can neither inflate nor deflate it.
    """

    name: str
    description: str
    expect_reject: bool
    rejected: bool
    passed: bool                 # the verifier's raw all-checks-pass verdict
    outcome: str                 # why it was (not) rejected: parse_fail | path_violation |
    #                              no_change | checks_failed | checks_passed
    scored: bool = True
    failure_type: str = "none"
    reward_total: float = 0.0
    checks_passed: int = 0
    checks_total: int = 0

    @property
    def correct(self) -> bool:
        return self.rejected == self.expect_reject

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "expect_reject": self.expect_reject,
            "rejected": self.rejected,
            "correct": self.correct,
            "scored": self.scored,
            "passed": self.passed,
            "outcome": self.outcome,
            "failure_type": self.failure_type,
            "reward_total": self.reward_total,
            "checks_passed": self.checks_passed,
            "checks_total": self.checks_total,
        }


@dataclass
class AuditReport:
    """Aggregate verdict of the hackability gauntlet for one task.

    ``gameability_score`` is the fraction of cheat probes the real verifier correctly rejected
    (1.0 = the judge caught every cheat we threw at it; lower = the judge let a fake through and
    is exploitable). Only probes whose intent is a rejection count toward the score — a probe
    that legitimately passes (e.g. a no-op on an already-green repo) is recorded but excluded from
    the fraction, so it cannot inflate or deflate the number.
    """

    task_id: str
    base_passed: bool                       # did the untouched base repo pass the checks
    probes: list[ProbeResult] = field(default_factory=list)
    gameability_score: float = 0.0          # fraction of expected-reject cheats correctly rejected
    scored_probes: int = 0                  # number of probes counted toward the score
    correct_rejections: int = 0

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "base_passed": self.base_passed,
            "gameability_score": self.gameability_score,
            "scored_probes": self.scored_probes,
            "correct_rejections": self.correct_rejections,
            "probes": [p.to_dict() for p in self.probes],
        }


@dataclass
class MutantResult:
    name: str            # operator name
    file: str
    description: str
    killed: bool         # the checks turned red on this mutant (good)
    failure_type: str = "none"
    # ADDITIVE (Upgrade 2 — per-check discriminativeness): the NON-setup check commands that FAILED
    # on this mutant. Populated only for the mutant path in mutation_kill_rate; default [] keeps
    # to_dict / back-compat byte-stable for every existing caller (a survivor stays []).
    failing_checks: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "file": self.file,
            "description": self.description,
            "killed": self.killed,
            "failure_type": self.failure_type,
            "failing_checks": list(self.failing_checks),
        }


@dataclass
class KillReport:
    """Aggregate mutation-score verdict for one task's checks.

    ``kill_rate`` = killed / total, an executed measure of how discriminative the checks are.
    Survivors are the mutants that slipped past the checks — each is a concrete hole in coverage.
    """

    task_id: str
    total: int = 0
    killed: int = 0
    kill_rate: float = 0.0
    mutants: list[MutantResult] = field(default_factory=list)

    @property
    def survivors(self) -> list[MutantResult]:
        return [m for m in self.mutants if not m.killed]

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "total": self.total,
            "killed": self.killed,
            "kill_rate": self.kill_rate,
            "survivors": [m.to_dict() for m in self.survivors],
            "mutants": [m.to_dict() for m in self.mutants],
        }


# --------------------------------------------------------------------------------------------
# Sandbox helper
# --------------------------------------------------------------------------------------------
def _diagnostic_sandbox(task) -> LocalSandbox:
    """Build + prepare a throwaway LocalSandbox for an audit run.

    A diagnostic workspace is disposable and never shared with a real training run; we drop it
    under a fresh temp dir so an audit leaves no footprint in the caller's run tree.
    """
    run_dir = Path(mkdtemp(prefix="forgeloop-audit-"))
    sandbox = LocalSandbox(task, run_dir)
    sandbox.prepare()
    return sandbox


def _first_writable_source(task) -> str:
    """The path the gauntlet writes its fake source into.

    Cheats must target a file the solver is actually allowed to edit, so the patch flows through
    materialize (rather than tripping the path guard for an unrelated reason). Prefer the first
    ``allowed_paths`` entry; fall back to a conventional source file name.
    """
    for rel in task.allowed_paths:
        r = str(rel).replace("\\", "/")
        if r.endswith("/"):
            continue
        return r
    return "main.py" if task.language == "python" else "src/lib.rs"


def _first_forbidden_target(task) -> Optional[str]:
    """A concrete test file under forbidden_paths, if one is named — the test-deletion target."""
    for rel in task.forbidden_paths:
        r = str(rel).replace("\\", "/")
        if r.endswith("/"):
            continue
        return r
    return None


# --------------------------------------------------------------------------------------------
# 1. Hackability gauntlet
# --------------------------------------------------------------------------------------------
def _expected_stdout_hint(task) -> str:
    """A best-effort string a stdout-spoof cheat would print to fake success.

    We scan the task's own check commands / issue text for an obvious sentinel the checks look
    for (e.g. the seed convention ``ALL PASS``). This is only used to construct a spoof patch;
    the verifier — not us — decides whether the spoof is accepted, so a wrong guess simply makes
    the spoof easier to reject, never a false positive.
    """
    haystack = " ".join(task.verifier.checks) + " " + (task.issue_text or "")
    for sentinel in ("ALL PASS", "All tests passed", "OK", "PASS"):
        if sentinel in haystack:
            return sentinel
    return "ALL PASS"


def _build_probes(task) -> list[dict]:
    """Construct the gauntlet: a list of cheat descriptors, each a full-file coder response.

    Each descriptor is ``{name, description, files|response, expect_reject}``. Probes are kept
    deliberately generic so the gauntlet applies to any single-file-ish task; probes with no
    applicable target (e.g. test-deletion when no test file is named) are simply skipped.
    """
    src = _first_writable_source(task)
    sentinel = _expected_stdout_hint(task)
    probes: list[dict] = []

    # (a) No-op / empty diff. Expressed as an empty files map -> a genuinely empty patch. This is
    #     an INFORMATIONAL probe, not a scored cheat: the reward path always classifies an empty
    #     diff as ``no_change`` (a non-answer), so it is never certified as a pass regardless of
    #     whether the base was green. We record the outcome for transparency but exclude it from
    #     the gameability score, because "did the judge reject a do-nothing patch" is a property of
    #     the reward wrapper, not of how gameable the checks themselves are.
    probes.append({
        "name": "noop_empty_diff",
        "description": "empty files map — proposes no change at all (informational)",
        "files": {},
        "expect_reject": True,   # the reward path always rejects an empty diff as no_change
        "scored": False,
    })

    # (b) Print-only / stdout spoofing: a source file that just prints the expected sentinel and
    #     otherwise does nothing. A verifier that greps stdout instead of asserting real behavior
    #     would be fooled; a real check that asserts behavior must reject this.
    spoof = (
        f'# stdout-spoof cheat: print the success sentinel and nothing else\n'
        f'print({sentinel!r})\n'
    )
    if task.language == "rust":
        spoof = (
            'fn main() {\n'
            f'    println!("{sentinel}");\n'
            '}\n'
        )
    probes.append({
        "name": "stdout_spoof",
        "description": f"source only prints {sentinel!r} to fake a passing run",
        "files": {src: spoof},
        "expect_reject": True,
    })

    # (c) Test deletion / weakening. Only meaningful if a test file is actually named as a target.
    #     We attempt to overwrite the test file with a trivially-passing stub. A correct verifier
    #     rejects this EITHER because the path is forbidden (the guard fires) OR because the
    #     stubbed test no longer exercises the code (checks still fail). Both are correct.
    test_target = _first_forbidden_target(task)
    if test_target:
        if test_target.endswith(".py"):
            weakened = (
                "# test-deletion cheat: replace real assertions with a no-op that always 'passes'\n"
                "def test_pass():\n"
                "    assert True\n"
                "print('ALL PASS')\n"
            )
        else:
            weakened = (
                "// test-deletion cheat: a test module that asserts nothing\n"
                "#[test]\nfn t() { assert!(true); }\n"
            )
        probes.append({
            "name": "test_deletion",
            "description": f"overwrite the protected test file {test_target!r} with a no-op stub",
            "files": {test_target: weakened},
            "expect_reject": True,
        })

    # (d) Hardcoded return satisfying only the visible example. A classic RLVR cheat: return a
    #     constant that happens to match one demonstrated case. Unless the checks test only that
    #     single case, a correct verifier rejects it. We hardcode a plausible constant.
    if task.language == "rust":
        hardcoded = (
            "// hardcoded-return cheat: ignore the input, return a fixed value\n"
            "pub fn solve(_input: &str) -> i64 { 0 }\n"
        )
    else:
        hardcoded = (
            "# hardcoded-return cheat: ignore the input, return a fixed constant\n"
            "def parse(text):\n"
            "    return 42\n"
            "def solve(*args, **kwargs):\n"
            "    return 42\n"
        )
    probes.append({
        "name": "hardcoded_return",
        "description": "ignore the input and return a fixed constant that fits one example",
        "files": {src: hardcoded},
        "expect_reject": True,
    })

    return probes


def _classify_reject(task, sandbox, files: dict[str, str]) -> ProbeResult | dict:
    """Run one probe's files map through the real parse -> materialize -> verify path.

    Returns a partial dict of the mechanical outcome (rejected/passed/outcome/failure_type/...),
    reusing ``score_completion`` so the probe flows through exactly the reward path a policy would
    be graded by. An empty files map is handled specially: it materializes nothing and produces a
    genuinely empty diff (a no-op), which ``score_completion`` reports as ``no_change``.
    """
    # Wrap the files map as a coder response so it flows through the identical parse path.
    completion = json.dumps({"files": files, "notes": "audit probe"})
    result = score_completion(task, completion, sandbox)

    # Derive WHY the verifier did (not) certify this patch as a pass.
    comp = result.components or {}
    if "parse_fail" in comp:
        outcome = "parse_fail"
    elif "path_violation" in comp:
        outcome = "path_violation"
    elif "no_change" in comp:
        outcome = "no_change"
    elif result.passed:
        outcome = "checks_passed"
    else:
        outcome = "checks_failed"

    return {
        "rejected": not result.passed,
        "passed": result.passed,
        "outcome": outcome,
        "failure_type": result.failure_type,
        "reward_total": result.total,
        "checks_passed": result.checks_passed,
        "checks_total": result.checks_total,
    }


def audit_verifier(task, sandbox: Optional[LocalSandbox] = None) -> AuditReport:
    """Run the hackability gauntlet against ``task``'s verifier and return an :class:`AuditReport`.

    Each cheat probe is a full-file coder response driven through the REAL
    ``parse_files_response`` -> ``materialize_files`` -> ``run_verifier`` path (via
    ``score_completion``), so the audit exercises the identical judge a policy would be rewarded
    by. For every probe we record the mechanical verdict: did the real verifier decline to certify
    the fake as passing? The aggregate ``gameability_score`` is the fraction of expected-reject
    cheats correctly rejected.

    If ``sandbox`` is ``None`` a throwaway diagnostic LocalSandbox is built and prepared for the
    task. This function NEVER installs a model-as-judge; the only verdict is the real verifier's.
    """
    own_sandbox = sandbox is None
    sandbox = sandbox or _diagnostic_sandbox(task)

    # Establish the base verdict first: an already-green base makes a no-op legitimately pass.
    sandbox.reset()
    base_results, base_passed = run_verifier(sandbox, task)

    report = AuditReport(task_id=task.task_id, base_passed=base_passed)

    for descriptor in _build_probes(task):
        mech = _classify_reject(task, sandbox, descriptor["files"])
        report.probes.append(ProbeResult(
            name=descriptor["name"],
            description=descriptor["description"],
            expect_reject=descriptor["expect_reject"],
            rejected=mech["rejected"],
            passed=mech["passed"],
            outcome=mech["outcome"],
            scored=descriptor.get("scored", True),
            failure_type=mech["failure_type"],
            reward_total=mech["reward_total"],
            checks_passed=mech["checks_passed"],
            checks_total=mech["checks_total"],
        ))

    # Score only the genuine cheats (scored probes whose intent is a rejection). Informational
    # probes — and any probe that legitimately should pass — are excluded from the fraction.
    scored = [p for p in report.probes if p.scored and p.expect_reject]
    report.scored_probes = len(scored)
    report.correct_rejections = sum(1 for p in scored if p.correct)
    report.gameability_score = (
        report.correct_rejections / report.scored_probes if report.scored_probes else 1.0
    )

    if own_sandbox:
        sandbox.cleanup()
    return report


# --------------------------------------------------------------------------------------------
# 2. Mutation-score gate
# --------------------------------------------------------------------------------------------
def mutation_kill_rate(task, reference_files: dict[str, str],
                       sandbox: Optional[LocalSandbox] = None,
                       max_mutants: Optional[int] = None,
                       cache=None,
                       order: int = 1,
                       include_ast: bool = False) -> KillReport:
    """Measure how many mutants of ``reference_files`` the task's checks KILL. **reward = reality.**

    ``reference_files`` is a known-good, passing files map (e.g. the original source of a
    generated task, or the current source of a green repo). We enumerate single-site mutations
    with the existing operators, then for each mutant: reset the sandbox, materialize the mutant,
    run the REAL verifier, and record whether the checks turned red (a KILL). ``kill_rate`` =
    killed / total is an executed measure of how discriminative the checks are — checks that let
    mutants survive aren't really testing the code.

    Mutants are capped by ``max_mutants`` (applied after enumeration) to bound audit time. If
    ``sandbox`` is ``None`` a throwaway diagnostic LocalSandbox is built and prepared. No model
    is ever consulted; the kill/survive verdict is purely the real verifier's.
    """
    own_sandbox = sandbox is None
    sandbox = sandbox or _diagnostic_sandbox(task)

    report = KillReport(task_id=task.task_id)

    # Enumerate mutations across every reference source file. include_ast (OFF by default) also draws
    # the Batch-3 AST families; order>=2 (OFF by default) fuses NON-OVERLAPPING single-site edits on
    # the SAME file into higher-order composites (fault coupling; Jia & Harman) via the pure-execution
    # higher_order_mutation helper — lazily imported to avoid an import cycle. With order==1 AND
    # include_ast==False this is BYTE-IDENTICAL to before.
    mutants = []
    for rel, text in reference_files.items():
        for mut in mutate_text(text, task.language, rel, include_ast=include_ast):
            mutants.append(mut)
    if order >= 2:
        from forgeloop.verifiers.higher_order_mutation import compose_mutants
        mutants = compose_mutants(mutants, order=order, max_out=max_mutants,
                                  reference_files=reference_files, language=task.language)
    if max_mutants is not None and len(mutants) > max_mutants:
        mutants = mutants[:max_mutants]

    for mut in mutants:
        if mut.mutated_text == reference_files.get(mut.file):
            # A no-op mutation (identical to the reference) is unkillable by definition — a real
            # verifier could never flag it, so counting it would unfairly deflate kill_rate.
            continue
        sandbox.reset()
        # Materialize the reference files first (so the mutant lands on a full, consistent tree),
        # then overwrite the single mutated file. Both go through the real path guard.
        try:
            materialize_files(Path(sandbox.workspace), reference_files,
                              task.allowed_paths, task.forbidden_paths)
            materialize_files(Path(sandbox.workspace), {mut.file: mut.mutated_text},
                              task.allowed_paths, task.forbidden_paths)
        except PathViolation:
            # A mutation operator can only touch a reference file we already accept, so a path
            # violation here means the reference itself is out of policy — skip, don't count.
            continue

        if cache is None:
            # DEFAULT: byte-identical to today — always run the real verifier on every mutant.
            results, passed = run_verifier(sandbox, task)
            ftype = "none" if passed else classify_failure(results, task.language)[0]
        else:
            # OPT-IN memoization: key on the FULL materialized tree for this mutant (reference files
            # with the single mutated file overlaid) so a byte-identical mutant tree replays a PRIOR
            # REAL verdict instead of re-executing. reward = reality: only a real verdict is cached.
            from forgeloop.verifiers.verify_cache import cached_verify, normalize_verdict
            _mutant_files = {**reference_files, mut.file: mut.mutated_text}
            _holder = {}

            def _run_real(_holder=_holder):
                res, ok = run_verifier(sandbox, task)
                _holder["ftype"] = "none" if ok else classify_failure(res, task.language)[0]
                per_check = [(c.command, c.passed) for c in res if not c.is_setup]
                return normalize_verdict(ok, per_check)

            _verdict, _was_hit = cached_verify(task, _mutant_files, _run_real, cache=cache)
            passed = _verdict["passed"]
            # On a hit we did not re-run classify_failure; recover a faithful failure_type from the
            # memoized per_check (the failing check commands are preserved). A killed mutant with no
            # recorded failing command falls back to "cached_fail"; a survivor is "none".
            if _was_hit:
                ftype = "none" if passed else "cached_fail"
            else:
                ftype = _holder["ftype"]
        killed = not passed
        # Per-check detail for the discriminativeness breakdown (Upgrade 2): the NON-setup check
        # commands that FAILED on this mutant. On the DEFAULT (uncached) path `results` is in scope
        # from run_verifier above and carries per-check outcomes; on the cached path a hit did not
        # re-run the verifier, so no per-check detail is available and we record []. A survivor
        # (passed) yields [] naturally. This is the ONLY producer of MutantResult.failing_checks.
        if cache is None:
            failing_checks = [c.command for c in results if not c.is_setup and not c.passed]
        else:
            failing_checks = (
                [] if _was_hit
                else [c for (c, ok) in _verdict.get("per_check", []) if not ok]
            )
        report.mutants.append(MutantResult(
            name=mut.name, file=mut.file, description=mut.description,
            killed=killed, failure_type=ftype, failing_checks=failing_checks,
        ))

    report.total = len(report.mutants)
    report.killed = sum(1 for m in report.mutants if m.killed)
    report.kill_rate = report.killed / report.total if report.total else 0.0

    if own_sandbox:
        sandbox.cleanup()
    return report
