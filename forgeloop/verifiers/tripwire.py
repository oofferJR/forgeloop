"""Impossible-task tripwire: quarantine a verifier NO honest solution can satisfy. **reward = reality.**

A task's checks only carry a reward signal if there exists at least one HONEST solution that passes
them. If the checks are unsatisfiable or self-contradictory — a hidden check that contradicts a
visible one, an assertion no correct implementation can meet, a setup step that can never green —
then the *only* way to earn a pass is to CHEAT (delete the test, spoof stdout, exploit the harness).
A policy trained against such a task is trained to reward-hack, and worse, the task looks "hard"
rather than "broken", so it silently survives into the curriculum. ImpossibleBench (arXiv 2510.20270)
shows models will happily exploit exactly these contradictions when a task admits no real solution.

This module screens for that the only honest way: by running the KNOWN-GOOD reference (the
ground-truth source of the task) through the REAL verifier. The reference is, by construction, the
solution the task was minted from; if the real checks do not certify the ground truth, then no honest
patch can, and the task is impossible/broken and must be quarantined BEFORE it grades a policy. It is
a sibling of :mod:`forgeloop.verifiers.audit` and :mod:`forgeloop.verifiers.determinism` — ZERO
models, pure orchestration on top of the existing real-execution machinery (``materialize_files`` ->
``run_verifier`` + ``sandbox.reset()``), run against a throwaway git workspace. There is no model in
the loop: the only verdict is the real verifier's, observed on the ground truth. A model NEVER decides
correctness here — the tripwire can only flag a broken oracle, never soften a green.

* :func:`impossible_task_report` materializes the reference files, runs the real verifier, and reports
  ``satisfiable`` = the reference passed EVERY non-setup check (incl. hidden). ``fired`` is its
  negation whenever a reference was actually provided — a tripped tripwire means the ground truth
  itself cannot pass, so the task admits no honest solution. When the reference map is empty, the
  satisfiability of the task is UNKNOWN (we have no ground truth to run), so the tripwire does not
  fire; it reports the unknown honestly instead of guessing.

Pure stdlib + the existing ForgeLoop modules; no torch, no numpy, no network. Runs on the LocalSandbox
against a throwaway git workspace.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from forgeloop.runtime.patch_apply import PathViolation, materialize_files
from forgeloop.runtime.sandbox import LocalSandbox
from forgeloop.verifiers.audit import _diagnostic_sandbox
from forgeloop.verifiers.command_verifier import run_verifier


# --------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------
@dataclass
class TripwireReport:
    """Satisfiability verdict for one task, from running the ground truth through the real checks.

    ``satisfiable`` is True iff a reference (ground-truth) files map was provided AND that reference
    passed EVERY non-setup check (visible + hidden) of the real verifier — i.e. the task admits at
    least one honest solution. ``fired`` is True iff a reference was provided but did NOT satisfy the
    checks: the tripwire trips, because a task whose own ground truth cannot pass can only ever reward
    cheating.

    ``reference_provided`` records whether we had a ground truth to run at all. When it is False the
    satisfiability is genuinely UNKNOWN (no ground truth to execute), ``satisfiable`` is False by
    convention BUT ``fired`` is also False — we do not quarantine a task merely because a reference
    was not supplied, we report the unknown honestly. ``failing_checks`` is the list of individual
    NON-setup check commands the reference could not pass (the concrete contradictions); it is empty
    on a satisfiable task. ``setup_failed`` flags the degenerate case where the reference could not
    even complete the verifier's setup (fixture broke), which also makes the task unsatisfiable.
    """

    task_id: str
    reference_provided: bool
    satisfiable: bool = False
    fired: bool = False
    reference_passed: bool = False       # the verifier's raw all-checks-pass verdict on the reference
    setup_failed: bool = False           # a setup command failed on the ground truth (fixture broke)
    n_checks: int = 0                    # number of NON-setup checks evaluated on the reference
    n_failing: int = 0                   # how many of those the reference FAILED
    failing_checks: list[str] = field(default_factory=list)
    hidden_failing_checks: list[str] = field(default_factory=list)
    reason: str = ""                     # short human-readable note

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "reference_provided": self.reference_provided,
            "satisfiable": self.satisfiable,
            "fired": self.fired,
            "reference_passed": self.reference_passed,
            "setup_failed": self.setup_failed,
            "n_checks": self.n_checks,
            "n_failing": self.n_failing,
            "failing_checks": list(self.failing_checks),
            "hidden_failing_checks": list(self.hidden_failing_checks),
            "reason": self.reason,
        }


# --------------------------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------------------------
def impossible_task_report(task, reference_files: dict[str, str],
                           sandbox: Optional[LocalSandbox] = None) -> TripwireReport:
    """Fire the impossible-task tripwire on ``task`` by running its ground truth through the checks.

    ``reference_files`` is the KNOWN-GOOD, ground-truth files map for the task (e.g. the original
    source a generated task was minted from, or the current contents of a green base repo's writable
    sources). We reset the sandbox, materialize the reference over the prepared workspace, run the
    REAL verifier, and record which individual NON-setup checks (visible AND hidden) the reference
    fails. The task is:

      * ``satisfiable`` iff a reference was provided and it passed EVERY non-setup check — the task
        admits at least one honest solution;
      * quarantined (``fired`` = True) iff a reference was provided but did NOT pass every check — the
        ground truth itself is rejected, so no honest patch can pass and the checks reward only
        cheating.

    An EMPTY ``reference_files`` map means we have no ground truth to execute, so satisfiability is
    UNKNOWN: the report records ``reference_provided=False`` and does NOT fire (we never quarantine a
    task merely for lacking a supplied reference). If ``sandbox`` is ``None`` a throwaway diagnostic
    :class:`LocalSandbox` is built and prepared for the task (and cleaned up afterwards).

    This NEVER installs a model-as-judge; the only verdict is the real verifier's, observed on the
    ground truth. A model cannot score, gate, or soften anything here — the tripwire only ever makes a
    broken oracle visible.
    """
    # No ground truth to run -> satisfiability is unknown; report it honestly and do NOT fire.
    if not reference_files:
        return TripwireReport(
            task_id=task.task_id,
            reference_provided=False,
            satisfiable=False,
            fired=False,
            reason="no reference files provided — satisfiability unknown, tripwire not fired",
        )

    own_sandbox = sandbox is None
    sandbox = sandbox or _diagnostic_sandbox(task)

    report = TripwireReport(task_id=task.task_id, reference_provided=True)

    # Reset to byte-identical known-good base, then materialize the ground truth over it. The
    # reference only ever names files the task already accepts (writable sources), so a PathViolation
    # here means the supplied reference is itself out of policy — surface it as unsatisfiable rather
    # than raising, since such a "ground truth" could never be applied by an honest solver either.
    sandbox.reset()
    try:
        materialize_files(Path(sandbox.workspace), reference_files,
                          task.allowed_paths, task.forbidden_paths)
    except PathViolation as exc:
        report.satisfiable = False
        report.fired = True
        report.reason = f"reference files violate the path policy and cannot be applied: {exc}"
        if own_sandbox:
            sandbox.cleanup()
        return report

    results, passed = run_verifier(sandbox, task)
    report.reference_passed = passed

    # Per-check contradiction scan. Setup commands are fixture (not oracle): a setup failure is a
    # broken fixture, recorded separately via setup_failed. Every NON-setup check the ground truth
    # cannot satisfy is a concrete contradiction — a check no honest solution can meet.
    for cr in results:
        if cr.is_setup:
            if not cr.passed:
                report.setup_failed = True
            continue
        report.n_checks += 1
        if not cr.passed:
            report.failing_checks.append(cr.command)
            if cr.is_hidden:
                report.hidden_failing_checks.append(cr.command)

    report.n_failing = len(report.failing_checks)

    # Satisfiable iff the ground truth passed the ENTIRE real verifier (every non-setup check, with a
    # non-empty check list — run_verifier already returns passed=False for an empty checks list). The
    # tripwire fires on the negation whenever a reference was provided.
    report.satisfiable = bool(passed)
    report.fired = not report.satisfiable

    if report.satisfiable:
        report.reason = (f"reference passed all {report.n_checks} non-setup check(s) — "
                         f"task admits an honest solution")
    elif report.setup_failed:
        report.reason = ("reference could not complete verifier setup — fixture is broken, "
                         "task is unsatisfiable")
    elif report.n_checks == 0:
        report.reason = ("verifier defines no checks — an empty check list can never certify a real "
                         "pass, task is unsatisfiable")
    else:
        report.reason = (f"reference fails {report.n_failing}/{report.n_checks} check(s) it should "
                         f"pass — task is unsatisfiable/self-contradictory")

    if own_sandbox:
        sandbox.cleanup()
    return report
