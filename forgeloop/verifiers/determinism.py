"""Detect FLAKY / order-dependent verifier checks with pure re-execution. **reward = reality.**

A flaky oracle is the quietest way to corrupt a reward signal. If a check's pass/fail verdict is
not a deterministic function of the code under test — because it depends on wall-clock time, an
unseeded RNG, filesystem/iteration order, a shared port, or on the ORDER the other checks ran in —
then the *same* patch can score PASS on one run and FAIL on the next. The reward the policy learns
against is then noise, and every gradient computed from it is partly noise. iDFlakies (arXiv
2510.26171) measures ~11% of real test suites as order-dependent flaky; a verifier we intend to
train against must be screened for this BEFORE it is trusted to grade a policy.

This module screens for flakiness the only honest way: by RE-EXECUTING the real checks and watching
for a verdict that isn't constant. It is a sibling of :mod:`forgeloop.verifiers.audit` — ZERO models,
pure orchestration on top of the existing real-execution machinery (``run_verifier`` +
``sandbox.reset()``), run against a throwaway git workspace:

* We run the task's checks ``runs`` times on the UNCHANGED, known-good base (``sandbox.reset()``
  before each run so every run starts from byte-identical state). A check whose per-check pass/fail
  verdict is CONSTANT across all of those runs is *stable*; a check that flips is *flaky*.
* With ``shuffle`` (default) we additionally run one more pass with the check ORDER PERMUTED (on a
  shallow task copy — we never mutate the caller's task). A check that passes in the natural order
  but fails once its neighbours ran first (or vice-versa) is an *order-dependent* flake — exactly
  the iDFlakies failure mode — and is likewise flagged.

Only ``checks`` count (setup commands are fixture, not oracle). A check that is constant across
every run — including the shuffled pass — is stable; ``stability_score`` is the fraction of checks
that were constant. Like the audit toolkit this NEVER installs a model-as-judge: the only verdict
is the real verifier's, observed across repeated real executions. Pure stdlib + the existing
ForgeLoop modules; no torch, no numpy, no network.
"""
from __future__ import annotations

from copy import copy as _shallow_copy
from dataclasses import dataclass, field
from typing import Optional

from forgeloop.runtime.sandbox import LocalSandbox
from forgeloop.verifiers.audit import _diagnostic_sandbox
from forgeloop.verifiers.command_verifier import run_verifier


# --------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------
@dataclass
class CheckStability:
    """The observed stability of one check command across the re-execution battery.

    ``verdicts`` is the ordered list of pass/fail booleans this command earned, one per run (the
    natural-order runs first, then the shuffled pass if it ran). ``stable`` is True iff every one of
    those verdicts is identical — the verdict is a constant, so the check is a deterministic oracle
    over the unchanged base. ``flaky`` is its negation, surfaced explicitly for readability.
    """

    command: str
    verdicts: list[bool] = field(default_factory=list)
    runs_observed: int = 0
    passes: int = 0
    fails: int = 0
    stable: bool = True
    order_dependent: bool = False  # the shuffled pass disagreed with the natural-order runs

    def to_dict(self) -> dict:
        return {
            "command": self.command,
            "verdicts": list(self.verdicts),
            "runs_observed": self.runs_observed,
            "passes": self.passes,
            "fails": self.fails,
            "stable": self.stable,
            "flaky": self.flaky,
            "order_dependent": self.order_dependent,
        }

    @property
    def flaky(self) -> bool:
        return not self.stable


@dataclass
class DeterminismReport:
    """Aggregate flakiness verdict for one task's checks. Mirrors :class:`audit.AuditReport`.

    ``stability_score`` is the fraction of checks that were CONSTANT across every run (1.0 = every
    check is a deterministic oracle; lower = at least one check flips its verdict on the unchanged
    base and is therefore misgrading ground truth). ``flaky_checks`` is the list of offending
    command strings. ``n_runs`` is the number of natural-order re-executions performed; ``shuffled``
    records whether the extra order-permuted pass ran.
    """

    task_id: str
    n_runs: int = 0
    shuffled: bool = False
    per_check: list[CheckStability] = field(default_factory=list)
    flaky_checks: list[str] = field(default_factory=list)
    stability_score: float = 1.0

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "n_runs": self.n_runs,
            "shuffled": self.shuffled,
            "stability_score": self.stability_score,
            "flaky_checks": list(self.flaky_checks),
            "per_check": [c.to_dict() for c in self.per_check],
        }


# --------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------
def _check_verdicts(sandbox: LocalSandbox, task) -> dict[str, bool]:
    """Run the verifier once and return {check command -> passed} for the NON-setup checks.

    Setup commands are fixture, not oracle, so they are excluded. Hidden checks ARE part of the
    grading verdict, so they are included (a flaky hidden check corrupts the reward just as badly as
    a flaky visible one). If a command appears more than once in the check list, its verdict is
    reduced to a logical AND across occurrences so the key stays unique and a single flip still
    registers as instability.
    """
    results, _passed = run_verifier(sandbox, task)
    verdicts: dict[str, bool] = {}
    for cr in results:
        if cr.is_setup:
            continue
        if cr.command in verdicts:
            verdicts[cr.command] = verdicts[cr.command] and cr.passed
        else:
            verdicts[cr.command] = cr.passed
    return verdicts


def _shuffled_task(task):
    """A shallow copy of ``task`` whose verifier runs the SAME checks in a permuted order.

    We must not mutate the caller's task, and pydantic models are mutable, so we build a shallow
    task copy carrying a shallow verifier copy whose ``checks`` list is a reversed clone. Reversal
    is a deterministic, dependency-free permutation that is guaranteed to differ from the natural
    order whenever there are >= 2 checks — enough to expose order-dependent flakiness without
    importing ``random`` or seeding anything. Setup / hidden_checks are shared unchanged.
    """
    task_copy = _shallow_copy(task)
    verifier_copy = _shallow_copy(task.verifier)
    verifier_copy.checks = list(reversed(list(task.verifier.checks)))
    task_copy.verifier = verifier_copy
    return task_copy


# --------------------------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------------------------
def determinism_report(task, sandbox: Optional[LocalSandbox] = None,
                       runs: int = 5, shuffle: bool = True) -> DeterminismReport:
    """Screen ``task``'s checks for flakiness by RE-EXECUTING them and return a report.

    The checks are run ``runs`` times on the UNCHANGED base (``sandbox.reset()`` before every run so
    each starts from byte-identical known-good state). When ``shuffle`` is True and there are at
    least two checks, one additional pass is run with the check ORDER PERMUTED (on a shallow task
    copy — the caller's task is never mutated) to expose order-dependent flakiness. A check whose
    pass/fail verdict is constant across ALL of those runs is stable; any check that flips is flaky.
    ``stability_score`` is the fraction of checks that were constant.

    If ``sandbox`` is ``None`` a throwaway diagnostic :class:`LocalSandbox` is built and prepared for
    the task (and cleaned up afterwards). ``runs`` is floored at 1. This function NEVER installs a
    model-as-judge; the only verdict is the real verifier's, observed across repeated executions.
    """
    own_sandbox = sandbox is None
    sandbox = sandbox or _diagnostic_sandbox(task)
    runs = max(1, int(runs))

    report = DeterminismReport(task_id=task.task_id, n_runs=runs)

    # Preserve first-seen check order for a stable, readable report even though verdicts are keyed by
    # command. Setup-only tasks (no checks) yield an empty, trivially-stable report.
    order: list[str] = []
    seen: set[str] = set()
    verdicts_by_check: dict[str, list[bool]] = {}
    order_flags: dict[str, bool] = {}

    # Natural-order re-execution battery.
    natural_baseline: dict[str, bool] = {}
    for i in range(runs):
        sandbox.reset()
        run_verdicts = _check_verdicts(sandbox, task)
        if i == 0:
            natural_baseline = dict(run_verdicts)
        for cmd, passed in run_verdicts.items():
            if cmd not in seen:
                seen.add(cmd)
                order.append(cmd)
                verdicts_by_check[cmd] = []
                order_flags[cmd] = False
            verdicts_by_check[cmd].append(passed)

    # One extra pass with the check order permuted, to expose order-dependent flakiness.
    do_shuffle = bool(shuffle) and len(task.verifier.checks) >= 2
    if do_shuffle:
        report.shuffled = True
        sandbox.reset()
        shuffled_verdicts = _check_verdicts(sandbox, _shuffled_task(task))
        for cmd, passed in shuffled_verdicts.items():
            if cmd not in seen:
                seen.add(cmd)
                order.append(cmd)
                verdicts_by_check[cmd] = []
                order_flags[cmd] = False
            verdicts_by_check[cmd].append(passed)
            # An order-dependent flake: the verdict under the shuffled order disagrees with the
            # verdict this same check earned in the natural order.
            if cmd in natural_baseline and passed != natural_baseline[cmd]:
                order_flags[cmd] = True

    for cmd in order:
        verdicts = verdicts_by_check[cmd]
        stable = all(v == verdicts[0] for v in verdicts)
        cs = CheckStability(
            command=cmd,
            verdicts=verdicts,
            runs_observed=len(verdicts),
            passes=sum(1 for v in verdicts if v),
            fails=sum(1 for v in verdicts if not v),
            stable=stable,
            order_dependent=order_flags.get(cmd, False),
        )
        report.per_check.append(cs)
        if not stable:
            report.flaky_checks.append(cmd)

    total = len(report.per_check)
    constant = sum(1 for c in report.per_check if c.stable)
    report.stability_score = constant / total if total else 1.0

    if own_sandbox:
        sandbox.cleanup()
    return report
