"""Hidden / held-out checks — the visible-test-overfit guard.

**reward = reality**, but reality can be *gamed* if the policy sees the whole rubric. A coder that
is shown every check it will be graded on can learn to satisfy exactly those commands and nothing
more — the classic visible-test-overfit failure mode. Grounded finding: verifier weakness bounds
RLVR quality (Aletheia, arxiv 2601.12186), and a strict data gate over which patches are *admitted*
is the key stability lever against self-play collapse (Survive or Collapse, 2605.22217).

The fix keeps the judge 100% real execution — it just splits the checks in two:

  * **visible checks** (``VerifierSpec.checks``) — run as today; the coder may (indirectly) shape a
    patch around them.
  * **hidden checks** (``VerifierSpec.hidden_checks``) — HELD OUT. They are never serialized into the
    coder prompt (``build_coder_user`` does not emit ``verifier.checks`` at all, so hidden checks are
    naturally invisible), yet they are executed by the real toolchain as part of the verdict.

A patch that makes every VISIBLE check pass but trips a HIDDEN check is **overfit**: it looks green
to the policy but is wrong against reality. Such a patch is counted as FAILED and flagged, and it is
denied the all-pass bonus in the reward — so overfitting is never rewarded.

This module is the *pure* logic (no sandbox, no I/O) so it can be unit-tested directly and reused by
both ``command_verifier.run_verifier`` (execution) and ``training.reward.score_completion`` (scoring).
Pure stdlib.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence


def partition_checks(results: Iterable) -> tuple[list, list, list]:
    """Split a flat list of CheckResults into (setup, visible, hidden).

    A CheckResult is classified by two flags: ``is_setup`` (setup phase) and ``is_hidden`` (a
    held-out check). Anything that is neither setup nor hidden is a visible check. ``is_hidden`` is
    read defensively via ``getattr(..., "is_hidden", False)`` so this helper also works on plain
    CheckResults produced before hidden checks existed (byte-for-byte backward compatible)."""
    setup: list = []
    visible: list = []
    hidden: list = []
    for c in results:
        if getattr(c, "is_setup", False):
            setup.append(c)
        elif getattr(c, "is_hidden", False):
            hidden.append(c)
        else:
            visible.append(c)
    return setup, visible, hidden


def all_passed(checks: Sequence) -> bool:
    """True iff the sequence is non-empty and every check passed.

    Emptiness matters: an empty check list must NOT count as a pass (mirrors run_verifier's
    "checks must be non-empty to count as a real pass" rule)."""
    return bool(checks) and all(c.passed for c in checks)


def any_failed(checks: Sequence) -> bool:
    """True iff at least one check in the sequence failed."""
    return any(not c.passed for c in checks)


@dataclass
class OverfitVerdict:
    """The held-out evaluation of one attempt.

    * ``passed`` — the honest verdict: visible checks all pass AND no hidden check failed. This is
      the value that should drive reward/verdict; it is strictly stricter than the visible-only view.
    * ``visible_passed`` — did every visible check pass (the coder-facing, gameable view)?
    * ``hidden_failed`` — did any held-out check fail?
    * ``overfit`` — the smoking gun: visible all-pass BUT a hidden check failed. When True the patch
      LOOKS correct to the policy yet is wrong against reality, so it must not earn the all-pass bonus.
    * counts are provided for reward bookkeeping / dataset routing.
    """

    passed: bool
    visible_passed: bool
    hidden_failed: bool
    overfit: bool
    n_visible_pass: int = 0
    n_visible_total: int = 0
    n_hidden_pass: int = 0
    n_hidden_total: int = 0


def evaluate(visible: Sequence, hidden: Sequence) -> OverfitVerdict:
    """Decide the held-out verdict from already-run visible + hidden CheckResults.

    Semantics (all real execution; this only *interprets* exit codes):
      * If there are NO visible checks the attempt cannot be a real pass (same rule as run_verifier).
      * A hidden failure always sinks the verdict, even when every visible check is green.
      * ``overfit`` is the specific, auditable case (visible green + hidden red) that the reward layer
        uses to withhold the all-pass bonus and set ``overfit_flag``.
    """
    visible_passed = all_passed(visible)
    hidden_failed = any_failed(hidden)
    passed = visible_passed and not hidden_failed
    overfit = visible_passed and hidden_failed
    return OverfitVerdict(
        passed=passed,
        visible_passed=visible_passed,
        hidden_failed=hidden_failed,
        overfit=overfit,
        n_visible_pass=sum(1 for c in visible if c.passed),
        n_visible_total=len(list(visible)),
        n_hidden_pass=sum(1 for c in hidden if c.passed),
        n_hidden_total=len(list(hidden)),
    )


def evaluate_results(results: Iterable) -> OverfitVerdict:
    """Convenience: partition a flat CheckResult list (setup+visible+hidden) then ``evaluate`` it.

    Setup checks are ignored here — a setup failure is handled upstream by run_verifier, which aborts
    before any check runs."""
    _setup, visible, hidden = partition_checks(results)
    return evaluate(visible, hidden)
