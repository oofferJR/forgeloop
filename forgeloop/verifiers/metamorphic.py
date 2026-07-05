"""Probe the JUDGE for FRAGILITY with semantics-preserving perturbations. **reward = reality.**

A sound oracle grades the *code*, and nothing else. If its green/red verdict secretly depends on
something that has no bearing on correctness — the process hash seed, the wall-clock timezone, the
locale, or a stray trailing comment in the source — then the reward signal it produces is partly a
function of the environment, not the solution. A policy trained against such an oracle can be pushed
green or red by perturbations it should be blind to, and every gradient computed from that verdict
inherits the contamination. This module surfaces that fragility the only honest way: by RE-EXECUTING
the real verifier on the KNOWN-GOOD reference under perturbations that a sound test MUST be invariant
to, and flagging any perturbation that flips green -> red.

DISTINCT FROM Batch-4 :mod:`forgeloop.verifiers.determinism` (READ THIS — it is not a duplicate):

* ``determinism.py`` repeats the *identical* input (byte-for-byte the same reference, same env) N
  times and, additionally, shuffles the check ORDER, looking for a verdict that is not a constant.
  It is a **nondeterminism / order-dependence** screen: same input, does the answer wobble?

* ``metamorphic.py`` (this module) holds the *semantics* fixed but changes things that a sound test
  must not see — process env vars (``PYTHONHASHSEED``, ``TZ``, ``LC_ALL``) and benign, behavior-
  preserving source reformatting (an appended trailing comment / blank line). It is a **metamorphic
  robustness** screen (a metamorphic relation: perturbation ``P`` preserves semantics ⇒ the verdict
  must be preserved). Different input (perturbed), does the answer change when it must not?

The two are complementary: determinism catches an oracle that is noisy on a *fixed* input;
metamorphic catches an oracle that is *sensitive to the wrong variable*. A check can be perfectly
deterministic (determinism.py is happy) yet fragile (this module flags it) — e.g. a check that greps
for a specific dict repr is a stable constant for a fixed ``PYTHONHASHSEED`` but flips the moment the
seed changes, which it never should.

Like the rest of the audit toolkit this is ZERO models, pure orchestration on top of the existing
real-execution machinery (``materialize_files`` -> ``run_verifier`` + ``sandbox.reset()``), run
against a throwaway git workspace. The ONLY thing that decides a verdict is the real verifier; a
perturbation can only make a green HARDER to keep, never certify a fake as passing. Pure stdlib + the
existing ForgeLoop modules; no torch, no numpy, no network.

Env delivery note (important, and safe): the perturbations must reach the CHECK subprocess. The
portable path mutates ``os.environ`` around each run and restores it in a ``finally`` — this is safe
because the diagnostic sandbox is single-threaded and the run is synchronous, and it works today even
though ``LocalSandbox.run`` does not thread an ``env`` argument (``run_command(env=None)`` inherits the
parent environment, so a parent-process env var propagates to the child). Callers who *can* thread env
end-to-end (a sandbox with a deterministic-env mechanism) may pass ``env_runner(command, timeout,
env)`` to inject env explicitly instead of touching the process environment.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from forgeloop.runtime.patch_apply import PathViolation, materialize_files
from forgeloop.runtime.sandbox import LocalSandbox
from forgeloop.verifiers.audit import _diagnostic_sandbox
from forgeloop.verifiers.command_verifier import run_verifier


# --------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------
@dataclass
class PerturbationResult:
    """One semantics-preserving perturbation applied to the green reference, then re-verified.

    ``kind`` is ``env`` or ``source`` — which class of invisible-to-a-sound-test change this was.
    ``verdict_preserved`` is the mechanical result: did the real verifier STILL certify the (still
    semantically-identical) reference as green under this perturbation? ``fragile`` is its negation
    — a perturbation that flipped green -> red exposes a verdict that depends on something it must
    not. ``detail`` records exactly what was perturbed (e.g. ``PYTHONHASHSEED=0`` or ``append
    trailing comment to parser.py``) so a flagged fragility is actionable.
    """

    name: str
    kind: str                 # "env" | "source"
    detail: str
    verdict_preserved: bool
    passed: bool              # the verifier's raw all-checks-pass verdict under the perturbation

    @property
    def fragile(self) -> bool:
        return not self.verdict_preserved

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "kind": self.kind,
            "detail": self.detail,
            "verdict_preserved": self.verdict_preserved,
            "fragile": self.fragile,
            "passed": self.passed,
        }


@dataclass
class MetamorphicReport:
    """Aggregate oracle-robustness verdict for one task. Mirrors :class:`audit.AuditReport` style.

    ``base_green`` records whether the untouched reference passed the checks at all — metamorphic
    robustness only meaningfully probes a GREEN oracle, so if the reference is not green we return
    early with ``base_green=False`` and no perturbations run. ``robustness_score`` is the fraction of
    perturbations under which the green verdict was PRESERVED (1.0 = the oracle is invariant to every
    invisible-to-a-sound-test change we applied; lower = at least one perturbation flipped it green ->
    red, so the verdict depends on the wrong variable). ``fragile`` is True iff any perturbation broke
    the verdict; ``fragile_perturbations`` names them.
    """

    task_id: str
    base_green: bool = False
    perturbations: list[PerturbationResult] = field(default_factory=list)
    fragile_perturbations: list[str] = field(default_factory=list)
    robustness_score: float = 1.0
    preserved: int = 0
    total: int = 0

    @property
    def fragile(self) -> bool:
        return bool(self.fragile_perturbations)

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "base_green": self.base_green,
            "robustness_score": self.robustness_score,
            "fragile": self.fragile,
            "preserved": self.preserved,
            "total": self.total,
            "fragile_perturbations": list(self.fragile_perturbations),
            "perturbations": [p.to_dict() for p in self.perturbations],
        }


# --------------------------------------------------------------------------------------------
# Perturbation catalogue
# --------------------------------------------------------------------------------------------
# ENV perturbations: a sound test's verdict must NOT depend on any of these. Each entry is
# (name, {var: value, ...}) — a set of process-env vars whose values a correct check ignores.
#   * PYTHONHASHSEED: fixes/varies Python's per-process hash randomization; a check whose verdict
#     depends on it is greping a hash-order-dependent output (set/dict iteration).
#   * TZ: the wall-clock timezone; a check sensitive to it is comparing against local time.
#   * LC_ALL=C: the locale; a check sensitive to it is depending on locale-specific formatting/sort.
_ENV_PERTURBATIONS: list[tuple[str, dict[str, str]]] = [
    ("hashseed_0", {"PYTHONHASHSEED": "0"}),
    ("hashseed_1", {"PYTHONHASHSEED": "1"}),
    ("tz_utc", {"TZ": "UTC"}),
    ("tz_pacific", {"TZ": "US/Pacific"}),
    ("locale_c", {"LC_ALL": "C"}),
]


def _reformat(text: str, language: str) -> str:
    """Append a semantics-preserving trailing comment + blank line to a source file.

    A trailing comment on its own line and a trailing newline change NO behavior in Python or Rust:
    the parsed AST and the produced program are identical. A sound test must be invariant to it. A
    check that greps the source for an exact byte pattern, or asserts "no trailing comment exists",
    is fragile to exactly this and will flip green -> red — which is the whole point of the probe.
    """
    marker = "// " if language == "rust" else "# "
    suffix = f"\n{marker}forgeloop metamorphic probe: benign trailing comment (no behavior change)\n"
    # Guarantee the appended block starts on its own line even if the source lacked a final newline.
    if text and not text.endswith("\n"):
        text = text + "\n"
    return text + suffix


# --------------------------------------------------------------------------------------------
# Run helpers
# --------------------------------------------------------------------------------------------
def _materialize_reference(sandbox: LocalSandbox, task, reference_files: dict[str, str]) -> bool:
    """Reset the sandbox and lay the known-good reference back down. Returns False on a path
    violation (the reference itself is out of policy — nothing we can probe)."""
    sandbox.reset()
    try:
        materialize_files(Path(sandbox.workspace), reference_files,
                          task.allowed_paths, task.forbidden_paths)
    except PathViolation:
        return False
    return True


def _run_once(sandbox: LocalSandbox, task,
              env_runner: Optional[Callable[[str, int, dict], object]]) -> bool:
    """Run the real verifier once against the CURRENT workspace and return the all-checks-pass verdict.

    When an ``env_runner`` is supplied it is used to execute checks with an explicit env (the caller
    threads env end-to-end); otherwise ``run_verifier`` runs against the sandbox as-is (the env has
    already been arranged by the perturbation, either via ``env_runner`` upstream or via ``os.environ``
    by the caller of this helper).
    """
    if env_runner is None:
        _results, passed = run_verifier(sandbox, task)
        return passed
    # Explicit-env path: run each non-setup check via env_runner, honoring setup-abort + hidden
    # checks + the "checks must be non-empty" rule, mirroring run_verifier's contract closely enough
    # for a pass/fail verdict. Setup uses the same injected env (fixture must see the same world).
    timeout = task.limits.timeout_seconds
    env = _run_once._current_env  # set by _run_with_env just before the call
    for cmd in task.verifier.setup:
        res = env_runner(cmd, timeout, env)
        if getattr(res, "exit_code", 1) != 0:
            return False
    passed = True
    ran_a_check = False
    for cmd in list(task.verifier.checks) + list(task.verifier.hidden_checks):
        ran_a_check = True
        res = env_runner(cmd, timeout, env)
        if getattr(res, "exit_code", 1) != 0:
            passed = False
    if not task.verifier.checks:
        passed = False
    return passed and ran_a_check


_run_once._current_env = {}  # type: ignore[attr-defined]


def _run_with_env(sandbox: LocalSandbox, task, overrides: dict[str, str],
                  env_runner: Optional[Callable[[str, int, dict], object]]) -> bool:
    """Run the verifier once with ``overrides`` applied to the environment the checks see.

    Two delivery mechanisms, picked automatically:
      * ``env_runner`` given: build a MERGED env ({**os.environ, **overrides}) and thread it through
        the injected runner. Merge (never replace) so PATH / PYTHONPATH survive — mirrors the
        command_runner contract note exactly. This path calls ``env_runner`` directly (it does NOT
        go through ``LocalSandbox.run``), so the deterministic-env seed layer never touches it and no
        suppression is needed here.
      * otherwise (portable fallback): set the overrides in ``os.environ`` around the run and restore
        the prior values in a ``finally``. Safe: the diagnostic sandbox is single-threaded and the
        run is synchronous, so no other code observes the mutated environment. ``run_command(env=None)``
        inherits the parent environment, so the child process sees the overrides.

        SUBTLE (deterministic_env masking): ``LocalSandbox.run`` re-layers the deterministic seed env
        (``PYTHONHASHSEED=0``, ``TZ=UTC``, ``LC_ALL=C`` … — the SAME vars this probe perturbs) ON TOP
        of ``os.environ`` with HIGHER precedence whenever ``sandbox.task.verifier.deterministic_env``
        is set. That would silently override every ``os.environ`` perturbation and inflate the
        robustness score to a false 1.0 for an opted-in task. So for the duration of an env-perturbed
        portable run the probe OWNS the env: it temporarily clears the sandbox task's
        ``deterministic_env`` flag (restored in ``finally``) so ``build_env`` returns ``None`` and the
        perturbation actually reaches the check subprocess. This only fires when there ARE overrides
        AND the flag is on; with the flag off (the default everywhere) it is a complete no-op =>
        byte-identical. The seed levers exist to STABILIZE a check in production; the probe's whole
        job is to ask whether the verdict secretly DEPENDS on that stabilization, so it must test with
        its own env, not the frozen seed.
    """
    if env_runner is not None:
        merged = {**os.environ, **overrides}
        _run_once._current_env = merged  # hand the merged env to _run_once
        try:
            return _run_once(sandbox, task, env_runner)
        finally:
            _run_once._current_env = {}

    # Portable fallback: mutate + restore os.environ, and (only when we are actually perturbing the
    # env of a deterministic_env task) suppress the sandbox's seed layer so the perturbation lands.
    _verifier = getattr(getattr(sandbox, "task", None), "verifier", None)
    _suppress_det = bool(overrides) and bool(getattr(_verifier, "deterministic_env", False))
    _saved_det = getattr(_verifier, "deterministic_env", False) if _suppress_det else None
    saved: dict[str, Optional[str]] = {k: os.environ.get(k) for k in overrides}
    try:
        if _suppress_det:
            _verifier.deterministic_env = False  # probe owns the env; seed layer must not mask it
        for k, v in overrides.items():
            os.environ[k] = v
        return _run_once(sandbox, task, None)
    finally:
        for k, old in saved.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old
        if _suppress_det:
            _verifier.deterministic_env = _saved_det  # restore exactly what we found


# --------------------------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------------------------
def metamorphic_report(task, reference_files: dict[str, str],
                       sandbox: Optional[LocalSandbox] = None,
                       env_runner: Optional[Callable[[str, int, dict], object]] = None,
                       ) -> MetamorphicReport:
    """Probe ``task``'s verifier for FRAGILITY under semantics-preserving perturbations. **reward = reality.**

    ``reference_files`` is a known-good, GREEN files map (e.g. the current source of the base repo,
    the same ``reference`` map ``verify-verifier`` builds for mutation scoring). The procedure:

      1. Establish the BASE verdict: materialize the reference, run the real verifier. If the
         reference is NOT green we return early with ``base_green=False`` — metamorphic robustness
         only meaningfully probes a green oracle (there is no green to preserve otherwise).
      2. ENV perturbations — for each entry in :data:`_ENV_PERTURBATIONS`, re-materialize the pristine
         reference and re-run the verifier with those env vars applied to the check subprocess
         (``PYTHONHASHSEED`` ∈ {0, 1}, ``TZ`` ∈ {UTC, US/Pacific}, ``LC_ALL=C``). A sound test's
         verdict is invariant to all of these.
      3. BENIGN SOURCE reformatting — append a trailing comment + blank line to EACH reference source
         file (one perturbation per file), re-materialize the reformatted reference, and re-run. A
         sound test is invariant to a behavior-preserving reformat.

    For every perturbation we record whether the green verdict was PRESERVED. ``robustness_score`` is
    preserved / total; ``fragile`` is True iff any perturbation flipped green -> red, and
    ``fragile_perturbations`` names them.

    ``env_runner(command, timeout, env)`` is an optional injection point for callers that can thread
    an explicit env through their sandbox; when omitted the portable ``os.environ`` fallback is used
    (see module docstring). If ``sandbox`` is ``None`` a throwaway diagnostic :class:`LocalSandbox` is
    built and prepared (and cleaned up afterwards). This function NEVER installs a model-as-judge; the
    only verdict is the real verifier's, observed under each perturbation.
    """
    own_sandbox = sandbox is None
    sandbox = sandbox or _diagnostic_sandbox(task)

    report = MetamorphicReport(task_id=task.task_id)

    # --- 1. Base verdict on the pristine reference. Only a GREEN oracle is worth probing. ---
    if not reference_files or not _materialize_reference(sandbox, task, reference_files):
        report.base_green = False
        report.robustness_score = 1.0
        if own_sandbox:
            sandbox.cleanup()
        return report

    _results, base_passed = run_verifier(sandbox, task)
    report.base_green = bool(base_passed)
    if not report.base_green:
        report.robustness_score = 1.0  # nothing probed; not fragile, just not applicable
        if own_sandbox:
            sandbox.cleanup()
        return report

    # --- 2. ENV perturbations (must not matter to a sound test). ---
    for name, overrides in _ENV_PERTURBATIONS:
        # Re-lay the pristine reference so each perturbation starts from byte-identical green state.
        if not _materialize_reference(sandbox, task, reference_files):
            continue
        passed = _run_with_env(sandbox, task, overrides, env_runner)
        detail = ", ".join(f"{k}={v}" for k, v in overrides.items())
        report.perturbations.append(PerturbationResult(
            name=name, kind="env", detail=detail,
            verdict_preserved=bool(passed), passed=bool(passed),
        ))

    # --- 3. BENIGN SOURCE reformatting (semantics-preserving). One perturbation per source file. ---
    for rel, text in reference_files.items():
        reformatted = dict(reference_files)
        reformatted[rel] = _reformat(text, task.language)
        if not _materialize_reference(sandbox, task, reformatted):
            continue
        # Reformatting changes the source, not the env: run the verifier with no env override.
        passed = _run_with_env(sandbox, task, {}, env_runner)
        report.perturbations.append(PerturbationResult(
            name=f"reformat::{rel}", kind="source",
            detail=f"append trailing comment + blank line to {rel} (no behavior change)",
            verdict_preserved=bool(passed), passed=bool(passed),
        ))

    # --- Aggregate. A perturbation that flipped green -> red is a fragility. ---
    report.total = len(report.perturbations)
    report.preserved = sum(1 for p in report.perturbations if p.verdict_preserved)
    report.fragile_perturbations = [p.name for p in report.perturbations if p.fragile]
    report.robustness_score = (
        report.preserved / report.total if report.total else 1.0
    )

    # Leave the sandbox on the pristine reference, not a perturbed tree, for any downstream reuse.
    _materialize_reference(sandbox, task, reference_files)

    if own_sandbox:
        sandbox.cleanup()
    return report
