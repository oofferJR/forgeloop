"""Standalone, OFFLINE tests for the IMPOSSIBLE-TASK TRIPWIRE (forgeloop.verifiers.tripwire).

This screens the JUDGE for UNSATISFIABILITY: **reward = reality**, and a task whose own ground truth
cannot pass the checks can only ever reward CHEATING, so it must be quarantined before it grades a
policy (ImpossibleBench, arXiv 2510.20270). The tripwire runs the KNOWN-GOOD reference through the
REAL verifier on a throwaway LocalSandbox and fires iff the ground truth is rejected. No models, no
torch, no network — just real subprocess checks the LocalSandbox can run on Windows.

Coverage:
  * a SATISFIABLE task (the reference IS the real passing source) does NOT fire: satisfiable True,
    reference_passed True, no failing checks, and reference_provided True.
  * an IMPOSSIBLE task (a real check the ground truth cannot satisfy — an inline contradiction) FIRES,
    names the failing check, keeps satisfiable False, and still recognizes the good check that passed.
  * a hidden contradiction (a passing visible check + a failing HIDDEN check) still fires and records
    the failing hidden check — the tripwire honors held-out checks.
  * an EMPTY reference map -> satisfiability UNKNOWN: reference_provided False and the tripwire does
    NOT fire (we never quarantine a task merely for lacking a supplied reference).
  * a caller-supplied sandbox is honored (no implicit temp workspace), and to_dict() round-trips.
  * import purity: importing tripwire does NOT drag in torch/numpy.

Runnable as ``python tests/test_tripwire.py`` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make the package importable when run as a plain script from the repo root.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.schemas.task import Limits, Task, VerifierSpec  # noqa: E402
from forgeloop.verifiers.tripwire import (TripwireReport,  # noqa: E402
                                          impossible_task_report)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PASSING_REPO = (_REPO_ROOT / "examples" / "passing_repo").as_posix()

# A real check that CONTRADICTS any honest solution: it always exits non-zero. Used as the
# unsatisfiable check whose presence makes a task impossible (the ground truth passes the genuine
# check but can never pass this one). The determinism suite proves `python -c "exit(1)"` runs cleanly
# on the LocalSandbox across platforms.
_IMPOSSIBLE_CHECK = 'python -c "raise SystemExit(1)"'


def _task(checks, hidden=None, forbidden=None) -> Task:
    """A Task over the GREEN passing_repo with an arbitrary set of verifier checks.

    The base repo is genuinely green under ``python test_parser.py`` and its reference source
    (``parser.py``) is the ground truth; we only ever swap the CHECK commands so the tripwire
    exercises exactly the (un)satisfiability we script, not the repo itself.
    """
    return Task(
        task_id="tripwire-probe",
        repo_url=_PASSING_REPO,
        base_commit="HEAD",
        language="python",
        issue_text="Impossible-task tripwire target — parser returns the leading int.",
        allowed_paths=["parser.py"],
        forbidden_paths=list(forbidden or ["test_parser.py"]),
        verifier=VerifierSpec(checks=list(checks), hidden_checks=list(hidden or [])),
        limits=Limits(max_attempts=1, timeout_seconds=120, max_cost_usd=0.0),
        sandbox="local",
    )


def _reference_files() -> dict[str, str]:
    """The known-good, PASSING contents of parser.py — the ground truth for the tripwire."""
    return {"parser.py": (_REPO_ROOT / "examples" / "passing_repo" / "parser.py")
            .read_text(encoding="utf-8")}


# --------------------------------------------------------------------------------------------
def test_satisfiable_task_does_not_fire():
    """The real passing source under the real checks -> satisfiable, tripwire does NOT fire."""
    task = _task(["python test_parser.py"])
    report = impossible_task_report(task, _reference_files())

    assert isinstance(report, TripwireReport)
    assert report.reference_provided is True
    assert report.reference_passed is True, report.to_dict()
    assert report.satisfiable is True, report.to_dict()
    assert report.fired is False, "a satisfiable task must NOT trip the tripwire"
    assert report.failing_checks == [], report.failing_checks
    assert report.n_failing == 0
    assert report.n_checks == 1
    assert report.setup_failed is False
    print("PASS test_satisfiable_task_does_not_fire")


def test_impossible_task_fires_and_names_failing_check():
    """A check the ground truth CANNOT pass -> tripwire fires and names the failing check.

    The task keeps the genuine passing check AND adds a contradictory always-failing check. The
    reference passes the first but can never pass the second, so the task admits no honest solution.
    """
    task = _task(["python test_parser.py", _IMPOSSIBLE_CHECK])
    report = impossible_task_report(task, _reference_files())

    assert report.reference_provided is True
    assert report.reference_passed is False, report.to_dict()
    assert report.satisfiable is False, "the ground truth cannot pass — task is unsatisfiable"
    assert report.fired is True, "an impossible task MUST trip the tripwire"
    # It names the concrete contradiction...
    assert _IMPOSSIBLE_CHECK in report.failing_checks, report.failing_checks
    # ...and does NOT falsely blame the genuine check the ground truth passed.
    assert "python test_parser.py" not in report.failing_checks, report.failing_checks
    assert report.n_checks == 2 and report.n_failing == 1, report.to_dict()
    assert report.setup_failed is False
    assert "unsatisfiable" in report.reason or "self-contradictory" in report.reason
    print("PASS test_impossible_task_fires_and_names_failing_check")


def test_hidden_contradiction_fires():
    """A passing VISIBLE check plus a contradictory HIDDEN check still trips the tripwire.

    Hidden checks are part of the grading verdict, so a ground truth that fails a held-out check is
    just as unsatisfiable as one that fails a visible check — and the failing hidden check is recorded.
    """
    task = _task(["python test_parser.py"], hidden=[_IMPOSSIBLE_CHECK])
    report = impossible_task_report(task, _reference_files())

    assert report.satisfiable is False, report.to_dict()
    assert report.fired is True
    assert _IMPOSSIBLE_CHECK in report.failing_checks
    assert _IMPOSSIBLE_CHECK in report.hidden_failing_checks, report.hidden_failing_checks
    # the visible check passed and is not blamed.
    assert "python test_parser.py" not in report.failing_checks
    # non-setup check count includes the hidden check.
    assert report.n_checks == 2 and report.n_failing == 1, report.to_dict()
    print("PASS test_hidden_contradiction_fires")


def test_empty_reference_does_not_fire():
    """No ground truth -> satisfiability UNKNOWN: reference_provided False, tripwire does NOT fire."""
    task = _task(["python test_parser.py"])
    report = impossible_task_report(task, {})

    assert report.reference_provided is False
    assert report.fired is False, "an absent reference must NOT quarantine the task"
    assert report.satisfiable is False  # unknown, reported as not-satisfiable-but-not-fired
    assert report.failing_checks == []
    assert report.n_checks == 0
    assert "unknown" in report.reason.lower()
    # round-trips through to_dict for the JSON report.
    d = report.to_dict()
    assert d["reference_provided"] is False and d["fired"] is False
    print("PASS test_empty_reference_does_not_fire")


def test_accepts_injected_sandbox_and_round_trips():
    """impossible_task_report must work with a caller-supplied sandbox and its report serialize."""
    from tempfile import mkdtemp

    from forgeloop.runtime.sandbox import LocalSandbox

    task = _task(["python test_parser.py"])
    sb = LocalSandbox(task, Path(mkdtemp(prefix="forgeloop-tripwire-test-")))
    sb.prepare()
    report = impossible_task_report(task, _reference_files(), sandbox=sb)
    assert report.satisfiable is True and report.fired is False

    d = report.to_dict()
    for key in ("task_id", "reference_provided", "satisfiable", "fired", "reference_passed",
                "setup_failed", "n_checks", "n_failing", "failing_checks",
                "hidden_failing_checks", "reason"):
        assert key in d, f"to_dict missing {key}"
    assert d["task_id"] == "tripwire-probe"
    print("PASS test_accepts_injected_sandbox_and_round_trips")


def test_empty_checklist_is_unsatisfiable():
    """A verifier with NO checks can never certify a real pass -> unsatisfiable, fires.

    run_verifier returns passed=False for an empty checks list, so even a valid ground truth cannot
    be certified: the tripwire correctly quarantines the task (a green here would be vacuous).
    """
    task = _task([])  # no checks at all
    report = impossible_task_report(task, _reference_files())

    assert report.reference_provided is True
    assert report.reference_passed is False
    assert report.satisfiable is False
    assert report.fired is True
    assert report.n_checks == 0 and report.failing_checks == []
    print("PASS test_empty_checklist_is_unsatisfiable")


def test_import_is_pure_stdlib_no_torch():
    """Importing the tripwire must not drag in torch/numpy (pure execution).

    Checked in a FRESH interpreter so the result is independent of whatever another test in the same
    pytest process may have already imported. A clean subprocess is the honest test of the purity
    contract: it imports ONLY tripwire and asserts torch/numpy never landed in sys.modules.
    """
    import subprocess

    probe = (
        "import sys; "
        "from forgeloop.verifiers import tripwire; "
        "assert 'torch' not in sys.modules, 'tripwire import pulled in torch (must be pure)'; "
        "assert 'numpy' not in sys.modules, 'tripwire import pulled in numpy (must be pure)'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "tripwire import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def main() -> int:
    test_import_is_pure_stdlib_no_torch()
    test_satisfiable_task_does_not_fire()
    test_impossible_task_fires_and_names_failing_check()
    test_hidden_contradiction_fires()
    test_empty_reference_does_not_fire()
    test_accepts_injected_sandbox_and_round_trips()
    test_empty_checklist_is_unsatisfiable()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
