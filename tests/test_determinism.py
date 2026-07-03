"""Standalone, OFFLINE tests for the FLAKY-CHECK DETECTOR (forgeloop.verifiers.determinism).

This screens the JUDGE for flakiness: **reward = reality**, so a check whose pass/fail verdict is
not a deterministic function of the code under test silently corrupts every reward computed from it.
The detector re-executes the REAL checks on a throwaway LocalSandbox and flags any check whose
verdict is not CONSTANT across runs (including an order-permuted pass). No models, no torch, no
network — just real subprocess checks the LocalSandbox can run on Windows.

Coverage:
  * a deterministic check (``python -c "exit(0)"``) is STABLE across N runs: stability_score == 1.0,
    no flaky checks, and the shuffled pass agrees.
  * a genuinely nondeterministic check (its exit code is driven by a monotonically-changing counter
    file that lives OUTSIDE the sandbox reset) is flagged FLAKY: it lands in flaky_checks,
    stability_score < 1.0, and its recorded verdicts are not all identical.
  * a stable + a flaky check together -> stability_score is the fraction that were constant (0.5),
    only the flaky one is reported, and the report round-trips through to_dict().
  * empty / setup-only handling: a task with NO checks is trivially stable (score 1.0), and setup
    commands are never counted as checks.
  * shuffle exposes order sensitivity but never fabricates flakiness on independent checks.
  * import purity: importing determinism does NOT drag in torch.

Runnable as ``python tests/test_determinism.py`` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

# Make the package importable when run as a plain script from the repo root.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.schemas.task import Limits, Task, VerifierSpec  # noqa: E402
from forgeloop.verifiers.determinism import (CheckStability,  # noqa: E402
                                             DeterminismReport, determinism_report)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PASSING_REPO = (_REPO_ROOT / "examples" / "passing_repo").as_posix()


def _task_with_checks(checks, setup=None, forbidden=None) -> Task:
    """A Task over the GREEN passing_repo with an arbitrary set of verifier checks.

    The base repo is genuinely green under ``python test_parser.py``; we only ever swap the CHECK
    commands so the detector exercises exactly the (non)determinism we script, not the repo itself.
    """
    return Task(
        task_id="determinism-probe",
        repo_url=_PASSING_REPO,
        base_commit="HEAD",
        language="python",
        issue_text="Determinism probe target.",
        allowed_paths=["parser.py"],
        forbidden_paths=list(forbidden or ["test_parser.py"]),
        verifier=VerifierSpec(setup=list(setup or []), checks=list(checks)),
        limits=Limits(max_attempts=1, timeout_seconds=120, max_cost_usd=0.0),
        sandbox="local",
    )


def _counter_check(counter_path: Path, modulus: int = 2) -> str:
    """A python -c check whose EXIT CODE flips deterministically-across-runs but nondeterministically
    w.r.t. the code under test: it increments a persistent counter file (living OUTSIDE the sandbox
    workspace, so ``sandbox.reset()`` cannot restore it) and exits 0 when the running count is even,
    1 when odd. Re-executed N>=2 times it is GUARANTEED to flip its verdict — a genuine flaky oracle,
    with no reliance on chance/timing so the test never flakes itself.
    """
    p = counter_path.as_posix()
    body = (
        "import io,os;"
        f"fp=r'{p}';"
        "n=int(open(fp).read().strip()) if os.path.exists(fp) else 0;"
        "n+=1;"
        "open(fp,'w').write(str(n));"
        f"raise SystemExit(0 if n%{modulus}==0 else 1)"
    )
    # Escape embedded double quotes are avoided by using single quotes inside; wrap the whole -c arg
    # in double quotes so cmd.exe / sh both pass it as one argument.
    return f'python -c "{body}"'


# --------------------------------------------------------------------------------------------
def test_deterministic_check_is_stable():
    """python -c "exit(0)" is a constant PASS across every run -> perfectly stable."""
    task = _task_with_checks(['python -c "exit(0)"'])
    report = determinism_report(task, runs=5, shuffle=True)

    assert isinstance(report, DeterminismReport)
    assert report.n_runs == 5
    assert report.stability_score == 1.0, report.to_dict()
    assert report.flaky_checks == [], report.flaky_checks
    assert len(report.per_check) == 1
    cs = report.per_check[0]
    assert cs.stable is True and cs.flaky is False
    assert cs.passes == cs.runs_observed and cs.fails == 0
    assert all(v is True for v in cs.verdicts)
    print("PASS test_deterministic_check_is_stable")


def test_nondeterministic_check_is_flagged_flaky():
    """A check whose verdict flips across re-executions is flagged flaky (stability < 1.0)."""
    with tempfile.TemporaryDirectory(prefix="forgeloop-flaky-") as td:
        counter = Path(td) / "counter.txt"
        check = _counter_check(counter)
        task = _task_with_checks([check])
        report = determinism_report(task, runs=6, shuffle=True)

        assert check in report.flaky_checks, (
            f"flaky check was NOT detected; report={report.to_dict()}")
        assert report.stability_score < 1.0, report.stability_score
        assert report.stability_score == 0.0, report.stability_score  # the only check is flaky
        cs = report.per_check[0]
        assert cs.flaky is True and cs.stable is False
        # It genuinely flipped: both a pass and a fail were observed.
        assert cs.passes > 0 and cs.fails > 0, cs.to_dict()
        assert not all(v == cs.verdicts[0] for v in cs.verdicts), cs.verdicts
    print("PASS test_nondeterministic_check_is_flagged_flaky")


def test_mixed_stable_and_flaky_scored_as_fraction():
    """One stable + one flaky check -> only the flaky one is reported; score == fraction stable."""
    with tempfile.TemporaryDirectory(prefix="forgeloop-mixed-") as td:
        counter = Path(td) / "counter.txt"
        stable_check = 'python -c "exit(0)"'
        flaky_check = _counter_check(counter)
        task = _task_with_checks([stable_check, flaky_check])
        report = determinism_report(task, runs=4, shuffle=True)

        assert len(report.per_check) == 2, [c.command for c in report.per_check]
        by_cmd = {c.command: c for c in report.per_check}
        assert by_cmd[stable_check].stable is True
        assert by_cmd[flaky_check].flaky is True
        assert report.flaky_checks == [flaky_check], report.flaky_checks
        # exactly half the checks were constant.
        assert report.stability_score == 0.5, report.stability_score

        # to_dict round-trips the aggregate + per-check detail.
        d = report.to_dict()
        assert d["stability_score"] == 0.5
        assert d["flaky_checks"] == [flaky_check]
        assert d["shuffled"] is True
        assert {c["command"] for c in d["per_check"]} == {stable_check, flaky_check}
    print("PASS test_mixed_stable_and_flaky_scored_as_fraction")


def test_empty_and_setup_only_tasks_are_trivially_stable():
    """No checks -> vacuously stable (score 1.0, no per-check rows); setup is never a check."""
    # No checks at all.
    empty = _task_with_checks([])
    r_empty = determinism_report(empty, runs=3, shuffle=True)
    assert r_empty.stability_score == 1.0
    assert r_empty.per_check == [] and r_empty.flaky_checks == []
    assert r_empty.shuffled is False  # nothing to permute

    # A setup command must NOT be counted as a check: the only reported row is the real check.
    task = _task_with_checks(['python -c "exit(0)"'], setup=['python -c "exit(0)"'])
    r = determinism_report(task, runs=3, shuffle=True)
    assert len(r.per_check) == 1, [c.command for c in r.per_check]
    assert r.stability_score == 1.0
    print("PASS test_empty_and_setup_only_tasks_are_trivially_stable")


def test_shuffle_flag_recorded_and_single_check_not_permuted():
    """shuffled is only set when there are >=2 checks to permute; runs<1 is floored to 1."""
    single = _task_with_checks(['python -c "exit(0)"'])
    r_single = determinism_report(single, runs=2, shuffle=True)
    assert r_single.shuffled is False, "a single check has no order to permute"

    two = _task_with_checks(['python -c "exit(0)"', 'python -c "exit(0)"'])
    # NOTE: two identical commands collapse to one key (AND-reduced), but the SHUFFLE pass still
    # runs because task.verifier.checks has length 2.
    r_two = determinism_report(two, runs=2, shuffle=True)
    assert r_two.shuffled is True

    # shuffle disabled -> never permutes even with >=2 checks.
    r_noshuf = determinism_report(two, runs=2, shuffle=False)
    assert r_noshuf.shuffled is False

    # runs floored to >=1.
    r_floor = determinism_report(single, runs=0, shuffle=False)
    assert r_floor.n_runs == 1
    assert r_floor.stability_score == 1.0
    print("PASS test_shuffle_flag_recorded_and_single_check_not_permuted")


def test_two_independent_stable_checks_not_falsely_flaky():
    """Two genuinely-deterministic checks (different verdicts) stay stable under shuffling.

    A PASS check and a FAIL check are each individually constant; permuting their order must not
    make either one flip. This guards against the shuffle pass fabricating order-dependence.
    """
    task = _task_with_checks(['python -c "exit(0)"', 'python -c "exit(1)"'])
    report = determinism_report(task, runs=4, shuffle=True)

    assert report.shuffled is True
    assert report.flaky_checks == [], report.to_dict()
    assert report.stability_score == 1.0
    for cs in report.per_check:
        assert cs.stable is True
        assert cs.order_dependent is False
    print("PASS test_two_independent_stable_checks_not_falsely_flaky")


def test_accepts_injected_sandbox():
    """determinism_report must work with a caller-supplied sandbox (no implicit temp workspace)."""
    from forgeloop.runtime.sandbox import LocalSandbox

    task = _task_with_checks(['python -c "exit(0)"'])
    sb = LocalSandbox(task, Path(tempfile.mkdtemp(prefix="forgeloop-det-test-")))
    sb.prepare()
    report = determinism_report(task, sandbox=sb, runs=3, shuffle=True)
    assert report.stability_score == 1.0
    assert isinstance(report.per_check[0], CheckStability)
    print("PASS test_accepts_injected_sandbox")


def test_import_is_pure_stdlib_no_torch():
    """Importing the determinism detector must not drag in torch/numpy (pure execution).

    Checked in a FRESH interpreter so the result is independent of whatever another test in the same
    pytest process may have already imported. A clean subprocess is the honest test of the purity
    contract: it imports ONLY determinism and asserts torch/numpy never landed in sys.modules.
    """
    import subprocess

    probe = (
        "import sys; "
        "from forgeloop.verifiers import determinism; "
        "assert 'torch' not in sys.modules, 'determinism import pulled in torch (must be pure)'; "
        "assert 'numpy' not in sys.modules, 'determinism import pulled in numpy (must be pure)'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "determinism import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def main() -> int:
    test_import_is_pure_stdlib_no_torch()
    test_deterministic_check_is_stable()
    test_nondeterministic_check_is_flagged_flaky()
    test_mixed_stable_and_flaky_scored_as_fraction()
    test_empty_and_setup_only_tasks_are_trivially_stable()
    test_shuffle_flag_recorded_and_single_check_not_permuted()
    test_two_independent_stable_checks_not_falsely_flaky()
    test_accepts_injected_sandbox()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
