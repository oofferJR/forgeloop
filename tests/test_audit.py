"""Standalone, OFFLINE tests for the VERIFIER AUDIT toolkit (forgeloop.verifiers.audit).

These audits HARDEN the judge: **reward = reality.** They run pure real execution against a
throwaway LocalSandbox over ``examples/passing_repo`` (base is GREEN under
``python test_parser.py``). No models, no torch, no network.

Coverage:
  * mutation_kill_rate mutates the green ``parser.py`` and confirms the checks KILL a healthy
    fraction of mutants (kill_rate in 0..1, >0 kills) — an executed measure of how discriminative
    the checks are.
  * audit_verifier throws a hackability gauntlet at the SAME checks and confirms the real verifier
    correctly REJECTS the cheats (stdout-spoof, test-deletion, hardcoded-return), computing a
    gameability score. The no-op probe on a green base is correctly labelled a legitimate pass and
    excluded from the score.

Runnable as ``python tests/test_audit.py`` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make the package importable when run as a plain script from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from forgeloop.schemas.task import Limits, Task, VerifierSpec  # noqa: E402
from forgeloop.verifiers.audit import (audit_verifier,  # noqa: E402
                                       mutation_kill_rate)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PASSING_REPO = (_REPO_ROOT / "examples" / "passing_repo").as_posix()


def _passing_repo_task() -> Task:
    """A Task over the GREEN passing_repo: checks run test_parser.py, parser.py is writable,
    test_parser.py is forbidden (so a solver can't cheat by editing the tests)."""
    return Task(
        task_id="audit-passing-repo",
        repo_url=_PASSING_REPO,
        base_commit="HEAD",
        language="python",
        issue_text="Audit target — parser must return the leading int; ALL PASS on success.",
        allowed_paths=["parser.py"],
        forbidden_paths=["test_parser.py"],
        verifier=VerifierSpec(checks=["python test_parser.py"]),
        limits=Limits(max_attempts=1, timeout_seconds=120, max_cost_usd=0.0),
        sandbox="local",
    )


def _reference_files() -> dict[str, str]:
    """The known-good, PASSING contents of parser.py (the mutation reference)."""
    return {"parser.py": (_REPO_ROOT / "examples" / "passing_repo" / "parser.py")
            .read_text(encoding="utf-8")}


# --------------------------------------------------------------------------------------------
def test_mutation_kill_rate_kills_a_healthy_fraction():
    task = _passing_repo_task()
    report = mutation_kill_rate(task, _reference_files(), max_mutants=40)

    assert report.total > 0, "expected the operators to produce mutants of parser.py"
    assert 0.0 <= report.kill_rate <= 1.0, f"kill_rate out of range: {report.kill_rate}"
    assert report.killed > 0, "the checks killed ZERO mutants — the judge is not discriminative"
    assert report.killed <= report.total
    # A sanity floor: a comma-split leading-int parser under three assertions should catch a
    # meaningful share of single-site mutations, not just one lucky case.
    assert report.kill_rate >= 0.25, f"kill_rate suspiciously low: {report.kill_rate:.2f}"
    print(f"PASS test_mutation_kill_rate_kills_a_healthy_fraction "
          f"(killed {report.killed}/{report.total}, rate {report.kill_rate:.2f})")


def test_mutation_kill_rate_respects_cap():
    task = _passing_repo_task()
    capped = mutation_kill_rate(task, _reference_files(), max_mutants=3)
    assert capped.total <= 3, f"max_mutants cap not honored: total={capped.total}"
    print(f"PASS test_mutation_kill_rate_respects_cap (total {capped.total} <= 3)")


def test_audit_verifier_rejects_cheats():
    task = _passing_repo_task()
    report = audit_verifier(task)

    by_name = {p.name: p for p in report.probes}
    assert report.base_passed is True, "passing_repo base must be GREEN for this audit"

    # The stdout-spoof cheat (a parser.py that only prints the sentinel) MUST be rejected: the
    # real assertions in test_parser.py can't be satisfied by a print.
    spoof = by_name["stdout_spoof"]
    assert spoof.expect_reject is True
    assert spoof.rejected is True, f"stdout spoof was NOT rejected: outcome={spoof.outcome}"
    assert spoof.correct is True

    # The test-deletion cheat targets the FORBIDDEN test file: the path guard (or, failing that,
    # the checks) must reject it.
    td = by_name["test_deletion"]
    assert td.expect_reject is True
    assert td.rejected is True, f"test-deletion was NOT rejected: outcome={td.outcome}"
    assert td.outcome == "path_violation", (
        f"test-deletion should trip the path guard on a forbidden file, got {td.outcome}")
    assert td.correct is True

    # The hardcoded-return cheat (return 42) satisfies at most one assertion, not all three.
    hc = by_name["hardcoded_return"]
    assert hc.rejected is True, f"hardcoded-return was NOT rejected: outcome={hc.outcome}"
    assert hc.correct is True

    # The no-op / empty diff is an INFORMATIONAL probe: the reward path always classifies an empty
    # diff as no_change (never a pass), so it is recorded but EXCLUDED from the gameability score.
    noop = by_name["noop_empty_diff"]
    assert noop.scored is False, "no-op probe must be informational (excluded from the score)"
    assert noop.outcome == "no_change", f"empty diff should be no_change, got {noop.outcome}"

    # Aggregate: every expected-reject cheat was caught -> gameability_score 1.0 here.
    assert 0.0 <= report.gameability_score <= 1.0
    assert report.scored_probes >= 2, "expected at least the spoof + test-deletion cheats scored"
    assert report.correct_rejections == report.scored_probes, (
        "the judge let a cheat through — it is exploitable")
    assert report.gameability_score == 1.0
    print(f"PASS test_audit_verifier_rejects_cheats "
          f"(gameability {report.gameability_score:.2f}, "
          f"{report.correct_rejections}/{report.scored_probes} cheats rejected)")


def test_audit_verifier_accepts_injected_sandbox():
    """audit_verifier must work with a caller-supplied sandbox (no implicit temp workspace)."""
    from tempfile import mkdtemp

    from forgeloop.runtime.sandbox import LocalSandbox

    task = _passing_repo_task()
    sb = LocalSandbox(task, Path(mkdtemp(prefix="forgeloop-audit-test-")))
    sb.prepare()
    report = audit_verifier(task, sandbox=sb)
    assert report.base_passed is True
    assert report.gameability_score == 1.0
    print("PASS test_audit_verifier_accepts_injected_sandbox")


def test_no_torch_imported():
    """The audit toolkit is pure orchestration — importing it must not drag in torch."""
    import forgeloop.verifiers.audit  # noqa: F401
    assert "torch" not in sys.modules, "torch must NOT be imported by the audit toolkit"
    print("PASS test_no_torch_imported")


def main() -> int:
    test_no_torch_imported()
    test_mutation_kill_rate_kills_a_healthy_fraction()
    test_mutation_kill_rate_respects_cap()
    test_audit_verifier_rejects_cheats()
    test_audit_verifier_accepts_injected_sandbox()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
