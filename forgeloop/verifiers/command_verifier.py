"""The verifier — the judge. Runs setup + checks, returns CheckResults + overall verdict,
and classifies *why* a failing attempt failed (this label feeds curriculum + dataset routing)."""
from __future__ import annotations

from forgeloop.runtime.command_runner import CmdResult
from forgeloop.runtime.sandbox import Sandbox
from forgeloop.schemas.task import Task
from forgeloop.schemas.trajectory import CheckResult


def _to_check(res: CmdResult, is_setup: bool = False) -> CheckResult:
    return CheckResult(
        command=res.command,
        exit_code=res.exit_code,
        stdout=res.stdout,
        stderr=res.stderr,
        duration_s=res.duration_s,
        is_setup=is_setup,
        timed_out=res.timed_out,
    )


def run_verifier(sandbox: Sandbox, task: Task) -> tuple[list[CheckResult], bool]:
    """Run setup then checks. A setup failure aborts early (can't trust later checks).
    Returns (all check results, overall_passed)."""
    results: list[CheckResult] = []
    timeout = task.limits.timeout_seconds

    for cmd in task.verifier.setup:
        cr = _to_check(sandbox.run(cmd, timeout), is_setup=True)
        results.append(cr)
        if not cr.passed:
            return results, False

    all_passed = True
    for cmd in task.verifier.checks:
        cr = _to_check(sandbox.run(cmd, timeout))
        results.append(cr)
        if not cr.passed:
            all_passed = False

    # HELD-OUT checks: executed by the real toolchain but never shown to the coder. A hidden
    # failure sinks the verdict even when every visible check is green (visible-test-overfit guard).
    for cmd in task.verifier.hidden_checks:
        cr = _to_check(sandbox.run(cmd, timeout))
        cr.is_hidden = True
        results.append(cr)
        if not cr.passed:
            all_passed = False

    # checks list must be non-empty to count as a real pass
    if not task.verifier.checks:
        all_passed = False
    return results, all_passed


# Ordered (signal substring -> failure_type). First match wins. Lowercased haystack.
# Language-specific compile/borrow/panic signatures come first so they win over the
# generic test/build catches near the bottom.
_SIGNATURES: list[tuple[str, str]] = [
    ("timed out", "timeout"),
    ("error[e0", "rust_compile_error"),
    ("cannot borrow", "rust_borrow_checker"),
    ("does not live long enough", "rust_lifetime"),
    # assertion checks come BEFORE "panicked at": a failed assert_eq! panics, but it is a
    # test failure, not a bug-panic. A panic with no assertion text is a real runtime_panic.
    ("assertion `left", "test_failure"),     # rust assert_eq!
    ("assertion failed", "test_failure"),
    ("assertionerror", "test_failure"),      # python assert
    ("test result: failed", "test_failure"),  # cargo summary line
    ("panicked at", "runtime_panic"),
    ("syntaxerror", "syntax_error"),
    ("indentationerror", "syntax_error"),
    ("modulenotfounderror", "import_error"),
    ("importerror", "import_error"),
    ("nameerror", "name_error"),
    ("typeerror", "type_error"),
    ("valueerror", "value_error"),
    ("mypy", "type_check_error"),
    ("clippy", "lint_error"),
    (" failed", "test_failure"),             # pytest "1 failed", generic runners
    ("fail ", "test_failure"),               # bare "FAIL <name>" harness convention
    ("error:", "build_error"),               # generic compile/build error, last resort
]


def classify_failure(results: list[CheckResult], language: str) -> tuple[str, str]:
    """Return (failure_type, short_summary) from the first failing check's output."""
    failing = [c for c in results if not c.passed]
    if not failing:
        return "none", ""
    first = failing[0]
    if first.timed_out:
        return "timeout", f"`{first.command}` timed out"
    hay = (first.stderr + "\n" + first.stdout).lower()
    for needle, label in _SIGNATURES:
        if needle in hay:
            return label, _summary(first)
    return "unknown", _summary(first)


def _summary(c: CheckResult) -> str:
    tail = (c.stderr or c.stdout or "").strip().splitlines()
    snippet = " ".join(tail[-3:]) if tail else f"exit {c.exit_code}"
    return f"`{c.command}` -> {snippet[:300]}"
