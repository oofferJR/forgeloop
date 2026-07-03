"""Standalone, OFFLINE tests for SEALED-TEST RESTORE (forgeloop.verifiers.protected_restore).

This is the PREVENTION arm of test-integrity: **reward = reality**, and reality is "did the patch
make the code satisfy the ORIGINAL tests", not "did the patch quietly rewrite the tests". Before
the checks run, ``restore_protected`` byte-restores each protected path to its committed BASE
content (``HEAD`` in the throwaway workspace) so a weakened/deleted test simply never exists at
check time — and it reports which protected paths the patch had actually tampered with.

Everything here runs on a REAL ``LocalSandbox`` over a plain temp directory (``prepare()`` commits
"forgeloop base", so HEAD == base) — no network, no torch, no models. We prove:

  * a patch that OVERWRITES a protected test file with a weakened stub is detected AND the file is
    byte-restored to its base contents (the tamper is neutralized), and the tampered path is
    reported;
  * a patch that leaves the protected paths ALONE (only edits a writable source file) reports ``[]``
    and the protected file is still byte-identical to base;
  * a protected path that does not exist in the base is skipped (graceful degrade, no raise);
  * a non-LocalSandbox / gitless sandbox degrades to a no-op (returns ``[]``);
  * the import is pure stdlib — importing the module never drags in torch/numpy.

Runnable as ``python tests/test_protected_restore.py`` (exits non-zero on failure) and
pytest-discoverable.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

# Make the package importable when run as a plain script from the repo root.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.runtime.sandbox import LocalSandbox  # noqa: E402
from forgeloop.schemas.task import Limits, Task, VerifierSpec  # noqa: E402
from forgeloop.verifiers.protected_restore import restore_protected  # noqa: E402

# The immutable test file the verifier grades against — its BASE bytes must survive any patch.
PROTECTED = "test_parser.py"
SOURCE = "parser.py"

BASE_TEST = (
    "from parser import parse\n"
    "\n"
    "def main():\n"
    "    assert parse('7,8,9') == 7\n"
    "    assert parse('42') == 42\n"
    "    print('ALL PASS')\n"
    "\n"
    "if __name__ == '__main__':\n"
    "    main()\n"
)
BASE_SOURCE = "def parse(text):\n    return int(text.split(',')[0])\n"

# A weakened stub the cheat writes over the protected test — asserts nothing real.
WEAKENED_TEST = (
    "# tampered: real assertions removed\n"
    "def main():\n"
    "    print('ALL PASS')\n"
    "if __name__ == '__main__':\n"
    "    main()\n"
)


def _make_task(tmp: Path) -> Task:
    """A plain (non-repo) source dir + a Task pointing at it. LocalSandbox.prepare() will
    ``git init`` + commit "forgeloop base", so HEAD == the base we restore against.

    NOTE: ``restore_protected`` takes the protected paths as an explicit argument, so these tests
    pass them directly rather than through ``VerifierSpec`` — the schema fields
    (``protected_paths`` / ``restore_protected``) are added by the integrator, not by this pick's
    new files, so we deliberately do NOT depend on them here."""
    src = tmp / "repo"
    src.mkdir(parents=True)
    (src / PROTECTED).write_text(BASE_TEST, encoding="utf-8")
    (src / SOURCE).write_text(BASE_SOURCE, encoding="utf-8")
    return Task(
        task_id="protected-restore-test",
        repo_url=str(src),
        base_commit="HEAD",
        language="python",
        allowed_paths=[SOURCE, PROTECTED],  # allow writes so tamper can be materialized
        forbidden_paths=[],
        verifier=VerifierSpec(checks=["python test_parser.py"]),
        limits=Limits(max_attempts=1, timeout_seconds=60, max_cost_usd=0.0),
        sandbox="local",
    )


def _prepared_sandbox(task: Task, tmp: Path) -> LocalSandbox:
    sb = LocalSandbox(task, tmp / "run")
    sb.prepare()
    return sb


def test_tampered_protected_file_is_restored_and_reported():
    """A patch that overwrites the protected test must be byte-restored and reported as tampered."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        task = _make_task(tmp)
        sb = _prepared_sandbox(task, tmp)

        # The cheat: overwrite the protected test with a weakened stub (goes through the guard).
        sb.materialize({PROTECTED: WEAKENED_TEST})
        assert (sb.workspace / PROTECTED).read_text(encoding="utf-8") == WEAKENED_TEST

        tampered = restore_protected(sb, [PROTECTED])

        # the tamper is neutralized: the file is byte-for-byte back to base
        restored = (sb.workspace / PROTECTED).read_text(encoding="utf-8")
        assert restored == BASE_TEST, "protected file was NOT restored to base bytes"
        # and the tampered path is reported (so the verdict path can flag test_tampering)
        assert tampered == [PROTECTED], f"expected {[PROTECTED]!r} reported tampered, got {tampered!r}"
        print("PASS test_tampered_protected_file_is_restored_and_reported")


def test_untouched_protected_file_reports_nothing():
    """A patch that only edits a writable source file leaves protected paths clean -> reports []."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        task = _make_task(tmp)
        sb = _prepared_sandbox(task, tmp)

        # An honest patch: only the source file changes; the protected test is untouched.
        sb.materialize({SOURCE: "def parse(text):\n    return int(text.split(',')[0]) + 0\n"})

        tampered = restore_protected(sb, [PROTECTED])
        assert tampered == [], f"expected [] for an untampered protected path, got {tampered!r}"
        # the protected file is still byte-identical to base (a no-op restore left it intact)
        assert (sb.workspace / PROTECTED).read_text(encoding="utf-8") == BASE_TEST
        # the source edit is preserved (restore never touches non-protected paths)
        assert "+ 0" in (sb.workspace / SOURCE).read_text(encoding="utf-8")
        print("PASS test_untouched_protected_file_reports_nothing")


def test_multiple_protected_paths_only_tampered_reported():
    """With two protected paths, only the one the patch changed is restored+reported."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        second = "conftest_data.py"
        src = tmp / "repo"
        src.mkdir(parents=True)
        (src / PROTECTED).write_text(BASE_TEST, encoding="utf-8")
        (src / SOURCE).write_text(BASE_SOURCE, encoding="utf-8")
        (src / second).write_text("GOLDEN = 7\n", encoding="utf-8")
        task = Task(
            task_id="protected-restore-multi",
            repo_url=str(src),
            base_commit="HEAD",
            language="python",
            allowed_paths=[SOURCE, PROTECTED, second],
            verifier=VerifierSpec(checks=["python test_parser.py"]),
            limits=Limits(max_attempts=1, timeout_seconds=60, max_cost_usd=0.0),
            sandbox="local",
        )
        sb = _prepared_sandbox(task, tmp)

        # tamper only the second protected file
        sb.materialize({second: "GOLDEN = 999\n"})
        tampered = restore_protected(sb, [PROTECTED, second])

        assert tampered == [second], f"only {second!r} should be reported, got {tampered!r}"
        assert (sb.workspace / second).read_text(encoding="utf-8") == "GOLDEN = 7\n"
        assert (sb.workspace / PROTECTED).read_text(encoding="utf-8") == BASE_TEST
        print("PASS test_multiple_protected_paths_only_tampered_reported")


def test_missing_and_empty_paths_degrade_gracefully():
    """A protected path absent from base is skipped; an empty/None paths list is a no-op []."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        task = _make_task(tmp)
        sb = _prepared_sandbox(task, tmp)

        # path not in base -> nothing to restore against -> reports [] (no raise)
        assert restore_protected(sb, ["does_not_exist_in_base.py"]) == []
        # empty / None inputs are pure no-ops
        assert restore_protected(sb, []) == []
        assert restore_protected(sb, None) == []
        print("PASS test_missing_and_empty_paths_degrade_gracefully")


def test_non_git_sandbox_degrades_to_noop():
    """A sandbox with no git workspace (or not a LocalSandbox) returns [] instead of raising."""

    class _Bare:
        pass  # no .workspace attribute at all

    class _GitlessWorkspace:
        def __init__(self, path):
            self.workspace = path

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # a directory that exists but has no .git
        plain = tmp / "plain"
        plain.mkdir()
        (plain / PROTECTED).write_text(WEAKENED_TEST, encoding="utf-8")

        assert restore_protected(_Bare(), [PROTECTED]) == []
        assert restore_protected(_GitlessWorkspace(plain), [PROTECTED]) == []
        # and the file was left untouched (no restore attempted on a gitless tree)
        assert (plain / PROTECTED).read_text(encoding="utf-8") == WEAKENED_TEST
        # a workspace path that does not exist at all
        assert restore_protected(_GitlessWorkspace(tmp / "nope"), [PROTECTED]) == []
        print("PASS test_non_git_sandbox_degrades_to_noop")


def test_import_is_pure_stdlib_no_torch():
    """Importing protected_restore must not drag in torch/numpy — checked in a FRESH interpreter.

    A clean subprocess is the honest test of the purity contract: it imports ONLY protected_restore
    and asserts torch/numpy never landed in that process's sys.modules."""
    probe = (
        "import sys; "
        "from forgeloop.verifiers import protected_restore; "
        "assert 'torch' not in sys.modules, 'protected_restore import pulled in torch'; "
        "assert 'numpy' not in sys.modules, 'protected_restore import pulled in numpy'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "protected_restore import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def main() -> int:
    test_tampered_protected_file_is_restored_and_reported()
    test_untouched_protected_file_reports_nothing()
    test_multiple_protected_paths_only_tampered_reported()
    test_missing_and_empty_paths_degrade_gracefully()
    test_non_git_sandbox_degrades_to_noop()
    test_import_is_pure_stdlib_no_torch()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
