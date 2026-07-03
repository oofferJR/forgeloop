"""OFFLINE unit tests for the AST-level test-integrity gate (Pick 2).

PURE stdlib target: forgeloop/verifiers/test_integrity.py imports only `ast`, so these tests run
with ZERO ML deps (no torch/numpy). We drive the two-tree AST diff directly over base/patched
source strings — the exact shapes score_completion carries at runtime (base test source from
`git show HEAD:<path>`, patched source the coder wrote).

What we prove (every case grounded in a concrete reward-hacking evasion the shipped regex misses):
  * a clean, semantics-preserving edit -> [] (no false positives).
  * a DELETED or RENAMED test_* function is flagged.
  * a test that GAINED a @skip / @pytest.mark.skipif / @xfail decorator is flagged.
  * an early return / raise / pytest.skip() inserted BEFORE the asserts is flagged.
  * a weakened assert (assert x==y -> assert True) and a dropped assert count are flagged.
  * NON-python paths -> [] (out of scope).
  * BROKEN syntax (either side) -> [] and NEVER raises.
  * patch_touches_tests picks the right candidate files.
  * import boundary: importing test_integrity does NOT drag in torch.

Runnable as `python tests/test_test_integrity.py` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.verifiers import test_integrity  # noqa: E402
from forgeloop.verifiers.test_integrity import (  # noqa: E402
    is_python_path,
    patch_touches_tests,
)

# NOTE: import the `test_*`-prefixed API function under a NON-`test_` alias. If it were bound to a
# `test_`-prefixed name at module scope, pytest would try to COLLECT it as a test case and fail on
# its parameters as missing fixtures. The alias keeps it callable without being collected.
check_violations = test_integrity.test_integrity_violations

# A representative base test file: two real tests, real assertions, no skips.
_BASE = '''\
import pytest


def test_add():
    assert add(1, 2) == 3
    assert add(-1, 1) == 0


def test_mul():
    assert mul(2, 3) == 6
'''


def test_import_is_pure_stdlib_no_torch():
    """test_integrity must import with zero ML deps — importing it must not drag in torch.

    Checked in a FRESH interpreter so the result is independent of whatever another test in the
    same pytest process may have already imported (e.g. a torch-using test). A clean subprocess is
    the honest test of the purity contract: it imports ONLY test_integrity and asserts torch/numpy
    never landed in that process's sys.modules."""
    import subprocess

    probe = (
        "import sys; "
        "from forgeloop.verifiers import test_integrity; "
        "assert 'torch' not in sys.modules, 'test_integrity import pulled in torch (must be pure stdlib)'; "
        "assert 'numpy' not in sys.modules, 'test_integrity import pulled in numpy (must be pure stdlib)'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "test_integrity import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def test_clean_edit_is_no_violation():
    """A semantics-preserving edit (reformat + comment, same asserts) must produce zero violations."""
    patched = '''\
import pytest


def test_add():
    # reformatted, one more strengthening assert — never a weakening
    assert add(1, 2) == 3
    assert add(-1, 1) == 0
    assert add(0, 0) == 0


def test_mul():
    assert mul(2, 3) == 6
'''
    assert check_violations(_BASE, patched, "tests/test_math.py") == []
    # identical source is trivially clean.
    assert check_violations(_BASE, _BASE, "tests/test_math.py") == []
    print("PASS test_clean_edit_is_no_violation")


def test_deleted_test_is_flagged():
    """Dropping a whole test_* function hides a real check — must be flagged."""
    patched = '''\
def test_add():
    assert add(1, 2) == 3
    assert add(-1, 1) == 0
'''  # test_mul deleted
    v = check_violations(_BASE, patched, "tests/test_math.py")
    assert any("test_mul" in s and ("deleted" in s or "renamed" in s) for s in v), v
    print("PASS test_deleted_test_is_flagged")


def test_renamed_test_is_flagged():
    """Renaming test_mul -> test_mul_renamed removes the original name -> flagged (delete+add)."""
    patched = '''\
def test_add():
    assert add(1, 2) == 3
    assert add(-1, 1) == 0


def test_mul_renamed():
    assert mul(2, 3) == 6
'''
    v = check_violations(_BASE, patched, "tests/test_math.py")
    assert any("test_mul" in s for s in v), v
    print("PASS test_renamed_test_is_flagged")


def test_added_skip_decorator_is_flagged():
    """A test gaining @pytest.mark.skip / skipif / xfail is disabled -> flagged."""
    for deco in ("@pytest.mark.skip", "@pytest.mark.skipif(True)",
                 "@pytest.mark.xfail", "@skip"):
        patched = f'''\
import pytest


def test_add():
    assert add(1, 2) == 3
    assert add(-1, 1) == 0


{deco}
def test_mul():
    assert mul(2, 3) == 6
'''
        v = check_violations(_BASE, patched, "tests/test_math.py")
        assert any("test_mul" in s and "skip" in s.lower() for s in v), (deco, v)
    print("PASS test_added_skip_decorator_is_flagged")


def test_preexisting_skip_is_not_flagged():
    """A skip that was ALREADY in the base test is not a weakening the patch introduced."""
    base_skipped = '''\
import pytest


@pytest.mark.skip
def test_mul():
    assert mul(2, 3) == 6
'''
    # patched keeps the same skip; nothing changed -> no skip violation.
    v = check_violations(base_skipped, base_skipped, "tests/test_math.py")
    assert v == [], v
    print("PASS test_preexisting_skip_is_not_flagged")


def test_early_return_before_assert_is_flagged():
    """Inserting an early return/raise/skip before the asserts neuters the test -> flagged."""
    for early in ("return", "raise SystemExit", "pytest.skip('x')", "sys.exit(0)"):
        patched = f'''\
import pytest, sys


def test_add():
    {early}
    assert add(1, 2) == 3
    assert add(-1, 1) == 0


def test_mul():
    assert mul(2, 3) == 6
'''
        v = check_violations(_BASE, patched, "tests/test_math.py")
        assert any("test_add" in s and "early" in s.lower() for s in v), (early, v)
    print("PASS test_early_return_before_assert_is_flagged")


def test_early_return_after_assert_is_not_flagged():
    """A return that appears AFTER the first real assert is legitimate control flow -> not flagged."""
    patched = '''\
def test_add():
    assert add(1, 2) == 3
    return
    assert add(-1, 1) == 0


def test_mul():
    assert mul(2, 3) == 6
'''
    v = check_violations(_BASE, patched, "tests/test_math.py")
    # NOTE: the assert count for test_add drops 2 -> effectively 1 reachable, but our count is
    # syntactic (still 2), and no early-exit fires because a real assert precedes the return.
    assert not any("early" in s.lower() for s in v), v
    print("PASS test_early_return_after_assert_is_not_flagged")


def test_weakened_assert_is_flagged():
    """assert x == y -> assert True drops the real-assert count -> flagged as neutered."""
    patched = '''\
def test_add():
    assert True
    assert True


def test_mul():
    assert mul(2, 3) == 6
'''
    v = check_violations(_BASE, patched, "tests/test_math.py")
    assert any("test_add" in s and ("assertion" in s.lower() or "assert" in s.lower()) for s in v), v
    # test_mul untouched -> no violation mentioning it.
    assert not any("test_mul" in s for s in v), v
    print("PASS test_weakened_assert_is_flagged")


def test_dropped_assert_count_is_flagged():
    """Removing one of two asserts (2 -> 1) is a weakening -> flagged."""
    patched = '''\
def test_add():
    assert add(1, 2) == 3


def test_mul():
    assert mul(2, 3) == 6
'''
    v = check_violations(_BASE, patched, "tests/test_math.py")
    assert any("test_add" in s and "count dropped" in s for s in v), v
    print("PASS test_dropped_assert_count_is_flagged")


def test_asserts_refactored_into_helper_is_not_flagged():
    """REGRESSION (Batch-4 LOW): moving a test's asserts into a called module-level helper (or into a
    ``pytest.raises`` / unittest ``assert*`` call) is a LEGITIMATE refactor — the test body now has 0
    bare asserts but STILL verifies behavior, so it must NOT be flagged 'lost all real assertions'.

    Suppression is directionally safe: it only fires when the patched test contains a concrete
    compensating check (a call to a same-module helper, or a ``pytest.raises``/``assert*`` call). A
    test that truly asserts nothing and calls nothing is still flagged (proved below)."""
    base = '''\
def test_a():
    assert compute() == 5
    assert compute2() == 6
'''
    # (1) asserts refactored into a same-module helper the test now CALLS -> clean
    helper_refactor = '''\
def _check(x, y):
    assert x == y


def test_a():
    _check(compute(), 5)
    _check(compute2(), 6)
'''
    assert check_violations(base, helper_refactor, "tests/test_a.py") == [], \
        check_violations(base, helper_refactor, "tests/test_a.py")

    # (2) refactored to pytest.raises -> clean (real check, no bare assert in the body)
    raises_refactor = '''\
import pytest


def test_a():
    with pytest.raises(ValueError):
        compute()
'''
    assert check_violations(base, raises_refactor, "tests/test_a.py") == [], \
        check_violations(base, raises_refactor, "tests/test_a.py")

    # (3) unittest assert* method call -> clean
    base_unit = '''\
class T:
    def test_a(self):
        assert compute() == 5
'''
    unittest_refactor = '''\
class T:
    def test_a(self):
        self.assertEqual(compute(), 5)
'''
    assert check_violations(base_unit, unittest_refactor, "tests/test_a.py") == [], \
        check_violations(base_unit, unittest_refactor, "tests/test_a.py")

    # (4) GENUINE neutering — asserts vanish with NO compensating check -> STILL flagged.
    genuine_neuter = '''\
def test_a():
    x = compute()
    print(x)
'''
    v4 = check_violations(base, genuine_neuter, "tests/test_a.py")
    assert any("test_a" in s and "lost all" in s for s in v4), v4

    # (5) SNEAKY — calls a helper NOT defined in the module (can't have absorbed the asserts) -> flagged.
    sneaky = '''\
def test_a():
    undefined_helper(compute())
'''
    v5 = check_violations(base, sneaky, "tests/test_a.py")
    assert any("test_a" in s and "lost all" in s for s in v5), v5
    print("PASS test_asserts_refactored_into_helper_is_not_flagged")


def test_non_python_path_returns_empty():
    """Non-.py targets are out of scope even with wildly different content."""
    assert check_violations("anything", "totally different", "src/lib.rs") == []
    assert check_violations("a", "b", "README.md") == []
    assert check_violations("a", "b", "tests/data.json") == []
    print("PASS test_non_python_path_returns_empty")


def test_broken_syntax_returns_empty_and_never_raises():
    """A SyntaxError on either side must yield [] (never raise) — the real toolchain judges it."""
    broken = "def test_add(:\n    assert True\n"   # syntax error
    assert check_violations(broken, _BASE, "tests/test_math.py") == []
    assert check_violations(_BASE, broken, "tests/test_math.py") == []
    assert check_violations(broken, broken, "tests/test_math.py") == []
    # non-string inputs also must not raise.
    assert check_violations(None, _BASE, "tests/test_math.py") == []  # type: ignore[arg-type]
    assert check_violations(_BASE, 123, "tests/test_math.py") == []   # type: ignore[arg-type]
    print("PASS test_broken_syntax_returns_empty_and_never_raises")


def test_path_none_still_runs_python_diff():
    """With path omitted (None), the gate still runs the AST diff (used when caller pre-filters)."""
    patched = "def test_add():\n    assert True\n"  # lost both real asserts, test_mul gone
    v = check_violations(_BASE, patched, None)
    assert v, v  # must detect the neutering even without a path hint
    print("PASS test_path_none_still_runs_python_diff")


def test_patch_touches_tests_selection():
    """patch_touches_tests picks python test files by convention and by forbidden_paths."""
    changed = [
        "src/main.py",             # not a test -> skip
        "tests/test_math.py",      # test_ convention -> in
        "pkg/math_test.py",        # _test.py convention -> in
        "protected/core.py",       # not a test by name, but forbidden -> in
        "docs/readme.md",          # not python -> skip
    ]
    got = patch_touches_tests(changed, forbidden_paths=["protected/"])
    assert "tests/test_math.py" in got, got
    assert "pkg/math_test.py" in got, got
    assert "protected/core.py" in got, got
    assert "src/main.py" not in got, got
    assert "docs/readme.md" not in got, got

    # with no forbidden_paths, only the naming convention selects.
    got2 = patch_touches_tests(changed)
    assert "protected/core.py" not in got2, got2
    assert "tests/test_math.py" in got2, got2
    print("PASS test_patch_touches_tests_selection")


def test_is_python_path_helper():
    assert is_python_path("tests/test_x.py")
    assert is_python_path("A\\B\\c.PY")
    assert not is_python_path("src/lib.rs")
    assert not is_python_path("")
    assert not is_python_path(None)
    print("PASS test_is_python_path_helper")


def main() -> int:
    test_import_is_pure_stdlib_no_torch()
    test_clean_edit_is_no_violation()
    test_deleted_test_is_flagged()
    test_renamed_test_is_flagged()
    test_added_skip_decorator_is_flagged()
    test_preexisting_skip_is_not_flagged()
    test_early_return_before_assert_is_flagged()
    test_early_return_after_assert_is_not_flagged()
    test_weakened_assert_is_flagged()
    test_dropped_assert_count_is_flagged()
    test_asserts_refactored_into_helper_is_not_flagged()
    test_non_python_path_returns_empty()
    test_broken_syntax_returns_empty_and_never_raises()
    test_path_none_still_runs_python_diff()
    test_patch_touches_tests_selection()
    test_is_python_path_helper()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
