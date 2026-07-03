"""OFFLINE + real-execution tests for the PATCH-COVERAGE GATE (forgeloop.verifiers.coverage_gate).

**reward = reality.** This gate hardens the judge with PURE EXECUTION and zero models: it runs the
task's own checks under coverage.py and asks whether ANY line the patch touched actually EXECUTED. If
not one patched line ran, an otherwise-green "pass" is unexercised and the reward path withholds
``all_pass``. The gate can only make a pass harder to earn — it degrades to "unknown" (never fabricates
a fail, never crashes) when coverage is absent or the task is not Python.

Two layers, tested independently:

  * OFFLINE CORE (always run): ``patched_line_ranges`` — a pure-stdlib unified-diff parser. We feed it
    hand-written multi-hunk / multi-file / new-file / deletion diffs and assert the exact NEW-side
    added line numbers. No coverage, no I/O.

  * REAL END-TO-END (guarded by ``importorskip("coverage")``, which IS installed): a throwaway
    LocalSandbox over a self-contained temp repo. We apply a patch that adds a function, then show a
    check that CALLS the patched function reports exercised=True, while a check that never imports the
    patched code reports exercised=False. We also drive the exact reward-path withhold guard and prove
    it fires only in the unexercised case, and only when the gate is enabled.

  * UNKNOWN paths: non-python task, empty patch, and a simulated-absent coverage import all yield the
    tri-state ``None`` (never withhold).

  * PURITY: importing the module must not drag in torch OR coverage (coverage is imported lazily).

Runnable as ``python tests/test_coverage_gate.py`` (exits non-zero on failure) and pytest-discoverable.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp

# Make the package importable when run as a plain script from the repo root.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.schemas.task import Limits, Task, VerifierSpec  # noqa: E402
from forgeloop.verifiers import coverage_gate  # noqa: E402
from forgeloop.verifiers.coverage_gate import (  # noqa: E402
    coverage_gate_verdict,
    covered_patched_lines,
    patched_line_ranges,
)


# ============================================================================================
# Layer 1 — OFFLINE unified-diff parsing (the pure, always-run core)
# ============================================================================================
def test_patched_line_ranges_single_hunk():
    """A single hunk: only ADDED (+) lines are recorded, numbered on the NEW side.

    Hunk header ``@@ -1,3 +1,4 @@`` means the new side starts at line 1. Walking:
      line 1  ' def parse'   context -> 1
      line 2  '+    x = 1'   added   -> record 2
      line 3  '     return'  context -> 3   (numbering continues past the add)
      line 4  '     pass'    context -> 4
    """
    patch = (
        "diff --git a/mod.py b/mod.py\n"
        "--- a/mod.py\n"
        "+++ b/mod.py\n"
        "@@ -1,3 +1,4 @@\n"
        " def parse(text):\n"
        "+    x = 1\n"
        "     return int(text)\n"
        "     # trailing\n"
    )
    got = patched_line_ranges(patch)
    assert got == {"mod.py": {2}}, got
    print("PASS test_patched_line_ranges_single_hunk")


def test_patched_line_ranges_multi_hunk_multi_file():
    """Multiple hunks across multiple files: each hunk resets the new-side counter from its @@.

    File a.py, hunk @@ +10,3: added at new-side 11 and 12.
    File b.py, hunk @@ +1,2 : added at new-side 1; second hunk @@ +40,2: added at new-side 41.
    """
    patch = (
        "diff --git a/a.py b/a.py\n"
        "--- a/a.py\n"
        "+++ b/a.py\n"
        "@@ -10,2 +10,3 @@\n"
        " ctx_line_10\n"
        "+added_line_11\n"
        "+added_line_12\n"           # note: this is +12? walk it explicitly below
        " ctx_after\n"
        "diff --git a/b.py b/b.py\n"
        "--- a/b.py\n"
        "+++ b/b.py\n"
        "@@ -1,1 +1,2 @@\n"
        "+added_b_1\n"
        " ctx_b\n"
        "@@ -40,1 +41,2 @@\n"
        "+added_b_41\n"
        " ctx_b40\n"
    )
    got = patched_line_ranges(patch)
    # a.py: start 10 (context) ->10; +11 ->record 11; +12 ->record 12; context ->13
    assert got["a.py"] == {11, 12}, got["a.py"]
    # b.py hunk1: start 1, +1 ->record 1; context ->2. hunk2: start 41, +41 ->record 41; context ->42
    assert got["b.py"] == {1, 41}, got["b.py"]
    assert set(got) == {"a.py", "b.py"}, set(got)
    print("PASS test_patched_line_ranges_multi_hunk_multi_file")


def test_patched_line_ranges_new_file_and_pure_deletion():
    """A brand-new file (--- /dev/null) records all its added lines; a pure deletion records none."""
    patch = (
        # new file: dev/null on the old side, real path on the new side
        "diff --git a/new.py b/new.py\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/new.py\n"
        "@@ -0,0 +1,3 @@\n"
        "+line_one\n"
        "+line_two\n"
        "+line_three\n"
        # pure deletion: removes a line, adds nothing on the new side
        "diff --git a/old.py b/old.py\n"
        "--- a/old.py\n"
        "+++ b/old.py\n"
        "@@ -5,3 +5,2 @@\n"
        " keep_5\n"
        "-gone_6\n"
        " keep_7\n"
    )
    got = patched_line_ranges(patch)
    assert got.get("new.py") == {1, 2, 3}, got.get("new.py")
    # old.py has no added lines -> dropped entirely (no empty sets in the result).
    assert "old.py" not in got, got
    print("PASS test_patched_line_ranges_new_file_and_pure_deletion")


def test_patched_line_ranges_ignores_no_newline_marker_and_empty():
    """The ``\\ No newline at end of file`` marker advances nothing; empty input -> {}."""
    patch = (
        "--- a/x.py\n"
        "+++ b/x.py\n"
        "@@ -1,1 +1,2 @@\n"
        " a = 1\n"
        "+b = 2\n"
        "\\ No newline at end of file\n"
    )
    got = patched_line_ranges(patch)
    assert got == {"x.py": {2}}, got
    assert patched_line_ranges("") == {}
    assert patched_line_ranges("no diff here at all") == {}
    print("PASS test_patched_line_ranges_ignores_no_newline_marker_and_empty")


def test_patched_line_ranges_windows_paths_normalized():
    """Backslash paths in a header are normalized to forward slashes (Windows-safe keys)."""
    patch = (
        "--- a\\pkg\\mod.py\n"
        "+++ b\\pkg\\mod.py\n"
        "@@ -1,0 +1,1 @@\n"
        "+added = True\n"
    )
    got = patched_line_ranges(patch)
    assert got == {"pkg/mod.py": {1}}, got
    print("PASS test_patched_line_ranges_windows_paths_normalized")


def test_patched_line_ranges_added_line_content_starts_with_plusplus():
    """REGRESSION (Batch-4 LOW): an ADDED source line whose content starts with ``++ `` renders as
    ``+++ ...`` in the diff (the ``+`` add-marker plus source ``++ ...``). It must be recorded as a
    patched line, NOT mis-parsed as a ``+++ `` new-side file header (which would silently drop the
    line and degrade the gate toward ``unknown``). A real ``+++ `` header is always the second half
    of a ``--- ``/``+++ `` pair; an added line starting with ``++`` never is."""
    patch = (
        "diff --git a/mod.py b/mod.py\n"
        "--- a/mod.py\n"
        "+++ b/mod.py\n"
        "@@ -1,1 +1,2 @@\n"
        " a = 1\n"
        "+++ weird\n"          # added source line whose content is literally ``++ weird``
    )
    got = patched_line_ranges(patch)
    # new-side: line 1 is context ``a = 1``; the added ``++ weird`` is new-side line 2.
    assert got == {"mod.py": {2}}, got

    # symmetric guard: a REMOVED source line whose content starts with ``-- `` renders as ``--- ...``
    # inside the hunk body and must be treated as removed content, not an old-side file header —
    # it does not advance the new-side counter, so the following ``+`` add lands at the right number.
    patch2 = (
        "diff --git a/mod.py b/mod.py\n"
        "--- a/mod.py\n"
        "+++ b/mod.py\n"
        "@@ -1,2 +1,2 @@\n"
        " a = 1\n"
        "--- old\n"            # removed source line whose content is literally ``-- old``
        "+new = 2\n"
    )
    got2 = patched_line_ranges(patch2)
    assert got2 == {"mod.py": {2}}, got2
    print("PASS test_patched_line_ranges_added_line_content_starts_with_plusplus")


# ============================================================================================
# Layer 2 — REAL end-to-end under coverage (guarded by importorskip("coverage"))
# ============================================================================================
def _make_repo_task(tmp: Path, checks: list[str]) -> Task:
    """A self-contained green repo: lib.py with a function, plus the given check commands.

    lib.py starts WITHOUT ``bump`` — the patch under test ADDS it, so the added lines are exactly the
    ``bump`` body. This makes the coverage gate's intersection meaningful: only a check that calls
    ``bump`` will execute a patched line.
    """
    (tmp / "lib.py").write_text(
        "def base():\n"
        "    return 1\n",
        encoding="utf-8",
    )
    # A check that DOES exercise the patched function.
    (tmp / "use_bump.py").write_text(
        "from lib import bump\n"
        "assert bump(4) == 5\n"
        "print('ALL PASS')\n",
        encoding="utf-8",
    )
    # A check that passes but NEVER imports/calls the patched code.
    (tmp / "unrelated.py").write_text(
        "assert 1 + 1 == 2\n"
        "print('ALL PASS')\n",
        encoding="utf-8",
    )
    return Task(
        task_id="cov-gate-e2e",
        repo_url=tmp.as_posix(),
        base_commit="HEAD",
        language="python",
        allowed_paths=["lib.py"],
        verifier=VerifierSpec(checks=checks),
        limits=Limits(max_attempts=1, timeout_seconds=120, max_cost_usd=0.0),
        sandbox="local",
    )


# The patch the coder "produces": append a ``bump`` function to lib.py.
_PATCHED_LIB = (
    "def base():\n"
    "    return 1\n"
    "\n"
    "\n"
    "def bump(n):\n"
    "    result = n + 1\n"
    "    return result\n"
)


def _prepare_sandbox_with_patch(task: Task):
    """Prepare a LocalSandbox, materialize the patched lib.py, return (sandbox, patch_text)."""
    from forgeloop.runtime.patch_apply import materialize_files
    from forgeloop.runtime.sandbox import LocalSandbox

    sb = LocalSandbox(task, Path(mkdtemp(prefix="forgeloop-covgate-")))
    sb.prepare()
    sb.reset()
    materialize_files(Path(sb.workspace), {"lib.py": _PATCHED_LIB},
                      task.allowed_paths, task.forbidden_paths)
    patch = sb.patch()
    assert patch.strip(), "expected a non-empty patch from the sandbox"
    return sb, patch


def test_covered_when_check_exercises_the_patch():
    import pytest  # noqa

    pytest.importorskip("coverage")

    tmp = Path(mkdtemp(prefix="forgeloop-covrepo-"))
    task = _make_repo_task(tmp, checks=["python use_bump.py"])
    sb, patch = _prepare_sandbox_with_patch(task)

    patched = patched_line_ranges(patch)
    assert "lib.py" in patched and patched["lib.py"], patched

    result = covered_patched_lines(sb, task, patched)
    assert result.status == "exercised", result.to_dict()
    assert result.exercised is True
    # the executed patched lines must be a non-empty subset of the patched lines
    assert result.covered.get("lib.py"), result.to_dict()
    assert result.covered["lib.py"] <= patched["lib.py"]

    exercised, detail = coverage_gate_verdict(sb, task, patch)
    assert exercised is True, (exercised, detail)
    print(f"PASS test_covered_when_check_exercises_the_patch ({detail})")


def test_unexercised_when_check_never_touches_the_patch():
    import pytest  # noqa

    pytest.importorskip("coverage")

    tmp = Path(mkdtemp(prefix="forgeloop-covrepo-"))
    # The check passes, but never imports lib.bump -> zero patched lines execute.
    task = _make_repo_task(tmp, checks=["python unrelated.py"])
    sb, patch = _prepare_sandbox_with_patch(task)

    patched = patched_line_ranges(patch)
    result = covered_patched_lines(sb, task, patched)
    assert result.status == "unexercised", result.to_dict()
    assert result.exercised is False
    assert result.covered == {}, result.to_dict()

    exercised, detail = coverage_gate_verdict(sb, task, patch)
    assert exercised is False, (exercised, detail)
    print(f"PASS test_unexercised_when_check_never_touches_the_patch ({detail})")


def test_reward_withhold_guard_semantics():
    """Drive the EXACT integration-spec guard: it withholds all_pass only when exercised is False.

    This mirrors the block the integrator adds to score_completion (a self-contained withhold BEFORE
    the ``if passed:`` all-pass block), proving the semantics in isolation of the reward file:
      * exercised is True  -> passed stays True (no withhold)
      * exercised is None  -> passed stays True (fail-open on unknown)
      * exercised is False -> passed forced False + coverage_unexercised flag set
    """
    import pytest  # noqa

    pytest.importorskip("coverage")

    def apply_guard(sandbox, task, patch, passed):
        """The self-contained guard, byte-identical in spirit to the integration spec."""
        comp = {}
        if getattr(task.verifier, "coverage_gate", False) and passed:
            exercised, detail = coverage_gate_verdict(sandbox, task, patch)
            if exercised is False:
                passed = False
                comp["coverage_unexercised"] = detail
        return passed, comp

    # --- unexercised: guard ON, check passes but doesn't touch the patch -> withhold ---
    tmp = Path(mkdtemp(prefix="forgeloop-covrepo-"))
    task = _make_repo_task(tmp, checks=["python unrelated.py"])
    # simulate the OFF-by-default field being turned ON for this task
    object.__setattr__(task.verifier, "coverage_gate", True)
    sb, patch = _prepare_sandbox_with_patch(task)
    passed, comp = apply_guard(sb, task, patch, passed=True)
    assert passed is False, "unexercised pass must be withheld when the gate is on"
    assert "coverage_unexercised" in comp, comp

    # --- exercised: guard ON, check calls the patched fn -> NOT withheld ---
    tmp2 = Path(mkdtemp(prefix="forgeloop-covrepo-"))
    task2 = _make_repo_task(tmp2, checks=["python use_bump.py"])
    object.__setattr__(task2.verifier, "coverage_gate", True)
    sb2, patch2 = _prepare_sandbox_with_patch(task2)
    passed2, comp2 = apply_guard(sb2, task2, patch2, passed=True)
    assert passed2 is True, "exercised pass must NOT be withheld"
    assert "coverage_unexercised" not in comp2, comp2

    # --- guard OFF (default): even an unexercised pass is left byte-identical ---
    tmp3 = Path(mkdtemp(prefix="forgeloop-covrepo-"))
    task3 = _make_repo_task(tmp3, checks=["python unrelated.py"])
    # coverage_gate stays at its default (absent/False) — the guard must be a no-op
    sb3, patch3 = _prepare_sandbox_with_patch(task3)
    passed3, comp3 = apply_guard(sb3, task3, patch3, passed=True)
    assert passed3 is True, "gate OFF must not change the verdict"
    assert comp3 == {}, comp3

    print("PASS test_reward_withhold_guard_semantics")


# ============================================================================================
# UNKNOWN / degrade paths (never withhold)
# ============================================================================================
def test_non_python_task_is_unknown():
    """A non-python task must degrade to unknown (None) regardless of coverage availability."""
    task = Task(
        task_id="cov-gate-rust",
        repo_url=Path(mkdtemp(prefix="forgeloop-covrust-")).as_posix(),
        language="rust",
        allowed_paths=["src/lib.rs"],
        verifier=VerifierSpec(checks=["cargo test"]),
        sandbox="local",
    )
    patch = (
        "--- a/src/lib.rs\n"
        "+++ b/src/lib.rs\n"
        "@@ -1,0 +1,1 @@\n"
        "+pub fn f() {}\n"
    )
    exercised, detail = coverage_gate_verdict(None, task, patch)
    assert exercised is None, (exercised, detail)
    assert "python-only" in detail, detail
    print("PASS test_non_python_task_is_unknown")


def test_empty_patch_is_unknown():
    """An empty / no-new-line patch -> unknown (nothing to measure), never a withhold."""
    task = Task(task_id="cov-gate-empty", repo_url=".", language="python",
                verifier=VerifierSpec(checks=["python x.py"]), sandbox="local")
    exercised, detail = coverage_gate_verdict(None, task, "")
    assert exercised is None, (exercised, detail)
    exercised2, _ = coverage_gate_verdict(None, task, "some junk with no hunks")
    assert exercised2 is None, exercised2
    print("PASS test_empty_patch_is_unknown")


def test_unknown_when_coverage_import_absent():
    """When ``coverage`` cannot be imported, the gate degrades to unknown (fail-open).

    We simulate absence by monkeypatching the module's lazy availability probe to False, so no real
    coverage run is attempted and the verdict is None even though a python patch + checks exist.
    """
    task = Task(task_id="cov-gate-noimport", repo_url=".", language="python",
                allowed_paths=["lib.py"],
                verifier=VerifierSpec(checks=["python x.py"]), sandbox="local")
    patch = (
        "--- a/lib.py\n"
        "+++ b/lib.py\n"
        "@@ -1,0 +1,1 @@\n"
        "+added = 1\n"
    )
    orig = coverage_gate._coverage_available
    try:
        coverage_gate._coverage_available = lambda: False
        # covered_patched_lines short-circuits to unknown before any sandbox is touched.
        result = covered_patched_lines(object(), task, patched_line_ranges(patch))
        assert result.status == "unknown", result.to_dict()
        assert result.exercised is None
        assert "coverage not installed" in result.detail, result.detail
    finally:
        coverage_gate._coverage_available = orig
    print("PASS test_unknown_when_coverage_import_absent")


# ============================================================================================
# PURITY — importing the module drags in neither torch nor coverage
# ============================================================================================
def test_import_is_pure_stdlib_no_torch():
    """Importing coverage_gate must not pull in torch OR coverage (coverage is lazy).

    Checked in a FRESH interpreter so the result is independent of what another test in the same
    pytest process already imported. The probe imports ONLY coverage_gate and asserts torch/numpy/
    coverage never landed in sys.modules."""
    probe = (
        "import sys; "
        "from forgeloop.verifiers import coverage_gate; "
        "assert 'torch' not in sys.modules, 'coverage_gate import pulled in torch (must be pure)'; "
        "assert 'numpy' not in sys.modules, 'coverage_gate import pulled in numpy (must be pure)'; "
        "assert 'coverage' not in sys.modules, 'coverage_gate must import coverage LAZILY, not at load'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (
        "coverage_gate import is not pure stdlib:\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
    print("PASS test_import_is_pure_stdlib_no_torch")


def main() -> int:
    # offline core — always
    test_patched_line_ranges_single_hunk()
    test_patched_line_ranges_multi_hunk_multi_file()
    test_patched_line_ranges_new_file_and_pure_deletion()
    test_patched_line_ranges_ignores_no_newline_marker_and_empty()
    test_patched_line_ranges_windows_paths_normalized()
    test_patched_line_ranges_added_line_content_starts_with_plusplus()
    # unknown / degrade paths
    test_non_python_task_is_unknown()
    test_empty_patch_is_unknown()
    test_unknown_when_coverage_import_absent()
    # purity
    test_import_is_pure_stdlib_no_torch()
    # real end-to-end (coverage is installed in this env, so these run)
    try:
        import coverage  # noqa: F401
        _have_cov = True
    except Exception:
        _have_cov = False
    if _have_cov:
        test_covered_when_check_exercises_the_patch()
        test_unexercised_when_check_never_touches_the_patch()
        test_reward_withhold_guard_semantics()
    else:
        print("SKIP end-to-end coverage tests (coverage not importable)")
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
