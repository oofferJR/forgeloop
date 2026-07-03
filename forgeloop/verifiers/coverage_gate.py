"""Patch-coverage gate — did the checks ACTUALLY EXECUTE the patched lines? **reward = reality.**

A verifier can be green for the wrong reason: the checks pass, but *not one line the patch added or
changed was ever executed*. (Cursor's SWE-bench-Pro analysis found a large tail of "passes" whose
patched lines never run — the tests happen to pass on the pre-patch behavior, so the patch is
uncorroborated.) This gate closes that hole with PURE EXECUTION and zero models: it runs the task's
own checks under `coverage.py`, reads back which line numbers actually executed, and intersects them
with the exact lines the unified diff touched on the NEW side of each allowed source file. If NOT ONE
patched line ran, the "pass" is unexercised and the reward path withholds ``all_pass``.

The gate can only make a pass HARDER to earn — turn an unexercised green into a fail. It NEVER
certifies a fail as a pass, and it NEVER crashes the reward path: if ``coverage`` is not installed, or
the task language is not Python, or anything goes wrong reading coverage data, the verdict degrades to
``None`` ("unknown") and the caller does not withhold (fail-open on the gate, never fake a fail).

Two layers, deliberately split so the discriminating core is fully offline-testable:

* :func:`patched_line_ranges` — pure-stdlib unified-diff parsing. Maps each changed file to the set
  of 1-based line numbers on the NEW side that the patch added/changed. No coverage, no I/O.

* :func:`covered_patched_lines` / :func:`coverage_gate_verdict` — run the checks under a real
  ``coverage.Coverage`` object (imported LAZILY), read the executed line numbers back out, and
  intersect. Only these touch the filesystem / subprocess / coverage.

Pure stdlib at import time (``coverage`` is imported lazily inside the functions that need it, never at
module load), so importing this module drags in NEITHER coverage NOR torch. Usable standalone.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Optional

# Unified-diff headers we parse. ``+++ b/path`` names the new-side file; ``@@ -a,b +c,d @@`` starts a
# hunk. Everything inside a hunk is a context/added/removed line distinguished by its first char.
_DIFF_FILE = re.compile(r"^\+\+\+ (?:b/)?(.+?)\s*$")
_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


# --------------------------------------------------------------------------------------------
# Layer 1 — pure-stdlib unified-diff parsing (the fully-offline-testable core)
# --------------------------------------------------------------------------------------------
def patched_line_ranges(patch_text: str) -> dict[str, set[int]]:
    """Parse a unified diff into ``{new_side_path -> {added/changed 1-based line numbers}}``.

    We walk each hunk and track the running line number on the NEW side (the ``+c`` in the ``@@``
    header). Context lines (leading space) and added lines (leading ``+``) both advance the new-side
    counter; removed lines (leading ``-``) do not (they exist only on the old side). Only ADDED lines
    (``+``, but not the ``+++`` file header) are recorded — those are the lines this patch is
    responsible for making the checks execute. A pure deletion touches no new-side line, so it
    contributes nothing (correct: there is no new code to exercise).

    Paths are normalized to forward slashes and stripped of a leading ``a/``/``b/``. ``/dev/null`` new
    files are handled naturally (the ``+++ b/<real>`` header still names the created file). Returns an
    empty dict for an empty / unparseable patch — never raises.
    """
    ranges: dict[str, set[int]] = {}
    if not patch_text:
        return ranges

    current: Optional[str] = None
    new_lineno = 0
    in_hunk = False          # are we consuming a hunk body (advancing new_lineno)?
    prev_was_oldhdr = False  # did the previous line look like a ``--- `` old-side header?
    for raw in patch_text.splitlines():
        # New-side file header. Must be checked before the generic ``+`` added-line branch, but a
        # unified-diff ADDED line whose source content literally begins with ``++ `` renders as
        # ``+++ ...`` (one ``+`` add-marker plus source ``++ ...``) and would otherwise be mis-parsed
        # as a file header — losing that patched line. A real ``+++ `` file header is always the
        # second half of a header pair: it is immediately preceded by a ``--- `` old-side header. So
        # only treat ``+++ `` as a header when the previous line was ``--- ``; otherwise, if we are
        # inside a hunk body, it is an added content line whose text starts with ``++ ``.
        if raw.startswith("+++ ") and (prev_was_oldhdr or not in_hunk):
            m = _DIFF_FILE.match(raw)
            path = m.group(1) if m else None
            if path is None or path == "/dev/null":
                current = None
            else:
                current = _norm_path(path)
                ranges.setdefault(current, set())
            in_hunk = False
            prev_was_oldhdr = False
            continue
        # Old-side header — ignore (we key off the new side). Symmetrically, a REMOVED content line
        # whose source begins with ``-- `` renders as ``--- ...``; that only occurs inside a hunk
        # body, so only treat ``--- `` as a header when we are NOT mid-hunk. Mark it so the next line
        # (a genuine ``+++ `` header) is recognized even if its content-collision guard would fire.
        if raw.startswith("--- ") and not in_hunk:
            prev_was_oldhdr = True
            continue
        prev_was_oldhdr = False
        # A structural between-files header (``diff --git``, ``index ``) ends the previous hunk body
        # so the NEXT ``--- ``/``+++ `` pair is recognized as headers again. These never appear inside
        # a hunk body as content (content renders with a ``+``/``-``/`` `` tag), so the bare
        # ``startswith`` is collision-safe.
        if raw.startswith(("diff --git ", "index ")):
            in_hunk = False
            continue
        m = _HUNK.match(raw)
        if m:
            new_lineno = int(m.group(1))
            in_hunk = True
            continue
        if current is None:
            continue
        if not raw:
            # a truly empty line inside a hunk is a context line (a blank source line)
            new_lineno += 1
            continue
        tag = raw[0]
        if tag == "+":
            ranges[current].add(new_lineno)
            new_lineno += 1
        elif tag == "-":
            # old-side only: does not advance the new-side counter
            continue
        elif tag == "\\":
            # "\ No newline at end of file" — metadata, advances nothing
            continue
        else:
            # context line (leading space) or any other line: advances the new side
            new_lineno += 1
    # Drop files that ended up with no added lines (pure deletions / renames with no additions).
    return {f: lines for f, lines in ranges.items() if lines}


def _norm_path(p: str) -> str:
    p = str(p).replace("\\", "/").strip()
    # strip a leading a/ or b/ that survived (defensive; header regex usually handles b/)
    if p.startswith(("a/", "b/")):
        p = p[2:]
    return str(PurePosixPath(p))


# --------------------------------------------------------------------------------------------
# Layer 2 — execute the checks under coverage and read back what ran (lazy coverage import)
# --------------------------------------------------------------------------------------------
@dataclass
class CoverageResult:
    """Outcome of running the checks under coverage and intersecting with the patched lines.

    ``status`` is one of:
      * ``"exercised"``  — at least one patched line in an allowed source file executed.
      * ``"unexercised"``— coverage ran, patched Python lines exist, but NONE of them executed.
      * ``"unknown"``    — coverage unavailable / non-python / no patched python lines / measurement
                            failed. The gate must NOT withhold on ``unknown`` (fail-open).
    ``covered`` maps file -> the subset of patched lines that were executed. ``detail`` is a short
    human string for the reward component. ``check_passed`` echoes whether the coverage run's own
    check command(s) exited 0 (used only for diagnostics; the reward path already knows the verdict).
    """

    status: str
    covered: dict[str, set[int]] = field(default_factory=dict)
    patched: dict[str, set[int]] = field(default_factory=dict)
    detail: str = ""
    check_passed: Optional[bool] = None

    @property
    def exercised(self) -> Optional[bool]:
        """Tri-state gate verdict: True / False / None(unknown)."""
        if self.status == "exercised":
            return True
        if self.status == "unexercised":
            return False
        return None

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "exercised": self.exercised,
            "covered": {f: sorted(v) for f, v in self.covered.items()},
            "patched": {f: sorted(v) for f, v in self.patched.items()},
            "detail": self.detail,
            "check_passed": self.check_passed,
        }


def _coverage_available() -> bool:
    """Is ``coverage`` importable RIGHT NOW? Imported lazily so this module stays pure at load."""
    try:
        import coverage  # noqa: F401
    except Exception:
        return False
    return True


def _allowed_patched_python(task, patched: dict[str, set[int]]) -> dict[str, set[int]]:
    """Restrict patched lines to Python source files the solver is allowed to edit.

    Only ``.py`` files count (the gate is Python-only). If the task names ``allowed_paths`` we keep
    only files under them; otherwise (empty == all writable) we keep every ``.py`` file. Test files
    under ``forbidden_paths`` are never eligible source (a patch shouldn't be editing them anyway).
    """
    from forgeloop.runtime.patch_apply import _is_under  # reuse the exact path policy

    allowed = list(getattr(task, "allowed_paths", []) or [])
    forbidden = list(getattr(task, "forbidden_paths", []) or [])
    out: dict[str, set[int]] = {}
    for rel, lines in patched.items():
        if not rel.endswith(".py"):
            continue
        if forbidden and _is_under(rel, forbidden):
            continue
        if allowed and not _is_under(rel, allowed):
            continue
        if lines:
            out[rel] = set(lines)
    return out


def covered_patched_lines(sandbox, task, patched_lines: dict[str, set[int]],
                          coverage_cmd: Optional[str] = None) -> CoverageResult:
    """Run the task's checks under coverage and report which patched lines actually executed.

    Steps (all real execution, no model):
      1. Restrict ``patched_lines`` to allowed Python source files. If none remain -> ``unknown``
         (nothing python to measure; never withhold).
      2. If ``coverage`` is not importable -> ``unknown``.
      3. Run the check(s) under a ``coverage.Coverage`` data file scoped to the workspace, using a
         subprocess so child processes (pytest, python -m ...) are measured. We inject
         ``COVERAGE_PROCESS_START`` + a sitecustomize shim so ``coverage`` starts in the child.
      4. Read executed line numbers back via the ``coverage`` API and intersect with the patched
         lines (matched by workspace-relative path).

    Returns a :class:`CoverageResult`. Any failure to measure degrades to ``unknown`` — this gate can
    only ever make a pass harder, never fabricate one, and must never crash the reward path.
    """
    patched_py = _allowed_patched_python(task, patched_lines)
    if not patched_py:
        return CoverageResult(status="unknown", patched=patched_lines,
                              detail="no allowed python lines in patch")
    if not _coverage_available():
        return CoverageResult(status="unknown", patched=patched_py,
                              detail="coverage not installed")

    checks = list(coverage_cmd and [coverage_cmd] or task.verifier.checks)
    if not checks:
        return CoverageResult(status="unknown", patched=patched_py, detail="no checks to run")

    workspace = Path(sandbox.workspace).resolve()
    try:
        covered_all, check_passed = _run_under_coverage(sandbox, task, workspace, checks)
    except Exception as exc:  # measurement is best-effort; any failure -> unknown, never crash
        return CoverageResult(status="unknown", patched=patched_py,
                              detail=f"coverage run failed: {type(exc).__name__}: {exc}")

    covered: dict[str, set[int]] = {}
    for rel, lines in patched_py.items():
        executed = covered_all.get(rel)
        if not executed:
            continue
        hit = lines & executed
        if hit:
            covered[rel] = hit

    if covered:
        n = sum(len(v) for v in covered.values())
        return CoverageResult(status="exercised", covered=covered, patched=patched_py,
                              check_passed=check_passed,
                              detail=f"{n} patched line(s) executed by the checks")
    return CoverageResult(status="unexercised", covered={}, patched=patched_py,
                          check_passed=check_passed,
                          detail="no patched line was executed by any check")


def _run_under_coverage(sandbox, task, workspace: Path, checks: list[str]) -> tuple[dict[str, set[int]], bool]:
    """Execute ``checks`` in the workspace with coverage measuring child processes.

    Returns ``({workspace_relative_path -> {executed 1-based line numbers}}, all_checks_exit_0)``.
    Uses ``COVERAGE_PROCESS_START`` + a ``sitecustomize.py`` shim written into the workspace so that
    subprocesses (pytest / ``python -m ...``) start coverage automatically; this is the robust way to
    measure the child the checks spawn (coverage.py docs: "Measuring subprocesses"). We clean the shim
    and data files up afterward and never leave a footprint that would show up in a computed patch
    (they live under the workspace but are ephemeral; the reward path computes its patch BEFORE this
    runs).
    """
    import coverage  # lazy — keeps module import pure

    data_file = workspace / ".forgeloop_cov"
    cfg_file = workspace / ".forgeloop_coveragerc"
    site_shim = workspace / "sitecustomize.py"

    # A .coveragerc so BOTH the parent Coverage() and the child (via COVERAGE_PROCESS_START) agree on
    # the data file and on parallel mode (each process writes its own suffixed file, then we combine).
    cfg_file.write_text(
        "[run]\n"
        f"data_file = {data_file.as_posix()}\n"
        "parallel = true\n"
        "branch = false\n",
        encoding="utf-8",
    )
    # The shim starts coverage in every child that imports site (pytest, python -m ...).
    site_shim.write_text(
        "import coverage\n"
        "coverage.process_startup()\n",
        encoding="utf-8",
    )

    env = dict(os.environ)
    env["COVERAGE_PROCESS_START"] = str(cfg_file)
    # Ensure the workspace (where sitecustomize.py lives) is importable by children.
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(workspace) + (os.pathsep + prev_pp if prev_pp else "")

    timeout = task.limits.timeout_seconds
    all_passed = True
    # Measure the parent process too (covers checks that call code in-process, not just subprocesses).
    cov = coverage.Coverage(data_file=str(data_file), config_file=str(cfg_file))
    cov.start()
    try:
        from forgeloop.runtime.command_runner import run_command
        for cmd in checks:
            res = run_command(cmd, workspace, timeout=timeout, env=env)
            if res.exit_code != 0:
                all_passed = False
    finally:
        cov.stop()
        try:
            cov.save()
        except Exception:
            pass

    # Combine parent + all child data files, then read executed lines per source file.
    executed: dict[str, set[int]] = {}
    try:
        combined = coverage.Coverage(data_file=str(data_file), config_file=str(cfg_file))
        combined.combine(strict=False)
        combined.save()
        data = combined.get_data()
        for measured in data.measured_files():
            try:
                rel = Path(measured).resolve().relative_to(workspace)
            except Exception:
                continue
            rel_key = _norm_path(str(rel))
            lines = data.lines(measured) or []
            if lines:
                executed.setdefault(rel_key, set()).update(int(n) for n in lines)
    finally:
        # Clean up all coverage + shim artifacts (best-effort; never fatal).
        for p in [site_shim, cfg_file]:
            _safe_unlink(p)
        for p in workspace.glob(".forgeloop_cov*"):
            _safe_unlink(p)
    return executed, all_passed


def _safe_unlink(p: Path) -> None:
    try:
        if p.exists():
            p.unlink()
    except Exception:
        pass


def coverage_gate_verdict(sandbox, task, patch_text: str,
                          coverage_cmd: Optional[str] = None) -> tuple[Optional[bool], str]:
    """Top-level gate: ``(exercised, detail)`` where ``exercised`` is True / False / None(unknown).

    ``None`` means the gate could not decide (coverage absent, non-python, no patched python lines, or
    a measurement failure) and the caller MUST NOT withhold. ``False`` means the checks passed without
    executing a single patched line — an unexercised green the reward path should withhold. ``True``
    means at least one patched line ran. Never raises: any unexpected error degrades to ``(None, ...)``.
    """
    try:
        if task.language != "python":
            return None, f"coverage gate skipped: language={task.language!r} (python-only)"
        patched = patched_line_ranges(patch_text)
        if not patched:
            return None, "coverage gate skipped: patch touches no new-side lines"
        result = covered_patched_lines(sandbox, task, patched, coverage_cmd=coverage_cmd)
        return result.exercised, result.detail
    except Exception as exc:  # fail-open: the gate can never fabricate a fail nor crash the caller
        return None, f"coverage gate error (fail-open): {type(exc).__name__}: {exc}"
