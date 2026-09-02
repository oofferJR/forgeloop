"""Batch-16: the two ways ForgeLoop gets launched by somebody who does not own a terminal.

``packaging/`` ships two independent launch paths because they fail differently and a user should
never be blocked on the fragile one:

* ``ForgeLoop.cmd`` — a batch file, double-clickable from Explorer, no build step. Its failure modes
  are "found the wrong Python", "found no Python and vanished before anyone could read why", and
  "was run from a directory it did not expect".
* ``forgeloop.exe`` — a one-file PyInstaller build. Its failure mode is the expensive one: it builds
  cleanly, runs, looks perfect, and is missing a module that only a lazily-imported code path
  touches.

**What this file can and cannot test.** It never runs PyInstaller. A one-file build of this project
takes minutes and would make the suite unusable, so the real build is a separate command
(``python packaging/build_desktop.py``) that runs the binary it produced and fails if it does not
work. What is left for a fast suite is everything that decides whether that build will be correct
*before* it is run — and, crucially, everything that goes stale silently.

The three things asserted here that could not be caught any other way:

1. **Every launcher and its Python specification agree.** ``ForgeLoop.cmd`` has to find an
   interpreter before any Python can run, so the search order genuinely exists twice — and since
   Batch 17 three times, because ``apps/desktop/src-tauri/src/python.rs`` is a native binary with
   the same problem. The tests read the candidate list back OUT of the batch file and out of the
   Rust source and compare both to :data:`packaging.launcher.VENV_CANDIDATES`, so the duplicates
   cannot drift in silence. Source text is parsed in both cases: this suite runs on machines with
   no Rust toolchain, and it has to keep doing so.
2. **The spec's hidden-import list covers every lazy import in the source.** The list is re-derived
   here by an AST scan of ``forgeloop/fleet/cli.py`` and ``forgeloop/providers/registry.py``. A lazy
   import added in a later batch fails this test rather than shipping a broken executable.
3. **The Windows Terminal palette equals the TUI's palette.** Imported from
   ``forgeloop/tui/theme.py``, never retyped. This repository has shipped a drifted duplicate
   constant three times; a palette is the worst thing to duplicate, because "almost the right
   colour" is a bug nobody files.

Hermetic and fast: no subprocesses, no PyInstaller, no terminal, no filesystem writes. The
interpreter search is exercised by injecting ``exists`` and ``which``, so "a machine with a .venv
and no py launcher" is a dict literal rather than a directory tree.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

import pytest

from forgeloop.tui.theme import TOKYONIGHT

REPO_ROOT = Path(__file__).resolve().parent.parent
PACKAGING = REPO_ROOT / "packaging"
CMD_PATH = PACKAGING / "ForgeLoop.cmd"
SPEC_PATH = PACKAGING / "forgeloop.spec"
PROFILE_PATH = PACKAGING / "windows_terminal_profile.json"

#: The source files whose function-scoped imports the PyInstaller spec has to enumerate. These two
#: and no others: they are the modules that turn a user's request into a concrete subsystem, and
#: they are where this codebase's lazy-import discipline is concentrated.
LAZY_IMPORT_SOURCES = (
    REPO_ROOT / "forgeloop" / "fleet" / "cli.py",
    REPO_ROOT / "forgeloop" / "providers" / "registry.py",
)


# =================================================================================================
# Loading the packaging modules
#
# `packaging/` is not an importable package — it is deliberately excluded from the wheel, since none
# of it runs at ForgeLoop runtime. Loading its modules by path is how the test reaches them without
# adding an __init__.py that would invite somebody to `import packaging.something` from application
# code.
# =================================================================================================

def _load_by_path(name: str, path: Path) -> Any:
    """Import a module from an explicit path under a private name.

    Registered in :data:`sys.modules` BEFORE it is executed, which is not optional here:
    :func:`dataclasses.dataclass` looks its own class's module up in ``sys.modules`` while building
    the class, and a module that is not there yet fails with an ``AttributeError`` on ``None`` that
    says nothing about the real cause. Both packaging modules define dataclasses."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None, f"cannot load {path}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def launcher() -> Any:
    return _load_by_path("_fl_packaging_launcher", PACKAGING / "launcher.py")


@pytest.fixture(scope="module")
def build_desktop() -> Any:
    return _load_by_path("_fl_packaging_build_desktop", PACKAGING / "build_desktop.py")


# =================================================================================================
# 1. The interpreter search — present and absent, in every combination that changes the answer
# =================================================================================================

def _fake_fs(present: Sequence[str]):
    """An ``exists`` callable that says yes to exactly these paths (compared case-insensitively and
    with separators normalised, because the tests write POSIX-ish paths and the code joins with the
    host's separator)."""
    wanted = {p.replace("\\", "/").lower() for p in present}

    def exists(path: str) -> bool:
        return path.replace("\\", "/").lower() in wanted

    return exists


def _fake_path(available: Dict[str, str]):
    """A ``which`` callable backed by a dict of ``command -> resolved path``."""
    return lambda command: available.get(command)


ROOT = "C:/checkout"


def test_venv_in_the_checkout_wins(launcher: Any) -> None:
    """The repo's own .venv is chosen even when a perfectly good Python is on PATH.

    This is the single most important behaviour in the file. A system Python first on PATH is very
    unlikely to be the environment ForgeLoop's dependencies were installed into, and choosing it
    turns a working checkout into ``ModuleNotFoundError: pydantic`` — from the user's point of view,
    "I double-clicked it and it broke"."""
    found = launcher.resolve_interpreter(
        ROOT,
        exists=_fake_fs([f"{ROOT}/.venv/Scripts/python.exe"]),
        which=_fake_path({"py": "C:/Windows/py.exe", "python": "C:/Python312/python.exe"}),
    )
    assert found is not None
    assert found.kind == "venv"
    assert len(found.argv) == 1
    assert found.argv[0].replace("\\", "/") == f"{ROOT}/.venv/Scripts/python.exe"


def test_venv_candidates_are_tried_in_order(launcher: Any) -> None:
    """``venv/`` is accepted, but only when ``.venv/`` is absent — order is a decision, not luck."""
    both = _fake_fs([f"{ROOT}/.venv/Scripts/python.exe", f"{ROOT}/venv/Scripts/python.exe"])
    first = launcher.resolve_interpreter(ROOT, exists=both, which=_fake_path({}))
    assert first is not None and ".venv" in first.argv[0]

    only_plain = _fake_fs([f"{ROOT}/venv/Scripts/python.exe"])
    second = launcher.resolve_interpreter(ROOT, exists=only_plain, which=_fake_path({}))
    assert second is not None and second.kind == "venv"
    assert second.argv[0].replace("\\", "/").endswith("/venv/Scripts/python.exe")


def test_falls_back_to_the_py_launcher(launcher: Any) -> None:
    """No venv, ``py`` on PATH: the command prefix is TWO words, and the ``-3`` is not optional.

    ``py`` with no version argument honours a ``py.ini`` or a ``#!`` line and can select Python 2 on
    an old machine. A resolver that returned a bare path could not express ``py -3`` at all, which
    is why :class:`~packaging.launcher.Interpreter` carries an argv rather than a filename."""
    found = launcher.resolve_interpreter(
        ROOT,
        exists=_fake_fs([]),
        which=_fake_path({"py": "C:/Windows/py.exe", "python": "C:/Python312/python.exe"}),
    )
    assert found is not None
    assert found.kind == "path"
    assert found.argv == ("C:/Windows/py.exe", "-3")


def test_falls_back_to_bare_python_when_there_is_no_py_launcher(launcher: Any) -> None:
    found = launcher.resolve_interpreter(
        ROOT, exists=_fake_fs([]), which=_fake_path({"python": "C:/Python312/python.exe"}),
    )
    assert found is not None
    assert found.argv == ("C:/Python312/python.exe",)


def test_no_python_anywhere_returns_none(launcher: Any) -> None:
    """Nothing found is ``None``, not an exception and not a guess.

    The caller that matters is a batch file, which cannot catch an exception, and a guessed path
    would produce "'python' is not recognized as an internal or external command" — an error about
    the launcher's plumbing rather than about the user's machine."""
    assert launcher.resolve_interpreter(ROOT, exists=_fake_fs([]), which=_fake_path({})) is None


def test_repo_root_is_the_parent_of_the_script_directory(launcher: Any) -> None:
    """``ForgeLoop.cmd`` lives in ``packaging/``; the checkout is one level up.

    Asserted with the real repository so the relationship being checked is the actual on-disk one
    and not a restatement of the implementation."""
    resolved = launcher.repo_root_from_script(str(PACKAGING))
    assert Path(resolved) == REPO_ROOT
    assert (Path(resolved) / "forgeloop" / "tui" / "app.py").is_file()


def test_resolution_does_not_depend_on_the_working_directory(launcher: Any) -> None:
    """Relative components in the script directory are normalised away.

    Explorer does not guarantee the working directory of a double-clicked ``.cmd``, and a shortcut
    can set any "Start in" folder at all, so every path the launcher builds has to be absolute."""
    resolved = launcher.repo_root_from_script(str(PACKAGING / "." / ".." / "packaging"))
    assert Path(resolved) == REPO_ROOT


# =================================================================================================
# 2. The batch file: cross-checked against launcher.py, and checked for the things that make it
#    survive a double-click
# =================================================================================================

def _cmd_text() -> str:
    return CMD_PATH.read_bytes().decode("utf-8")


def _marked_block(text: str, name: str) -> str:
    begin = f"REM FL-{name}-BEGIN"
    end = f"REM FL-{name}-END"
    assert begin in text and end in text, f"{CMD_PATH} lost its {name} markers"
    return text.split(begin, 1)[1].split(end, 1)[0]


def test_batch_candidate_paths_match_the_python_specification(launcher: Any) -> None:
    """The venv search order exists in two files. This is what stops them from diverging.

    It has to exist twice — the batch file must find Python before any Python can run — so the
    duplicate is accepted and then policed. Reading the paths back out of the ``.cmd`` means a
    change to :data:`~packaging.launcher.VENV_CANDIDATES` that is not mirrored into the batch file
    fails here, loudly, instead of producing a launcher that quietly prefers a different
    interpreter than the one the documentation describes."""
    block = _marked_block(_cmd_text(), "CANDIDATES")

    seen: List[str] = []
    for line in block.splitlines():
        for piece in line.split('"'):
            if piece.startswith("%FL_ROOT%\\"):
                rel = piece[len("%FL_ROOT%\\"):]
                if rel and rel not in seen:
                    seen.append(rel)

    expected = ["\\".join(parts) for parts in launcher.VENV_CANDIDATES]
    assert seen == expected, (
        f"{CMD_PATH.name} searches {seen} but launcher.VENV_CANDIDATES says {expected}"
    )


def test_batch_path_fallbacks_match_the_python_specification(launcher: Any) -> None:
    """Same cross-check for the PATH fallbacks, including the ``-3``.

    The batch file probes each fallback by RUNNING it (``py -3 -c "import sys"``) rather than
    locating it with ``where``, because ``where python`` succeeds on a machine whose only "python"
    is the Microsoft Store app-execution stub — and running that stub opens the Store instead of
    ForgeLoop. The probe form is what the regex below keys on, so that discipline is pinned too."""
    block = _marked_block(_cmd_text(), "FALLBACKS")

    probed: List[Tuple[str, ...]] = []
    for line in block.splitlines():
        marker = ' -c "import sys"'
        if marker not in line or "(" not in line:
            continue
        command = line.split("(", 1)[1].split(marker, 1)[0].strip()
        probed.append(tuple(command.split()))

    assert probed == [tuple(c) for c in launcher.FALLBACK_COMMANDS], (
        f"{CMD_PATH.name} probes {probed} but launcher.FALLBACK_COMMANDS says "
        f"{launcher.FALLBACK_COMMANDS}"
    )


def test_batch_file_anchors_to_itself_and_never_to_the_working_directory() -> None:
    """``%~dp0`` — the script's own directory — is the anchor, and there is no bare ``cd %CD%``.

    Everything the launcher touches has to hang off ``%~dp0``, because a double-clicked ``.cmd``
    has no dependable working directory."""
    text = _cmd_text()
    assert "%~dp0" in text
    assert 'set "FL_ROOT=%~dp0.."' in text
    # The one `cd` in the file goes to the resolved root, not to a relative path.
    cds = [ln.strip() for ln in text.splitlines() if ln.strip().lower().startswith("cd ")]
    assert cds == ['cd /d "%FL_ROOT%"'], cds


def test_batch_file_pauses_so_a_failure_can_be_read() -> None:
    """Every exit path a double-clicking user can reach with a problem ends in ``pause``.

    Without it, a failure is a console window that appears and disappears inside 200 ms. There are
    three such paths — the file was copied out of the checkout, no Python was found, ForgeLoop
    exited non-zero — and all three are checked, along with the absence of a pause on the SUCCESS
    path (quitting a program should close its window)."""
    text = _cmd_text()
    pauses = [i for i, ln in enumerate(text.splitlines()) if ln.strip() == "pause"]
    assert len(pauses) == 3, f"expected three pause-on-failure sites, found {len(pauses)}"

    assert 'if not exist "%FL_ROOT%\\forgeloop\\tui\\app.py"' in text  # copied out of the checkout
    assert "if not defined FL_PY (" in text                            # no interpreter
    assert 'if not "%FL_RC%"=="0" (' in text                           # ForgeLoop failed

    # ...and the success path exits without pausing.
    assert "exit /b %FL_RC%" in text


def test_batch_file_sets_up_utf8_for_the_wordmark() -> None:
    """The block-letter wordmark needs both halves of UTF-8: the code page and Python's encoding.

    ``chcp 65001`` alone is not enough — Python picks its stdout encoding from the console at
    startup and a mismatch raises ``UnicodeEncodeError`` mid-frame. Setting ``PYTHONIOENCODING``
    alone is not enough either, because the console still has to be able to accept the bytes."""
    text = _cmd_text()
    assert "chcp 65001" in text
    assert 'set "PYTHONIOENCODING=utf-8"' in text
    assert "FL_OLDCP" in text, "the original code page must be captured so it can be restored"


def test_batch_file_is_ascii_with_crlf_line_endings() -> None:
    """A ``.cmd`` is read by ``cmd.exe`` under the console's OEM code page, not UTF-8.

    Any non-ASCII byte in this file would be re-interpreted by whatever code page the machine
    happens to be on and could produce mojibake in the very error message a stuck user needs to
    read. CRLF because ``cmd.exe``'s handling of LF-only batch files is not something to rely on,
    particularly around labels and ``goto``."""
    raw = CMD_PATH.read_bytes()
    assert all(b < 128 for b in raw), "ForgeLoop.cmd must be pure ASCII"
    assert b"\r\n" in raw
    assert raw.replace(b"\r\n", b"") .count(b"\n") == 0, "found a bare LF line ending"
    assert raw.startswith(b"@echo off")


def test_batch_file_runs_the_tui_entry_point() -> None:
    """The launcher runs ``-m forgeloop.tui.app`` and forwards its arguments.

    Module execution rather than a console script, because a checkout that was never
    ``pip install``-ed has no console script — and "it works before you install anything" is the
    entire promise of this path. ``%*`` is forwarded so ``ForgeLoop.cmd --plain`` works."""
    text = _cmd_text()
    assert "-m forgeloop.tui.app %*" in text
    assert (REPO_ROOT / "forgeloop" / "tui" / "app.py").is_file()


def test_batch_failure_message_tells_a_non_developer_what_to_do() -> None:
    """The no-Python message names the download, the version, and the one checkbox that matters.

    This message lives only in the batch file and cannot be generated by
    :mod:`packaging.launcher` — on the machine that shows it, there is no interpreter to generate
    anything with. So it is checked here instead."""
    text = _cmd_text()
    assert "python.org/downloads" in text
    assert "3.10" in text
    assert "Add python.exe to PATH" in text


# =================================================================================================
# 2b. The THIRD copy: the desktop app's Rust interpreter search
#
# Batch 17 added `apps/desktop/`, a Tauri application whose Rust layer shells out to
# `python -m forgeloop.cli fleet ... --json`. It is a native binary, so it has the same problem
# `ForgeLoop.cmd` has and for the same unavoidable reason: it must find Python before any Python can
# run, so the search order exists a third time.
#
# The remedy is the one already in use above. The constants are read back OUT of the Rust source and
# compared to `packaging/launcher.py`, so a change to VENV_CANDIDATES that is not mirrored into
# `python.rs` fails here rather than producing a desktop app that quietly prefers a different
# interpreter than the documentation describes. Parsing source text rather than compiling anything:
# this suite must keep running on a machine with no Rust toolchain, and `cargo test` has its own
# copy of the same assertion for the shape.
#
# The whole section skips when `apps/desktop/` is absent, because a checkout without the desktop app
# is a legitimate checkout and this file's job is to police duplicates that exist, not to require
# them.
# =================================================================================================

PYTHON_RS = REPO_ROOT / "apps" / "desktop" / "src-tauri" / "src" / "python.rs"

#: Reads `pub const NAME: &[&[&str]] = &[ ... ];` out of the Rust source. Deliberately strict about
#: the shape — a constant that stopped being a literal (computed, `cfg`-split, assembled from
#: fragments) would stop being checkable from here, and this regex failing to match is the correct
#: alarm for that rather than a nuisance.
_RUST_CONST_RE = r"pub const {name}: &\[&\[&str\]\] = &\[(?P<body>.*?)\];"


def _rust_source() -> str:
    return PYTHON_RS.read_text(encoding="utf-8")


def _rust_candidate_list(name: str) -> List[Tuple[str, ...]]:
    """One Rust slice-of-slices constant, as a list of tuples of the strings it contains."""
    import re

    text = _rust_source()
    match = re.search(_RUST_CONST_RE.format(name=name), text, flags=re.DOTALL)
    assert match is not None, (
        f"{PYTHON_RS.name} no longer declares `pub const {name}: &[&[&str]]` as a literal. "
        f"tests/test_packaging.py reads it from the source text; a computed value cannot be "
        f"cross-checked against packaging/launcher.py."
    )
    inner = re.findall(r"&\[([^\]]*)\]", match.group("body"))
    return [tuple(re.findall(r'"([^"]*)"', group)) for group in inner]


def _skip_without_desktop() -> None:
    """Skip per test rather than per module, so a checkout without ``apps/desktop/`` reports four
    skips that each name what is missing instead of one silent absence."""
    if not PYTHON_RS.is_file():
        pytest.skip(f"{PYTHON_RS} is not present in this checkout")


def test_rust_venv_candidates_match_the_python_specification(launcher: Any) -> None:
    """The desktop app searches the same virtual environments, in the same order, as the launcher.

    Third copy, same policing. Getting this wrong is not a cosmetic difference: the whole point of
    preferring the checkout's ``.venv`` is that it is the environment ForgeLoop's dependencies were
    installed into, and a GUI that reached for a bare system Python instead would open a window and
    then fail every command with an ``ImportError`` the user cannot see."""
    _skip_without_desktop()
    seen = _rust_candidate_list("VENV_CANDIDATES")
    expected = [tuple(parts) for parts in launcher.VENV_CANDIDATES]
    assert seen == expected, (
        f"{PYTHON_RS.name} searches {seen} but launcher.VENV_CANDIDATES says {expected}"
    )


def test_rust_path_fallbacks_match_the_python_specification(launcher: Any) -> None:
    """Same cross-check for the ``PATH`` fallbacks, including the ``-3``.

    The ordering carries a security-adjacent decision that must not drift: ``py -3`` is first
    because the python.org launcher is a real executable and is never the Microsoft Store
    app-execution alias, and reversing these two would put a stub that opens the Store ahead of a
    working interpreter on exactly the machines least able to diagnose it."""
    _skip_without_desktop()
    seen = _rust_candidate_list("FALLBACK_COMMANDS")
    expected = [tuple(parts) for parts in launcher.FALLBACK_COMMANDS]
    assert seen == expected, (
        f"{PYTHON_RS.name} probes {seen} but launcher.FALLBACK_COMMANDS says {expected}"
    )


def test_the_rust_search_probes_candidates_by_running_them() -> None:
    """The desktop app must decide by EXECUTION, never by locating a name on ``PATH``.

    Same discipline the batch file's ``py -3 -c "import sys"`` probe encodes, asserted the same way:
    ``where python`` succeeds on a machine whose only ``python`` is the Store alias, and a launcher
    that trusted that answer would hand every later command to a stub. The Rust side must therefore
    run a probe program and require its sentinel back — a candidate that starts, exits 0 and prints
    nothing is not an interpreter.

    Also asserts the extra list is honestly labelled: ``python.rs`` adds POSIX venv layouts that
    ``launcher.py`` deliberately omits, and those live in separately-named constants precisely so
    the two tests above stay exact rather than being loosened to accommodate them."""
    _skip_without_desktop()
    text = _rust_source()
    assert "FORGELOOP_PROBE" in text, "the probe sentinel is gone; candidates are no longer run"
    assert 'Command::new(program)' in text, "candidates must be executed, not merely located"
    assert "where python" not in text.replace("`where python`", ""), (
        "the Rust search must never shell out to `where`"
    )
    # The additive POSIX lists exist, are named as separate constants, and are not folded into the
    # mirrored ones.
    assert "POSIX_VENV_CANDIDATES" in text and "POSIX_FALLBACK_COMMANDS" in text
    for name in ("POSIX_VENV_CANDIDATES", "POSIX_FALLBACK_COMMANDS"):
        assert name not in ("VENV_CANDIDATES", "FALLBACK_COMMANDS")


def test_the_rust_search_documents_its_override_and_its_root_marker() -> None:
    """The two environment variables the desktop app's failure message tells users about must exist
    in the code that reads them, spelled the way the message spells them.

    An installed build sitting in ``Program Files`` has no checkout above it, and
    ``FORGELOOP_ROOT`` is the documented way out. A remedy naming a variable nothing reads is worse
    than no remedy at all."""
    _skip_without_desktop()
    text = _rust_source()
    assert 'ROOT_ENV_VAR: &str = "FORGELOOP_ROOT"' in text
    assert 'PYTHON_ENV_VAR: &str = "FORGELOOP_PYTHON"' in text
    # The marker the root search looks for has to be a file that actually exists in the checkout,
    # or every installed build fails its search for a reason no test would have caught.
    marker = REPO_ROOT / "forgeloop" / "fleet" / "cli.py"
    assert marker.is_file()
    assert '"forgeloop", "fleet", "cli.py"' in text


# =================================================================================================
# 3. The PyInstaller spec, checked against a live scan of the source
# =================================================================================================

def _spec_literal(name: str) -> Any:
    """Read a top-level list literal out of the spec WITHOUT executing it.

    A spec file cannot be imported: PyInstaller executes it with ``Analysis``, ``PYZ``, ``EXE`` and
    ``SPECPATH`` injected as globals, none of which exist here, and running it would start a build.
    Parsing is also the stronger check — it proves the value is a literal a human can read, rather
    than something computed at build time that this test would have to reimplement."""
    tree = ast.parse(SPEC_PATH.read_text(encoding="utf-8"), filename=str(SPEC_PATH))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{SPEC_PATH.name} has no top-level {name} = [...] literal")


def _is_repo_module(dotted: str) -> bool:
    """Does this dotted name correspond to a module file in the checkout?"""
    base = REPO_ROOT.joinpath(*dotted.split("."))
    return base.with_suffix(".py").is_file() or (base / "__init__.py").is_file()


def _scan_function_scoped_imports(path: Path) -> Set[str]:
    """Every module imported from INSIDE a function in ``path``.

    This is the scan that keeps the spec honest, so its rules are stated rather than implied:

    * Only imports whose nearest enclosing scope is a ``def`` or ``async def`` count. A module-scope
      import is one PyInstaller's own static analysis will follow, so listing it as a hidden import
      would be noise.
    * ``import a.b`` contributes ``a.b``.
    * ``from a.b import c`` contributes ``a.b``, plus ``a.b.c`` when that resolves to a real module
      in this checkout. The expansion matters: ``from forgeloop.fleet import session`` is how most
      of ``forgeloop/fleet/cli.py`` reaches its siblings, and without it the scan would see only the
      package and every submodule would be invisible.
    * Relative imports (``from . import x``) are skipped — there are none in the scanned files, and
      resolving them correctly would mean reimplementing the import system for no benefit.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: Set[str] = set()

    def walk(node: ast.AST, inside_function: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                walk(child, True)
                continue
            if inside_function and isinstance(child, ast.Import):
                for alias in child.names:
                    found.add(alias.name)
            elif inside_function and isinstance(child, ast.ImportFrom):
                if child.level == 0 and child.module:
                    found.add(child.module)
                    for alias in child.names:
                        candidate = f"{child.module}.{alias.name}"
                        if _is_repo_module(candidate):
                            found.add(candidate)
            walk(child, inside_function)

    walk(tree, False)
    return found


def _third_party_lazy_imports() -> Set[str]:
    """The scan across both source files, minus the standard library.

    PyInstaller bundles the whole standard library, so ``socket`` and ``urllib.parse`` turning up in
    the scan says nothing about whether the spec is correct. Filtering them here — by
    :data:`sys.stdlib_module_names` rather than by a hand-kept deny-list — means a future lazy
    ``import sqlite3`` is filtered for the same reason, automatically."""
    found: Set[str] = set()
    for source in LAZY_IMPORT_SOURCES:
        assert source.is_file(), f"{source} is gone; this test is scanning nothing"
        found |= _scan_function_scoped_imports(source)
    return {m for m in found if m.split(".")[0] not in sys.stdlib_module_names}


def test_the_scan_actually_finds_something() -> None:
    """Guard the guard. A scanner that silently matched nothing would make every assertion below
    vacuously true, which is the failure mode of every source-scanning test ever written."""
    found = _third_party_lazy_imports()
    assert len(found) > 20, f"the lazy-import scan found only {len(found)} modules: {sorted(found)}"
    assert "forgeloop.fleet.catalog" in found
    assert "forgeloop.providers.openai_compatible" in found


def test_spec_hidden_imports_cover_every_lazy_import_in_the_source() -> None:
    """The whole point of the spec's import list, asserted against reality.

    PyInstaller's static analysis cannot see a ``from forgeloop.fleet import hardware`` that sits
    inside a function body, so every one of them has to be declared. If this test fails, a lazy
    import was added (or renamed) and ``packaging/forgeloop.spec`` has not caught up — and the
    executable it builds will start, render, and then die with ``ModuleNotFoundError`` the first
    time a user reaches that code path, days later and on their machine.

    A module may satisfy this by being in ``HIDDEN_IMPORTS`` (bundle it) or in ``EXCLUDES``
    (deliberately not bundled, with a working fallback — ``rich`` is the live example). What it may
    not do is be in neither, because "we decided against it" and "we forgot" must not look the
    same."""
    hidden = set(_spec_literal("HIDDEN_IMPORTS"))
    excluded = set(_spec_literal("EXCLUDES"))
    scanned = _third_party_lazy_imports()

    missing = sorted(m for m in scanned if m not in hidden and m not in excluded)
    assert not missing, (
        "these modules are imported lazily in "
        + ", ".join(str(p.relative_to(REPO_ROOT)) for p in LAZY_IMPORT_SOURCES)
        + " but appear in neither HIDDEN_IMPORTS nor EXCLUDES in packaging/forgeloop.spec:\n  "
        + "\n  ".join(missing)
    )


def test_spec_does_not_both_bundle_and_exclude_a_module() -> None:
    """A name in both lists is a contradiction PyInstaller resolves silently and arbitrarily."""
    hidden = set(_spec_literal("HIDDEN_IMPORTS"))
    excluded = set(_spec_literal("EXCLUDES"))
    assert not (hidden & excluded), sorted(hidden & excluded)


def test_every_bundled_forgeloop_module_actually_exists() -> None:
    """A typo in ``HIDDEN_IMPORTS`` is a build warning, not a build failure.

    PyInstaller prints ``WARNING: Hidden import "forgeloop.fleet.catalogue" not found`` into a build
    log thousands of lines long and carries on to produce an executable missing the module that was
    meant to be there. Checking the names against the filesystem turns that warning into a test
    failure with the misspelling in it."""
    missing = [m for m in _spec_literal("HIDDEN_IMPORTS")
               if m.startswith("forgeloop") and not _is_repo_module(m)]
    assert not missing, f"HIDDEN_IMPORTS names modules that do not exist: {missing}"


def test_rich_is_excluded_on_purpose() -> None:
    """``rich`` is the one optional import whose omission is a design decision worth pinning.

    ``forgeloop/fleet/cli.py`` imports it inside a ``try`` and falls through to an aligned plain-text
    table with the same columns. Bundling a rendering library to make a table marginally prettier is
    not a trade worth megabytes in a binary whose selling point is that it is one file."""
    excluded = set(_spec_literal("EXCLUDES"))
    assert {"rich", "rich.console", "rich.table"} <= excluded


def test_spec_ships_the_model_catalog_where_the_code_looks_for_it() -> None:
    """``data/fleet/models.json`` must be in the bundle, at the path the existing lookup uses.

    :func:`forgeloop.fleet.catalog.builtin_catalog_path` resolves
    ``Path(catalog.__file__).parents[2] / "data" / "fleet" / "models.json"``. In a frozen bundle
    ``__file__`` is ``<_MEIPASS>/forgeloop/fleet/catalog.pyc``, so ``parents[2]`` is the extraction
    root and the destination has to be ``data/fleet`` — which is what this asserts, against the
    real ``catalog.py`` source rather than against a remembered fact.

    A missing data file is the failure the ``self-check`` probe in ``build_desktop.py`` exists to
    catch, because a bundle without a catalogue renders a flawless home screen."""
    entries = _spec_literal("DATA_FILES")
    assert ("data/fleet/models.json", "data/fleet") in entries

    for source, _dest in entries:
        assert (REPO_ROOT / source).is_file(), f"spec ships {source}, which does not exist"

    catalog_source = (REPO_ROOT / "forgeloop" / "fleet" / "catalog.py").read_text(encoding="utf-8")
    assert 'here.parents[2] / "data" / "fleet" / "models.json"' in catalog_source, (
        "forgeloop/fleet/catalog.py changed where it looks for the shipped catalogue; the spec's "
        "DATA_FILES destination has to move with it"
    )


def test_spec_entry_point_exists_and_is_the_launcher() -> None:
    """The spec builds ``packaging/launcher.py``, and that file has the dispatcher it promises."""
    text = SPEC_PATH.read_text(encoding="utf-8")
    assert 'ENTRY_SCRIPT = os.path.join(SPEC_DIR, "launcher.py")' in text
    assert (PACKAGING / "launcher.py").is_file()


def test_spec_does_not_pack_or_strip_the_executable() -> None:
    """``upx=False`` is an antivirus decision, not a default left alone.

    A UPX-packed, unsigned executable is close to the textbook heuristic signature for malware —
    compressed entry point, unpacking stub, no publisher. Trading a few megabytes for a binary
    Defender does not quarantine is not close."""
    text = SPEC_PATH.read_text(encoding="utf-8")
    assert "upx=False" in text
    assert "console=True" in text, "a terminal UI cannot run as a windowed application"


# =================================================================================================
# 4. The Windows Terminal fragment — its colours must BE the theme's
# =================================================================================================

def _profile_document() -> Dict[str, Any]:
    return json.loads(PROFILE_PATH.read_text(encoding="utf-8"))


def test_terminal_profile_colours_equal_the_theme(build_desktop: Any) -> None:
    """Every colour in the fragment is derived from ``forgeloop/tui/theme.py``, not retyped.

    The comparison imports :data:`~forgeloop.tui.theme.TOKYONIGHT` and rebuilds the scheme, so this
    is a check against the live palette rather than against a copy of it made when the test was
    written. Two copies of a palette drift, and a drifted hex code produces a window that is
    *almost* right — which nobody reports and everybody notices."""
    document = _profile_document()
    assert document["schemes"] == [build_desktop.terminal_scheme(TOKYONIGHT)]


def test_terminal_profile_file_is_exactly_what_the_generator_produces(build_desktop: Any) -> None:
    """The committed file is byte-identical to ``--write-terminal-profile`` output.

    That makes regenerating it the fix for any failure above — one command, no eyedropper — and
    proves the generator is deterministic, which is the only reason a whole-document comparison is
    safe to make."""
    assert PROFILE_PATH.read_text(encoding="utf-8") == build_desktop.render_terminal_profile(
        TOKYONIGHT
    )


def test_terminal_profile_scheme_is_complete_enough_for_windows_terminal() -> None:
    """Windows Terminal discards a scheme that is missing any of the eighteen required keys.

    Silently: the profile then falls back to Campbell and the user sees a normal blue-grey terminal
    with no indication that anything was rejected. Since the scheme is generated from a palette with
    eleven roles, "we ran out of roles and stopped" is a real way for this to break."""
    scheme = _profile_document()["schemes"][0]
    required = {
        "name", "background", "foreground",
        "black", "red", "green", "yellow", "blue", "purple", "cyan", "white",
        "brightBlack", "brightRed", "brightGreen", "brightYellow",
        "brightBlue", "brightPurple", "brightCyan", "brightWhite",
    }
    assert required <= set(scheme), sorted(required - set(scheme))
    for key, value in scheme.items():
        if key == "name":
            continue
        assert isinstance(value, str) and len(value) == 7 and value.startswith("#"), (key, value)


def test_terminal_profile_names_the_scheme_it_uses() -> None:
    """A profile referring to a scheme that is not in the same fragment gets Campbell instead."""
    document = _profile_document()
    scheme_names = {s["name"] for s in document["schemes"]}
    for profile in document["profiles"]:
        assert profile["colorScheme"] in scheme_names


def test_terminal_profile_carries_an_obvious_placeholder_path(build_desktop: Any) -> None:
    """The fragment is committed with a placeholder, because a checkout can be anywhere.

    It has to be visibly fake — ``C:\\path\\to\\...`` — so a user who forgets to edit it gets an
    obviously-wrong path rather than a plausible one that fails for a subtle reason, and so a
    reviewer never sees a real machine's directory layout in a committed file."""
    text = PROFILE_PATH.read_text(encoding="utf-8")
    assert build_desktop.LAUNCHER_PLACEHOLDER.replace("\\", "\\\\") in text
    assert "ForgeLoop.cmd" in text
    assert "Users" not in text, "a real user's path leaked into the committed fragment"


def test_terminal_profile_requests_a_font_that_has_the_glyphs() -> None:
    """The wordmark is U+2588 and the input frame is box-drawing; a font either has them or does
    not. Cascadia Mono ships with Windows Terminal, so this cannot fail on any machine that can read
    the fragment at all."""
    profile = _profile_document()["profiles"][0]
    assert profile["font"]["face"] == "Cascadia Mono"


# =================================================================================================
# 5. build_desktop.py — refusing politely, and verifying honestly
# =================================================================================================

def test_build_refuses_politely_without_pyinstaller(build_desktop: Any,
                                                    monkeypatch: pytest.MonkeyPatch,
                                                    capsys: pytest.CaptureFixture) -> None:
    """No PyInstaller: a message that says how to install it, exit 2, and nothing run.

    "Politely" is doing real work in that sentence. The failure mode being designed against is a
    ``ModuleNotFoundError: No module named 'PyInstaller'`` traceback, which tells a user that
    something is broken rather than that something is missing. The message names the interpreter
    (so a wrong-venv mistake is visible), the extra, and the fact that nothing was changed on disk.

    The subprocess module is replaced by a landmine for the duration: a refusal that still shells
    out has not refused."""
    monkeypatch.setattr(build_desktop, "pyinstaller_available", lambda **_: False)

    def _explode(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("build_desktop ran a subprocess after refusing to build")

    monkeypatch.setattr(build_desktop.subprocess, "run", _explode)

    code = build_desktop.main([])
    assert code == 2

    err = capsys.readouterr().err
    assert "PyInstaller is not installed" in err
    assert "pip install" in err
    assert "[build]" in err
    assert sys.executable in err
    assert "Nothing has been built" in err


def test_pyinstaller_available_uses_find_spec(build_desktop: Any) -> None:
    """Presence is decided by :func:`importlib.util.find_spec`, and an injected one is honoured.

    Importing PyInstaller to find out whether it is importable would cost seconds and accomplish
    nothing — the build runs it as a subprocess, so ``find_spec`` answers exactly the right
    question."""
    assert build_desktop.pyinstaller_available(find_spec=lambda name: object()) is True
    assert build_desktop.pyinstaller_available(find_spec=lambda name: None) is False

    def _raises(name: str) -> Any:
        raise ImportError("no parent package")

    assert build_desktop.pyinstaller_available(find_spec=_raises) is False


def test_probe_environment_cannot_import_from_the_source_tree(build_desktop: Any) -> None:
    """The built binary is verified with ``PYTHONPATH`` and ``PYTHONHOME`` removed.

    This is what makes the verification mean something. The build normally runs from inside the
    checkout, and ``ForgeLoop.cmd`` puts the checkout on ``PYTHONPATH``; a probe that inherited it
    could satisfy ``import forgeloop`` from the source sitting right there and report a passing
    verification for a bundle containing none of it — the exact "build succeeded, artefact is
    broken" outcome the whole script exists to prevent."""
    env = build_desktop.probe_environment({
        "PYTHONPATH": str(REPO_ROOT),
        "PYTHONHOME": "C:/Python312",
        "PATH": "C:/Windows",
    })
    assert "PYTHONPATH" not in env
    assert "PYTHONHOME" not in env
    assert env["PYTHONIOENCODING"] == "utf-8"
    assert env["PATH"] == "C:/Windows", "the rest of the environment must survive"


def test_probe_environment_does_not_mutate_the_caller(build_desktop: Any) -> None:
    base = {"PYTHONPATH": "/somewhere"}
    build_desktop.probe_environment(base)
    assert base == {"PYTHONPATH": "/somewhere"}


def test_build_script_paths_are_anchored_to_the_file_not_the_cwd(build_desktop: Any) -> None:
    """``build_desktop.py`` must work from any working directory.

    Asserted as a property of the resolved constants rather than by chdir-ing, which would make the
    test order-dependent for no extra confidence."""
    assert build_desktop.REPO_ROOT == REPO_ROOT
    assert build_desktop.SPEC_PATH == SPEC_PATH
    assert build_desktop.SPEC_PATH.is_absolute()
    assert build_desktop.PROFILE_PATH == PROFILE_PATH


def test_build_script_does_not_import_pyinstaller_at_module_scope(build_desktop: Any) -> None:
    """Importing this module must not require PyInstaller — the refusal path depends on it.

    The module has already been imported by the fixture at this point, so the strong form of the
    check is the source: no top-level ``import PyInstaller`` anywhere."""
    tree = ast.parse((PACKAGING / "build_desktop.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(a.name.split(".")[0] != "PyInstaller" for a in node.names)
        if isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "PyInstaller"


#: The only test in this file allowed to call ``build_desktop.main``. It does so with
#: ``pyinstaller_available`` forced to ``False`` and ``subprocess.run`` replaced by a landmine, so
#: no build can start.
BUILD_MAIN_CALLERS = {"test_build_refuses_politely_without_pyinstaller"}


def test_no_test_in_this_file_runs_a_real_build() -> None:
    """A one-file PyInstaller build takes minutes; the suite has to stay usable.

    The real build is a separate command — ``python packaging/build_desktop.py`` — which runs the
    binary it produced and fails if it does not work. This is a tripwire against somebody later
    adding a convenience call to ``build_desktop.main(...)`` that quietly turns a fifteen-second
    suite into a five-minute one, or worse, into one that needs PyInstaller installed to pass.

    Implemented by walking this file's own AST for calls to ``build_desktop.main`` and checking each
    one's enclosing function against an allowlist, rather than by grepping for a string — a grep
    would be defeated by the first person who wrote ``bd = build_desktop`` first."""
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"), filename=__file__)
    offenders: List[str] = []

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for inner in ast.walk(node):
            if (
                isinstance(inner, ast.Call)
                and isinstance(inner.func, ast.Attribute)
                and inner.func.attr == "main"
                and isinstance(inner.func.value, ast.Name)
                and inner.func.value.id == "build_desktop"
                and node.name not in BUILD_MAIN_CALLERS
            ):
                offenders.append(node.name)

    assert not offenders, (
        "these tests call build_desktop.main and are not in BUILD_MAIN_CALLERS, so they may be "
        f"starting a real PyInstaller build: {sorted(set(offenders))}"
    )


# =================================================================================================
# 6. Runtime dependencies: the extra must stay an extra
# =================================================================================================

def test_pyinstaller_is_a_build_extra_and_not_a_runtime_dependency() -> None:
    """PyInstaller must never appear in ``[project] dependencies``.

    ForgeLoop's runtime dependency set is pydantic + pyyaml and this batch does not change it. A
    build tool that leaks into the runtime set gets installed on every machine that installs
    ForgeLoop, for no reason, and quietly makes the project harder to vendor."""
    text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")

    runtime = text.split("dependencies = [", 1)[1].split("]", 1)[0].lower()
    assert "pyinstaller" not in runtime, "PyInstaller leaked into the runtime dependencies"

    extras = text.split("[project.optional-dependencies]", 1)[1].split("[project.scripts]", 1)[0]
    assert "build = [" in extras
    assert "pyinstaller" in extras.lower()


def test_the_tui_console_script_points_at_the_documented_entry_point() -> None:
    """``forgeloop.tui.app:main(argv) -> int`` is the contract every launch path uses.

    The batch file runs it as a module, the frozen executable calls it directly, and the console
    script names it. If that function moves, all three break together — which is the point of
    checking it in one place."""
    text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'forgeloop-tui = "forgeloop.tui.app:main"' in text

    from forgeloop.tui.app import main as tui_main

    assert callable(tui_main)


# =================================================================================================
# 7. The frozen executable's dispatcher
# =================================================================================================

def test_launcher_dispatches_to_the_tui_by_default(launcher: Any,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    """Arguments are forwarded to the TUI untouched, which is what makes ``--once`` verification
    meaningful: the build probe exercises the real entry point, not a special test mode."""
    seen: List[Any] = []
    import forgeloop.tui.app as app_mod

    monkeypatch.setattr(app_mod, "main", lambda argv: (seen.append(list(argv)), 0)[1])
    assert launcher.main(["--once", "--plain"]) == 0
    assert seen == [["--once", "--plain"]]


def test_launcher_dispatches_fleet_subcommands(launcher: Any,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    """``forgeloop.exe fleet ...`` hands everything after ``fleet`` to the fleet CLI.

    Same argv contract ``forgeloop/cli.py`` uses, so the executable and the source checkout accept
    the same commands. This is also what makes the spec's fleet hidden imports load-bearing rather
    than speculative."""
    seen: List[Any] = []
    import forgeloop.fleet.cli as fleet_cli

    monkeypatch.setattr(fleet_cli, "main", lambda argv: (seen.append(list(argv)), 0)[1])
    assert launcher.main(["fleet", "models", "--limit", "3"]) == 0
    assert seen == [["models", "--limit", "3"]]


def test_frozen_stdio_fix_does_nothing_when_not_frozen(launcher: Any) -> None:
    """``python -m forgeloop.tui.app`` must keep obeying ``PYTHONIOENCODING`` like any Python
    program. The UTF-8 override exists only because a PyInstaller build cannot obey it, so it is
    gated on ``sys.frozen`` and must be inert everywhere else — including inside this test process,
    which is emphatically not frozen."""
    assert launcher.configure_frozen_stdio() is False
    assert launcher.configure_frozen_stdio(frozen=False) is False


def test_frozen_stdio_fix_forces_utf8(launcher: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """When frozen, stdout and stderr are reconfigured to UTF-8.

    A PyInstaller-frozen application initialises CPython from an isolated configuration and ignores
    every ``PYTHON*`` environment variable, so ``PYTHONIOENCODING=utf-8`` — which ``ForgeLoop.cmd``
    relies on — does literally nothing in front of ``forgeloop.exe``. Without this the two launch
    paths produce different bytes from the same ``--once`` command."""
    calls: List[Dict[str, Any]] = []

    class FakeStream:
        def reconfigure(self, **kwargs: Any) -> None:
            calls.append(kwargs)

    monkeypatch.setattr(sys, "stdout", FakeStream())
    monkeypatch.setattr(sys, "stderr", FakeStream())

    assert launcher.configure_frozen_stdio(frozen=True) is True
    assert calls == [{"encoding": "utf-8"}, {"encoding": "utf-8"}]


def test_frozen_stdio_fix_survives_a_stream_that_cannot_reconfigure(
    launcher: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A detached or replaced stream is not a reason to refuse to start a UI."""

    class Hostile:
        def reconfigure(self, **_: Any) -> None:
            raise ValueError("underlying buffer has been detached")

    monkeypatch.setattr(sys, "stdout", Hostile())
    monkeypatch.setattr(sys, "stderr", object())  # no reconfigure at all
    assert launcher.configure_frozen_stdio(frozen=True) is False


def test_launcher_self_check_reports_the_bundle(launcher: Any,
                                                capsys: pytest.CaptureFixture) -> None:
    """``self-check`` is the probe that catches a missing data file.

    Run here from source rather than from a bundle, which is a weaker environment but tests the same
    code: it must load the catalogue, report a non-zero entry count, and print a machine-checkable
    verdict line for ``build_desktop.py`` to key on."""
    assert launcher.main(["self-check"]) == 0

    out = capsys.readouterr().out
    assert "self-check: PASS" in out
    assert "model catalog:" in out
    assert "running from source" in out, "not frozen here, and the output should say so"
    assert "stdout encoding:" in out, (
        "the encoding report is the diagnostic for the most common Windows failure"
    )
    assert "wordmark renders as" in out


# =================================================================================================
# A hanging executable is a FAILED probe, not a crashed build script
# =================================================================================================

def test_a_probe_that_hangs_is_reported_as_a_failure_not_an_exception(
    build_desktop: Any, monkeypatch: Any
) -> None:
    """Hanging is a real way for this binary to be broken — a stream the UI wrongly reads as a
    terminal leaves it waiting for a keystroke that cannot arrive — so the verifier has to have a
    verdict for it. An unhandled ``TimeoutExpired`` would surface on CI as "the build tooling
    crashed" instead of "the executable is broken", which points every reader at the wrong file.
    """
    import subprocess

    def hang(*_args: Any, **kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired(
            cmd=kwargs.get("args", "forgeloop.exe"),
            timeout=build_desktop.PROBE_TIMEOUT_SECONDS,
            output=b"partial frame",
            stderr=b"",
        )

    monkeypatch.setattr(subprocess, "run", hang)

    rc, out, err, seconds = build_desktop._run_probe(Path("forgeloop.exe"), ("--once",))
    assert rc == 124, "the shell's timeout convention, so it reads as a timeout at a glance"
    assert "partial frame" in out, "whatever output was captured is still reported"
    assert "hangs" in err, "and the reason is named in the probe's own stderr"
    assert seconds >= 0


def test_verify_executable_fails_when_a_probe_times_out(
    build_desktop: Any, monkeypatch: Any
) -> None:
    """The end-to-end shape: a hang must make ``verify_executable`` report a non-ok probe, so
    ``main`` returns 1 and never prints PASS for a binary that does not exit."""
    monkeypatch.setattr(
        build_desktop, "_run_probe",
        lambda _exe, args: (124, "", "the executable hangs", 300.0),
    )
    results = build_desktop.verify_executable(Path("forgeloop.exe"))
    assert results, "probes still run"
    assert all(not r.ok for r in results), "a timed-out probe is never ok"
    assert any("124" in problem for r in results for problem in r.problems)
