"""How ForgeLoop gets STARTED — the two launch paths, and the one piece of logic they share.

There are exactly two ways a person who does not own a terminal habit can start ForgeLoop, and this
module is the Python half of both:

``ForgeLoop.cmd``
    A batch file the user double-clicks in Explorer. It has to find a Python interpreter before it
    can run any Python at all, so the *search itself* is written in batch — but the SEARCH ORDER is
    a decision, not an implementation detail, and a decision that lives only inside a ``.cmd`` file
    is a decision nobody can test. :func:`resolve_interpreter` is that decision, expressed as a pure
    function over an injected filesystem, and ``tests/test_packaging.py`` cross-checks the batch
    file's candidate list against :data:`VENV_CANDIDATES` and :data:`FALLBACK_COMMANDS` so the two
    copies cannot drift in silence. That cross-check is the whole reason this function exists: it is
    not called at launch time (nothing Python is running yet), it is the executable specification
    that the batch file is measured against.

``forgeloop.exe``
    A one-file PyInstaller build. :func:`main` is its entry point — it is the script named by
    ``packaging/forgeloop.spec``, and it is deliberately thin: three branches and no logic of its
    own, because a frozen entry point is the one piece of code that cannot be exercised by the test
    suite without a multi-minute build. Its one act of setup is
    :func:`configure_frozen_stdio`, which does for the executable what ``ForgeLoop.cmd``'s
    ``PYTHONIOENCODING=utf-8`` does for the source path — necessary because a frozen build ignores
    every ``PYTHON*`` environment variable and so cannot be configured from outside.

**Why one module for both.** The alternative was two files, one of which would have been four lines
long. They share a subject — "what happens between a double-click and a rendered frame" — and
keeping them together means the README has one file to point at.

**Import cost.** Module scope is stdlib-only and side-effect-free: nothing under ``forgeloop`` is
imported until :func:`main` actually dispatches. That matters twice. It lets the test import this
module to exercise :func:`resolve_interpreter` without dragging in pydantic, and it keeps the frozen
executable's startup from unpacking the fleet on a run that only wants to draw the home screen.

**What this module does NOT do.** It does not activate a virtual environment (it runs the venv's
``python.exe`` directly, which is equivalent for every purpose that matters and does not require a
shell), it does not install anything, and it does not touch ``forgeloop/cli.py``. Wiring the TUI
into the main CLI is a later pass; ``forgeloop.tui.app.main(argv) -> int`` is the only contract this
file depends on.
"""
from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple

__all__ = [
    "VENV_CANDIDATES",
    "FALLBACK_COMMANDS",
    "Interpreter",
    "repo_root_from_script",
    "resolve_interpreter",
    "configure_frozen_stdio",
    "main",
]


# =================================================================================================
# The interpreter search
# =================================================================================================

#: Interpreters to look for INSIDE the checkout, in priority order, as path components relative to
#: the repository root. The repo's own ``.venv`` wins because it is the environment the developer
#: installed ForgeLoop's dependencies into; a system Python that happens to be first on ``PATH``
#: would fail at ``import yaml`` and the user would get a traceback instead of a UI.
#:
#: ``venv`` (no dot) is second because it is the other name people give the same directory, and
#: guessing wrong there costs a user their entire first impression of the tool.
#:
#: Only ``Scripts\python.exe`` layouts are listed, and that is a deliberate omission rather than an
#: oversight: ``ForgeLoop.cmd`` is a Windows batch file, and a POSIX venv's ``bin/python`` in the
#: same checkout would be an ELF binary that ``cmd.exe`` cannot execute. On Linux and macOS the
#: launcher is ``python -m forgeloop.tui.app``, which needs no discovery at all.
VENV_CANDIDATES: Tuple[Tuple[str, ...], ...] = (
    (".venv", "Scripts", "python.exe"),
    ("venv", "Scripts", "python.exe"),
)

#: Interpreters to look for on ``PATH`` when the checkout has no virtual environment, in priority
#: order. ``py -3`` first because the Windows launcher is installed by every python.org installer,
#: resolves to a real interpreter, and is never the Microsoft Store app-execution stub. Bare
#: ``python`` second because it is what a conda or Store install leaves behind.
#:
#: A ForgeLoop started this way is running against whatever packages that interpreter happens to
#: have, which may not include ``pydantic`` and ``pyyaml``. That is a worse launch than the venv
#: path and the batch file says so when it fails — but it is a far better *attempt* than refusing to
#: start on a machine where the checkout was never ``pip install``-ed.
FALLBACK_COMMANDS: Tuple[Tuple[str, ...], ...] = (
    ("py", "-3"),
    ("python",),
)


@dataclass(frozen=True)
class Interpreter:
    """A resolved way to run Python, and where it came from.

    ``argv`` is the command prefix — ``[python_exe]`` or ``["py", "-3"]`` — to which the caller
    appends ``-m forgeloop.tui.app`` and the user's arguments. It is a prefix rather than a single
    path precisely because ``py -3`` is two words, and a resolver that returned only a path could
    not express it.

    ``kind`` is ``"venv"`` for an interpreter found inside the checkout and ``"path"`` for one found
    on ``PATH``; ``detail`` is the human-readable provenance the launcher can print when someone
    asks why ForgeLoop is using the Python it is using. Neither is load-bearing for execution — they
    exist so a support conversation is one line long instead of twenty.
    """

    argv: Tuple[str, ...]
    kind: str
    detail: str


def repo_root_from_script(script_dir: str) -> str:
    """The repository root, given the directory the launcher script sits in.

    ``ForgeLoop.cmd`` lives in ``packaging/``, so the root is its parent — and the whole point is
    that this is computed from the SCRIPT's location (``%~dp0`` in batch) and never from the current
    working directory. Explorer starts a double-clicked ``.cmd`` with the working directory set to
    the script's folder *usually*, but "usually" is not a specification: a shortcut can set any
    "Start in" directory it likes, and a ``.cmd`` launched from a network share can start in
    ``C:\\Windows\\system32``. Every path in both launchers is anchored here.

    Returns an absolute, normalised path. Does not check that anything exists — that is the caller's
    job, and it wants to report the path it looked at.
    """
    return os.path.abspath(os.path.join(script_dir, os.pardir))


def resolve_interpreter(
    repo_root: str,
    *,
    exists: Optional[Callable[[str], bool]] = None,
    which: Optional[Callable[[str], Optional[str]]] = None,
) -> Optional[Interpreter]:
    """Pick the interpreter ``ForgeLoop.cmd`` should run, or ``None`` when there is none.

    ``None`` carries no message, deliberately. The text a user reads when no Python exists has to be
    printed by ``ForgeLoop.cmd`` itself — on that machine there is no interpreter available to print
    anything with — so keeping a second copy of it here, reachable by nothing, would be exactly the
    kind of duplicate that goes stale unnoticed.

    The order is :data:`VENV_CANDIDATES` first (every one of them, in order), then
    :data:`FALLBACK_COMMANDS`. In-checkout beats on-``PATH`` unconditionally, because an interpreter
    sitting next to the source is overwhelmingly likely to be the one the source was installed into,
    and picking a bare system Python over a populated venv turns a working checkout into an
    ``ImportError``.

    ``exists`` and ``which`` are injected so the test suite can describe a machine — "a checkout with
    a ``.venv`` and no ``py``", "no venv but ``py`` on ``PATH``", "nothing at all" — without creating
    directories or depending on what is installed on the machine running the tests. They default to
    :func:`os.path.isfile` and :func:`shutil.which`.

    **The honest limit.** This answers "which interpreter", not "which interpreter can import
    ForgeLoop's dependencies". A ``.venv`` that exists but was never ``pip install``-ed resolves
    happily here and then fails at ``import pydantic``. Detecting that would mean *running* the
    candidate, which is what the batch file does for the ``PATH`` fallbacks (where a Microsoft Store
    stub would otherwise be selected and then open the Store) but deliberately not for the venv
    (where a slow probe on the happy path buys nothing — a venv in the checkout is not ambiguous the
    way a name on ``PATH`` is).
    """
    isfile = exists if exists is not None else os.path.isfile
    lookup = which if which is not None else shutil.which

    for parts in VENV_CANDIDATES:
        candidate = os.path.join(repo_root, *parts)
        if isfile(candidate):
            return Interpreter(
                argv=(candidate,),
                kind="venv",
                detail=f"virtual environment in the checkout ({os.path.join(*parts)})",
            )

    for command in FALLBACK_COMMANDS:
        found = lookup(command[0])
        if found:
            return Interpreter(
                argv=(found,) + tuple(command[1:]),
                kind="path",
                detail=f"{' '.join(command)} on PATH ({found})",
            )

    return None


# =================================================================================================
# The frozen executable's entry point
# =================================================================================================

def configure_frozen_stdio(*, frozen: Optional[bool] = None) -> bool:
    """Force UTF-8 on stdout/stderr, but only inside a PyInstaller build. Returns whether it acted.

    **The problem, measured rather than assumed.** ``ForgeLoop.cmd`` sets ``PYTHONIOENCODING=utf-8``
    before starting the UI, and that is what lets the block-letter wordmark survive a redirect on a
    machine whose locale encoding is cp1252 or cp932. The frozen executable has no equivalent: a
    PyInstaller-frozen application initialises CPython from an *isolated* configuration, which
    ignores every ``PYTHON*`` environment variable. Setting ``PYTHONIOENCODING`` in front of
    ``forgeloop.exe`` does nothing at all — verified on this build, not inferred from the docs — so
    the decision has to be made in-process, here, which is the frozen program's equivalent of the
    two lines the batch file runs.

    **Why this changes nothing on a console, which is the case that matters.** On Windows, CPython
    attaches ``io._WindowsConsoleIO`` to console handles and reports ``utf-8`` for them regardless of
    the active code page, so a double-clicked ``forgeloop.exe`` was already going to encode the
    wordmark correctly. The case this fixes is the redirected one — ``forgeloop.exe --once >
    frame.txt``, or anything capturing the output — where the encoding falls back to the locale's
    and the wordmark silently degrades to its ASCII form. That degradation is *correct* (see
    :func:`forgeloop.tui.logo.use_ascii`: it is an encode-capability probe, and a
    ``UnicodeEncodeError`` mid-frame is much worse than ASCII), but it made the same command produce
    different bytes from the two launch paths, which is exactly the kind of difference that turns
    into a bug report nobody can reproduce.

    **What it deliberately does not touch.** Whether the terminal can DISPLAY a full block is a font
    question, not an encoding one, and this function has no opinion on it; a conhost still set to
    Raster Fonts will draw hollow rectangles no matter what encoding is in play. It also leaves
    ``stdin`` alone — the key reader wants bytes as the console produces them — and it never runs
    outside a frozen build, so ``python -m forgeloop.tui.app`` keeps obeying ``PYTHONIOENCODING``
    like every other Python program.

    Failures are swallowed. A stream that has been replaced by something without ``reconfigure``, or
    detached entirely, is not a reason to refuse to start a UI.
    """
    is_frozen = bool(getattr(sys, "frozen", False)) if frozen is None else bool(frozen)
    if not is_frozen:
        return False

    acted = False
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8")
            acted = True
        except Exception:  # noqa: BLE001 - a detached or exotic stream; the UI still runs
            pass
    return acted


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point for ``forgeloop.exe``. Three branches, no logic of its own.

    * ``forgeloop.exe self-check`` — prove the bundle is intact and exit. See :func:`_self_check`.
    * ``forgeloop.exe fleet ...`` — hand everything after ``fleet`` to
      :func:`forgeloop.fleet.cli.main`, which is the same argv contract ``forgeloop/cli.py`` uses.
      This exists because the fleet is what actually gets a model running on the machine, and an
      executable that could draw a home screen but not start a server would be a demo.
    * anything else — :func:`forgeloop.tui.app.main`, which owns its own ``argparse`` and its own
      ``--help``. Passing the argv through untouched is what makes ``forgeloop.exe --once`` behave
      identically to ``python -m forgeloop.tui.app --once``, which is what makes the build
      verification in ``build_desktop.py`` meaningful: it exercises the real entry point, not a
      special test mode.

    The imports are inside the branches, matching the rest of the codebase — and here it also means
    a frozen run that only draws a frame never pages the fleet in off disk.

    ``argv`` defaults to ``sys.argv[1:]``. Returns a process exit code; never raises for a user
    error, because a traceback in a double-clicked window is not a bug report, it is a person
    deciding the tool is broken.
    """
    configure_frozen_stdio()
    args = list(sys.argv[1:] if argv is None else argv)

    if args and args[0] == "self-check":
        return _self_check(args[1:])

    if args and args[0] == "fleet":
        from forgeloop.fleet.cli import main as fleet_main  # noqa: PLC0415 - deliberate

        return int(fleet_main(args[1:]))

    from forgeloop.tui.app import main as tui_main  # noqa: PLC0415 - deliberate

    return int(tui_main(args))


def _self_check(_args: Sequence[str]) -> int:
    """Prove the *bundle* is intact: the fleet imports, and the shipped model catalog is present.

    This is the probe that ``build_desktop.py`` runs after a build, and it is here rather than in the
    build script because it has to execute INSIDE the frozen process — that is the only place where
    "is ``data/fleet/models.json`` actually in the archive, and can
    :func:`forgeloop.fleet.catalog.builtin_catalog_path` find it from a ``__file__`` that points into
    ``sys._MEIPASS``?" is a real question with an answer.

    It is the specific guard against the build's worst failure mode. A one-file PyInstaller build
    that omits a data file still starts, still renders the home screen, and still exits 0 — the
    breakage only surfaces the first time a user asks which models their machine can run, which is
    days later and on their machine, not ours. Checking it at build time costs one subprocess.

    Loads the catalog with ``include_user=False`` so the answer is about the BUILD and not about
    whatever overlay happens to sit in ``~/.forgeloop`` on the machine doing the building.

    Prints one line per check and returns 0 only if every check passed.
    """
    ok = True

    try:
        from forgeloop import __version__ as version  # noqa: PLC0415

        print(f"ok    forgeloop {version}")
    except Exception as exc:  # noqa: BLE001 - report, do not raise: this IS the report
        print(f"FAIL  import forgeloop: {exc}")
        return 1

    frozen = getattr(sys, "frozen", False)
    meipass = getattr(sys, "_MEIPASS", None)
    print(f"ok    frozen={bool(frozen)} bundle={meipass or '(running from source)'}")

    # The encoding report. This is the single most common thing to be wrong on Windows and the
    # hardest to diagnose from a screenshot: a console that cannot encode U+2588 gets the ASCII
    # wordmark, which looks like a deliberate design choice rather than a fallback. Printing the
    # encoding AND the decision it produces turns "why is my logo made of hashes" into one command.
    # Note that the decision below is asked of THIS stdout — pipe it somewhere and the answer can
    # legitimately differ from what the same binary does on a console.
    try:
        from forgeloop.tui import logo as logo_mod  # noqa: PLC0415

        encoding = getattr(sys.stdout, "encoding", None) or "(unknown)"
        wordmark = "ASCII fallback" if logo_mod.use_ascii(stream=sys.stdout) else "block letters"
        print(f"ok    stdout encoding: {encoding} -> wordmark renders as {wordmark}")
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL  encoding probe: {type(exc).__name__}: {exc}")
        ok = False

    try:
        from forgeloop.fleet import catalog as catalog_mod  # noqa: PLC0415

        path = catalog_mod.builtin_catalog_path()
        loaded = catalog_mod.load(include_user=False)
        count = len(getattr(loaded, "entries", ()) or ())
        if count <= 0:
            print(f"FAIL  model catalog loaded from {path} but is empty")
            ok = False
        else:
            print(f"ok    model catalog: {count} entries from {path}")
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL  model catalog: {type(exc).__name__}: {exc}")
        ok = False

    try:
        from forgeloop.tui import theme as theme_mod  # noqa: PLC0415

        print(f"ok    theme: {theme_mod.TOKYONIGHT.name}")
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL  theme: {type(exc).__name__}: {exc}")
        ok = False

    print("self-check: " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":  # pragma: no cover - this is what the frozen executable runs
    raise SystemExit(main())
