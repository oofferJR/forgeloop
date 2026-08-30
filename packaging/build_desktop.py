"""Build ``forgeloop.exe`` — and then PROVE it works before saying the build succeeded.

    python packaging/build_desktop.py

Run it from anywhere. Every path is derived from this file's own location, never from the working
directory, because the most common way to invoke a build script is to double-click it or to paste
its path into a shell that is sitting somewhere else entirely.

--------------------------------------------------------------------------------------------------
THE FAILURE MODE THIS SCRIPT EXISTS TO PREVENT
--------------------------------------------------------------------------------------------------
PyInstaller almost never fails. It emits warnings — ``WARNING: Hidden import "x" not found``, module
X not found by the analysis — writes a perfectly valid executable, and exits 0. That executable then
starts, draws the home screen, and dies with ``ModuleNotFoundError`` the first time a user reaches a
code path whose module was never bundled. The build said SUCCESS; the artefact is broken; nobody
finds out until it is on somebody else's machine.

So "build succeeded" is defined here as: PyInstaller exited 0, AND the resulting binary was executed
and did two things.

1. ``forgeloop.exe --once --plain`` rendered a real frame — the wordmark, the command list, the
   version, the status bar — and exited 0. That exercises the actual entry point (there is no
   special test mode), the whole TUI stack, and the frozen bootloader's stdout handling.
2. ``forgeloop.exe self-check`` imported the fleet and loaded ``data/fleet/models.json`` FROM INSIDE
   the bundle. This is the one that catches a missing data file, which the frame render cannot: a
   bundle with no catalogue draws a flawless home screen.

Both probes run with ``PYTHONPATH`` and ``PYTHONHOME`` REMOVED from the environment. Without that,
a build run inside the ForgeLoop checkout could import ``forgeloop`` from the source tree sitting
right there and pass a verification that says nothing at all about the bundle. It is a two-line
precaution against a test that would otherwise be reassuring and worthless.

--------------------------------------------------------------------------------------------------
RE-RUNNING IT
--------------------------------------------------------------------------------------------------
Safe, and idempotent in the way that matters: PyInstaller is invoked with ``--noconfirm`` so it
overwrites ``dist/forgeloop.exe`` without prompting, and it reuses ``build/pyinstaller`` as its work
directory so a second build skips the analysis it has already done. Pass ``--clean`` to throw that
cache away when you have changed the spec's import list and want to be certain the change took.

The one thing a re-run cannot survive is Windows' file locking: if the previous ``forgeloop.exe`` is
still running, the write fails with ``PermissionError``. That is reported as such, with the fix,
rather than as a PyInstaller stack trace.

--------------------------------------------------------------------------------------------------
WHAT THIS IS NOT
--------------------------------------------------------------------------------------------------
It is not a release pipeline. It does not sign the binary (see the antivirus caveat in
``packaging/README.md`` — signing is the actual fix, and it needs a certificate this repo does not
have), it does not build for any platform other than the one it runs on (PyInstaller cannot
cross-compile; a Windows .exe requires a Windows machine), and it does not upload anything.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "SPEC_PATH",
    "REPO_ROOT",
    "PROFILE_PATH",
    "LAUNCHER_PLACEHOLDER",
    "pyinstaller_available",
    "MISSING_PYINSTALLER_MESSAGE",
    "probe_environment",
    "verify_executable",
    "terminal_scheme",
    "terminal_profile_document",
    "render_terminal_profile",
    "main",
]

# --- Anchors. Everything is relative to this file, never to os.getcwd(). --------------------------
PACKAGING_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGING_DIR.parent
SPEC_PATH = PACKAGING_DIR / "forgeloop.spec"
PROFILE_PATH = PACKAGING_DIR / "windows_terminal_profile.json"
DEFAULT_DIST = REPO_ROOT / "dist"
DEFAULT_WORK = REPO_ROOT / "build" / "pyinstaller"

#: What the executable is called once built. The name comes from ``name="forgeloop"`` in the spec;
#: the extension is the platform's, which is why this is computed rather than hard-coded — the same
#: script builds a bare ``forgeloop`` on Linux and macOS.
EXE_NAME = "forgeloop.exe" if os.name == "nt" else "forgeloop"

#: Wall-clock ceiling for one probe run of the built executable, in seconds. Generous on purpose:
#: the FIRST launch of a one-file build unpacks the entire archive into a temporary directory, and
#: on a machine with real-time antivirus scanning every extracted file is inspected on the way out.
#: Ten seconds of unpacking is normal, a minute is possible on a slow disk with an aggressive
#: scanner, and a timeout that fires on a merely-slow machine would be a build failure that is not a
#: build failure.
PROBE_TIMEOUT_SECONDS = 300

MISSING_PYINSTALLER_MESSAGE = (
    "PyInstaller is not installed in this interpreter, so there is nothing to build with.\n"
    "\n"
    "  interpreter: {python}\n"
    "\n"
    "Install it — it is a BUILD-TIME tool and is deliberately not a runtime dependency of\n"
    "ForgeLoop, so it lives in an optional extra:\n"
    "\n"
    '  "{python}" -m pip install -e "{repo}[build]"\n'
    "\n"
    "or, if you would rather not touch the project install:\n"
    "\n"
    '  "{python}" -m pip install pyinstaller\n'
    "\n"
    "Nothing has been built and nothing has been changed on disk.\n"
)


# =================================================================================================
# Prerequisites
# =================================================================================================

def pyinstaller_available(*, find_spec=importlib.util.find_spec) -> bool:
    """Is PyInstaller importable by the interpreter running this script?

    Checked with :func:`importlib.util.find_spec` rather than a ``try: import PyInstaller`` because
    importing it is slow and has no purpose here — the build runs it as a subprocess of this same
    interpreter (``sys.executable -m PyInstaller``), so *importable by us* is exactly the right
    question and the only one.

    ``find_spec`` is injected so the test can describe a machine without PyInstaller without
    uninstalling anything. :func:`importlib.util.find_spec` raises ``ModuleNotFoundError`` for a
    dotted name whose parent is missing; a plain top-level name cannot hit that, but the guard costs
    nothing and keeps an injected fake from having to reproduce the exact exception behaviour.
    """
    try:
        return find_spec("PyInstaller") is not None
    except (ImportError, ValueError):
        return False


# =================================================================================================
# Verification
# =================================================================================================

def probe_environment(base: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """The environment the built executable is verified under.

    Two changes to the inherited environment, both load-bearing:

    ``PYTHONPATH`` and ``PYTHONHOME`` are REMOVED. This script normally runs from inside the
    ForgeLoop checkout, and ``ForgeLoop.cmd`` puts the checkout on ``PYTHONPATH``; a probe that
    inherited it could satisfy ``import forgeloop`` from the source tree and report a passing
    verification for a bundle that contains none of it. PyInstaller's frozen importer does sit ahead
    of ``sys.path``, so this is belt-and-braces rather than a known live bug — but the entire value
    of this verification is that its result means something, and "probably fine because of an
    implementation detail of the bootloader" is not that.

    ``PYTHONIOENCODING=utf-8`` is SET, and it is worth being precise about what that does here,
    because the obvious reading is wrong. It does NOT configure the executable being tested: a
    PyInstaller-frozen program initialises CPython from an isolated configuration and ignores every
    ``PYTHON*`` variable — measured on this build, not assumed — which is exactly why
    :func:`packaging.launcher.configure_frozen_stdio` forces UTF-8 from inside the process instead.
    What it does do is keep this environment honest for anything else that runs under it (a probe
    against the source tree, a future ``--onedir`` build, a debugging session), so that the one
    environment used for verification is not quietly wrong for half its possible subjects.
    """
    env = dict(os.environ if base is None else base)
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env["PYTHONIOENCODING"] = "utf-8"
    return env


@dataclass(frozen=True)
class ProbeResult:
    """One execution of the built binary, and the verdict on it."""

    name: str
    argv: Tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    seconds: float
    problems: Tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.problems


def _run_probe(exe: Path, args: Sequence[str]) -> Tuple[int, str, str, float]:
    """Run the built binary once and return ``(returncode, stdout, stderr, seconds)``.

    A probe that never returns is turned into a FAILED probe, not an exception. That distinction is
    load-bearing: hanging is a real way for this binary to be broken — a stream the UI wrongly reads
    as a terminal puts it in the interactive loop waiting for a keystroke that cannot arrive — and it
    is the failure a build script is most likely to meet at exactly the wrong moment, on CI, where an
    unhandled ``TimeoutExpired`` traceback reads as "the build tooling crashed" rather than "the
    executable is broken". Returning ``124`` (the shell's convention for a timeout) and whatever
    partial output was captured keeps the verdict in :func:`verify_executable` where every other
    verdict lives.
    """
    started = time.monotonic()
    try:
        proc = subprocess.run(
            [str(exe), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=probe_environment(),
            # cwd is somewhere neutral so the probe cannot accidentally pick anything up from the
            # checkout — the same reasoning as stripping PYTHONPATH.
            cwd=str(Path(exe).resolve().parent),
            timeout=PROBE_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as expired:
        def _text(raw: Any) -> str:
            if raw is None:
                return ""
            return raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)

        stderr = _text(expired.stderr)
        note = (f"probe did not exit within {PROBE_TIMEOUT_SECONDS}s and was killed; "
                "the executable hangs")
        return 124, _text(expired.stdout), (stderr + "\n" + note).strip(), \
            time.monotonic() - started
    return proc.returncode, proc.stdout or "", proc.stderr or "", time.monotonic() - started


def _repo_version(repo_root: Path) -> str:
    """ForgeLoop's version, read out of ``forgeloop/__init__.py`` as TEXT.

    Read rather than imported so this script needs no dependency of ForgeLoop's to run — and so the
    version the probe checks for comes from the source tree, independently of whatever the built
    binary believes. Falls back to an empty string, which makes the version assertion a no-op rather
    than a spurious failure, if the line ever moves.
    """
    try:
        text = (repo_root / "forgeloop" / "__init__.py").read_text(encoding="utf-8")
    except OSError:
        return ""
    match = re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']', text, re.MULTILINE)
    return match.group(1) if match else ""


def verify_executable(exe: Path, *, repo_root: Path = REPO_ROOT) -> List[ProbeResult]:
    """Run the built binary and decide whether it actually works. Returns one result per probe.

    **Probe 1 — render a frame.** ``--once --plain --columns 100 --lines 30`` asks the real entry
    point for exactly one frame and exits. ``--plain`` selects the ASCII wordmark and drops colour,
    which makes the expected output a stable string on any console; the explicit size makes the
    frame a pure function of the arguments rather than of whatever terminal the build happened to
    run in.

    What is asserted is deliberately *structural* rather than a golden-file comparison: the wordmark
    (a run of ``#``), a command from the list, the version string, and the status-bar hint. Four
    landmarks from four different parts of the layout. A golden file would fail every time somebody
    legitimately edits a command description, and the resulting habit of regenerating it on failure
    is how a verification stops verifying anything.

    **Probe 2 — self-check.** ``forgeloop.exe self-check`` runs inside the frozen process and reports
    whether the fleet imports and whether ``data/fleet/models.json`` is present and loadable. See
    :func:`packaging.launcher._self_check`. A missing data file is invisible to probe 1 and is the
    single most likely thing to be wrong with a bundle.

    Every probe runs even if an earlier one failed, because two failures and one failure point at
    different problems and finding that out costs seconds.
    """
    version = _repo_version(repo_root)
    results: List[ProbeResult] = []

    # ---- probe 1: one rendered frame -----------------------------------------------------------
    args = ("--once", "--plain", "--columns", "100", "--lines", "30")
    rc, out, err, secs = _run_probe(exe, args)
    problems: List[str] = []
    if rc != 0:
        problems.append(f"exit code {rc}, expected 0")
    landmarks = [
        ("the block wordmark", "#####"),
        ("the command list", "/help"),
        ("the status bar hint", "enter send"),
    ]
    if version:
        landmarks.append(("the version string", f"v{version}"))
    for label, needle in landmarks:
        if needle not in out:
            problems.append(f"{label} is missing from the frame (no {needle!r} in stdout)")
    if out.count("\n") < 10:
        problems.append(f"the frame is only {out.count(chr(10))} lines; expected a full screen")
    results.append(ProbeResult("render", args, rc, out, err, secs, tuple(problems)))

    # ---- probe 2: the bundle's own self-check --------------------------------------------------
    args = ("self-check",)
    rc, out, err, secs = _run_probe(exe, args)
    problems = []
    if rc != 0:
        problems.append(f"exit code {rc}, expected 0")
    if "self-check: PASS" not in out:
        problems.append("self-check did not report PASS")
    if "model catalog:" not in out:
        problems.append("data/fleet/models.json was not loadable from inside the bundle")
    results.append(ProbeResult("self-check", args, rc, out, err, secs, tuple(problems)))

    return results


# =================================================================================================
# The Windows Terminal fragment
# =================================================================================================
#
# The colours in packaging/windows_terminal_profile.json are DERIVED from
# forgeloop/tui/theme.py by the two functions below, and never typed by hand. That is not fussiness:
# this repository has shipped a duplicated constant that drifted from its source three separate
# times, and a palette is the worst possible thing to duplicate — a drifted hex code produces a
# window that is *almost* the right colour, which nobody reports as a bug and everybody finds
# slightly wrong.
#
# `tests/test_packaging.py` imports TOKYONIGHT, calls terminal_scheme(), and asserts the committed
# JSON matches it exactly. `--write-terminal-profile` regenerates the file, so fixing a failure is
# one command rather than an eyedropper.

#: The literal string that stands in for the user's own path to ``ForgeLoop.cmd`` in the committed
#: fragment. It is a placeholder rather than a real path because a fragment is a static file shared
#: by everyone and the checkout could be anywhere; ``packaging/README.md`` names the one line to
#: edit. Generation is deterministic — running ``--write-terminal-profile`` on any machine produces
#: byte-identical output — which is what lets the test compare whole documents.
LAUNCHER_PLACEHOLDER = "C:\\path\\to\\forgeloop\\packaging\\ForgeLoop.cmd"

#: The scheme's name inside Windows Terminal. Namespaced with "ForgeLoop" on purpose: a bare
#: "Tokyo Night" would collide with the several tokyonight schemes users already have installed, and
#: a collision means one of them silently wins.
SCHEME_NAME = "ForgeLoop Tokyo Night"

PROFILE_NAME = "ForgeLoop"


def terminal_scheme(theme: Any) -> Dict[str, str]:
    """A complete Windows Terminal colour scheme, built from ``theme``'s eleven semantic roles.

    Windows Terminal will not accept a partial scheme: all sixteen ANSI slots plus ``background``
    and ``foreground`` must be present or the whole scheme is discarded and the profile silently
    falls back to Campbell. The theme has eleven roles. The gap is closed by ASSIGNING roles to
    slots — never by inventing a hex value — which is the same discipline
    ``forgeloop/tui/theme.py`` applies to its own ``prompt`` and ``cursor`` roles.

    The assignments, and why:

    ``black``/``brightBlack`` -> ``background`` / ``border``
        The two darkest values in the palette, in the right order. ``border`` (tokyonight's
        ``fg_gutter``) is the conventional "bright black" — it is what a dimmed prompt uses.
    ``red``/``green``/``yellow``/``blue`` -> ``error``/``success``/``warning``/``accent``
        Direct, and these four are the published tokyonight values for exactly those slots.
    ``purple``/``cyan`` -> ``accent``
        **The honest gap.** The theme has no magenta and no cyan role, because ForgeLoop's own UI
        never needs one. Rather than invent two numbers that would then be cited back as canonical
        tokyonight, both slots are assigned the accent blue. The visible consequence is real and
        worth stating: a program run inside this profile that emits ANSI magenta or cyan — ``git
        diff``, a colourised ``ls`` — will render those as blue. If that matters to you, use a full
        tokyonight scheme from upstream instead; this fragment exists to match ForgeLoop, not to be
        a general-purpose terminal theme.
    ``white``/``brightWhite`` -> ``dim`` / ``foreground``
        A readable two-tier grey, with the palette's actual foreground as the bright one.
    ``bright*`` for the four state colours -> the same value as the normal slot
        The theme carries one shade per state. Fabricating a lighter variant would be inventing a
        number; repeating it means bold text stays the colour it was, which is a much smaller
        surprise than bold text changing hue.

    ``cursorColor`` and ``selectionBackground`` map to the roles of the same name and affect only
    Windows Terminal's own chrome — the TUI draws its own cursor per-cell.
    """
    return {
        "name": SCHEME_NAME,
        "background": theme.background.hex,
        "foreground": theme.foreground.hex,
        "cursorColor": theme.cursor.hex,
        "selectionBackground": theme.selection.hex,
        "black": theme.background.hex,
        "red": theme.error.hex,
        "green": theme.success.hex,
        "yellow": theme.warning.hex,
        "blue": theme.accent.hex,
        "purple": theme.accent.hex,
        "cyan": theme.accent.hex,
        "white": theme.dim.hex,
        "brightBlack": theme.border.hex,
        "brightRed": theme.error.hex,
        "brightGreen": theme.success.hex,
        "brightYellow": theme.warning.hex,
        "brightBlue": theme.accent.hex,
        "brightPurple": theme.accent.hex,
        "brightCyan": theme.accent.hex,
        "brightWhite": theme.foreground.hex,
    }


def terminal_profile_document(theme: Any, *,
                              launcher: str = LAUNCHER_PLACEHOLDER) -> Dict[str, Any]:
    """The whole fragment: one scheme and one profile that uses it.

    A Windows Terminal *fragment* is an additive settings file — dropping it in the Fragments folder
    adds this profile to the user's terminal without touching their ``settings.json``, and deleting
    it removes it again cleanly. That is why this is a fragment rather than a settings snippet to
    paste: nothing this repository ships should edit a config file a user maintains by hand.

    No ``guid`` is set. Windows Terminal derives a stable one from the fragment's folder name and
    the profile's name, which is both the documented way to add a fragment profile and the reason
    re-installing the fragment does not produce a second copy of the profile.

    ``cmd.exe /k`` — not ``/c`` — keeps the window open after ForgeLoop exits. ``ForgeLoop.cmd``
    already pauses on a *failed* exit; ``/k`` covers the other case, where somebody launched the
    profile to read something ForgeLoop printed on the way out.

    The font is Cascadia Mono because it ships with Windows Terminal (so this cannot fail on a
    machine that can read the fragment at all) and because it has real glyphs for U+2588 FULL BLOCK
    and the box-drawing range the input frame is made of. That is the whole font requirement: the
    wordmark and the border are the only characters here that a font can get wrong.
    """
    return {
        "$schema": "https://aka.ms/terminal-profiles-schema",
        "profiles": [
            {
                "name": PROFILE_NAME,
                "commandline": f'cmd.exe /k "{launcher}"',
                "colorScheme": SCHEME_NAME,
                "font": {"face": "Cascadia Mono", "size": 11},
                "antialiasingMode": "grayscale",
                "cursorShape": "filledBox",
                "padding": "12",
                "useAcrylic": False,
                "scrollbarState": "hidden",
                "historySize": 4000,
                "closeOnExit": "graceful",
            }
        ],
        "schemes": [terminal_scheme(theme)],
    }


def _load_theme() -> Any:
    """``forgeloop.tui.theme.TOKYONIGHT``, importable even when this script is run by path.

    Running ``python packaging/build_desktop.py`` puts ``packaging/`` on ``sys.path``, not the repo
    root, so the import needs help. ``forgeloop/tui/theme.py`` is pure stdlib and side-effect free
    at import (it detects nothing and touches no terminal until something renders), so this costs a
    few milliseconds and pulls in no dependency.
    """
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from forgeloop.tui.theme import TOKYONIGHT  # noqa: PLC0415 - deliberate, see above

    return TOKYONIGHT


def render_terminal_profile(theme: Optional[Any] = None) -> str:
    """The fragment as the exact text that belongs in ``windows_terminal_profile.json``.

    Two-space indent, a trailing newline, and ``ensure_ascii`` left on — every value here is ASCII
    anyway, and the setting removes one way for two machines to produce different bytes from the
    same theme. Determinism is the point: the test compares the committed file to this output.
    """
    document = terminal_profile_document(theme if theme is not None else _load_theme())
    return json.dumps(document, indent=2) + "\n"


# =================================================================================================
# The build
# =================================================================================================

def _human_size(n: int) -> str:
    """``12.3 MiB`` — binary units, because that is what a file manager on Windows shows."""
    value = float(n)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024 or unit == "GiB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{value:.1f} GiB"  # pragma: no cover - unreachable, the loop returns


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="build_desktop.py",
        description="Build forgeloop.exe with PyInstaller, then verify that it runs.",
    )
    parser.add_argument("--dist", default=str(DEFAULT_DIST),
                        help=f"where the executable is written (default: {DEFAULT_DIST})")
    parser.add_argument("--work", default=str(DEFAULT_WORK),
                        help=f"PyInstaller's scratch directory (default: {DEFAULT_WORK})")
    parser.add_argument("--clean", action="store_true",
                        help="discard PyInstaller's analysis cache first; slower, and the right "
                             "thing to do after editing the spec's import list")
    parser.add_argument("--skip-verify", action="store_true",
                        help="build without running the executable. Only for a cross-checked CI "
                             "job that verifies on a separate machine — a build nobody ran is not "
                             "a build anybody should ship")
    parser.add_argument("--write-terminal-profile", action="store_true",
                        help="regenerate packaging/windows_terminal_profile.json from "
                             "forgeloop/tui/theme.py and exit without building anything")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Build, verify, report. Returns 0 only if the executable exists AND passed every probe."""
    args = build_parser().parse_args(list(argv) if argv is not None else None)

    if args.write_terminal_profile:
        # Deliberately an EXIT, not a step of the build: regenerating a checked-in file is a source
        # edit, and silently rewriting one on the way to producing a binary is how a build starts
        # dirtying a working tree.
        text = render_terminal_profile()
        changed = (not PROFILE_PATH.is_file()
                   or PROFILE_PATH.read_text(encoding="utf-8") != text)
        PROFILE_PATH.write_text(text, encoding="utf-8", newline="\n")
        print(f"{'updated' if changed else 'unchanged'}   {PROFILE_PATH}")
        return 0

    if not pyinstaller_available():
        sys.stderr.write(
            MISSING_PYINSTALLER_MESSAGE.format(python=sys.executable, repo=REPO_ROOT)
        )
        return 2

    if not SPEC_PATH.is_file():
        sys.stderr.write(f"the PyInstaller spec is missing: {SPEC_PATH}\n")
        return 2

    dist = Path(args.dist).resolve()
    work = Path(args.work).resolve()
    exe = dist / EXE_NAME

    command = [
        sys.executable, "-m", "PyInstaller",
        str(SPEC_PATH),
        "--noconfirm",
        "--distpath", str(dist),
        "--workpath", str(work),
    ]
    if args.clean:
        command.append("--clean")

    print(f"repo        {REPO_ROOT}")
    print(f"spec        {SPEC_PATH}")
    print(f"python      {sys.executable}")
    print(f"output      {exe}")
    print()
    print("$ " + " ".join(command))
    print()

    started = time.monotonic()
    try:
        completed = subprocess.run(command, cwd=str(REPO_ROOT))
    except PermissionError as exc:  # pragma: no cover - needs a locked file to reproduce
        sys.stderr.write(
            f"\nCould not write the executable: {exc}\n"
            "On Windows this almost always means a previous forgeloop.exe is still running.\n"
            "Close it and run this script again.\n"
        )
        return 1
    build_seconds = time.monotonic() - started

    if completed.returncode != 0:
        sys.stderr.write(f"\nPyInstaller exited {completed.returncode}. Nothing was verified.\n")
        return completed.returncode

    if not exe.is_file():
        sys.stderr.write(
            f"\nPyInstaller reported success but {exe} does not exist.\n"
            "Check the --distpath above and the spec's EXE(name=...).\n"
        )
        return 1

    size = exe.stat().st_size
    print()
    print("=" * 88)
    print(f"built       {exe}")
    print(f"size        {_human_size(size)}  ({size:,} bytes)")
    print(f"build time  {build_seconds:.1f} s")

    if args.skip_verify:
        print("verify      SKIPPED (--skip-verify). This binary has never been run.")
        print("=" * 88)
        return 0

    print("verify      running the executable...")
    results = verify_executable(exe)
    print("=" * 88)
    for result in results:
        status = "ok  " if result.ok else "FAIL"
        print(f"{status}        {result.name}: "
              f"{' '.join(result.argv)}  (exit {result.returncode}, {result.seconds:.1f} s)")
        for problem in result.problems:
            print(f"              - {problem}")

    failed = [r for r in results if not r.ok]
    if failed:
        print()
        print("The executable was built but does NOT work. Output from the failing probes:")
        for result in failed:
            print(f"\n--- {result.name} stdout " + "-" * 50)
            print(result.stdout.rstrip()[-4000:] or "(empty)")
            print(f"--- {result.name} stderr " + "-" * 50)
            print(result.stderr.rstrip()[-4000:] or "(empty)")
        print()
        print("Most likely cause: a module the fleet imports lazily is not in HIDDEN_IMPORTS in")
        print(f"{SPEC_PATH}, or data/fleet/models.json did not make it into the bundle.")
        print("Run `pytest tests/test_packaging.py` — it checks the import list against the source.")
        return 1

    print()
    print(f"PASS. {exe} works.")
    print("Read packaging/README.md before handing it to anyone: unsigned one-file builds do get")
    print("flagged by antivirus, and the first launch is slow while the archive unpacks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
