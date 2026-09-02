"""Build the ForgeLoop desktop application — and then PROVE the installer is not hollow.

    python packaging/build_desktop_gui.py

Run it from anywhere: every path is derived from this file's own location, never from the working
directory. It builds ``apps/desktop`` with ``cargo tauri build`` and writes a Windows installer.

This is the GUI sibling of ``packaging/build_desktop.py``, which builds the PyInstaller console
binary. They share a thesis and nothing else: **a build script that reports success by reading an
exit code is a build script that will one day report success for a broken artefact.**

--------------------------------------------------------------------------------------------------
THE FAILURE MODE THIS SCRIPT EXISTS TO PREVENT
--------------------------------------------------------------------------------------------------
This repository has already shipped one installer that "succeeded" while producing a runtime that
could not see the GPU. Nothing in that pipeline lied; every command returned 0. The artefact was
simply not what the build believed it was, and no step ever looked.

A Tauri build has its own version of that, and it is worse than a crash because it looks fine:

* **The window opens blank.** ``frontendDist`` points at a directory; if that directory is empty,
  misspelled, or points at a stale copy, ``tauri-build`` embeds an empty asset table, the compile
  succeeds, the installer is produced, the application starts, and the user gets a background
  colour and nothing else. Exit code 0 throughout.
* **The bundler is skipped.** ``cargo tauri build`` can compile the binary and then produce no
  installer at all — a bundler that is not installed, a target that is not available on the host —
  and the previous run's installer is still sitting in ``bundle/``. A script that checks "does the
  file exist" then reports yesterday's build as today's.
* **The resources did not compile in.** On Windows ``tauri-build`` compiles the icon and the version
  block into the executable. When that step is misconfigured the binary still links; it just has a
  blank icon and no version, which nobody notices until it is on a user's desktop.

So "build succeeded" is defined here as: the toolchain was present BEFORE the build started, the
build exited 0, AND every check in :func:`verify_build` passed on files that were written by *this*
run. The checks are deliberately about properties of the artefact rather than about the build log.

--------------------------------------------------------------------------------------------------
WHAT IS VERIFIED, AND WHAT EACH CHECK ACTUALLY PROVES
--------------------------------------------------------------------------------------------------
Each of these is honest about its own limits, because a check that overstates what it proves is how
the next hollow installer gets shipped.

1. **Freshness.** Every artefact's mtime must be at or after the moment the build started. This is
   the check that makes all the others mean anything: without it, every assertion below can be
   satisfied by a file from a previous run that is still on disk.
2. **The executable is a 64-bit PE.** Read out of the DOS/COFF header — ``MZ``, then the ``PE\\0\\0``
   signature at the offset stored at 0x3C, then the machine type. Sixteen bytes of struct, no
   dependency. Proves the linker produced a real Windows binary for this architecture and not a
   truncated write.
3. **The frontend is embedded.** ``tauri-codegen`` compresses the asset *contents* with brotli, so
   searching the binary for HTML is pointless — but the asset **keys** are ``&'static str`` in a
   perfect-hash map and are stored as plain bytes. So the binary is searched for ``/index.html``,
   ``/main.js`` and the module paths. THIS IS THE CHECK AGAINST THE BLANK WINDOW, and it is the one
   worth having: it fails when ``frontendDist`` resolved to nothing, which is the single most common
   way a Tauri app builds cleanly and does not work.
   *What it does not prove:* that the JavaScript runs. Nothing short of opening the window does.
4. **The version resource is present.** ``VS_VERSIONINFO`` stores its strings as UTF-16LE, so
   ``ProductName``, ``ForgeLoop`` and the configured version are searched for in that encoding.
   Proves the Windows resource step ran and carried this build's version.
   *What it does not prove:* which field each string landed in. It is a presence check, not a parse.
5. **The installer is the format it claims to be.** An NSIS installer is a PE (``MZ``); an MSI is an
   OLE compound file (``D0 CF 11 E0 A1 B1 1A E1``). A zero-byte or half-written file fails here.
6. **The installer's name carries the version**, which is how the configured version is shown to
   have reached the bundler rather than only the compiler.
7. **Size floors.** Deliberately far below what a correct build produces — the question being asked
   is "is this obviously broken", not "has this changed". A 40 kB "installer" is a bundler that
   emitted a stub.

**What this script cannot check, stated plainly.** It does not run the application: it is a GUI, it
has no ``--version``, and starting it would open a window on the build machine and wait. It does not
install anything. So the last mile — the installer actually installing, and the installed app
actually finding a Python interpreter — is manual, and ``docs/DESKTOP.md`` says so rather than
letting a green build imply it.

--------------------------------------------------------------------------------------------------
THE VERSION, AND WHY THIS SCRIPT WRITES IT
--------------------------------------------------------------------------------------------------
``tauri.conf.json`` needs a version literal; Tauri puts it in the installer's filename, in the
Windows version block and in the uninstall entry. ForgeLoop's version lives in
``forgeloop/__init__.py``. Those are two files, so by default they drift, and the way you find out
is a user reporting a version number that was true two releases ago.

So the Python package is the single source of truth and this script SYNCS ``tauri.conf.json`` to it
before building, printing exactly what it changed. ``tests/test_desktop_bundle.py`` asserts all four
places agree, so a commit that skips the build still fails a fast test. ``Cargo.toml`` is *checked*
and never written: it belongs to the Rust crate, and a build script that silently edits another
owner's manifest is how a "helpful" tool becomes the thing nobody trusts. A disagreement there is a
hard error with the exact one-line edit printed.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = [
    "REPO_ROOT",
    "APP_DIR",
    "SRC_TAURI",
    "TAURI_CONF",
    "BUNDLE_TARGETS",
    "Prerequisite",
    "Check",
    "package_version",
    "version_sources",
    "sync_tauri_version",
    "check_prerequisites",
    "webview2_version",
    "pe_machine",
    "find_installers",
    "verify_build",
    "human_size",
    "main",
]

# --- Anchors. Everything hangs off this file, never off os.getcwd(). ------------------------------
PACKAGING_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGING_DIR.parent
APP_DIR = REPO_ROOT / "apps" / "desktop"
SRC_TAURI = APP_DIR / "src-tauri"
TAURI_CONF = SRC_TAURI / "tauri.conf.json"
CARGO_TOML = SRC_TAURI / "Cargo.toml"
FRONTEND_DIR = APP_DIR / "src"
TARGET_DIR = SRC_TAURI / "target" / "release"
BUNDLE_DIR = TARGET_DIR / "bundle"

#: The binary Cargo produces. Spelled with capitals because ``[[bin]] name = "ForgeLoop"`` is, and
#: the name is what the taskbar and the About box show. NAMING: ForgeLoop everywhere.
EXE_NAME = "ForgeLoop.exe"

#: The bundle formats this project builds on Windows, and where each writes.
#:
#: ``nsis`` is first and is the default because it needs nothing but the tauri CLI, which downloads
#: its own NSIS on first use. ``msi`` needs the WiX toolset, which the CLI also fetches, but WiX
#: brings constraints NSIS does not (it cannot express a per-user install as simply, and it is the
#: one that fails on a machine with no network on a cold cache). Both are declared in
#: ``tauri.conf.json``; ``--targets`` picks a subset for a single run.
BUNDLE_TARGETS: Dict[str, Dict[str, object]] = {
    "nsis": {
        "subdir": "nsis",
        "suffix": "-setup.exe",
        # An NSIS installer is an ordinary Windows executable.
        "magic": b"MZ",
        "magic_name": "PE executable",
        "min_bytes": 1_000_000,
    },
    "msi": {
        "subdir": "msi",
        "suffix": ".msi",
        # An MSI is an OLE2 / Compound File Binary Format document.
        "magic": b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1",
        "magic_name": "OLE compound file",
        "min_bytes": 1_000_000,
    },
}

#: Asset keys that must appear verbatim in the built executable. See point 3 of the module
#: docstring: contents are brotli-compressed, keys are not. These four are chosen because they span
#: the whole frontend — the entry document, the entry module, a library module and a stylesheet — so
#: a partial embed fails as loudly as an empty one.
EMBEDDED_ASSET_KEYS: Tuple[str, ...] = (
    "/index.html",
    "/main.js",
    "/lib/ipc.js",
    "/styles/tokens.css",
)

#: Below this the executable is not a Tauri application, it is a stub. A release ForgeLoop.exe is
#: several megabytes; this floor is set an order of magnitude lower on purpose.
MIN_EXE_BYTES = 1_000_000

#: IMAGE_FILE_MACHINE_AMD64. The only host this project is tested on.
PE_MACHINE_AMD64 = 0x8664
PE_MACHINE_NAMES = {0x8664: "x86-64", 0x014C: "x86", 0xAA64: "arm64"}


# =================================================================================================
# Versions — one source of truth, three places that have to agree with it
# =================================================================================================

def _read_version_literal(path: Path, pattern: str) -> Optional[str]:
    """First capture group of ``pattern`` in ``path``, or ``None`` if the file or line is missing.

    Everything here is read as TEXT and never imported or parsed with a TOML library. Importing
    ``forgeloop`` would drag pydantic into a build script that must run before anything is
    installed; ``tomllib`` would work on 3.11+ and this repository supports 3.10.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    match = re.search(pattern, text, re.MULTILINE)
    return match.group(1) if match else None


def package_version(repo_root: Path = REPO_ROOT) -> Optional[str]:
    """ForgeLoop's version, from ``forgeloop/__init__.py``. The single source of truth."""
    return _read_version_literal(
        repo_root / "forgeloop" / "__init__.py",
        r'^__version__\s*=\s*["\']([^"\']+)["\']',
    )


def version_sources(repo_root: Path = REPO_ROOT) -> Dict[str, Optional[str]]:
    """Every place a ForgeLoop version number is written down, read back as text.

    Returned as a mapping rather than four positional values so both the build script and
    ``tests/test_desktop_bundle.py`` can iterate it and report *which* file disagreed. Adding a
    fifth place to write a version means adding a line here, and then the test covers it for free.
    """
    src_tauri = repo_root / "apps" / "desktop" / "src-tauri"
    return {
        "forgeloop/__init__.py": package_version(repo_root),
        "pyproject.toml": _read_version_literal(
            repo_root / "pyproject.toml", r'^version\s*=\s*["\']([^"\']+)["\']'
        ),
        "apps/desktop/src-tauri/tauri.conf.json": _read_version_literal(
            src_tauri / "tauri.conf.json", r'^\s*"version"\s*:\s*"([^"]+)"'
        ),
        "apps/desktop/src-tauri/Cargo.toml": _read_version_literal(
            src_tauri / "Cargo.toml", r'^version\s*=\s*["\']([^"\']+)["\']'
        ),
    }


def sync_tauri_version(version: str, conf_path: Path = TAURI_CONF) -> Optional[str]:
    """Point ``tauri.conf.json``'s ``version`` at *version*. Returns the old value if it changed.

    A targeted regular-expression substitution on one line, not a JSON round-trip. ``json.dump``
    would reformat the whole document — key order, indentation, the ``$schema`` line — turning a
    version bump into a diff nobody can review. The pattern is anchored to a top-level ``"version"``
    key at the document's own indentation, and the only other ``version`` in the file is inside
    ``$schema``'s URL, which is not a JSON key and cannot match.
    """
    text = conf_path.read_text(encoding="utf-8")
    match = re.search(r'^(\s*"version"\s*:\s*")([^"]+)(")', text, re.MULTILINE)
    if match is None:
        raise ValueError(f'{conf_path} has no top-level "version" key to sync')
    current = match.group(2)
    if current == version:
        return None
    updated = text[: match.start()] + match.group(1) + version + match.group(3) + text[match.end():]
    conf_path.write_text(updated, encoding="utf-8", newline="\n")
    return current


# =================================================================================================
# Prerequisites — checked BEFORE the build, because a 6-minute compile is a bad error message
# =================================================================================================

@dataclass
class Prerequisite:
    """One thing the build needs, whether it is there, and what to type if it is not."""

    name: str
    found: Optional[str]
    required: bool
    remedy: str
    note: str = ""

    @property
    def ok(self) -> bool:
        return self.found is not None or not self.required


def _tool_version(command: Sequence[str], *, run=subprocess.run) -> Optional[str]:
    """First line of ``command``'s output, or ``None`` if it cannot be run or fails.

    Every failure collapses to ``None`` — missing executable, PATH entry that is not executable,
    non-zero exit — because the caller's response to all of them is the same install line, and a
    taxonomy nobody acts on is noise. ``run`` is injected so a test can describe a machine without
    a toolchain without uninstalling one.
    """
    try:
        proc = run(
            list(command),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    first = ((proc.stdout or "") + (proc.stderr or "")).strip().splitlines()
    return first[0].strip() if first else None


def webview2_version(*, hive_reader=None) -> Optional[str]:
    """The installed WebView2 Evergreen Runtime version, or ``None``.

    WebView2 is the only piece of this stack that is a *runtime* dependency of the built application
    rather than a build dependency, and it is checked here anyway: a machine that cannot run the app
    it just built is worth knowing about before the build, not after.

    Detection is the registry key the runtime's own installer writes, which is the method Microsoft
    documents for exactly this question. Three locations are tried because there are three ways it
    gets installed: 64-bit machine-wide (under ``WOW6432Node`` — the key is written by a 32-bit
    updater even on 64-bit Windows), 32-bit machine-wide, and per-user. A ``pv`` of ``0.0.0.0``
    means "the key exists but the runtime was removed" and is treated as absent, which is what it
    is.

    Returns ``None`` on any non-Windows platform without pretending to have looked: WebView2 is a
    Windows component, and on macOS/Linux the webview is WKWebView/WebKitGTK. Those platforms are
    untested for this application (see ``docs/DESKTOP.md``) and this function does not claim
    otherwise.
    """
    if sys.platform != "win32":
        return None
    try:
        import winreg  # noqa: PLC0415 - Windows-only, imported where it is used
    except ImportError:  # pragma: no cover - only on a non-Windows interpreter
        return None

    reader = hive_reader
    if reader is None:
        def reader(hive: int, subkey: str) -> Optional[str]:
            try:
                with winreg.OpenKey(hive, subkey) as key:
                    value, _ = winreg.QueryValueEx(key, "pv")
            except OSError:
                return None
            return str(value)

    client = r"{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"
    locations = (
        (winreg.HKEY_LOCAL_MACHINE, rf"SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{client}"),
        (winreg.HKEY_LOCAL_MACHINE, rf"SOFTWARE\Microsoft\EdgeUpdate\Clients\{client}"),
        (winreg.HKEY_CURRENT_USER, rf"SOFTWARE\Microsoft\EdgeUpdate\Clients\{client}"),
    )
    for hive, subkey in locations:
        value = reader(hive, subkey)
        if value and value != "0.0.0.0":
            return value
    return None


CARGO_REMEDY = (
    "install Rust from https://rustup.rs — on Windows choose the MSVC host triple, which also\n"
    "    needs the Visual Studio Build Tools with the 'Desktop development with C++' workload"
)
TAURI_CLI_REMEDY = 'cargo install tauri-cli --version "^2"'
NODE_REMEDY = "install Node from https://nodejs.org (LTS)"
WEBVIEW2_REMEDY = (
    "install the WebView2 Evergreen Runtime:\n"
    "    https://developer.microsoft.com/microsoft-edge/webview2/  (it ships with Windows 11\n"
    "    and with any installed Edge, so this is usually already true)"
)


def check_prerequisites(*, run=subprocess.run, webview=webview2_version) -> List[Prerequisite]:
    """Everything the build needs, in the order it would fail without them.

    ``node`` is listed as **not required**, and that is a deliberate correction rather than an
    oversight. The frontend has no bundler and no build step — ``frontendDist`` points at a
    directory of static files that Tauri embeds directly — so ``cargo tauri build`` never invokes
    node. What node is for is ``apps/desktop/package.json``, which exists so that ``npm run dev``
    works the way it does in every other desktop project. Reporting it as mandatory would be
    inventing a requirement, and a prerequisite check that is wrong about one entry is a
    prerequisite check nobody reads.
    """
    checks = [
        Prerequisite(
            name="cargo",
            found=_tool_version(["cargo", "--version"], run=run),
            required=True,
            remedy=CARGO_REMEDY,
        ),
        Prerequisite(
            name="rustc",
            found=_tool_version(["rustc", "--version", "--verbose"], run=run),
            required=True,
            remedy=CARGO_REMEDY,
        ),
        Prerequisite(
            name="cargo tauri",
            found=_tool_version(["cargo", "tauri", "--version"], run=run),
            required=True,
            remedy=TAURI_CLI_REMEDY,
            note="the CLI that reads tauri.conf.json and drives the bundler",
        ),
        Prerequisite(
            name="node",
            found=_tool_version(["node", "--version"], run=run),
            required=False,
            remedy=NODE_REMEDY,
            note="only for the `npm run` aliases; the build itself does not use it",
        ),
        Prerequisite(
            name="WebView2 runtime",
            found=webview(),
            required=sys.platform == "win32",
            remedy=WEBVIEW2_REMEDY,
            note="a runtime dependency of the built app, not of the build",
        ),
    ]
    return checks


# =================================================================================================
# Verification — properties of the artefact, never the exit code
# =================================================================================================

@dataclass
class Check:
    """One verification, its verdict, and one line a person can read."""

    name: str
    passed: bool
    detail: str


@dataclass
class BuildArtifacts:
    """What a build produced, once it has been looked at rather than assumed."""

    executable: Optional[Path] = None
    installers: Dict[str, Path] = field(default_factory=dict)
    checks: List[Check] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.checks) and all(check.passed for check in self.checks)


def pe_machine(path: Path) -> Optional[int]:
    """The COFF machine type of a PE file, or ``None`` if it is not one.

    Hand-parsed from the header rather than shelled out to ``dumpbin`` (which needs a Visual Studio
    developer prompt) or a PE library (which would be a dependency this script does not otherwise
    have). The layout is fixed by the format: ``MZ`` at 0, a little-endian u32 at 0x3C giving the
    offset of the PE signature, ``PE\\0\\0`` there, then the u16 machine type immediately after.

    Returns ``None`` for anything that is not a PE, which is the correct answer for a truncated
    file, an empty file or a shell script with the wrong name.
    """
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    if len(raw) < 0x40 or raw[:2] != b"MZ":
        return None
    offset = int.from_bytes(raw[0x3C:0x40], "little")
    if offset + 6 > len(raw) or raw[offset:offset + 4] != b"PE\x00\x00":
        return None
    return int.from_bytes(raw[offset + 4:offset + 6], "little")


def _utf16le(text: str) -> bytes:
    return text.encode("utf-16-le")


def find_installers(targets: Sequence[str], bundle_dir: Path = BUNDLE_DIR) -> Dict[str, List[Path]]:
    """Locate the installer each target should have written, by globbing its own subdirectory.

    Globbed rather than composed from ``productName`` and version, because the exact filename is the
    bundler's business — it encodes the architecture and, for MSI, the language, and those spellings
    have changed between Tauri versions. What this script asserts about the name is only that the
    version is in it, which is the part that carries meaning.
    """
    found: Dict[str, List[Path]] = {}
    for target in targets:
        spec = BUNDLE_TARGETS[target]
        directory = bundle_dir / str(spec["subdir"])
        suffix = str(spec["suffix"])
        found[target] = sorted(
            p for p in directory.glob("*") if p.is_file() and p.name.endswith(suffix)
        )
    return found


def verify_build(
    targets: Sequence[str],
    version: str,
    *,
    started: float,
    target_dir: Path = TARGET_DIR,
    bundle_dir: Path = BUNDLE_DIR,
) -> BuildArtifacts:
    """Decide whether the build actually produced a working application. See the module docstring.

    ``started`` is the wall-clock time taken immediately before ``cargo tauri build`` was invoked,
    and it is what makes every other check meaningful: an artefact whose mtime predates it is a
    leftover, and a leftover satisfies every structural assertion below while telling you nothing
    about this run. A two-second tolerance absorbs filesystem timestamp granularity (FAT32 is
    2-second; a network share can be worse) without opening a window wide enough to admit a
    previous build.
    """
    result = BuildArtifacts()
    floor = started - 2.0

    def fresh(path: Path) -> bool:
        try:
            return path.stat().st_mtime >= floor
        except OSError:
            return False

    # --- The executable ---------------------------------------------------------------------
    exe = target_dir / EXE_NAME
    if not exe.is_file():
        result.checks.append(Check(EXE_NAME, False, f"not produced — looked in {target_dir}"))
        return result
    result.executable = exe
    size = exe.stat().st_size

    result.checks.append(
        Check(
            f"{EXE_NAME} is from this build",
            fresh(exe),
            "written by this run"
            if fresh(exe)
            else "STALE — mtime predates this build, so this is a leftover artefact",
        )
    )
    result.checks.append(
        Check(
            f"{EXE_NAME} size",
            size >= MIN_EXE_BYTES,
            f"{human_size(size)}"
            + ("" if size >= MIN_EXE_BYTES else f" — below the {human_size(MIN_EXE_BYTES)} floor"),
        )
    )

    machine = pe_machine(exe)
    result.checks.append(
        Check(
            f"{EXE_NAME} is a 64-bit PE",
            machine == PE_MACHINE_AMD64,
            PE_MACHINE_NAMES.get(machine, f"machine 0x{machine:04x}" if machine else "not a PE file"),
        )
    )

    blob = exe.read_bytes()

    missing_assets = [key for key in EMBEDDED_ASSET_KEYS if key.encode("utf-8") not in blob]
    result.checks.append(
        Check(
            "frontend embedded",
            not missing_assets,
            f"all {len(EMBEDDED_ASSET_KEYS)} asset keys present"
            if not missing_assets
            else "MISSING " + ", ".join(missing_assets) + " — the window would open blank",
        )
    )

    version_markers = {
        "ProductName": _utf16le("ProductName") in blob,
        "ForgeLoop": _utf16le("ForgeLoop") in blob,
        version: _utf16le(version) in blob,
    }
    absent = [name for name, present in version_markers.items() if not present]
    result.checks.append(
        Check(
            "Windows version resource",
            not absent,
            f"ProductName / ForgeLoop / {version} present (UTF-16LE)"
            if not absent
            else "MISSING " + ", ".join(absent) + " — the resource step did not run",
        )
    )

    # --- The installers ---------------------------------------------------------------------
    located = find_installers(targets, bundle_dir=bundle_dir)
    for target in targets:
        spec = BUNDLE_TARGETS[target]
        candidates = located[target]
        if not candidates:
            result.checks.append(
                Check(
                    f"{target} installer",
                    False,
                    f"not produced — nothing matching *{spec['suffix']} in "
                    f"{bundle_dir / str(spec['subdir'])}",
                )
            )
            continue
        # Newest wins: a rebuild after a version bump leaves the older file in place, and the one
        # this run produced is the one being judged.
        installer = max(candidates, key=lambda p: p.stat().st_mtime)
        result.installers[target] = installer
        weight = installer.stat().st_size

        result.checks.append(
            Check(
                f"{target} installer is from this build",
                fresh(installer),
                installer.name
                if fresh(installer)
                else f"STALE — {installer.name} predates this build",
            )
        )
        head = installer.read_bytes()[:8]
        magic = bytes(spec["magic"])  # type: ignore[arg-type]
        result.checks.append(
            Check(
                f"{target} installer format",
                head.startswith(magic),
                str(spec["magic_name"])
                if head.startswith(magic)
                else f"not a {spec['magic_name']} — header is {head!r}",
            )
        )
        result.checks.append(
            Check(
                f"{target} installer carries the version",
                version in installer.name,
                installer.name
                if version in installer.name
                else f"{installer.name} does not contain {version}",
            )
        )
        minimum = int(spec["min_bytes"])  # type: ignore[arg-type]
        result.checks.append(
            Check(
                f"{target} installer size",
                weight >= minimum,
                human_size(weight)
                + ("" if weight >= minimum else f" — below the {human_size(minimum)} floor"),
            )
        )

    return result


# =================================================================================================
# Driving the build
# =================================================================================================

def human_size(n: int) -> str:
    """``12.3 MiB`` — binary units, because that is what a file manager on Windows shows."""
    value = float(n)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024 or unit == "GiB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{value:.1f} GiB"  # pragma: no cover - unreachable, the loop returns


def build_command(targets: Sequence[str], *, debug: bool = False) -> List[str]:
    """The exact command line, in one place so the docs and the script cannot disagree.

    ``--features tauri-app`` is not optional. The crate keeps Tauri behind an off-by-default feature
    so that ``cargo test`` can exercise the bridge with no webview stack; the *application* needs it
    turned on, and without it Cargo silently skips the binary target (it has
    ``required-features``) and the build produces nothing while exiting 0. That is precisely the
    class of failure this script is about, and the reason the flag is here rather than in a habit.
    """
    command = ["cargo", "tauri", "build", "--features", "tauri-app"]
    if debug:
        command.append("--debug")
    command += ["--bundles", ",".join(targets)]
    return command


def _print_prerequisites(checks: Sequence[Prerequisite]) -> bool:
    print("prerequisites")
    width = max(len(c.name) for c in checks)
    for check in checks:
        if check.found is not None:
            mark, text = "ok  ", check.found
        elif check.required:
            mark, text = "MISS", "not found"
        else:
            mark, text = "--  ", "not found (optional)"
        suffix = f"   [{check.note}]" if check.note else ""
        print(f"  {mark} {check.name:<{width}}  {text}{suffix}")

    missing = [c for c in checks if not c.ok]
    if missing:
        print("\nthis machine cannot build the desktop application yet:\n")
        for check in missing:
            print(f"  {check.name} is missing —")
            print(f"    {check.remedy}\n")
    return not missing


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="build_desktop_gui.py",
        description="Build the ForgeLoop desktop application and verify the installer.",
    )
    parser.add_argument(
        "--targets",
        default="nsis",
        help=(
            "comma-separated bundle formats: "
            + ", ".join(sorted(BUNDLE_TARGETS))
            + ". Default: nsis — it needs nothing but the tauri CLI. msi additionally needs the "
            "WiX toolset, which the CLI downloads on first use and therefore needs network."
        ),
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="build the debug profile instead of release. Faster to compile, much larger, slower "
             "to run; useful only when reproducing a crash with symbols.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="report prerequisites and version agreement, then stop. Writes nothing and builds "
             "nothing, so a version disagreement is reported rather than corrected.",
    )
    parser.add_argument(
        "--no-sync-version",
        action="store_true",
        help="do not write tauri.conf.json. A version disagreement then FAILS instead of being "
             "corrected, which is what a release pipeline wants.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    unknown = [t for t in targets if t not in BUNDLE_TARGETS]
    if unknown or not targets:
        sys.stderr.write(
            f"unknown bundle target(s): {', '.join(unknown) or '(none given)'}\n"
            f"known: {', '.join(sorted(BUNDLE_TARGETS))}\n"
        )
        return 2

    print(f"repository   {REPO_ROOT}")
    print(f"application  {APP_DIR}")
    print(f"targets      {', '.join(targets)}\n")

    # --- Prerequisites, before anything expensive -------------------------------------------
    if not _print_prerequisites(check_prerequisites()):
        return 2

    # --- Versions ---------------------------------------------------------------------------
    version = package_version()
    if not version:
        sys.stderr.write(
            "\ncould not read __version__ from forgeloop/__init__.py — that file is the single\n"
            "source of truth for the version and the build cannot label an artefact without it\n"
        )
        return 2

    print(f"\nversion      {version}  (from forgeloop/__init__.py)")
    # `--check-only` never writes. A flag with "check" in its name that edits a tracked file is a
    # surprise, and the one place you most want a read-only answer is a release pipeline asking
    # "is this tree consistent?" — so it reports a disagreement exactly as `--no-sync-version` does.
    if args.no_sync_version or args.check_only:
        disagree = {
            where: found
            for where, found in version_sources().items()
            if found != version
        }
        if disagree:
            flag = "--check-only" if args.check_only else "--no-sync-version"
            sys.stderr.write(f"\nversion disagreement, and {flag} was given (nothing written):\n")
            for where, found in disagree.items():
                sys.stderr.write(f"  {where}: {found!r}, expected {version!r}\n")
            sys.stderr.write(
                "\nrun without that flag to sync tauri.conf.json; Cargo.toml is never written\n"
            )
            return 2
    else:
        previous = sync_tauri_version(version)
        if previous is not None:
            print(f"             tauri.conf.json {previous} -> {version} (synced)")

    # Cargo.toml is another owner's file: report, never write. See the module docstring.
    cargo_version = version_sources()["apps/desktop/src-tauri/Cargo.toml"]
    if cargo_version != version:
        sys.stderr.write(
            f"\napps/desktop/src-tauri/Cargo.toml says version = {cargo_version!r}, but ForgeLoop\n"
            f"is {version!r}. This script does not edit another crate's manifest. Make it read:\n\n"
            f'    version = "{version}"\n\n'
        )
        return 2

    # The blank-window failure, caught before the compile rather than after it. `frontendDist` is a
    # path in tauri.conf.json that nothing validates until tauri-codegen reads it, and an empty or
    # wrong directory embeds an empty asset table without complaining.
    if not FRONTEND_DIR.is_dir():
        sys.stderr.write(f"\nfrontendDist source is missing: {FRONTEND_DIR}\n")
        return 2
    if not (FRONTEND_DIR / "index.html").is_file():
        sys.stderr.write(
            f"\n{FRONTEND_DIR / 'index.html'} is missing. Tauri would embed an empty asset table,\n"
            "the build would succeed, and the window would open blank.\n"
        )
        return 2

    if args.check_only:
        print("\n--check-only: prerequisites and versions are consistent; nothing was built")
        return 0

    # --- Build ------------------------------------------------------------------------------
    command = build_command(targets, debug=args.debug)
    print(f"\nbuilding     {' '.join(command)}")
    print(f"working dir  {SRC_TAURI}")
    print("\nA cold cargo cache takes several minutes. Output follows.\n" + "-" * 96)

    # Hand the terminal over cleanly. The child writes to this process's stdout directly, and when
    # stdout is a pipe rather than a console Python's buffer is 8 kB and block-buffered — so
    # everything printed above would appear AFTER five minutes of cargo output, which is exactly
    # backwards for a progress report. Observed, not theorised: the first run of this script piped
    # into `tail` printed its prerequisite table below the build log.
    sys.stdout.flush()

    started = time.time()
    try:
        proc = subprocess.run(command, cwd=str(SRC_TAURI), check=False)
    except OSError as exc:
        sys.stderr.write(f"\ncould not start the build: {exc}\n")
        return 2
    elapsed = time.time() - started
    print("-" * 96 + f"\ncargo tauri build exited {proc.returncode} after {elapsed:.0f}s")

    # --- Verify, whatever the exit code said ------------------------------------------------
    #
    # Deliberately run even when the exit code is non-zero. A partial build is worth describing:
    # "the executable is fine and the bundler did not run" is a different problem from "nothing
    # compiled", and the exit code alone cannot tell them apart.
    profile_dir = SRC_TAURI / "target" / ("debug" if args.debug else "release")
    artifacts = verify_build(
        targets,
        version,
        started=started,
        target_dir=profile_dir,
        bundle_dir=profile_dir / "bundle",
    )

    print("\nverification")
    width = max((len(c.name) for c in artifacts.checks), default=0)
    for check in artifacts.checks:
        print(f"  {'ok  ' if check.passed else 'FAIL'} {check.name:<{width}}  {check.detail}")

    if proc.returncode != 0 or not artifacts.ok:
        print("\nBUILD FAILED.")
        if proc.returncode == 0:
            print(
                "cargo exited 0 and the artefacts are still wrong — which is the exact reason\n"
                "this script does not trust an exit code. Read the FAIL lines above."
            )
        return 1

    print("\nBUILD OK\n")
    print(f"  executable  {artifacts.executable}")
    print(f"              {human_size(artifacts.executable.stat().st_size)}")
    for target, path in artifacts.installers.items():
        print(f"  {target:<10}  {path}")
        print(f"              {human_size(path.stat().st_size)}")
    print(
        "\nNot verified by this script, because it cannot be without a second machine: that the\n"
        "installer installs, and that the installed application finds a Python interpreter. See\n"
        "the 'What this does not prove' section of docs/DESKTOP.md."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
