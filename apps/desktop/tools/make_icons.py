"""Regenerate the application icon set from ``src-tauri/icons/forgeloop.svg``.

    .venv/Scripts/python.exe apps/desktop/tools/make_icons.py
    cd apps/desktop && npm run icons          # the same thing, spelled the way people type it

Run it from anywhere: every path is derived from this file's location, never from the working
directory. It writes into ``apps/desktop/src-tauri/icons/`` and prints what it wrote.

--------------------------------------------------------------------------------------------------
ONE SOURCE, MANY RASTERS
--------------------------------------------------------------------------------------------------
``src-tauri/icons/forgeloop.svg`` is the mark. Everything beside it — nineteen PNGs, a Windows
``.ico`` and a macOS ``.icns`` — is generated from that one file and must never be edited by hand.
An icon set is a dozen files that all have to say the same thing, and the moment one of them is
opened in an image editor the set has two authors and starts to drift; this repository has been
bitten by a duplicated constant drifting from its source often enough to treat a palette the same
way (see ``packaging/build_desktop.py``, which derives the Windows Terminal scheme from
``forgeloop/tui/theme.py`` for exactly this reason). Regenerating is cheap, so nothing is hand-made.

--------------------------------------------------------------------------------------------------
WHY ``cargo tauri icon`` AND NOT AN IMAGING LIBRARY
--------------------------------------------------------------------------------------------------
This script is a thin, checked wrapper around::

    cargo tauri icon src-tauri/icons/forgeloop.svg --output src-tauri/icons

which is the same CLI you already need in order to build the application at all. That is the whole
argument: regenerating the icons adds *zero* prerequisites over building, it rasterises the SVG
through resvg, and it is the tool whose opinion about which filenames constitute "the icon set" is
the authoritative one — the bundler that reads them is the same program. An earlier version of this
script drew the mark directly with Pillow. That worked, but it made the icon a second definition of
the mark in a second language with no vector source, it added an imaging dependency to a build
step, and it could not produce the ``.icns`` at all.

The wrapper still earns its place. ``cargo tauri icon`` (2.11.4, measured) **panics** on a malformed
input instead of reporting an error, and exits **0** while doing it — an XML comment containing a
double hyphen is enough, which is easy to write and produces ``called `Result::unwrap()` on an
`Err`value: ParsingFailed`` and no icons. A caller that trusted the exit code would report success
and leave the previous set in place. So this script checks the tool exists first, and verifies the
files afterwards: every expected name present, non-empty, and the right pixel dimensions.

--------------------------------------------------------------------------------------------------
WHAT IS PRUNED, AND WHY
--------------------------------------------------------------------------------------------------
``cargo tauri icon`` always emits ``android/`` and ``ios/`` subtrees. They are deleted here.
ForgeLoop's desktop application has no mobile targets — no ``tauri android init``, no Gradle
project, nothing that would ever read them — and thirty committed launcher PNGs for platforms this
project does not build is a claim it cannot support. Deleting them is part of generation, so the
result is reproducible rather than a state somebody once tidied by hand.

The Windows Store logos (``Square*Logo.png``, ``StoreLogo.png``) are *kept* even though the NSIS and
MSI bundles do not read them: unlike the mobile trees they cost 40 kB, they are part of the desktop
set the tool produces, and an MSIX target is a config line away rather than a new toolchain.
"""
from __future__ import annotations

import argparse
import filecmp
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = [
    "APP_DIR",
    "ICON_DIR",
    "SVG_SOURCE",
    "EXPECTED",
    "PRUNED_SUBTREES",
    "MISSING_TAURI_CLI_MESSAGE",
    "png_size",
    "verify_icons",
    "main",
]

# --- Anchors. Everything hangs off this file, never off os.getcwd(). ------------------------------
TOOLS_DIR = Path(__file__).resolve().parent
APP_DIR = TOOLS_DIR.parent
SRC_TAURI = APP_DIR / "src-tauri"
ICON_DIR = SRC_TAURI / "icons"
SVG_SOURCE = ICON_DIR / "forgeloop.svg"

#: Every file the generator must produce, mapped to the square pixel size it must be. ``None`` means
#: "container format, dimensions are not a single number" — the ``.ico`` holds six sizes and the
#: ``.icns`` holds five, and both are checked for a plausible size rather than a shape.
#:
#: This table is written out rather than discovered by listing the directory afterwards, because the
#: entire point of it is to fail when a name STOPS being produced. A list derived from the output
#: would agree enthusiastically with an output that had lost half its files.
EXPECTED: Dict[str, Optional[int]] = {
    # The four names tauri.conf.json's `bundle.icon` array points at.
    "32x32.png": 32,
    "128x128.png": 128,
    "128x128@2x.png": 256,
    "icon.ico": None,
    # The rest of the desktop set. `icon.png` is the 512px master Tauri uses as a generic fallback
    # and what the About box and the Linux .desktop entry would read; `icon.icns` is macOS.
    "64x64.png": 64,
    "icon.png": 512,
    "icon.icns": None,
    # Windows Store / MSIX logos. Unused by NSIS and MSI; see the module docstring.
    "Square30x30Logo.png": 30,
    "Square44x44Logo.png": 44,
    "Square71x71Logo.png": 71,
    "Square89x89Logo.png": 89,
    "Square107x107Logo.png": 107,
    "Square142x142Logo.png": 142,
    "Square150x150Logo.png": 150,
    "Square284x284Logo.png": 284,
    "Square310x310Logo.png": 310,
    "StoreLogo.png": 50,
}

#: Emitted by the tool, deleted by this script. See the module docstring.
PRUNED_SUBTREES = ("android", "ios")

#: Files whose bytes are NOT reproducible, so ``--check`` compares everything else and only checks
#: that these exist and are the right weight.
#:
#: MEASURED, not assumed. Rendering the same SVG twice in a row with the same tauri-cli (2.11.4)
#: produces an ``icon.icns`` of *identical length* (83,732 bytes) whose contents differ in 66,369
#: bytes from offset 10 onwards — the compressed image region. Every PNG and the ``.ico`` are
#: byte-identical across the same two runs, so this is specific to the ICNS writer and not to
#: rasterisation.
#:
#: Without this exclusion ``--check`` reports a difference on every single run, on a set nobody
#: touched. A check that always fails is a check people learn to ignore, and then it is worse than
#: no check at all — it is the one that was green-adjacent on the day something really did drift.
#: The cost is stated plainly: a hand-edited ``icon.icns`` would not be caught by ``--check``. It is
#: still caught by :func:`verify_icons` if it is missing or truncated, it is regenerated by every
#: ordinary run of this script, and it is the macOS icon on a project whose only tested platform is
#: Windows.
NONDETERMINISTIC = frozenset({"icon.icns"})

#: A container format is not verified by shape, so it is verified by weight: an ``.ico`` holding six
#: images down to 16x16 and one 256x256 cannot be smaller than this, and a truncated or empty write
#: is the failure this catches. Deliberately far below the ~14 kB the current mark produces, because
#: the number that matters is "obviously broken", not "changed".
MIN_CONTAINER_BYTES = 2048

MISSING_TAURI_CLI_MESSAGE = """\
`cargo tauri` is not available, so there is nothing to rasterise the icon with.

Install it — it is the same tool that builds the application, so this is not an extra
dependency for icons, it is the dependency you already needed:

  cargo install tauri-cli --version "^2"

Then re-run this script. Nothing has been changed on disk.
"""


# =================================================================================================
# Prerequisites
# =================================================================================================

def tauri_cli_version(*, run=subprocess.run) -> Optional[str]:
    """The version string of ``cargo tauri``, or ``None`` if the subcommand is not installed.

    ``run`` is injected so a test can describe a machine without the CLI without uninstalling
    anything. Every failure mode collapses to ``None`` on purpose — a missing ``cargo``, a missing
    ``cargo-tauri`` shim, a PATH that resolves to something that is not executable — because the
    caller's response to all of them is the same message, and distinguishing them would be a
    taxonomy nobody acts on.
    """
    try:
        proc = run(
            ["cargo", "tauri", "--version"],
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
    return (proc.stdout or "").strip() or None


# =================================================================================================
# Verification
# =================================================================================================

def png_size(path: Path) -> Tuple[int, int]:
    """``(width, height)`` of a PNG, read from its IHDR chunk.

    Sixteen bytes of struct rather than an image library. Pillow is in the development environment
    and would do this in one line, but this script's whole claim is that regenerating the icons
    needs nothing beyond the toolchain that builds the app; importing Pillow to check a header would
    quietly put that claim back. The PNG signature and IHDR layout are fixed by the format: 8 bytes
    of signature, a 4-byte length, the literal ``IHDR``, then width and height as big-endian u32.

    Raises ``ValueError`` for anything that is not a PNG, which is the correct outcome — a file with
    the right name and the wrong contents is exactly the failure this exists to find.
    """
    raw = path.read_bytes()[:24]
    if len(raw) < 24 or raw[:8] != b"\x89PNG\r\n\x1a\n" or raw[12:16] != b"IHDR":
        raise ValueError(f"{path.name} is not a PNG")
    return (
        int.from_bytes(raw[16:20], "big"),
        int.from_bytes(raw[20:24], "big"),
    )


def verify_icons(directory: Path) -> List[str]:
    """Check the generated set. Returns a list of problems; empty means good.

    Three checks, and they are the three things that actually go wrong: a file the tool stopped
    emitting (a CLI upgrade renames something), a file that is present but empty or truncated (an
    interrupted write, a full disk), and a file whose pixel dimensions are not what the name
    promises. The last one sounds paranoid until you remember that ``128x128@2x.png`` must be 256
    pixels — a set where it is 128 looks perfectly fine in a file listing and produces a blurry icon
    on every high-DPI display.
    """
    problems: List[str] = []
    for name, size in sorted(EXPECTED.items()):
        path = directory / name
        if not path.is_file():
            problems.append(f"{name}: not generated")
            continue
        weight = path.stat().st_size
        if size is None:
            if weight < MIN_CONTAINER_BYTES:
                problems.append(
                    f"{name}: {weight} bytes, expected at least {MIN_CONTAINER_BYTES} — "
                    "the container looks truncated"
                )
            continue
        if weight == 0:
            problems.append(f"{name}: empty file")
            continue
        try:
            width, height = png_size(path)
        except (OSError, ValueError) as exc:
            problems.append(f"{name}: {exc}")
            continue
        if (width, height) != (size, size):
            problems.append(f"{name}: {width}x{height}, expected {size}x{size}")
    return problems


# =================================================================================================
# Generation
# =================================================================================================

def generate(destination: Path, *, run=subprocess.run) -> int:
    """Rasterise :data:`SVG_SOURCE` into ``destination``. Returns a process-style exit code.

    ``cwd`` is ``src-tauri`` because ``cargo tauri`` locates the project by walking up for a
    ``tauri.conf.json``; running it from the repository root finds nothing and running it from a
    parent of two Tauri projects would find the wrong one.

    The exit code is checked *and then ignored as insufficient* — see the module docstring on the
    panic-with-status-0 behaviour. :func:`verify_icons` is what decides whether this worked.
    """
    destination.mkdir(parents=True, exist_ok=True)
    proc = run(
        ["cargo", "tauri", "icon", str(SVG_SOURCE), "--output", str(destination)],
        cwd=str(SRC_TAURI),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout or "")
        sys.stderr.write(proc.stderr or "")
        sys.stderr.write(f"\ncargo tauri icon exited {proc.returncode}\n")
        return proc.returncode
    # The panic path: exit 0, no files, the message on stderr.
    combined = (proc.stdout or "") + (proc.stderr or "")
    if "panicked at" in combined:
        sys.stderr.write(combined)
        sys.stderr.write(
            "\ncargo tauri icon PANICKED (and still exited 0). The usual cause is invalid XML in\n"
            f"{SVG_SOURCE.name} — an XML comment may not contain a double hyphen.\n"
        )
        return 1
    for subtree in PRUNED_SUBTREES:
        shutil.rmtree(destination / subtree, ignore_errors=True)
    return 0


def _report(directory: Path) -> None:
    """Print the set, largest first, so a truncated file is visible at a glance."""
    files = sorted(
        (directory / name for name in EXPECTED),
        key=lambda p: (-p.stat().st_size if p.is_file() else 0, p.name),
    )
    root = directory.parents[3] if len(directory.parents) > 3 else directory
    for path in files:
        if path.is_file():
            try:
                shown = path.relative_to(root)
            except ValueError:
                shown = path
            print(f"  {str(shown):<60} {path.stat().st_size:>8,} bytes")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Regenerate apps/desktop/src-tauri/icons from forgeloop.svg.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help=(
            "Do not write. Render into a temporary directory and report any committed icon that "
            "differs from a fresh render of the SVG. Note that this pins the tauri-cli version as "
            "well as the mark: a CLI upgrade can change PNG encoding without changing a pixel, so "
            "a difference here means 'regenerate and look', not 'someone edited an icon'. It is "
            "deliberately not part of the pytest suite for that reason. The files in "
            "NONDETERMINISTIC are checked for presence only — see the constant for the measurement "
            "behind that."
        ),
    )
    args = parser.parse_args(argv)

    if not SVG_SOURCE.is_file():
        sys.stderr.write(f"the mark is missing: {SVG_SOURCE}\n")
        return 2

    version = tauri_cli_version()
    if version is None:
        sys.stderr.write(MISSING_TAURI_CLI_MESSAGE)
        return 2

    print(f"source   {SVG_SOURCE}")
    print(f"tool     {version}")

    if args.check:
        with tempfile.TemporaryDirectory(prefix="forgeloop-icons-") as tmp:
            scratch = Path(tmp)
            code = generate(scratch)
            if code != 0:
                return code
            problems = verify_icons(scratch)
            if problems:
                sys.stderr.write("the fresh render is itself broken:\n")
                for problem in problems:
                    sys.stderr.write(f"  {problem}\n")
                return 1
            compared = [name for name in sorted(EXPECTED) if name not in NONDETERMINISTIC]
            missing = [name for name in sorted(EXPECTED) if not (ICON_DIR / name).is_file()]
            differing = [
                name
                for name in compared
                if (ICON_DIR / name).is_file()
                and not filecmp.cmp(scratch / name, ICON_DIR / name, shallow=False)
            ]
        if missing or differing:
            if missing:
                sys.stderr.write(f"\n{len(missing)} committed icon(s) are absent:\n")
                for name in missing:
                    sys.stderr.write(f"  {name}\n")
            if differing:
                sys.stderr.write(
                    f"\n{len(differing)} committed icon(s) differ from a fresh render:\n"
                )
                for name in differing:
                    sys.stderr.write(f"  {name}\n")
            sys.stderr.write("\nrun this script without --check to update them\n")
            return 1
        print(f"\nall {len(compared)} byte-comparable icons match a fresh render of the SVG")
        skipped = ", ".join(sorted(NONDETERMINISTIC))
        print(f"not byte-compared (the writer is not reproducible): {skipped}")
        return 0

    code = generate(ICON_DIR)
    if code != 0:
        return code

    problems = verify_icons(ICON_DIR)
    if problems:
        sys.stderr.write("\nthe generated set is incomplete:\n")
        for problem in problems:
            sys.stderr.write(f"  {problem}\n")
        return 1

    print(f"\nwrote {len(EXPECTED)} files to {ICON_DIR}:")
    _report(ICON_DIR)
    pruned = ", ".join(f"{name}/" for name in PRUNED_SUBTREES)
    print(f"\npruned: {pruned} (no mobile targets in this project)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
