"""Batch-17: the desktop application's BUNDLE — its version, its window, and its build script.

``apps/desktop`` is the one artefact in this repository that a fast Python suite cannot build. It
needs a Rust toolchain, a linker, a WebView2 runtime and about five minutes; ``cargo tauri build``
is a separate command (``packaging/build_desktop_gui.py``) that runs it and verifies what came out.

So what is left for a hermetic suite is everything that decides whether that build will be *correct*
before it is run, and — more importantly — everything that goes stale in silence. Nothing here
starts a process, touches the network, or needs Rust installed. The three properties worth having:

1. **The version is written in four places and they all agree.** ``forgeloop/__init__.py`` is the
   source of truth; ``pyproject.toml``, ``tauri.conf.json`` and the Rust crate's ``Cargo.toml`` all
   restate it, because each is read by a different tool that has no way to ask Python. The installer
   filename, the Windows version block and the Add/Remove Programs entry all come from
   ``tauri.conf.json``, so a drifted copy there is a user reading a version number that was true two
   releases ago — and nothing else in this repository would notice.

2. **The window's minimum size is one the layout actually survives.** A minimum is a promise: below
   it the user cannot go, so at it the application must still work. ``layout.css`` has a
   narrow-window rule at a breakpoint, and the test reads that breakpoint out of the stylesheet and
   requires the configured minimum to be at or below it. That turns "the layout works at the
   minimum" from a claim into a checked relationship between two files that are otherwise unaware of
   each other — and it fails the day someone raises ``minWidth`` past the breakpoint, which would
   make the narrow-window CSS unreachable dead code without changing a pixel.

3. **The build script's verification is discriminating.** ``build_desktop_gui.verify_build`` is the
   thing standing between this project and a second hollow installer, so it is tested the only way
   a checker can honestly be tested: by feeding it broken builds and requiring it to say no. A
   verifier that has only ever been run against a good build is a verifier with no evidence.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = REPO_ROOT / "apps" / "desktop"
SRC_TAURI = APP_DIR / "src-tauri"
TAURI_CONF = SRC_TAURI / "tauri.conf.json"
LAYOUT_CSS = APP_DIR / "src" / "styles" / "layout.css"


def _load_build_script():
    """Import ``packaging/build_desktop_gui.py`` by path.

    ``packaging/`` is not a package on ``sys.path`` and deliberately is not one — it holds scripts
    that must run before anything is installed. Loading by file location is how the other packaging
    tests reach their subject and keeps this suite from depending on how it was invoked.
    """
    path = REPO_ROOT / "packaging" / "build_desktop_gui.py"
    spec = importlib.util.spec_from_file_location("forgeloop_build_desktop_gui", path)
    assert spec and spec.loader, f"cannot load {path}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


gui = _load_build_script()


@pytest.fixture(scope="module")
def conf() -> Dict:
    return json.loads(TAURI_CONF.read_text(encoding="utf-8"))


# =================================================================================================
# The version, in four places
# =================================================================================================

def test_every_version_source_agrees_with_the_python_package():
    """One version, four files, no drift.

    Reported as a mapping of the ones that disagree rather than a bare assert, so the failure names
    the file to edit instead of showing two strings and leaving you to find which is which.
    """
    sources = gui.version_sources(REPO_ROOT)
    truth = sources["forgeloop/__init__.py"]
    assert truth, "forgeloop/__init__.py has no __version__ — it is the source of truth"

    disagree = {where: found for where, found in sources.items() if found != truth}
    assert not disagree, (
        f"ForgeLoop is {truth!r}, but these disagree: {disagree}. "
        "Run `python packaging/build_desktop_gui.py --check-only`, which syncs tauri.conf.json "
        "and prints the exact edit for Cargo.toml."
    )


def test_version_sources_names_every_file_that_restates_the_version():
    """The mapping must not quietly lose an entry.

    :func:`version_sources` is what both the build script and the test above iterate; if a future
    edit dropped a key, the drift test would keep passing while covering less. Pinning the key set
    makes removing a file from the check a deliberate act.
    """
    assert set(gui.version_sources(REPO_ROOT)) == {
        "forgeloop/__init__.py",
        "pyproject.toml",
        "apps/desktop/src-tauri/tauri.conf.json",
        "apps/desktop/src-tauri/Cargo.toml",
    }


def test_syncing_the_version_rewrites_only_the_version_line(tmp_path: Path):
    """A version bump must be a one-line diff, not a reformatted document."""
    original = TAURI_CONF.read_text(encoding="utf-8")
    scratch = tmp_path / "tauri.conf.json"
    scratch.write_text(original, encoding="utf-8", newline="\n")

    previous = gui.sync_tauri_version("9.9.9", scratch)
    assert previous == json.loads(original)["version"]

    updated = scratch.read_text(encoding="utf-8")
    assert json.loads(updated)["version"] == "9.9.9"

    changed = [
        (a, b)
        for a, b in zip(original.splitlines(), updated.splitlines())
        if a != b
    ]
    assert len(changed) == 1, f"expected exactly one changed line, got {changed}"
    assert '"version"' in changed[0][0]

    # Idempotent: syncing to the value already there reports no change and does not rewrite.
    assert gui.sync_tauri_version("9.9.9", scratch) is None


def test_syncing_refuses_a_document_with_no_version_key(tmp_path: Path):
    scratch = tmp_path / "tauri.conf.json"
    scratch.write_text('{\n  "productName": "ForgeLoop"\n}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="no top-level"):
        gui.sync_tauri_version("1.2.3", scratch)


# =================================================================================================
# The bundle configuration
# =================================================================================================

def test_the_app_is_called_forgeloop_everywhere_a_user_can_read_it(conf: Dict):
    """NAMING: ForgeLoop in the window, the installer, the binary and the About box.

    ``productName`` is the installer name, the Start-menu entry and the Add/Remove Programs entry;
    the window ``title`` is the taskbar label. The binary is named by ``[[bin]]`` in Cargo.toml,
    which is read here as text rather than restated.
    """
    assert conf["productName"] == "ForgeLoop"
    assert conf["app"]["windows"][0]["title"] == "ForgeLoop"

    cargo = (SRC_TAURI / "Cargo.toml").read_text(encoding="utf-8")
    assert re.search(r'^name\s*=\s*"ForgeLoop"', cargo, re.MULTILINE), (
        "the [[bin]] target must be named ForgeLoop — it is the filename in Program Files "
        "and the name Task Manager shows"
    )


def test_the_identifier_is_a_reverse_dns_string_that_is_not_the_tauri_default(conf: Dict):
    """``com.tauri.dev`` is the scaffold's identifier and Tauri refuses to bundle with it.

    It is asserted anyway: the identifier is what Windows keys the install on, so a placeholder that
    slipped through would collide with every other unmodified Tauri app on the machine.
    """
    identifier = conf["identifier"]
    assert re.fullmatch(r"[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)+", identifier), identifier
    assert "tauri" not in identifier.lower()
    assert "forgeloop" in identifier.lower()


def test_windows_installer_targets_are_the_ones_the_build_script_knows_how_to_verify(conf: Dict):
    """Every declared bundle target must have a verification recipe in the build script.

    This is the coupling that matters: adding a target to ``tauri.conf.json`` and forgetting to
    teach ``build_desktop_gui`` what a good one looks like would produce an artefact nobody checks —
    which is how the unverified installer gets shipped, one target at a time.
    """
    targets = conf["bundle"]["targets"]
    assert targets, "bundle.targets must be explicit, never the 'all' default"
    assert "nsis" in targets, "NSIS is the primary Windows installer for this project"
    unknown = set(targets) - set(gui.BUNDLE_TARGETS)
    assert not unknown, (
        f"{unknown} is declared in tauri.conf.json but build_desktop_gui.BUNDLE_TARGETS has no "
        "recipe for verifying it"
    )


def test_every_icon_the_bundler_is_pointed_at_exists_and_is_not_empty(conf: Dict):
    """A missing icon path fails the build late and confusingly; here it fails in milliseconds.

    Only presence and weight are checked. Whether the PNGs are the right pixel size is
    ``apps/desktop/tools/make_icons.py``'s job — it is the generator, it owns that table, and
    restating it here would be a second opinion about the icon set.
    """
    for relative in conf["bundle"]["icon"]:
        path = SRC_TAURI / relative
        assert path.is_file(), f"bundle.icon names {relative}, which does not exist"
        assert path.stat().st_size > 0, f"{relative} is empty"

    assert (SRC_TAURI / "icons" / "forgeloop.svg").is_file(), (
        "the vector source must stay in the repository so the set can be regenerated"
    )


# =================================================================================================
# The window
# =================================================================================================

def _narrow_breakpoint() -> int:
    """The largest ``max-width`` breakpoint in ``layout.css``, in CSS pixels.

    Read out of the stylesheet rather than restated, which is the entire point: the assertion below
    is about two files agreeing, and a copy of the number here would let them stop agreeing.
    """
    css = LAYOUT_CSS.read_text(encoding="utf-8")
    widths = [int(m) for m in re.findall(r"@media\s*\(max-width:\s*(\d+)px\)", css)]
    assert widths, f"{LAYOUT_CSS} has no max-width media query to check the minimum against"
    return max(widths)


def test_the_window_opens_at_a_size_that_fits_the_smallest_screen_this_app_targets(conf: Dict):
    """1366x768 is the smallest laptop panel still in circulation, and its *work area* is smaller.

    Windows reserves roughly 40 logical pixels for the taskbar, so the usable height there is about
    728. A default taller than that opens centred and clipped at both edges — the window is still
    usable and still resizable, but the first thing a user on an old laptop sees is an application
    that does not fit, which is a bad first frame for a tool whose whole pitch is that it knows what
    your machine can do.

    Tauri's ``width``/``height`` are LOGICAL pixels, so these numbers are already independent of the
    display's scale factor; on a 150% display 1120 logical is 1680 physical, and the comparison
    against a logical work area is the right one.
    """
    window = conf["app"]["windows"][0]
    assert window["width"] <= 1366, "wider than the smallest common laptop panel"
    assert window["height"] <= 728, (
        "taller than the work area of a 1366x768 screen once the taskbar is subtracted"
    )
    # ...and not so small that the default is indistinguishable from the minimum.
    assert window["width"] >= window["minWidth"] + 200
    assert window["height"] >= window["minHeight"] + 120


def test_the_minimum_window_size_is_one_the_stylesheet_has_a_rule_for(conf: Dict):
    """The minimum must sit at or below the narrow-window breakpoint. See the module docstring.

    Two failures are caught by one comparison. Raise ``minWidth`` above the breakpoint and the
    narrow-window CSS becomes unreachable — dead code that looks maintained. Lower the breakpoint
    below ``minWidth`` and the layout at its own minimum is running rules written for a wider
    window, which is the case nobody looked at.
    """
    window = conf["app"]["windows"][0]
    breakpoint_px = _narrow_breakpoint()
    assert window["minWidth"] <= breakpoint_px, (
        f'minWidth is {window["minWidth"]} but the narrowest rule in layout.css applies at '
        f"{breakpoint_px}px and below, so it can never apply. Either lower the minimum or "
        "delete the rule."
    )
    assert window["resizable"] is True
    assert window["minHeight"] >= 400, "below this the screen header plus status bar leave no body"


def test_the_window_paints_its_background_before_the_page_loads(conf: Dict):
    """A cold start must not flash white. The colour is the TUI's, and it is checked against it."""
    from forgeloop.tui.theme import TOKYONIGHT

    declared = conf["app"]["windows"][0]["backgroundColor"].lower()
    assert declared == TOKYONIGHT.background.hex.lower(), (
        "the window's pre-paint colour must be the same background as the terminal UI; "
        "two ForgeLoop surfaces with different backgrounds is the drift this repo keeps paying for"
    )


def test_the_security_posture_is_declared_and_locked(conf: Dict):
    """The CSP and the asset protocol, asserted so a convenience edit cannot loosen them quietly."""
    security = conf["app"]["security"]
    csp = security["csp"]
    assert "default-src 'none'" in csp
    assert "unsafe-eval" not in csp
    assert "unsafe-inline" not in csp
    assert "https:" not in csp and "http://" not in csp.replace("http://ipc.localhost", "")
    assert security["freezePrototype"] is True
    assert security["assetProtocol"]["enable"] is False


# =================================================================================================
# The build script's prerequisite check
# =================================================================================================

class _FakeRun:
    """A ``subprocess.run`` that answers from a dict, so a machine can be described as a literal."""

    def __init__(self, answers: Dict[str, Optional[str]]):
        self.answers = answers

    def __call__(self, command, **kwargs):
        key = " ".join(command[:2])
        answer = self.answers.get(key, ...)
        if answer is ...:
            raise FileNotFoundError(command[0])

        class Completed:
            returncode = 0 if answer is not None else 1
            stdout = answer or ""
            stderr = ""

        return Completed()


def test_a_machine_with_the_whole_toolchain_passes():
    checks = gui.check_prerequisites(
        run=_FakeRun(
            {
                "cargo --version": "cargo 1.93.0",
                "rustc --version": "rustc 1.93.0",
                "cargo tauri": "tauri-cli 2.11.4",
                "node --version": "v22.14.0",
            }
        ),
        webview=lambda: "151.0.4129.107",
    )
    assert all(c.ok for c in checks)
    assert {c.name for c in checks} == {
        "cargo",
        "rustc",
        "cargo tauri",
        "node",
        "WebView2 runtime",
    }


def test_a_machine_with_no_rust_fails_and_says_where_to_get_it():
    checks = gui.check_prerequisites(run=_FakeRun({}), webview=lambda: "151.0")
    failed = {c.name: c for c in checks if not c.ok}
    assert "cargo" in failed
    assert "rustup.rs" in failed["cargo"].remedy


def test_a_machine_with_rust_but_no_tauri_cli_names_the_install_command():
    checks = gui.check_prerequisites(
        run=_FakeRun({"cargo --version": "cargo 1.93.0", "rustc --version": "rustc 1.93.0"}),
        webview=lambda: "151.0",
    )
    failed = {c.name: c for c in checks if not c.ok}
    assert "cargo tauri" in failed
    assert 'cargo install tauri-cli --version "^2"' in failed["cargo tauri"].remedy


def test_node_is_reported_but_never_blocks_the_build():
    """There is no frontend build step, so node is not a build prerequisite. See the function.

    Asserted because the tempting edit is to mark it required "to be safe", and that would make the
    check wrong about one of its five entries — enough for a user to stop believing the other four.
    """
    checks = gui.check_prerequisites(
        run=_FakeRun(
            {
                "cargo --version": "cargo 1.93.0",
                "rustc --version": "rustc 1.93.0",
                "cargo tauri": "tauri-cli 2.11.4",
            }
        ),
        webview=lambda: "151.0",
    )
    node = next(c for c in checks if c.name == "node")
    assert node.found is None and node.required is False and node.ok is True
    assert all(c.ok for c in checks)


def test_webview2_reads_the_registry_key_microsoft_documents():
    """Present, absent, and the tombstone value that means 'uninstalled'."""
    if sys.platform != "win32":
        pytest.skip("WebView2 is a Windows component; the function returns None elsewhere")

    assert gui.webview2_version(hive_reader=lambda hive, key: "151.0.4129.107") == "151.0.4129.107"
    assert gui.webview2_version(hive_reader=lambda hive, key: None) is None
    # `pv` of 0.0.0.0 is what EdgeUpdate leaves behind when the runtime is removed. Reporting that
    # as an installed version would send a user to a build that cannot open a window.
    assert gui.webview2_version(hive_reader=lambda hive, key: "0.0.0.0") is None


def test_the_build_command_always_enables_the_tauri_feature():
    """Without ``--features tauri-app`` Cargo SKIPS the binary target and still exits 0.

    The binary has ``required-features``, which makes an absent feature a silent skip rather than an
    error — so the flag missing from this command line is a build that succeeds and produces no
    application. It is the single most load-bearing argument here.
    """
    command = gui.build_command(["nsis"])
    assert "--features" in command and "tauri-app" in command
    assert command[:3] == ["cargo", "tauri", "build"]
    assert "--bundles" in command and "nsis" in command
    assert "--debug" not in command
    assert "--debug" in gui.build_command(["nsis"], debug=True)


# =================================================================================================
# The build script's VERIFICATION, tested against broken builds
# =================================================================================================

def _pe(size: int = gui.MIN_EXE_BYTES + 1024) -> bytes:
    """A minimal well-formed 64-bit PE: ``MZ``, an e_lfanew, ``PE\\0\\0`` and a machine type."""
    header = bytearray(b"\x00" * 0x40)
    header[0:2] = b"MZ"
    header[0x3C:0x40] = (0x40).to_bytes(4, "little")
    body = bytearray(b"PE\x00\x00" + gui.PE_MACHINE_AMD64.to_bytes(2, "little"))
    blob = bytes(header + body)
    return blob + b"\x00" * max(0, size - len(blob))


def _good_build(root: Path, version: str = "0.1.0", *, targets=("nsis",)) -> Path:
    """Lay out a target directory that a correct build would have produced."""
    release = root / "release"
    release.mkdir(parents=True, exist_ok=True)

    payload = _pe()
    payload += b"".join(k.encode("utf-8") for k in gui.EMBEDDED_ASSET_KEYS)
    payload += "ProductName".encode("utf-16-le")
    payload += "ForgeLoop".encode("utf-16-le")
    payload += version.encode("utf-16-le")
    (release / gui.EXE_NAME).write_bytes(payload)

    for target in targets:
        spec = gui.BUNDLE_TARGETS[target]
        directory = release / "bundle" / str(spec["subdir"])
        directory.mkdir(parents=True, exist_ok=True)
        name = f"ForgeLoop_{version}_x64{spec['suffix']}"
        (directory / name).write_bytes(
            bytes(spec["magic"]) + b"\x00" * int(spec["min_bytes"])
        )
    return release


def _verify(release: Path, targets=("nsis",), version: str = "0.1.0"):
    return gui.verify_build(
        list(targets),
        version,
        started=0.0,  # everything on disk is "fresh" unless a test says otherwise
        target_dir=release,
        bundle_dir=release / "bundle",
    )


def _failed(result) -> List[str]:
    return [c.name for c in result.checks if not c.passed]


def test_a_correct_build_passes_every_check(tmp_path: Path):
    """The control. Without it, the failure tests below could pass for the wrong reason."""
    result = _verify(_good_build(tmp_path))
    assert result.ok, _failed(result)
    assert result.executable and result.executable.name == gui.EXE_NAME
    assert set(result.installers) == {"nsis"}


def test_a_build_whose_frontend_did_not_embed_is_rejected(tmp_path: Path):
    """THE blank-window case: everything links, the installer is produced, the app shows nothing.

    Reproduced by writing an executable with no asset keys — which is exactly what
    ``tauri-codegen`` embeds when ``frontendDist`` resolves to an empty or wrong directory.
    """
    release = _good_build(tmp_path)
    exe = release / gui.EXE_NAME
    blob = exe.read_bytes()
    for key in gui.EMBEDDED_ASSET_KEYS:
        blob = blob.replace(key.encode("utf-8"), b"x" * len(key))
    exe.write_bytes(blob)

    result = _verify(release)
    assert not result.ok
    assert "frontend embedded" in _failed(result)


def test_a_partial_frontend_embed_is_rejected(tmp_path: Path):
    """One missing asset key is a failure, not a rounding error."""
    release = _good_build(tmp_path)
    exe = release / gui.EXE_NAME
    key = gui.EMBEDDED_ASSET_KEYS[-1]
    exe.write_bytes(exe.read_bytes().replace(key.encode("utf-8"), b"x" * len(key)))
    assert "frontend embedded" in _failed(_verify(release))


def test_a_build_with_no_windows_version_resource_is_rejected(tmp_path: Path):
    release = _good_build(tmp_path)
    exe = release / gui.EXE_NAME
    exe.write_bytes(exe.read_bytes().replace("ProductName".encode("utf-16-le"), b"\x00" * 22))
    assert "Windows version resource" in _failed(_verify(release))


def test_a_stale_installer_from_a_previous_run_is_rejected(tmp_path: Path):
    """The check that makes every other check mean something.

    The bundler can be skipped entirely — an unavailable target, a bundler that did not install —
    while the previous run's installer sits in ``bundle/`` looking perfect. Everything structural
    about it is still true. Only its age gives it away.
    """
    release = _good_build(tmp_path)
    installer = next((release / "bundle" / "nsis").glob("*-setup.exe"))
    os.utime(installer, (1_000_000, 1_000_000))  # long before any plausible build

    result = gui.verify_build(
        ["nsis"],
        "0.1.0",
        started=2_000_000.0,
        target_dir=release,
        bundle_dir=release / "bundle",
    )
    assert not result.ok
    assert "nsis installer is from this build" in _failed(result)


def test_a_stale_executable_is_rejected(tmp_path: Path):
    release = _good_build(tmp_path)
    os.utime(release / gui.EXE_NAME, (1_000_000, 1_000_000))
    result = gui.verify_build(
        ["nsis"], "0.1.0", started=2_000_000.0, target_dir=release, bundle_dir=release / "bundle"
    )
    assert f"{gui.EXE_NAME} is from this build" in _failed(result)


def test_a_missing_installer_is_rejected_even_though_the_executable_is_perfect(tmp_path: Path):
    """cargo compiled, the bundler did not run. Exit code 0 cannot tell you this."""
    release = _good_build(tmp_path, targets=())
    result = _verify(release)
    assert not result.ok
    assert "nsis installer" in _failed(result)
    # ...and the executable's own checks still pass, so the report says which half worked.
    assert f"{gui.EXE_NAME} is a 64-bit PE" not in _failed(result)


def test_a_truncated_installer_is_rejected(tmp_path: Path):
    release = _good_build(tmp_path)
    installer = next((release / "bundle" / "nsis").glob("*-setup.exe"))
    installer.write_bytes(b"MZ")
    failed = _failed(_verify(release))
    assert "nsis installer size" in failed


def test_an_installer_of_the_wrong_format_is_rejected(tmp_path: Path):
    """An MSI that is secretly a PE, which is what a misrouted bundler produces."""
    release = _good_build(tmp_path, targets=("msi",))
    installer = next((release / "bundle" / "msi").glob("*.msi"))
    installer.write_bytes(_pe(gui.MIN_EXE_BYTES + 1024))
    failed = _failed(_verify(release, targets=("msi",)))
    assert "msi installer format" in failed


def test_an_installer_carrying_the_wrong_version_is_rejected(tmp_path: Path):
    """The bundler ran with a config the compiler did not see."""
    release = _good_build(tmp_path, version="0.1.0")
    result = _verify(release, version="0.2.0")
    assert "nsis installer carries the version" in _failed(result)


def test_a_missing_executable_stops_verification_immediately(tmp_path: Path):
    """Nothing downstream is worth reporting, and a wall of consequential failures hides the cause."""
    release = tmp_path / "release"
    release.mkdir()
    result = _verify(release)
    assert not result.ok
    assert result.executable is None
    assert len(result.checks) == 1


def test_pe_machine_rejects_everything_that_is_not_a_pe(tmp_path: Path):
    not_pe = tmp_path / "a.exe"
    for content in (b"", b"MZ", b"#!/bin/sh\n", b"\x89PNG\r\n\x1a\n" + b"\x00" * 64):
        not_pe.write_bytes(content)
        assert gui.pe_machine(not_pe) is None
    not_pe.write_bytes(_pe())
    assert gui.pe_machine(not_pe) == gui.PE_MACHINE_AMD64
    assert gui.pe_machine(tmp_path / "does-not-exist.exe") is None


def test_an_empty_check_list_is_not_success():
    """``all([])`` is ``True``, and a verifier that ran no checks must never report OK."""
    assert gui.BuildArtifacts().ok is False
