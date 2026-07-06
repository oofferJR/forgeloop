"""Tests for the friendly front-end (forgeloop/ui.py) + its CLI wiring.

The UI is pure orchestration (rich-optional, no torch). We prove: status collection returns the
expected shape; every renderer runs without raising in BOTH rich and plain modes; the no-argument
`main()` shows the home screen and returns 0 (without argparse's "required" error); the new
home/ui/status/doctor subcommands return 0; the interactive menu degrades to a static guide when
not a TTY; and importing the module drags in NO torch (purity).

Runnable standalone (`python tests/test_ui.py` -> ALL PASS) and pytest-discoverable.
"""
from __future__ import annotations

import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop import ui  # noqa: E402
from forgeloop.cli import main  # noqa: E402


def _capture(fn, *a, **k) -> str:
    buf = io.StringIO()
    with redirect_stdout(buf):
        fn(*a, **k)
    return buf.getvalue()


def test_collect_status_shape():
    st = ui.collect_status()
    for key in ("version", "root", "is_git", "example_tasks", "runs", "sft_rows",
                "dpo_rows", "repair_rows", "deps"):
        assert key in st, f"missing status key {key}"
    assert isinstance(st["example_tasks"], list)
    assert isinstance(st["deps"], dict) and "torch" in st["deps"] and "rich" in st["deps"]
    print("PASS test_collect_status_shape")


def test_renderers_do_not_raise_plain_and_rich():
    # Plain mode (force_plain=True -> no rich) and rich mode (force_plain=False) must both render.
    for plain in (True, False):
        out = _capture(ui.render_home, force_plain=plain)
        assert "FORGELOOP" in out or "forgeloop" in out.lower(), out[:200]
        _capture(ui.render_status, force_plain=plain)
        _capture(ui.render_guide, force_plain=plain)
        rc = ui.render_doctor(force_plain=plain)  # returns an int; python>=3.9 here -> 0
        assert rc == 0, rc
    print("PASS test_renderers_do_not_raise_plain_and_rich")


def test_home_output_is_ascii_safe_in_plain_mode():
    # Plain mode must never emit a decorative non-ascii glyph that a legacy console renders as '?'.
    out = _capture(ui.render_home, force_plain=True)
    # The banner + separators are pure ASCII; the only non-ascii would be a bug (raw ·/— ungated).
    nonascii = [c for c in out if ord(c) > 126]
    assert not nonascii, f"plain home leaked non-ascii chars: {nonascii!r}"
    print("PASS test_home_output_is_ascii_safe_in_plain_mode")


def test_rich_home_is_ascii_safe_when_torch_absent():
    """Regression for the em-dash-bypasses-_dash() class: the RICH home path (not just plain) must
    stay ASCII-safe on a non-utf8 sink — INCLUDING the torch-absent branch, whose 'GPU-gated' note
    once hardcoded a literal em-dash that skipped the charset gate. We force torch absent and render
    the rich path into a StringIO (encoding None -> _supports_unicode() False -> ASCII helpers AND
    rich draws ASCII borders), so ANY char > 126 in the output is a raw-glyph leak like that bug."""
    real = ui.collect_status

    def _torch_absent(root=None):
        st = real(root)
        st = dict(st)
        st["deps"] = dict(st["deps"])
        st["deps"]["torch"] = False  # force the else-branch that carries the 'GPU-gated' note
        return st

    ui.collect_status = _torch_absent  # type: ignore[assignment]
    try:
        out = _capture(ui.render_home, force_plain=False)  # rich path
    finally:
        ui.collect_status = real  # type: ignore[assignment]
    # rich's OWN box-drawing borders (U+2500..U+257F) are safe — rich re-encodes them per real
    # stream (only a StringIO ever sees the unicode). We flag any OTHER non-ascii: those are content
    # glyphs (e.g. a raw em-dash U+2014) that skipped the _dash()/_mid() charset gate.
    leaked = [c for c in out if ord(c) > 126 and not (0x2500 <= ord(c) <= 0x257F)]
    assert not leaked, f"rich home (torch absent) leaked a content glyph past the charset gate: {leaked!r}"
    print("PASS test_rich_home_is_ascii_safe_when_torch_absent")


def test_no_arg_main_shows_home_and_returns_zero():
    # `forgeloop` with no subcommand -> home screen, exit 0 (NOT argparse's required-subcommand error).
    out = io.StringIO()
    with redirect_stdout(out):
        rc = main([])
    assert rc == 0
    assert "FORGELOOP" in out.getvalue() or "forgeloop" in out.getvalue().lower()
    print("PASS test_no_arg_main_shows_home_and_returns_zero")


def test_new_subcommands_return_zero():
    for argv in (["home", "--plain"], ["status", "--plain"], ["doctor", "--plain"], ["ui", "--plain"]):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(argv)
        assert rc == 0, (argv, rc)
    print("PASS test_new_subcommands_return_zero")


def test_interactive_menu_non_tty_is_static_guide():
    # In a non-TTY context (pytest capture / pipe) the menu must NOT block on input — it prints the
    # guide once and returns 0. We also pass an _input that would raise if called, to prove it isn't.
    def _boom(_prompt):  # pragma: no cover - must never be called in the non-tty path
        raise AssertionError("interactive_menu blocked on input in a non-TTY context")

    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = ui.interactive_menu(force_plain=True, _input=_boom)
    assert rc == 0
    assert "Solve & measure" in buf.getvalue()
    print("PASS test_interactive_menu_non_tty_is_static_guide")


def test_import_is_pure_no_torch():
    import subprocess

    probe = (
        "import sys; import forgeloop.ui; "
        "assert 'torch' not in sys.modules, 'ui import pulled in torch'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "PURE_OK" in proc.stdout, (proc.stdout, proc.stderr)
    print("PASS test_import_is_pure_no_torch")


def main_() -> int:
    test_collect_status_shape()
    test_renderers_do_not_raise_plain_and_rich()
    test_home_output_is_ascii_safe_in_plain_mode()
    test_rich_home_is_ascii_safe_when_torch_absent()
    test_no_arg_main_shows_home_and_returns_zero()
    test_new_subcommands_return_zero()
    test_interactive_menu_non_tty_is_static_guide()
    test_import_is_pure_no_torch()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main_())
