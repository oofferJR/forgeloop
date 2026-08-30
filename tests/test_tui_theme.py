"""Batch-16: the TUI colour system (forgeloop/tui/theme.py).

Hermetic by construction and fast: no terminal, no console handle, no subprocess, no ``os.environ``
mutation, no sleeps. Every test that asks "what would this do on that terminal?" answers it by
INJECTION — a plain dict for the environment, a tiny object with an ``isatty`` for the stream, a
fake :class:`~forgeloop.tui.theme.ConsoleApi` for the Win32 calls, and an explicit ``os_name``. That
is what lets the Windows conhost degradation path be asserted on any platform, and what stops these
tests from behaving differently under ``pytest -s`` (where stdout IS a tty) than in CI.

The invariants asserted here are the ones that, if they broke, would produce the two visible TUI
failures: escapes printed literally on a terminal that cannot render them, and layout computed from
a width that is not the width the terminal will actually use.
"""
from __future__ import annotations

import io
import subprocess
import sys
from pathlib import Path

import pytest

from forgeloop.tui import theme as th
from forgeloop.tui.theme import (
    TOKYONIGHT,
    Color,
    ColorMode,
    detect_color_mode,
    enable_windows_vt,
    is_interactive_stream,
    nearest_xterm256,
    pad_to,
    strip_ansi,
    style,
    truncate_visible,
    visible_len,
    xterm256_rgb,
)

ESC = "\x1b"
REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _no_mode_leak():
    """Every test starts and ends with the process-wide mode unpinned.

    :func:`~forgeloop.tui.theme.get_color_mode` caches, so a single test that pinned a mode would
    silently decide the outcome of every later test in the file. Autouse because remembering to do
    it by hand is exactly the kind of thing that gets forgotten in the test added six months from
    now."""
    th.reset_color_mode()
    yield
    th.reset_color_mode()


class FakeStream:
    """Minimal stand-in for stdout: it only has to answer ``isatty``."""

    def __init__(self, tty: bool) -> None:
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


TTY = FakeStream(True)
PIPE = FakeStream(False)


# =================================================================================================
# Import hygiene: nothing happens until something renders
# =================================================================================================

def test_importing_the_package_detects_nothing_and_touches_no_console():
    """Detection must be LAZY. If importing ``forgeloop.tui`` resolved the colour mode, then a
    ``--no-color`` flag — or a ``NO_COLOR`` set by the CLI before the first render — would arrive
    too late to be obeyed, and on Windows the import would have reached for a console handle.

    Checked in a subprocess because this process has already imported the module; asserting on
    ``th._MODE`` in-process would only prove the fixture ran."""
    script = (
        "import sys\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "import forgeloop.tui as tui\n"
        "from forgeloop.tui import theme, logo\n"
        "assert theme._MODE is None, 'colour mode was resolved at import time'\n"
        "assert tui.TOKYONIGHT.accent.hex == '#7aa2f7'\n"
        "assert logo.width('FORGELOOP') == 53\n"
        "print('ok')\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                          timeout=120, cwd=str(REPO_ROOT))
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"


def test_main_is_lazily_resolved_so_the_primitives_never_depend_on_the_app_layer():
    """``forgeloop.tui.main`` is resolved through PEP 562 on first access. Importing the package
    must not require the application module to exist, and an unknown attribute must still raise
    AttributeError rather than something exotic from the lazy hook."""
    import forgeloop.tui as tui

    with pytest.raises(AttributeError):
        tui.no_such_attribute  # noqa: B018 — the point is the raise


# =================================================================================================
# Colour values and the theme
# =================================================================================================

def test_color_from_hex_accepts_the_three_spellings():
    assert Color.from_hex("#7aa2f7") == Color(122, 162, 247)
    assert Color.from_hex("7aa2f7") == Color(122, 162, 247)
    assert Color.from_hex("#abc") == Color(0xAA, 0xBB, 0xCC)  # CSS nibble expansion
    assert Color.from_hex("#7AA2F7").hex == "#7aa2f7"          # round-trips lowercase


@pytest.mark.parametrize("bad", ["", "#12345", "#gggggg", "rgb(1,2,3)", "#12345678"])
def test_color_from_hex_rejects_garbage(bad):
    with pytest.raises(ValueError):
        Color.from_hex(bad)


def test_color_rejects_out_of_range_channels():
    with pytest.raises(ValueError):
        Color(256, 0, 0)
    with pytest.raises(ValueError):
        Color(-1, 0, 0)


def test_tokyonight_matches_the_published_palette():
    """The eight values the brief cites as published tokyonight. Pinned so a "tidy-up" of the
    palette has to be a deliberate edit to this test, not a silent shade change on screen."""
    assert TOKYONIGHT.background.hex == "#1a1b26"
    assert TOKYONIGHT.foreground.hex == "#c0caf5"
    assert TOKYONIGHT.dim.hex == "#565f89"
    assert TOKYONIGHT.accent.hex == "#7aa2f7"
    assert TOKYONIGHT.border.hex == "#3b4261"
    assert TOKYONIGHT.success.hex == "#9ece6a"
    assert TOKYONIGHT.warning.hex == "#e0af68"
    assert TOKYONIGHT.error.hex == "#f7768e"


def test_prompt_and_cursor_introduce_no_new_numbers():
    """They are role assignments of already-published values, which is why they need no citation."""
    assert TOKYONIGHT.prompt == TOKYONIGHT.accent
    assert TOKYONIGHT.cursor == TOKYONIGHT.foreground


def test_selection_is_the_one_documented_prior():
    """#283457 is chosen-by-eye. The test does not bless it as canonical — it pins the value and
    asserts the property it was chosen FOR: darker than the border, lighter than the background, so
    a highlighted row lifts without competing with the accent."""
    sel = TOKYONIGHT.selection
    assert sel.hex == "#283457"
    luma = lambda c: 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b  # noqa: E731
    assert luma(TOKYONIGHT.background) < luma(sel) < luma(TOKYONIGHT.border)


def test_every_role_is_a_color_and_roles_is_derived_not_hand_listed():
    roles = TOKYONIGHT.roles()
    assert "name" not in roles
    assert set(roles) == {
        "background", "foreground", "dim", "accent", "border",
        "prompt", "cursor", "success", "warning", "error", "selection",
    }
    assert all(isinstance(c, Color) for c in roles.values())


def test_theme_is_frozen():
    with pytest.raises(Exception):  # FrozenInstanceError is a subclass of AttributeError
        TOKYONIGHT.accent = Color(0, 0, 0)  # type: ignore[misc]


# =================================================================================================
# Capability detection: the three tiers
# =================================================================================================

def test_truecolor_from_colorterm():
    for value in ("truecolor", "24bit", "TrueColor"):
        assert detect_color_mode({"COLORTERM": value}, TTY, os_name="posix") is ColorMode.TRUECOLOR


def test_256_from_term_and_as_the_conservative_default():
    assert detect_color_mode({"TERM": "xterm-256color"}, TTY, os_name="posix") is ColorMode.ANSI256
    # No COLORTERM at all: a TTY still gets colour, at the tier a 20-year-old terminal can handle.
    assert detect_color_mode({"TERM": "xterm"}, TTY, os_name="posix") is ColorMode.ANSI256
    assert detect_color_mode({}, TTY, os_name="posix") is ColorMode.ANSI256


def test_truecolor_from_recognised_terminals():
    assert detect_color_mode({"WT_SESSION": "abc"}, TTY, os_name="nt") is ColorMode.TRUECOLOR
    assert detect_color_mode(
        {"TERM_PROGRAM": "vscode"}, TTY, os_name="posix"
    ) is ColorMode.TRUECOLOR


def test_no_colour_when_not_a_tty():
    """The pytest case: stdout is captured, so the render must be plain even with COLORTERM set."""
    assert detect_color_mode({"COLORTERM": "truecolor"}, PIPE, os_name="posix") is ColorMode.NONE
    assert detect_color_mode({}, io.StringIO(), os_name="posix") is ColorMode.NONE


def test_no_colour_for_term_dumb_even_on_a_tty():
    assert detect_color_mode(
        {"TERM": "dumb", "COLORTERM": "truecolor"}, TTY, os_name="posix"
    ) is ColorMode.NONE


def test_no_color_is_honoured_and_empty_no_color_is_not():
    assert detect_color_mode(
        {"NO_COLOR": "1", "COLORTERM": "truecolor"}, TTY, os_name="posix"
    ) is ColorMode.NONE
    # The standard's own carve-out: presence is the signal, but an EMPTY value means unset.
    assert detect_color_mode(
        {"NO_COLOR": "", "COLORTERM": "truecolor"}, TTY, os_name="posix"
    ) is ColorMode.TRUECOLOR
    # Any non-empty value works, not just "1".
    assert detect_color_mode({"NO_COLOR": "yes please"}, TTY, os_name="posix") is ColorMode.NONE


def test_force_color_levels():
    assert detect_color_mode({"FORCE_COLOR": "3"}, PIPE, os_name="posix") is ColorMode.TRUECOLOR
    assert detect_color_mode({"FORCE_COLOR": "1"}, PIPE, os_name="posix") is ColorMode.ANSI256
    assert detect_color_mode({"FORCE_COLOR": "2"}, PIPE, os_name="posix") is ColorMode.ANSI256
    assert detect_color_mode({"FORCE_COLOR": "0"}, TTY, os_name="posix") is ColorMode.NONE
    assert detect_color_mode({"FORCE_COLOR": "false"}, TTY, os_name="posix") is ColorMode.NONE


def test_force_color_without_a_level_turns_colour_on_and_lets_env_pick_the_tier():
    assert detect_color_mode(
        {"FORCE_COLOR": "", "COLORTERM": "truecolor"}, PIPE, os_name="posix"
    ) is ColorMode.TRUECOLOR
    assert detect_color_mode({"FORCE_COLOR": ""}, PIPE, os_name="posix") is ColorMode.ANSI256


def test_force_color_beats_every_other_veto():
    """Documented precedence: an escape hatch a stray environment variable can veto is not one. All
    four vetoes — NO_COLOR, TERM=dumb, not-a-TTY, and (below) the Windows console probe — are
    skipped when FORCE_COLOR is set, so the rule in the docstring is literally true."""
    assert detect_color_mode(
        {"FORCE_COLOR": "3", "NO_COLOR": "1"}, PIPE, os_name="posix"
    ) is ColorMode.TRUECOLOR
    assert detect_color_mode(
        {"FORCE_COLOR": "3", "TERM": "dumb"}, PIPE, os_name="posix"
    ) is ColorMode.TRUECOLOR
    # ...and TERM=dumb still wins when nobody forced anything.
    assert detect_color_mode({"TERM": "dumb"}, TTY, os_name="posix") is ColorMode.NONE


def test_force_color_zero_beats_everything():
    env = {"FORCE_COLOR": "0", "COLORTERM": "truecolor", "TERM": "xterm-256color"}
    assert detect_color_mode(env, TTY, os_name="posix") is ColorMode.NONE


# --- Windows-specific degradation ----------------------------------------------------------------

def test_windows_without_vt_degrades_to_plain_text():
    """The legacy-conhost case: SetConsoleMode failed and nothing says ANSI works. A screen full of
    literal escapes is strictly worse than plain text, so we choose plain text."""
    calls = []

    def enabler():
        calls.append(1)
        return False

    assert detect_color_mode({}, TTY, os_name="nt", vt_enabler=enabler) is ColorMode.NONE
    assert calls == [1]


def test_windows_with_vt_gets_colour():
    assert detect_color_mode({}, TTY, os_name="nt", vt_enabler=lambda: True) is ColorMode.ANSI256


def test_windows_terminal_is_trusted_without_probing_the_console():
    """WT_SESSION means Windows Terminal, which always understands ANSI — no Win32 call needed."""
    calls = []

    def enabler():
        calls.append(1)
        return False

    mode = detect_color_mode(
        {"WT_SESSION": "x"}, TTY, os_name="nt", vt_enabler=enabler
    )
    assert mode is ColorMode.TRUECOLOR
    assert calls == []


def test_windows_ansi_wrapper_markers_skip_the_probe():
    for marker in ("ANSICON", "ConEmuANSI"):
        assert detect_color_mode(
            {marker: "1"}, TTY, os_name="nt", vt_enabler=lambda: False
        ) is ColorMode.ANSI256


def test_force_color_overrides_the_windows_vt_veto_but_still_attempts_it():
    calls = []

    def enabler():
        calls.append(1)
        return False

    mode = detect_color_mode(
        {"FORCE_COLOR": "3"}, PIPE, os_name="nt", vt_enabler=enabler
    )
    assert mode is ColorMode.TRUECOLOR
    assert calls == [1], "VT enabling is best-effort even when forced — only the veto is skipped"


# =================================================================================================
# enable_windows_vt: the ctypes seam
# =================================================================================================

class FakeConsole:
    """A fake Win32 console: handles that exist, modes that can be read, writes that are recorded."""

    def __init__(self, *, modes=None, handles=None, writable=True) -> None:
        self.modes = {-11: 0x0003, -12: 0x0003} if modes is None else modes
        self.handles = {-11: 100, -12: 200} if handles is None else handles
        self.writable = writable
        self.writes: list[tuple[int, int]] = []

    def std_handle(self, which: int) -> int:
        return self.handles.get(which, -1)

    def get_mode(self, handle: int):
        for which, h in self.handles.items():
            if h == handle:
                return self.modes.get(which)
        return None

    def set_mode(self, handle: int, mode: int) -> bool:
        self.writes.append((handle, mode))
        return self.writable


def test_enable_windows_vt_ors_the_flag_and_preserves_existing_mode_bits():
    """Clobbering the mode with a bare 0x0004 would switch off line input and echo for the rest of
    the process. The existing bits must survive."""
    api = FakeConsole(modes={-11: 0x0003, -12: 0x0003})
    assert enable_windows_vt(api=api, os_name="nt") is True
    assert api.writes == [(100, 0x0007), (200, 0x0007)]


def test_enable_windows_vt_is_a_noop_off_windows():
    api = FakeConsole()
    assert enable_windows_vt(api=api, os_name="posix") is False
    assert api.writes == []


def test_enable_windows_vt_skips_redirected_handles():
    """A handle whose mode cannot be read is a pipe or a file, not a console. Skipping it is
    correct; the redirected stream never needed VT."""
    api = FakeConsole(modes={-11: None, -12: 0x0001})
    assert enable_windows_vt(api=api, os_name="nt") is True
    assert api.writes == [(200, 0x0005)]


def test_enable_windows_vt_reports_failure_when_every_write_fails():
    api = FakeConsole(writable=False)
    assert enable_windows_vt(api=api, os_name="nt") is False
    assert len(api.writes) == 2  # both attempted before giving up


def test_enable_windows_vt_succeeds_if_any_one_handle_works():
    """Redirecting only stdout while stderr stays on the console is completely normal."""
    api = FakeConsole(modes={-11: None, -12: 0x0000})
    assert enable_windows_vt(api=api, os_name="nt") is True


def test_enable_windows_vt_is_idempotent():
    api = FakeConsole(modes={-11: 0x0007, -12: 0x0007})
    assert enable_windows_vt(api=api, os_name="nt") is True
    assert api.writes == [(100, 0x0007), (200, 0x0007)]


def test_enable_windows_vt_ignores_invalid_handles():
    api = FakeConsole(handles={-11: -1, -12: 0})
    assert enable_windows_vt(api=api, os_name="nt") is False
    assert api.writes == []


# =================================================================================================
# 256-colour approximation
# =================================================================================================

#: Computed, then pinned. These are not hand-picked "nice" indices — they are what the redmean
#: search over the xterm cube plus grey ramp returns, recorded so that a change to the metric or the
#: search space is something a human has to look at.
EXPECTED_INDEXES = {
    "background": 234,
    "foreground": 153,
    "dim": 60,
    "accent": 111,
    "border": 239,
    "prompt": 111,
    "cursor": 153,
    "success": 149,
    "warning": 179,
    "error": 210,
    "selection": 237,
}


def test_nearest_xterm256_is_pinned_for_the_whole_theme():
    got = {name: nearest_xterm256(c) for name, c in TOKYONIGHT.roles().items()}
    assert got == EXPECTED_INDEXES


def test_nearest_xterm256_is_deterministic_across_a_cold_cache():
    """Memoisation must be a speed-up, never a source of a different answer."""
    first = {name: nearest_xterm256(c) for name, c in TOKYONIGHT.roles().items()}
    nearest_xterm256._cache = {}  # type: ignore[attr-defined]
    second = {name: nearest_xterm256(c) for name, c in TOKYONIGHT.roles().items()}
    assert first == second


def test_nearest_xterm256_is_exact_for_colours_that_are_in_the_palette():
    assert nearest_xterm256(Color(255, 0, 0)) == 196
    assert nearest_xterm256(Color(255, 255, 255)) == 231
    assert nearest_xterm256(Color(0, 0, 0)) == 16
    assert nearest_xterm256(Color(128, 128, 128)) == 244   # the grey ramp, not the cube
    assert nearest_xterm256(Color(135, 175, 255)) == 111   # a cube vertex


def test_the_approximation_actually_lands_near_the_target():
    """"Nearest" is only meaningful if the result is close. Every role must land within 30/255 per
    channel, which is under a quantisation step of the cube in its coarsest region."""
    for name, c in TOKYONIGHT.roles().items():
        got = xterm256_rgb(nearest_xterm256(c))
        error = max(abs(a - b) for a, b in zip(c.rgb, got))
        assert error <= 30, f"{name} {c.hex} -> {got}, off by {error}"


def test_nearest_beats_every_other_palette_entry():
    """The search is exhaustive, so the winner must genuinely be the minimum. Verified against an
    independently-written brute force so a bug in the loop cannot hide behind a pinned constant."""
    from forgeloop.tui.theme import _redmean_distance, _xterm256_palette

    for c in TOKYONIGHT.roles().values():
        chosen = nearest_xterm256(c)
        best = min(_redmean_distance(c.rgb, rgb) for _, rgb in _xterm256_palette())
        assert _redmean_distance(c.rgb, xterm256_rgb(chosen)) == best


def test_xterm256_rgb_refuses_the_terminal_configurable_indices():
    """0-15 are whatever the user's terminal profile says. Claiming to know them would make our
    output depend on somebody's theme file."""
    for bad in (0, 7, 15, 256, -1):
        with pytest.raises(ValueError):
            xterm256_rgb(bad)


def test_the_cube_levels_are_not_linear():
    """A ``round(v/255*5)`` mapping — the usual shortcut — is wrong precisely because of this."""
    assert xterm256_rgb(16 + 36) == (95, 0, 0)     # the first non-zero level is 95, not 51
    assert xterm256_rgb(232) == (8, 8, 8)
    assert xterm256_rgb(255) == (238, 238, 238)


def test_dark_navy_border_quantises_to_grey_and_that_is_the_palette_not_a_bug():
    """Documented limit, pinned: the 6x6x6 cube has no dark blue (lowest non-zero level is 95), so
    #3b4261 legitimately resolves to a neutral grey on a 256-colour terminal."""
    assert xterm256_rgb(nearest_xterm256(TOKYONIGHT.border)) == (78, 78, 78)


# =================================================================================================
# SGR emission
# =================================================================================================

def test_truecolor_escape_is_exact():
    out = style("x", fg=TOKYONIGHT.accent, mode=ColorMode.TRUECOLOR)
    assert out == "\x1b[38;2;122;162;247mx\x1b[0m"


def test_ansi256_escape_is_exact():
    out = style("x", fg=TOKYONIGHT.accent, mode=ColorMode.ANSI256)
    assert out == "\x1b[38;5;111mx\x1b[0m"


def test_background_uses_48_not_38():
    assert style("x", bg=TOKYONIGHT.selection, mode=ColorMode.TRUECOLOR) == (
        "\x1b[48;2;40;52;87mx\x1b[0m"
    )
    assert style("x", bg=TOKYONIGHT.selection, mode=ColorMode.ANSI256) == "\x1b[48;5;237mx\x1b[0m"


def test_attributes_collapse_into_one_sequence():
    """One escape, not four. Fewer bytes on a slow link and a smaller diff in a render assertion."""
    out = style("x", fg=TOKYONIGHT.foreground, bg=TOKYONIGHT.background,
                bold=True, dim=True, mode=ColorMode.TRUECOLOR)
    assert out == "\x1b[1;2;38;2;192;202;245;48;2;26;27;38mx\x1b[0m"
    assert out.count(ESC) == 2  # the opening run and the reset


def test_no_colour_mode_emits_not_one_escape_byte():
    for kwargs in ({"fg": TOKYONIGHT.accent}, {"bg": TOKYONIGHT.error},
                   {"bold": True}, {"dim": True},
                   {"fg": TOKYONIGHT.accent, "bg": TOKYONIGHT.background, "bold": True}):
        out = style("hello", mode=ColorMode.NONE, **kwargs)
        assert out == "hello"
        assert ESC not in out


def test_style_with_no_attributes_is_the_identity():
    assert style("hello", mode=ColorMode.TRUECOLOR) == "hello"


def test_style_uses_the_process_mode_when_none_is_passed():
    th.set_color_mode(ColorMode.NONE)
    assert style("x", fg=TOKYONIGHT.accent) == "x"
    th.set_color_mode(ColorMode.ANSI256)
    assert style("x", fg=TOKYONIGHT.accent) == "\x1b[38;5;111mx\x1b[0m"


def test_color_mode_context_manager_restores_the_previous_pin_including_unpinned():
    assert th._MODE is None
    with th.color_mode(ColorMode.TRUECOLOR):
        assert th.get_color_mode() is ColorMode.TRUECOLOR
        with th.color_mode(ColorMode.NONE):
            assert th.get_color_mode() is ColorMode.NONE
        assert th.get_color_mode() is ColorMode.TRUECOLOR
    assert th._MODE is None, "unpinned must be restored as unpinned, not as a detected value"


# =================================================================================================
# visible_len — the single owner of width
# =================================================================================================

def test_visible_len_matches_len_for_plain_ascii():
    assert visible_len("") == 0
    assert visible_len("forgeloop") == 9


def test_visible_len_ignores_colour_escapes_in_every_tier():
    for mode in (ColorMode.TRUECOLOR, ColorMode.ANSI256, ColorMode.NONE):
        styled = style("abc", fg=TOKYONIGHT.accent, bold=True, mode=mode)
        assert visible_len(styled) == 3, mode
    # The naive version is wrong by the length of the colour — the bug this function exists for.
    assert len(style("abc", fg=TOKYONIGHT.accent, mode=ColorMode.TRUECOLOR)) == 26


def test_visible_len_is_invariant_across_colour_modes():
    """The property the plain-text tier depends on: turning colour off moves nothing."""
    text = "/help  show help"
    widths = {
        visible_len(style(text, fg=TOKYONIGHT.accent, bold=True, mode=m))
        for m in ColorMode
    }
    assert widths == {len(text)}


def test_visible_len_handles_cursor_and_erase_sequences():
    assert visible_len("\x1b[2J\x1b[H" + "hi") == 2
    assert visible_len("\x1b[10;20Hx") == 1
    # DECSC/DECRC. Their second byte (0x37/0x38) sits BELOW the @-_ range most strip-ANSI regexes
    # use, so a screen saving the cursor around a redraw would have every width over-counted by 2.
    assert visible_len("\x1b7abc\x1b8") == 3
    assert visible_len("\x1bMx") == 1        # reverse index (Fe)
    assert visible_len("\x1b(Babc") == 3     # nF: intermediates then final


def test_visible_len_handles_osc_hyperlinks():
    """OSC 8 hyperlinks wrap the label in a sequence terminated by BEL or ST. The label is what
    prints; the sequence is zero columns."""
    bel = "\x1b]8;;https://example.com\x07label\x1b]8;;\x07"
    st = "\x1b]8;;https://example.com\x1b\\label\x1b]8;;\x1b\\"
    assert visible_len(bel) == 5
    assert visible_len(st) == 5


def test_east_asian_wide_characters_are_two_columns():
    assert visible_len("日本語") == 6            # W
    assert visible_len("ａ") == 2                # F (fullwidth latin)
    assert visible_len("model: 日本") == 11      # mixed
    assert len("日本語") == 3, "len() under-counts by one column per wide char — the whole point"


def test_combining_marks_and_format_characters_are_zero_columns():
    assert visible_len("é") == 1           # e + combining acute
    assert visible_len("à́") == 1     # stacked marks
    assert visible_len("⃣") == 0            # enclosing keycap (Me)
    assert visible_len("a‍b") == 2          # ZWJ (Cf)
    assert visible_len("❤️") == 1      # variation selector (Cf) is zero-width


def test_control_characters_including_tab_count_zero():
    """Not a claim that a tab is invisible — a refusal to guess. Its width depends on the cursor
    position and the terminal's tab stops, so the TUI must never emit one, and counting it zero
    makes a stray tab show up as a visibly broken layout in a test."""
    assert visible_len("a\tb") == 2
    assert visible_len("a\x00b") == 2
    assert visible_len("\r\n") == 0


def test_strip_ansi_leaves_the_characters_and_only_the_characters():
    styled = style("hello", fg=TOKYONIGHT.error, bold=True, mode=ColorMode.TRUECOLOR)
    assert strip_ansi(styled) == "hello"
    assert strip_ansi("plain") == "plain"


# =================================================================================================
# pad_to / truncate_visible — the layout helpers built on visible_len
# =================================================================================================

def test_pad_to_pads_styled_strings_by_visible_width():
    """The classic ragged-border bug, asserted directly: ljust on a coloured string pads by nothing
    because the escapes already exceeded the target width."""
    styled = style("ab", fg=TOKYONIGHT.accent, mode=ColorMode.TRUECOLOR)
    padded = pad_to(styled, 10)
    assert visible_len(padded) == 10
    assert len(styled.ljust(10)) == len(styled), "str.ljust is fooled by the escapes"


def test_pad_to_alignments():
    assert pad_to("ab", 6) == "ab    "
    assert pad_to("ab", 6, align="right") == "    ab"
    assert pad_to("ab", 6, align="center") == "  ab  "
    assert pad_to("ab", 7, align="center") == "  ab   "  # odd column on the right, like str.center


def test_pad_to_accounts_for_wide_characters():
    assert visible_len(pad_to("日本", 10)) == 10
    assert pad_to("日本", 10) == "日本" + " " * 6


def test_pad_to_never_truncates():
    assert pad_to("abcdef", 3) == "abcdef"


def test_pad_to_rejects_a_multi_column_fill():
    with pytest.raises(ValueError):
        pad_to("a", 5, fill="日")
    with pytest.raises(ValueError):
        pad_to("a", 5, fill="ab")
    with pytest.raises(ValueError):
        pad_to("a", 5, align="middle")


def test_truncate_visible_respects_the_width_ceiling():
    assert truncate_visible("hello", 10) == "hello"
    assert truncate_visible("hello world", 8) == "hello..."
    assert visible_len(truncate_visible("hello world", 8)) == 8


def test_truncate_visible_degrades_when_the_ellipsis_will_not_fit():
    """The invariant downstream layout depends on is "never wider than width", so a tiny width
    yields a hard cut rather than a string that is wider than requested."""
    assert truncate_visible("hello", 2) == "he"
    assert truncate_visible("hello", 0) == ""
    assert visible_len(truncate_visible("hello", 3)) == 3


def test_truncate_visible_never_splits_a_wide_character_across_the_boundary():
    out = truncate_visible("日本語です", 5, ellipsis="")
    assert visible_len(out) == 4, "a two-column glyph cannot half-fit into the last column"


def test_truncate_visible_returns_unstyled_text():
    """Documented contract: truncate first, style second. Slicing a styled string correctly needs a
    full escape parser, and a TUI that needs one has a design problem."""
    styled = style("hello world", fg=TOKYONIGHT.accent, mode=ColorMode.TRUECOLOR)
    assert truncate_visible(styled, 8) == "hello..."
    assert ESC not in truncate_visible(styled, 100)


# =================================================================================================
# is_interactive_stream: the Windows NUL trap
#
# These exist because `isatty()` alone shipped a hang. On Windows the C runtime answers `_isatty`
# with "is this a character device", and NUL is one — so `forgeloop.exe > NUL < NUL`, which is what
# a scheduled task or a service wrapper writes, reported a terminal on both streams, entered the
# alternate screen and blocked forever on a keystroke that could not arrive.
# =================================================================================================

class FdStream:
    """A stdout/stdin stand-in that can answer both ``isatty`` and ``fileno``."""

    def __init__(self, tty: bool, fd: int = 1) -> None:
        self._tty = tty
        self._fd = fd

    def isatty(self) -> bool:
        return self._tty

    def fileno(self) -> int:
        return self._fd


#: A handle table standing in for msvcrt.get_osfhandle: fd 1 is a real console, fd 7 is NUL.
_HANDLES = {1: 100, 7: 700}


def _handle_for_fd(fd: int) -> int:
    return _HANDLES[fd]


def test_is_interactive_stream_is_plain_isatty_off_windows():
    """POSIX has no NUL trap: /dev/null answers isatty() False like every other non-terminal, so the
    extra probe would only add a way to be wrong."""
    assert is_interactive_stream(FdStream(True), os_name="posix") is True
    assert is_interactive_stream(FdStream(False), os_name="posix") is False


def test_is_interactive_stream_rejects_windows_nul_despite_isatty_saying_yes():
    """The regression. NUL reports isatty() True and GetConsoleMode failure; measured on Windows 10.

    Trusting isatty() here is what made `forgeloop.exe > NUL < NUL` hang forever.
    """
    console = FakeConsole(modes={-11: 0x0003}, handles={-11: 100})
    nul = FdStream(True, fd=7)  # isatty says yes, but handle 700 has no console mode
    assert is_interactive_stream(
        nul, api=console, os_name="nt", handle_for_fd=_handle_for_fd
    ) is False


def test_is_interactive_stream_accepts_a_real_windows_console():
    """The other direction, which matters just as much: the fix must not turn the actual TUI off.
    A real console answers isatty() True AND has a readable console mode."""
    console = FakeConsole(modes={-11: 0x0003}, handles={-11: 100})
    real = FdStream(True, fd=1)
    assert is_interactive_stream(
        real, api=console, os_name="nt", handle_for_fd=_handle_for_fd
    ) is True


def test_is_interactive_stream_never_probes_a_stream_that_is_not_a_tty():
    """A pipe is settled by isatty() alone; the Win32 probe is skipped, so a stream with no fileno
    is still answered rather than raising."""
    assert is_interactive_stream(PIPE, os_name="nt", handle_for_fd=_handle_for_fd) is False


def test_is_interactive_stream_resolves_failure_towards_non_interactive():
    """Every unknown resolves to "not a terminal". Calling a real terminal a pipe costs one printed
    frame; calling NUL a terminal costs a process that never exits."""
    console = FakeConsole(modes={-11: 0x0003}, handles={-11: 100})

    class NoFileno:
        def isatty(self) -> bool:
            return True

    def raising(_fd: int) -> int:
        raise OSError("closed descriptor")

    assert is_interactive_stream(
        NoFileno(), api=console, os_name="nt", handle_for_fd=_handle_for_fd
    ) is False
    assert is_interactive_stream(
        FdStream(True), api=console, os_name="nt", handle_for_fd=raising
    ) is False
    assert is_interactive_stream(
        FdStream(True), api=console, os_name="nt", handle_for_fd=lambda _fd: 0
    ) is False
