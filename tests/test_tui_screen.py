"""Batch-16: the home screen (``forgeloop/tui/screen.py``) and its command registry
(``forgeloop/tui/commands.py``).

Hermetic and fast, in the specific sense that matters for a terminal UI: **nothing here needs a
terminal**. The renderer is a pure function of ``(state, theme, size)``, so every test hands it a
size it invents, a colour mode it names, and an ``ascii_only`` it chooses, and asserts on the string
that comes back. No TTY, no console handle, no ``sys.stdout``, no subprocess, no clock, no sleep.

The invariants asserted here are the ones whose violation is *visible* and whose cause is
*arithmetic*:

  * **A line wider than the terminal.** It wraps, and every row below it is displaced. This is the
    defect that actually happens, it is always an off-by-one, and it always happens at a width the
    author did not try — so the width tests are a LOOP over 60, 80, 100 and 200 columns crossed with
    10, 24 and 40 rows, in every colour tier and both character sets, rather than one assertion at
    the size someone had open.
  * **A frame that is not exactly as tall as the terminal.** One row too many scrolls the screen on
    every redraw; one too few leaves the previous frame's tail visible under the new one.
  * **A block centred row by row.** The wordmark shears, and it only shears on some widths.
  * **Keybindings that do not share a right edge.** The command list stops reading as a table.
  * **A colour render whose columns differ from the plain one.** Padding computed with ``len()`` on
    a styled string is the classic cause, and it is invisible until someone turns colour off.

The degradation ladder gets its own section, because it is a *promise* about priority order and a
promise nobody checks is a promise that stops being true the first time somebody adds a row.
"""
from __future__ import annotations

import os
from dataclasses import replace

import pytest

from forgeloop.tui import logo
from forgeloop.tui.commands import (
    COMMANDS,
    KEYBINDING_RE,
    LEADER,
    MAX_DESCRIPTION_WIDTH,
    Command,
    by_key,
    by_keybinding,
    by_slash,
    handlers,
    mnemonic_letters,
    slashes,
)
from forgeloop.tui.screen import (
    ASCII_BOX_CHARS,
    ASCII_CURSOR,
    BOX_CHARS,
    BOX_MARGIN,
    COLUMN_GAP,
    CURSOR,
    Degradation,
    HomeState,
    NO_MODEL,
    PROMPT,
    STATUS_HINT,
    Size,
    plan_degradation,
    render_home,
)
from forgeloop.tui.theme import TOKYONIGHT, ColorMode, strip_ansi, visible_len

ESC = "\x1b"
THEME = TOKYONIGHT
PLAIN = ColorMode.NONE

#: The sweep. Widths and heights chosen to bracket the sizes that matter: 60 is below the reference
#: layout's comfort but above the block wordmark's 53 columns, 80x24 is the historical floor every
#: terminal supports, 100x30 is the reference screenshot's shape, and 200 is a maximised window on a
#: wide monitor. Heights 10/24/40 straddle four rungs of the degradation ladder.
WIDTHS = (60, 80, 100, 200)
HEIGHTS = (10, 24, 40)
MODES = (ColorMode.NONE, ColorMode.ANSI256, ColorMode.TRUECOLOR)

#: A small fixed registry for the byte-exact golden frame. Deliberately NOT the real
#: :data:`~forgeloop.tui.commands.COMMANDS`: a golden frame built on the live registry fails every
#: time somebody rewords a description, which trains people to regenerate goldens without reading
#: them. This one freezes the LAYOUT — pads, gaps, centring, right edges — against content that has
#: no reason to change.
DEMO = (
    Command("/help", "show help", f"{LEADER} h", "show_help"),
    Command("/models", "list models", f"{LEADER} m", "list_models"),
    Command("/quit", "leave forgeloop", f"{LEADER} q", "quit"),
)


def running_state(**overrides) -> HomeState:
    """A home screen with a model actually up. Every field explicit, so a test that cares about one
    of them does not silently depend on a default."""
    base = dict(
        version="v0.1.0",
        model="qwen3-coder-30b",
        endpoint="127.0.0.1:8080",
        key_count=1,
        commands=COMMANDS,
        notice=None,
    )
    base.update(overrides)
    return HomeState(**base)


def idle_state(**overrides) -> HomeState:
    """A home screen with nothing running — the state a first run is actually in."""
    base = dict(version="v0.1.0", model=None, endpoint=None, key_count=0,
                commands=COMMANDS, notice=None)
    base.update(overrides)
    return HomeState(**base)


def lines_of(state: HomeState, columns: int, rows: int, **kwargs) -> list[str]:
    """Render and split. Defaults to the plain tier so assertions can talk about columns directly."""
    kwargs.setdefault("mode", PLAIN)
    return render_home(state, THEME, (columns, rows), **kwargs).split("\n")


def leading(line: str) -> int:
    """Columns of blank before the first visible character. ``-1`` for a blank line, so that blank
    lines cannot masquerade as a left edge of zero."""
    stripped = strip_ansi(line)
    return -1 if not stripped.strip() else len(stripped) - len(stripped.lstrip(" "))


# =================================================================================================
# The command registry
# =================================================================================================

def test_registry_covers_the_commands_the_home_screen_promises():
    """Every command the screen is specified to offer is present, and each maps to ForgeLoop's own
    surface rather than the reference UI's — there is no ``/editor`` here because ForgeLoop does not
    open editors."""
    required = {"/help", "/models", "/serve", "/setup", "/status",
                "/doctor", "/sessions", "/connect", "/compact", "/quit"}
    assert required <= set(slashes())
    assert "/editor" not in slashes()


def test_slashes_chords_and_handlers_are_all_unique():
    """Any duplicate here is two rows fighting over one input. The registry's import-time
    self-check already refuses it; asserting again makes the failure a named test rather than a
    collection error whose traceback points at an import statement."""
    assert len(set(slashes())) == len(COMMANDS)
    assert len(set(c.keybinding for c in COMMANDS)) == len(COMMANDS)
    assert len(set(handlers())) == len(COMMANDS)


def test_every_keybinding_is_a_leader_chord():
    for c in COMMANDS:
        assert KEYBINDING_RE.match(c.keybinding), c.keybinding
        assert c.keybinding.startswith(LEADER + " ")
        assert len(c.key) == 1


def test_keybindings_follow_the_documented_mnemonic_rule():
    """The letters are not taste. ``/serve`` takes ``s``; ``/setup``, arriving later, finds ``s``
    taken and takes ``e``; ``/sessions`` walks ``s-e-s-s`` and takes ``i``. Asserting the rule (not
    the letters) means a reordered registry fails here with an explanation instead of silently
    rebinding a key the user's fingers already know."""
    assert tuple(c.key for c in COMMANDS) == mnemonic_letters()


def test_descriptions_fit_the_narrowest_supported_block():
    """The budget is arithmetic, not editorial: at 60 columns the block gets 56, and
    ``len('/sessions') + 2 + D + 2 + len('ctrl+x h')`` must fit inside it."""
    cmd_w = max(visible_len(c.slash) for c in COMMANDS)
    key_w = max(visible_len(c.keybinding) for c in COMMANDS)
    desc_w = max(visible_len(c.description) for c in COMMANDS)
    assert desc_w <= MAX_DESCRIPTION_WIDTH
    assert cmd_w + COLUMN_GAP + desc_w + COLUMN_GAP + key_w <= 60 - 2 * BOX_MARGIN


def test_lookup_accepts_a_missing_slash_but_refuses_a_prefix():
    """Tolerant of what a human types, intolerant of guessing. A dispatcher that resolves ``/q`` to
    the nearest command is a dispatcher that eventually quits when somebody meant something else."""
    assert by_slash("/models") is by_slash("models") is by_slash("  models  ")
    assert by_slash("/mod") is None
    assert by_slash("/MODELS") is None
    assert by_slash("") is None


def test_lookup_by_chord_and_by_bare_letter():
    target = by_slash("/models")
    assert by_keybinding("ctrl+x m") is target
    assert by_keybinding("  Ctrl+X   M ") is target  # normalised, not a different key
    assert by_key("m") is target
    assert by_key("M") is target
    assert by_key("mm") is None
    assert by_key("§") is None


# =================================================================================================
# Golden frames
# =================================================================================================

#: The byte-exact 80x24 frame for :data:`DEMO`. Verified by eye against the reference layout: six
#: rows of headroom, the centred wordmark, ``v0.1.0`` flush under its right edge, one blank, the
#: three-column list with the chords sharing a right edge, four blanks, the bordered box inset two
#: columns, and the status bar with the hint left and the model hard against column 80.
#:
#: To regenerate after a deliberate layout change (and only then, after looking at the new frame):
#: ``render_home(HomeState(...commands=DEMO...), TOKYONIGHT, (80, 24), mode=ColorMode.NONE)``.
GOLDEN_80x24 = [
    "",
    "",
    "",
    "",
    "",
    "",
    "             █████ ▄███▄ ████▄ ▄████ █████ █     ▄███▄ ▄███▄ ████▄",
    "             █     █   █ █   █ █     █     █     █   █ █   █ █   █",
    "             ████  █   █ ████▀ █  ██ ████  █     █   █ █   █ ████▀",
    "             █     █   █ █  █  █   █ █     █     █   █ █   █ █",
    "             █     ▀███▀ █   █ ▀████ █████ █████ ▀███▀ ▀███▀ █",
    "                                                            v0.1.0",
    "",
    "                       /help    show help        ctrl+x h",
    "                       /models  list models      ctrl+x m",
    "                       /quit    leave forgeloop  ctrl+x q",
    "",
    "",
    "",
    "",
    "  ┌──────────────────────────────────────────────────────────────────────────┐",
    "  │ > █                                                                      │",
    "  └──────────────────────────────────────────────────────────────────────────┘",
    "enter send   ctrl+x h help                1 key  127.0.0.1:8080  qwen3-coder-30b",
]


def test_golden_frame_at_80x24():
    state = running_state(commands=DEMO)
    assert lines_of(state, 80, 24) == GOLDEN_80x24


def test_golden_frame_at_100x30_has_the_reference_structure():
    """100x30 with the real registry: the shape of the reference screenshot. Asserted structurally
    rather than byte-for-byte so that rewording a description does not fail a layout test — the
    byte-exact check lives in :data:`GOLDEN_80x24` on a frozen registry."""
    rendered = lines_of(idle_state(), 100, 30)
    assert len(rendered) == 30

    block = [i for i, line in enumerate(rendered) if "█" in line and "│" not in line]
    # Five wordmark rows, contiguous, and nothing above them but blank headroom.
    assert len(block) == logo.GLYPH_HEIGHT
    assert block == list(range(block[0], block[0] + logo.GLYPH_HEIGHT))
    assert all(rendered[i] == "" for i in range(block[0]))
    assert block[0] >= 4, "the reference has generous headroom above the wordmark"

    # The version tucks directly under the wordmark, then the command list, then the box, then the
    # status bar on the very last row.
    assert rendered[block[-1] + 1].strip() == "v0.1.0"
    for c in COMMANDS:
        assert any(c.slash in line and c.description in line and c.keybinding in line
                   for line in rendered)
    assert rendered[-1].endswith(NO_MODEL)
    assert rendered[-4].lstrip().startswith(BOX_CHARS["top_left"])
    assert rendered[-2].lstrip().startswith(BOX_CHARS["bottom_left"])


# =================================================================================================
# The two hard guarantees: exact height, never too wide
# =================================================================================================

@pytest.mark.parametrize("columns", WIDTHS)
@pytest.mark.parametrize("rows", HEIGHTS)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("ascii_only", [False, True])
def test_no_line_ever_exceeds_the_width(columns, rows, mode, ascii_only):
    """The loop is the test. Off-by-one in centring is the defect that actually happens, and it only
    shows up at particular widths — a single assertion at whatever size the author had open proves
    nothing about the size the user has."""
    for state in (idle_state(), running_state(), running_state(notice="a" * 300)):
        rendered = render_home(state, THEME, (columns, rows),
                               mode=mode, ascii_only=ascii_only).split("\n")
        assert len(rendered) == rows
        for i, line in enumerate(rendered):
            assert visible_len(line) <= columns, (
                f"row {i} is {visible_len(line)} columns wide in a {columns}-column terminal: "
                f"{strip_ansi(line)!r}"
            )


@pytest.mark.parametrize("columns", [1, 2, 3, 8, 20, 53, 54, 79, 300])
@pytest.mark.parametrize("rows", [1, 2, 3, 5, 9, 23, 25, 120])
def test_pathological_sizes_still_produce_a_clean_frame(columns, rows):
    """Sizes nobody designs for: one column, one row, exactly the wordmark's own width, and a
    terminal taller than any monitor. A TUI that corrupts here corrupts on somebody's tiling window
    manager."""
    rendered = lines_of(running_state(notice="something happened"), columns, rows)
    assert len(rendered) == rows
    assert all(visible_len(line) <= columns for line in rendered)


@pytest.mark.parametrize("columns", [4, 8, 12, 20, 30, 53, 60, 100])
def test_the_last_resort_width_net_never_actually_fires(columns):
    """``_fit`` exists to stop a too-wide row from wrapping, and it does so by throwing that row's
    colour away. Every builder is supposed to make its row fit on its own, so the net should be dead
    code in practice — and this is how that gets checked without reaching inside the module: in a
    colour tier, every row with visible content is painted by construction, so a row that has
    content and no escape byte in it is a row the net stripped.
    """
    for rows in (6, 12, 24, 40):
        for line in render_home(running_state(), THEME, (columns, rows),
                                mode=ColorMode.TRUECOLOR).split("\n"):
            if strip_ansi(line).strip():
                assert ESC in line, f"the width net stripped a row at {columns}x{rows}: {line!r}"


def test_no_row_carries_trailing_whitespace():
    """Trailing spaces are invisible on screen but they make a frame diff show changes that are not
    there, and they are the residue of padding a row to the full width when it did not need to be."""
    for columns, rows in ((100, 30), (80, 24), (60, 40), (200, 10)):
        for line in lines_of(running_state(notice="heads up"), columns, rows):
            assert line == line.rstrip(" "), repr(line)


# =================================================================================================
# Centring and alignment
# =================================================================================================

@pytest.mark.parametrize("columns", WIDTHS)
def test_wordmark_is_centred_within_one_column(columns):
    """Centred as a rigid block: every row shares ONE left pad, and the block's own left and right
    margins differ by at most one column (the odd column goes right, by convention)."""
    rendered = lines_of(idle_state(), columns, 40)
    block = [line for line in rendered if "█" in line and "│" not in line]
    assert len(block) == logo.GLYPH_HEIGHT

    pads = {leading(line) for line in block}
    assert len(pads) == 1, f"the wordmark rows are staggered: {sorted(pads)}"
    left = pads.pop()
    right = columns - left - logo.width(logo.WORDMARK)
    assert abs(left - right) <= 1, f"off centre: {left} left, {right} right"


@pytest.mark.parametrize("columns", WIDTHS)
def test_version_lands_under_the_wordmarks_right_edge(columns):
    """The reference tucks the version under the final letter. The version row is padded to the
    block's width with the text flush right, and shares the block's pad — so its last visible column
    is the block's last column, whatever the version string happens to be."""
    for version in ("v0.1.0", "v12.34.56-rc1"):
        rendered = lines_of(idle_state(version=version), columns, 40)
        block = [line for line in rendered if "█" in line and "│" not in line]
        left = leading(block[0])
        version_row = strip_ansi(rendered[rendered.index(block[-1]) + 1])
        assert version_row.strip() == version
        assert len(version_row.rstrip()) == left + logo.width(logo.WORDMARK)


@pytest.mark.parametrize("columns", WIDTHS)
def test_keybindings_share_one_right_edge(columns):
    """The three columns are aligned to EACH OTHER and the block is centred once. Centring the
    columns independently would give three ragged edges; this asserts the chords end on a single
    column and the descriptions start on a single column."""
    rendered = lines_of(idle_state(), columns, 40)[:-1]  # the status hint also names a chord
    ends, starts = set(), set()
    for c in COMMANDS:
        rows = [strip_ansi(line) for line in rendered if line and c.slash + " " in strip_ansi(line)]
        assert len(rows) == 1, f"{c.slash} should appear on exactly one row"
        row = rows[0]
        ends.add(row.index(c.keybinding) + len(c.keybinding))
        starts.add(row.index(c.description))
    assert len(ends) == 1, f"the chords do not share a right edge: {sorted(ends)}"
    assert len(starts) == 1, f"the descriptions do not share a left edge: {sorted(starts)}"
    assert ends.pop() <= columns


@pytest.mark.parametrize("columns", WIDTHS)
def test_command_block_is_centred_as_a_block(columns):
    """The BLOCK is centred, not each row: every command row shares one left pad, and the block's
    margins differ by at most one column."""
    rendered = lines_of(idle_state(), columns, 40)[:-1]
    rows = [strip_ansi(line) for line in rendered
            if any(line and c.slash + " " in strip_ansi(line) for c in COMMANDS)]
    assert len(rows) == len(COMMANDS)
    pads = {len(r) - len(r.lstrip(" ")) for r in rows}
    assert len(pads) == 1
    left = pads.pop()
    width = max(len(r.rstrip()) for r in rows) - left
    assert abs(left - (columns - left - width)) <= 1


# =================================================================================================
# The input box
# =================================================================================================

@pytest.mark.parametrize("columns", WIDTHS)
@pytest.mark.parametrize("ascii_only", [False, True])
def test_input_box_is_closed_and_of_one_width(columns, ascii_only):
    """Three rows, one width, one left edge, corners on the corners. A box whose bottom border is a
    column wider than its top is the signature of a width computed with ``len()`` on a styled
    string."""
    chars = ASCII_BOX_CHARS if ascii_only else BOX_CHARS
    cursor = ASCII_CURSOR if ascii_only else CURSOR
    rendered = [strip_ansi(line)
                for line in lines_of(running_state(), columns, 40, ascii_only=ascii_only)]

    # The box is found by its ONE unambiguous row — the one carrying the prompt — and its borders
    # are the rows either side of it. Matching the corner character instead would work for the
    # Unicode set and quietly break for the ASCII one, where '+' is all four corners.
    inner = [i for i, r in enumerate(rendered) if r.lstrip().startswith(chars["vertical"])]
    assert len(inner) == 1
    top, middle, bottom = rendered[inner[0] - 1], rendered[inner[0]], rendered[inner[0] + 1]

    widths = {visible_len(r.strip()) for r in (top, middle, bottom)}
    assert len(widths) == 1, f"the box borders disagree about width: {sorted(widths)}"
    assert widths.pop() == columns - 2 * BOX_MARGIN
    assert {leading(r) for r in (top, middle, bottom)} == {BOX_MARGIN}

    assert top.strip().startswith(chars["top_left"]) and top.strip().endswith(chars["top_right"])
    assert bottom.strip().startswith(chars["bottom_left"])
    assert bottom.strip().endswith(chars["bottom_right"])
    assert set(top.strip()[1:-1]) == set(bottom.strip()[1:-1]) == {chars["horizontal"]}
    assert middle.strip().endswith(chars["vertical"])
    assert PROMPT + cursor in middle


# =================================================================================================
# The status bar
# =================================================================================================

def test_status_bar_says_so_when_nothing_is_running():
    """The honest answer, not an invented one. The whole point of the fleet is that the thing on the
    right is a model that is actually up."""
    for columns in WIDTHS:
        last = strip_ansi(lines_of(idle_state(), columns, 30)[-1])
        assert last.endswith(NO_MODEL)
        assert visible_len(last) == columns


def test_status_bar_puts_the_active_model_hard_against_the_right_edge():
    """The model's last character IS the terminal's last column, at every width — no trailing space,
    which is what 'right-aligned' has to mean if it is going to be assertable. The hint on the left
    is only there when it fits beside the model; at 60 columns it does not, and it goes."""
    for columns in WIDTHS:
        last = strip_ansi(lines_of(running_state(), columns, 30)[-1])
        assert last.endswith("qwen3-coder-30b")
        assert visible_len(last) == columns
        right = "1 key  127.0.0.1:8080  qwen3-coder-30b"
        if visible_len(STATUS_HINT) + 1 <= columns - visible_len(right):
            assert last.startswith(STATUS_HINT)
        else:
            assert last.startswith(" ")


def test_status_bar_never_shows_an_endpoint_or_keys_without_a_model():
    """An endpoint with nothing behind it is not a fact worth printing next to 'no model running'."""
    state = idle_state(endpoint="127.0.0.1:8080", key_count=4)
    last = strip_ansi(lines_of(state, 100, 30)[-1])
    assert "127.0.0.1" not in last and "key" not in last
    assert last.endswith(NO_MODEL)


def test_status_bar_sheds_segments_from_the_left_as_the_terminal_narrows():
    """Key count first, then the endpoint, and the model last — because the model is what the status
    bar is for."""
    state = running_state(model="a-very-long-model-name-indeed", endpoint="127.0.0.1:8080",
                          key_count=3)
    # "3 keys  127.0.0.1:8080  a-very-long-model-name-indeed" is 53 columns; the endpoint and model
    # alone are 45; the model alone is 29. The three widths below sit one either side of each cut.
    wide = strip_ansi(lines_of(state, 200, 30)[-1])
    assert "3 keys" in wide and "127.0.0.1:8080" in wide

    medium = strip_ansi(lines_of(state, 50, 30)[-1])
    assert "3 keys" not in medium
    assert "127.0.0.1:8080" in medium
    assert medium.endswith("a-very-long-model-name-indeed")

    narrow = strip_ansi(lines_of(state, 32, 30)[-1])
    assert "127.0.0.1:8080" not in narrow
    assert narrow.endswith("a-very-long-model-name-indeed")

    tiny = strip_ansi(lines_of(state, 12, 30)[-1])
    assert visible_len(tiny) <= 12


def test_singular_and_plural_key_counts():
    assert "1 key " in strip_ansi(lines_of(running_state(key_count=1), 200, 30)[-1])
    assert "2 keys" in strip_ansi(lines_of(running_state(key_count=2), 200, 30)[-1])
    assert "key" not in strip_ansi(lines_of(running_state(key_count=0), 200, 30)[-1])


# =================================================================================================
# Degradation
# =================================================================================================

def test_degradation_fires_in_the_documented_order():
    """Sweep the height downward at a comfortable width and watch the ladder.

    Two assertions, and both matter. The level never moves *backwards* as the terminal shrinks — a
    ladder that un-degrades would make the frame flicker between two layouts on a slow resize. And
    the distinct levels observed, in the order observed, are exactly the documented sequence: no rung
    is skipped and none arrives out of turn.
    """
    state = idle_state()
    observed = [plan_degradation(state, (100, h)) for h in range(40, 0, -1)]

    assert observed == sorted(observed), "the ladder went backwards as the terminal shrank"

    distinct = [lvl for i, lvl in enumerate(observed) if i == 0 or lvl != observed[i - 1]]
    assert distinct == [
        Degradation.FULL,
        Degradation.NO_VERSION,
        Degradation.NO_BLANKS,
        Degradation.NO_DESCRIPTIONS,
        Degradation.TEXT_TITLE,
        Degradation.TRIM_COMMANDS,
        Degradation.BARE,
    ]


def test_each_rung_gives_up_exactly_what_it_documents():
    """The ladder is ordinal: at rung k, every rung below k is also in force. This walks the height
    down and asserts the frame's CONTENT matches the level's promise at every step."""
    state = idle_state()
    for height in range(40, 2, -1):
        level = plan_degradation(state, (100, height))
        frame = "\n".join(lines_of(state, 100, height))
        rendered = frame.split("\n")

        has_version = "v0.1.0" in frame
        has_blanks = any(line == "" for line in rendered[:-1])
        has_descriptions = COMMANDS[0].description in frame
        has_block_wordmark = sum(1 for line in rendered if "█" in line and "│" not in line) >= 2
        shown = sum(1 for c in COMMANDS if c.slash in frame)

        assert has_version == (level < Degradation.NO_VERSION)
        assert has_descriptions == (level < Degradation.NO_DESCRIPTIONS)
        assert has_block_wordmark == (level < Degradation.TEXT_TITLE)
        if level < Degradation.TRIM_COMMANDS:
            assert shown == len(COMMANDS), "nothing above rung 5 is allowed to drop a command"
        else:
            # Rung 5 is only ENTERED because the full list did not fit, so at least one entry has
            # gone by the time we are standing on it. "Some commands" is the promise, not "all".
            assert shown < len(COMMANDS)
        if level is Degradation.NO_BLANKS:
            # This rung is entered because two rows were missing, so at most one can be spare — the
            # reserved rhythm really is gone here. HIGHER rungs may free far more than they needed
            # (rung 3 reflows ten list rows into three) and buy the rhythm back out of the surplus,
            # which is deliberate and is why this assertion is on the rung and not on `>=`.
            assert sum(1 for line in rendered if line == "") <= 1
        if level < Degradation.NO_BLANKS:
            assert has_blanks
        if level >= Degradation.BARE:
            assert BOX_CHARS["top_left"] not in frame


def test_width_drops_the_wordmark_without_climbing_the_ladder():
    """The block wordmark is 53 columns wide. Below that it becomes a text title — but that is a
    WIDTH constraint, not a rung, so a narrow-but-tall terminal keeps its version string and its
    blank rows."""
    tall_and_narrow = lines_of(idle_state(), 40, 40)
    assert plan_degradation(idle_state(), (40, 40)) is Degradation.FULL
    assert not any("█" in line and "│" not in line for line in tall_and_narrow)
    assert any(strip_ansi(line).strip() == logo.WORDMARK for line in tall_and_narrow)
    assert any("v0.1.0" in line for line in tall_and_narrow)
    assert any(line == "" for line in tall_and_narrow)

    wide_enough = lines_of(idle_state(), 53, 40)
    assert any("█" in line and "│" not in line for line in wide_enough)


def test_width_drops_the_descriptions_and_reflows_into_a_grid():
    """When the block cannot hold a useful description column the list goes compact — again by
    width, without the ladder moving."""
    narrow = lines_of(idle_state(), 30, 40)
    assert plan_degradation(idle_state(), (30, 40)) is Degradation.FULL
    assert COMMANDS[0].description not in "\n".join(narrow)
    for c in COMMANDS:
        assert any(c.slash in line and c.keybinding in line for line in narrow)


def test_the_compact_grid_packs_more_commands_per_row_on_a_wider_terminal():
    """The grid is what makes rung 3 buy rows rather than only columns: ten entries that occupied
    ten rows occupy three at 100 columns."""
    state = idle_state()
    rendered = lines_of(state, 100, 16)
    assert plan_degradation(state, (100, 16)) is Degradation.NO_DESCRIPTIONS
    grid = [line for line in rendered if COMMANDS[0].slash in line or "/status" in line]
    assert grid, "the grid rows vanished"
    assert max(strip_ansi(line).count(LEADER) for line in rendered[:-1]) >= 2
    for c in COMMANDS:
        assert c.slash in "\n".join(rendered)


def test_below_the_last_rung_the_bottom_of_the_frame_survives():
    """One and two rows: the input and the status bar are the functional half, so they are what is
    kept. A frame that kept the top would show a wordmark and no way to type."""
    one = lines_of(running_state(), 100, 1)
    assert len(one) == 1
    assert one[0].endswith("qwen3-coder-30b")

    two = lines_of(running_state(), 100, 2)
    assert len(two) == 2
    assert PROMPT.strip() in two[0]
    assert two[1].endswith("qwen3-coder-30b")


# =================================================================================================
# Colour
# =================================================================================================

def test_no_escape_bytes_at_all_when_colour_is_disabled():
    for columns, rows in ((100, 30), (80, 24), (60, 12)):
        assert ESC not in render_home(idle_state(), THEME, (columns, rows), mode=PLAIN)


@pytest.mark.parametrize("columns", WIDTHS)
@pytest.mark.parametrize("rows", HEIGHTS)
@pytest.mark.parametrize("mode", [ColorMode.ANSI256, ColorMode.TRUECOLOR])
def test_colour_does_not_move_a_single_column(columns, rows, mode):
    """The one property that makes ``forgeloop tui | tee log.txt`` readable, and the one that
    padding computed with ``len()`` on a styled string destroys: the coloured render with its
    escapes removed IS the plain render, byte for byte."""
    state = running_state(notice="a notice that says something")
    coloured = render_home(state, THEME, (columns, rows), mode=mode)
    plain = render_home(state, THEME, (columns, rows), mode=PLAIN)
    assert strip_ansi(coloured) == plain
    for a, b in zip(coloured.split("\n"), plain.split("\n")):
        assert visible_len(a) == visible_len(b)


def test_ascii_fallback_keeps_every_left_edge():
    """The ASCII substitutions are one column in, one column out, so nothing MOVES — the frame
    changes texture, not geometry. Row lengths can differ (a row ending in a half block loses it to
    the right-strip), so the assertion is on the left edges, which is what positions everything."""
    for columns, rows in ((100, 30), (80, 24), (60, 20)):
        unicode_frame = lines_of(running_state(), columns, rows, ascii_only=False)
        ascii_frame = lines_of(running_state(), columns, rows, ascii_only=True)
        assert len(unicode_frame) == len(ascii_frame)
        assert [leading(a) for a in unicode_frame] == [leading(b) for b in ascii_frame]
        assert "█" not in "\n".join(ascii_frame)
        assert BOX_CHARS["vertical"] not in "\n".join(ascii_frame)


# =================================================================================================
# Purity, state, and the size argument
# =================================================================================================

def test_render_is_pure():
    """Same inputs, same bytes, and the state comes back untouched. This is what the golden frames
    are standing on — a renderer with a hidden dependency turns an off-by-one into an intermittent
    failure, which is the kind nobody fixes."""
    state = running_state(notice="something")
    snapshot = replace(state)
    first = render_home(state, THEME, (100, 30), mode=PLAIN)
    second = render_home(state, THEME, (100, 30), mode=PLAIN)
    assert first == second
    assert state == snapshot


def test_the_frame_has_no_trailing_newline():
    """A full-screen frame is written after a cursor-home. A trailing newline scrolls the terminal by
    one row on every redraw, and the frame walks up the screen."""
    frame = render_home(idle_state(), THEME, (80, 24), mode=PLAIN)
    assert not frame.endswith("\n")
    assert frame.count("\n") == 23


def test_size_accepts_a_tuple_a_size_and_a_terminal_size():
    expected = render_home(idle_state(), THEME, Size(80, 24), mode=PLAIN)
    assert render_home(idle_state(), THEME, (80, 24), mode=PLAIN) == expected
    assert render_home(idle_state(), THEME, os.terminal_size((80, 24)), mode=PLAIN) == expected
    with pytest.raises(TypeError):
        render_home(idle_state(), THEME, "80x24", mode=PLAIN)


def test_non_positive_sizes_are_clamped_rather_than_crashing():
    """A detached or closing terminal reports zero. Clamping in one place means every arithmetic
    path below can assume it is subtracting from a positive number."""
    assert Size(0, -3) == Size(1, 1)
    assert len(lines_of(idle_state(), 0, 0)) == 1


def test_an_empty_command_registry_still_renders():
    """A legitimate state — a filtered list, or a very short terminal that trimmed them all. The
    ``max(())`` in the column-width calculation is the thing this catches."""
    rendered = lines_of(idle_state(commands=()), 100, 30)
    assert len(rendered) == 30
    assert all(visible_len(line) <= 100 for line in rendered)
    assert rendered[-1].endswith(NO_MODEL)


def test_a_notice_appears_above_the_input_box_and_is_never_too_wide():
    rendered = lines_of(running_state(notice="that model does not fit here"), 100, 30)
    hits = [i for i, line in enumerate(rendered) if "that model does not fit here" in line]
    assert len(hits) == 1
    assert rendered[hits[0] + 1].lstrip().startswith(BOX_CHARS["top_left"])

    long_notice = lines_of(running_state(notice="x" * 500), 80, 24)
    assert all(visible_len(line) <= 80 for line in long_notice)


def test_a_version_wider_than_the_wordmark_does_not_push_the_frame_over():
    """``version_suffix``-style right alignment overflows to the LEFT when the string is wider than
    the block, which is the right behaviour for a build identifier — but it must not overflow off
    the terminal."""
    state = idle_state(version="v0.1.0+build.20260830.deadbeefcafe.reallylong")
    for columns in WIDTHS:
        rendered = lines_of(state, columns, 40)
        assert all(visible_len(line) <= columns for line in rendered)


def test_a_whitespace_only_model_counts_as_not_running():
    """An empty string that reached this field is a bug upstream; rendering it would put a blank
    where the truth belongs."""
    assert not HomeState(model="   ").running
    assert strip_ansi(lines_of(idle_state(model="   "), 100, 30)[-1]).endswith(NO_MODEL)


# =================================================================================================
# No trailing whitespace — the promise the module docstring makes about every row
# =================================================================================================

@pytest.mark.parametrize("columns", [20, 21, 22, 40, 60, 80, 100, 200])
@pytest.mark.parametrize("rows", [6, 12, 24, 30, 50])
def test_no_row_ever_carries_trailing_whitespace(columns, rows):
    """The module docstring promises every row is emitted without trailing whitespace.

    The rung that broke it was the chord-less compact grid: every cell was padded to the cell width
    to position the cell after it, including the LAST cell on a row, which has nothing after it. It
    fired only between 20 and 22 columns — narrow enough that the chord column is dropped — which is
    exactly the kind of width nobody looks at by hand, and exactly why this sweeps.
    """
    for line in lines_of(idle_state(), columns, rows):
        assert line == line.rstrip(), f"trailing whitespace at {columns}x{rows}: {line!r}"


@pytest.mark.parametrize("columns", [20, 21, 22])
def test_the_chordless_grid_still_aligns_the_cells_it_keeps(columns):
    """Stripping the last cell's pad must not disturb the cells to its left: a row with two cells
    still starts its second cell where every other row starts one."""
    lines = lines_of(idle_state(), columns, 40)
    grid = [ln for ln in lines if ln.strip().startswith("/")]
    assert grid, "this width is expected to use the compact grid"
    lefts = {leading(ln) for ln in grid}
    assert len(lefts) == 1, f"the grid block has one left edge, got {lefts}"
