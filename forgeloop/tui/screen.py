"""The ForgeLoop home screen: one pure function that turns state plus a terminal size into the whole
frame as a single string.

This is the layout layer. It owns *where things go*; :mod:`forgeloop.tui.theme` owns what colour
they are and how wide they print, :mod:`forgeloop.tui.logo` owns the wordmark's glyphs, and
:mod:`forgeloop.tui.commands` owns what the command list says. Nothing here writes a hex value,
nothing here calls ``len()`` on something that will be printed, and nothing here touches the
terminal.

**Why the renderer is pure, and why ``size`` is a parameter.** :func:`render_home` takes
``(state, theme, size)`` and returns a string. It does not call ``shutil.get_terminal_size()``, does
not read the clock, does not ask ``sys.stdout`` anything, and does not write. That is not
minimalism for its own sake — it is what makes the layout *testable at sizes nobody has*. Off-by-one
errors in centring and padding are the defect that actually happens in terminal UIs, and they only
show up at particular widths. A renderer that queries its own size can be tested at exactly one
size: whatever the machine running the tests happens to have, which on CI is 80x24 and on a
developer's box is something else. A renderer that is handed its size can be swept across 60, 80,
100 and 200 columns in a loop, which is what the test suite does, and which is the only way the
promise "never emits a line wider than the terminal" gets to be a fact rather than a hope.

The same reasoning makes ``ascii_only`` an explicit parameter rather than a call to
:func:`forgeloop.tui.logo.use_ascii`. Deciding whether the console can encode ``█`` and ``┌``
requires asking the real ``sys.stdout`` about its encoding; that question belongs to the application
layer, which asks it once and passes the answer down. The renderer stays a function of its
arguments. ``mode`` is the one documented seam: passing ``None`` defers to the process-wide colour
tier that :mod:`~forgeloop.tui.theme` detects and caches, which is what an application wants; every
test passes ``mode=`` explicitly and gets a render that is a pure function of its inputs.

**The frame.** Top to bottom, matching the reference:

    (headroom)
    the FORGELOOP wordmark, horizontally centred
    the version, dim, tucked under the wordmark's RIGHT edge
    (gap)
    the command list, centred AS A BLOCK
    (gap)
    an optional one-line notice
    a single-line-bordered input box with a ``>`` prompt and a block cursor
    the status bar: a dim hint on the left, the active model on the right

Two of those need their mechanism spelled out, because the obvious implementation of each is wrong:

*The wordmark is centred as a rigid object.* :func:`forgeloop.tui.logo.rows` returns rows all padded
to the block width; this module computes **one** left pad from that block width and applies the same
pad to every row, including the version line (whose own width equals the block's, with the version
flush right inside it). Centring each row independently by its own content would stagger the block,
because the glyph rows genuinely have different amounts of ink — the last row of ``P`` is one column
of ink followed by four of air.

*The command list is centred as a block, and the columns inside it are not centred at all.* Three
columns: the slash command left-aligned in the widest command's width, the description left-aligned
in the description width, the chord **right-aligned** in the widest chord's width. The block's total
width is then centred once. The consequence — and the reason to do it this way — is that the chords
form a clean right edge and the descriptions form a clean left one, which is what the reference
looks like. Centring the three columns independently produces three ragged edges and reads as a
mistake.

**Vertical rhythm, computed from the height.** The reference has a generous void above the wordmark
and real air between the blocks, and it fills the screen — the status bar is *at the bottom*, not
floating in the middle of an empty terminal. So the spacing is derived, not constant. The minimum
frame reserves one blank row between the wordmark block and the command list, and one between the
command list and the input box. Whatever height is left over after that is surplus, and the surplus
is split: **one third opens above the input box, two thirds becomes headroom above the wordmark.**
That ratio is a composition choice, stated here so it is visible and changeable; the arithmetic is
integer and exact, so the frame is always precisely ``size.lines`` rows.

**Degradation, in a documented priority order.** A TUI that corrupts below 80x24 is a broken TUI, so
the frame gives things up in a fixed sequence as the terminal shrinks. The sequence is
:class:`Degradation`, and it is *ordinal*: being at a rung means every rung below it has already
been given up.

    1. :attr:`~Degradation.NO_VERSION`      — the dim version line goes. It is the least
       informative thing on the screen; someone who needs it can read it from ``--version``.
    2. :attr:`~Degradation.NO_BLANKS`       — the vertical rhythm stops being *reserved*. Blank rows
       buy the most height for the least information, which is exactly why they are given up before
       content is. They are not banned, though: if a rung above this one frees more rows than it
       needed — rung 3 reflows ten list rows into three — the first two of those rows buy the rhythm
       back before any of them becomes headroom. Giving up a reservation under pressure is thrift;
       refusing to spend a windfall on the thing you gave up is dogma.
    3. :attr:`~Degradation.NO_DESCRIPTIONS` — the descriptions go, and the list reflows into a
       multi-column grid of ``/command  chord`` cells. This is the rung that buys the most rows
       without losing a single command: ten entries that occupied ten rows occupy three at 100
       columns. The command names are still legible on their own; the descriptions were the
       redundant half, which is why they go before anything else that carries information.
    4. :attr:`~Degradation.TEXT_TITLE`      — the five-row block wordmark collapses to one row of
       plain text. Four rows recovered, and the screen is still identifiably ForgeLoop's.
    5. :attr:`~Degradation.TRIM_COMMANDS`   — the grid is truncated from the end, one entry at a
       time, down to nothing if it must be. Truncated rather than dropped whole because five
       visible commands are worth more than none.
    6. :attr:`~Degradation.BARE`            — the input box loses its border and becomes a single
       prompt row. The box is decoration around the one thing that must never disappear: somewhere
       to type, and the status bar that says what is running.

Below even that — a terminal of one or two rows — a final clamp keeps the **bottom** of the frame,
because the bottom is the functional half. At one row you get the status bar and nothing else.

Two constraints are handled *outside* that ladder, because they are width constraints and the ladder
orders height:

  * the block wordmark is replaced by the text title whenever it is wider than the terminal
    (:func:`forgeloop.tui.logo.width` of ``FORGELOOP`` is 53 columns, so this fires below 53);
  * the descriptions are dropped — and the grid used — whenever the three-column block cannot hold a
    description of at least :data:`MIN_DESCRIPTION_WIDTH` columns.

Treating those as rungs would mean a narrow-but-tall terminal losing its version string and its
blank rows for no reason at all. The grid has one further width fallback of its own: below the width
of ``/command`` plus its chord, the chord column goes and the cell is the command name alone.

**Honest limits.**

  * ``HomeState`` has no input buffer. This renders the *home* screen — the state before anything is
    typed — so the box always contains an empty prompt and a cursor. An editing screen is a
    different function with a different state, and pretending otherwise here would mean a field that
    is always empty and a code path with no caller.
  * The frame does not paint the background. The reference's dark navy field is the *terminal's*
    background in a tokyonight profile, and emitting a background colour on every row would fight
    with a terminal configured differently and leave a coloured rectangle behind when the frame is
    shorter than the scrollback. Consequently the ``background`` and ``selection`` roles are unused
    by this module.
  * The frame is returned without a trailing newline, and every row is emitted without trailing
    whitespace. The newline matters: a full-screen frame is written after a cursor-home, and a
    trailing newline scrolls the terminal by one row, which walks the whole frame up the screen one
    line per redraw. The absent trailing whitespace matters less, but it makes a diff of two frames
    show only what actually changed.
  * The very last thing :func:`render_home` does is check every row against the width and, for any
    row that is somehow still too wide, replace it with a truncated **unstyled** copy. That net
    should never fire — every row is built to fit — and when it does it trades that row's colour for
    the guarantee that nothing wraps. A wrapped row corrupts every row below it; a grey row does not.
  * Ambiguous-width characters are counted as one column by
    :func:`~forgeloop.tui.theme.visible_len`, and the wordmark and the box borders are made of them.
    In a CJK locale a terminal may render them double-width, in which case the centring here is
    wrong by exactly a factor of two on those rows. That limit belongs to the measuring function and
    is inherited, not introduced, here.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Any, List, Optional, Sequence, Tuple

from forgeloop.tui import logo
from forgeloop.tui.commands import COMMANDS, Command
from forgeloop.tui.theme import (
    Color,
    ColorMode,
    Theme,
    pad_to,
    style,
    truncate_visible,
    visible_len,
)

__all__ = [
    "Size",
    "HomeState",
    "Degradation",
    "BOX_MARGIN",
    "COLUMN_GAP",
    "CONTENT_MARGIN",
    "GRID_GAP",
    "BLOCK_GAP",
    "MIN_DESCRIPTION_WIDTH",
    "BOX_CHARS",
    "ASCII_BOX_CHARS",
    "CURSOR",
    "ASCII_CURSOR",
    "PROMPT",
    "STATUS_HINT",
    "NO_MODEL",
    "plan_degradation",
    "render_home",
]


# =================================================================================================
# Geometry constants
# =================================================================================================

#: Columns of empty terminal left either side of the input box. Two, because one reads as a
#: rendering accident and three starts to look like a dialog.
BOX_MARGIN = 2

#: Columns between the columns of the command list. Two: one column is not visibly a gutter at all
#: when the neighbouring text is dense, and the block has width to spare even at 60 columns.
COLUMN_GAP = 2

#: Columns kept clear either side of the centred command block. Matches :data:`BOX_MARGIN` so the
#: block never reaches past the input box's borders.
CONTENT_MARGIN = 2

#: Columns between cells of the compact grid (:attr:`Degradation.NO_DESCRIPTIONS` and above). Wider
#: than :data:`COLUMN_GAP` on purpose: inside a cell two columns separate two *related* things, and
#: between cells the gap has to read as a stronger break than the one inside them, or the grid looks
#: like one long ragged row.
GRID_GAP = 4

#: Blank rows the frame reserves between the wordmark block and the command list, and between the
#: command list and the input box, before any surplus is distributed. One each — the minimum that
#: still reads as separate blocks.
BLOCK_GAP = 1

#: Narrowest description column worth printing. Below this a description is a fragment plus an
#: ellipsis, which is noise; the whole column is dropped and the grid is used instead.
MIN_DESCRIPTION_WIDTH = 8

#: The single-line box drawing set: ``┌ ─ ┐ │ └ ┘`` — U+250C, U+2500, U+2510, U+2502, U+2514,
#: U+2518. All six exist in codepage 437, so a genuinely old Windows console still gets real
#: borders; cp1252 cannot encode them and gets :data:`ASCII_BOX_CHARS`.
BOX_CHARS = {
    "top_left": "┌", "top_right": "┐",
    "bottom_left": "└", "bottom_right": "┘",
    "horizontal": "─", "vertical": "│",
}

#: The ASCII fallback. Every character is one column, exactly like the one it replaces, so the box's
#: geometry is identical in both modes and only its texture changes.
ASCII_BOX_CHARS = {
    "top_left": "+", "top_right": "+",
    "bottom_left": "+", "bottom_right": "+",
    "horizontal": "-", "vertical": "|",
}

#: The block cursor: U+2588 FULL BLOCK, the same glyph the wordmark is built from, so a terminal
#: that can draw one can draw the other.
CURSOR = "█"

#: The ASCII cursor. An underscore, because it is the one ASCII character that reads as "the caret
#: is here" and it is one column wide like the block it replaces.
ASCII_CURSOR = "_"

#: What sits before the cursor in the input box.
PROMPT = "> "

#: The dim hint on the left of the status bar. Two facts a first-time user needs and cannot guess:
#: how to send, and how to reach everything else.
STATUS_HINT = "enter send   ctrl+x h help"

#: What the status bar says when nothing is running. It says so; it does not name a model ForgeLoop
#: merely knows about. A home screen that displays a model the machine is not serving is a home
#: screen that lies, and the whole point of the fleet is that the thing on the right is real.
NO_MODEL = "no model running"


# =================================================================================================
# Inputs
# =================================================================================================

@dataclass(frozen=True, slots=True)
class Size:
    """A terminal size in ``(columns, lines)``.

    A named type rather than a bare tuple because ``(24, 80)`` and ``(80, 24)`` are both plausible
    and only one is right, and because :func:`os.get_terminal_size` already returns something with
    exactly these two attribute names — so an application can pass its result straight through and
    :func:`_coerce_size` accepts it unchanged.

    Both values are clamped to at least 1. A zero or negative size is what a closed or detached
    terminal reports, and every arithmetic path below assumes it can subtract from a positive
    number; clamping here means one guard instead of thirty.
    """

    columns: int
    lines: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "columns", max(1, int(self.columns)))
        object.__setattr__(self, "lines", max(1, int(self.lines)))


def _coerce_size(size: Any) -> Size:
    """Accept a :class:`Size`, an :class:`os.terminal_size`, or any ``(columns, lines)`` pair.

    The permissiveness is deliberate and narrow: the two things a caller actually has are the result
    of :func:`shutil.get_terminal_size` and a literal tuple in a test, and refusing either would buy
    nothing. Anything else raises ``TypeError`` with the offending value in the message, rather than
    failing later inside an arithmetic expression whose traceback names a subtraction.
    """
    if isinstance(size, Size):
        return size
    columns = getattr(size, "columns", None)
    lines = getattr(size, "lines", None)
    if columns is not None and lines is not None:
        return Size(columns, lines)
    try:
        columns, lines = size  # type: ignore[misc]
    except Exception as exc:  # noqa: BLE001 — every unpack failure means the same thing
        raise TypeError(
            f"size must be a Size, an os.terminal_size, or a (columns, lines) pair; got {size!r}"
        ) from exc
    return Size(columns, lines)


@dataclass(frozen=True, slots=True)
class HomeState:
    """Everything the home screen draws, and nothing it does not.

    Frozen so that a render cannot mutate the state it was handed — a renderer with a side effect is
    a renderer whose second call differs from its first, and the golden-frame tests would be
    asserting on a moving target. Every field defaults to something honest about not knowing:
    ``model`` is ``None`` until something is actually running, ``endpoint`` is ``None`` until there
    is one to connect to, ``key_count`` is 0 until a key has been issued. Nothing is invented.

    ``version``   what to print under the wordmark's right edge, e.g. ``"v0.1.0"``. Empty means the
                  line is not drawn at all — this module never fabricates a version, and the caller
                  formats it (with or without the leading ``v``) because that is a presentation
                  decision the application owns.
    ``model``     the model currently being served, or ``None``. See :data:`NO_MODEL`.
    ``endpoint``  where it is being served, e.g. ``"127.0.0.1:8080"``, or ``None``.
    ``key_count`` how many API keys the fleet keystore holds. Shown so that "the endpoint is up but
                  nothing can reach it" is visible before someone spends an afternoon on it.
    ``commands``  the registry to draw. Defaults to :data:`~forgeloop.tui.commands.COMMANDS`; taking
                  it as state rather than importing it at render time is what lets a test render a
                  one-command or zero-command screen and prove the layout survives both.
    ``notice``    one line of transient text above the input box, or ``None``. A warning, the result
                  of the last command, the reason a launch failed.
    """

    version: str = ""
    model: Optional[str] = None
    endpoint: Optional[str] = None
    key_count: int = 0
    commands: Tuple[Command, ...] = COMMANDS
    notice: Optional[str] = None

    @property
    def running(self) -> bool:
        """True when a model is actually being served. A whitespace-only ``model`` counts as not
        running: an empty string that reached this field is a bug upstream, and rendering it would
        put a blank where the truth belongs."""
        return bool(self.model and self.model.strip())


# =================================================================================================
# The degradation ladder
# =================================================================================================

class Degradation(IntEnum):
    """What the frame has given up, in the order it gives things up. See the module docstring.

    An :class:`~enum.IntEnum` rather than a plain :class:`~enum.Enum` because the ordering is the
    whole point: the renderer asks ``level < Degradation.TEXT_TITLE``, and every rung *implies*
    every rung below it. Comparing by identity would need a lookup table to answer the only question
    anyone asks of this type.
    """

    FULL = 0
    NO_VERSION = 1
    NO_BLANKS = 2
    NO_DESCRIPTIONS = 3
    TEXT_TITLE = 4
    TRIM_COMMANDS = 5
    BARE = 6


@dataclass(frozen=True, slots=True)
class _Plan:
    """The resolved layout decisions for one render: what is shown, how many rows of it, and how the
    vertical surplus was spent.

    Internal, because it is an implementation detail of :func:`render_home`;
    :func:`plan_degradation` exposes the one field a caller has a reason to ask about. It exists as
    a value rather than as a pile of locals so the *decisions* can be made in one place, tested as
    arithmetic, and then merely obeyed by the row builders — which is what keeps a builder from
    quietly re-deciding something on its own and disagreeing with the row count.
    """

    level: Degradation
    top_gap: int
    gap_after_wordmark: int
    gap_before_box: int
    commands_shown: int
    show_wordmark: bool
    show_version: bool
    show_descriptions: bool
    show_chords: bool
    boxed_input: bool
    description_width: int
    name_width: int
    cell_width: int
    grid_columns: int


def _command_columns(commands: Sequence[Command]) -> Tuple[int, int, int]:
    """The natural widths of the command list's three columns, in terminal columns.

    Measured with :func:`~forgeloop.tui.theme.visible_len`, never ``len()`` — the registry is ASCII
    today and this is the calculation that decides where the chords' right edge lands, so it goes
    through the one owner of width like everything else. Returns zeros for an empty list rather than
    raising on ``max(())``: a zero-command screen is a legitimate state (a filtered list, a very
    short terminal) and it must render, not crash.
    """
    if not commands:
        return 0, 0, 0
    return (
        max(visible_len(c.slash) for c in commands),
        max(visible_len(c.description) for c in commands),
        max(visible_len(c.keybinding) for c in commands),
    )


def _grid_rows(count: int, columns_per_row: int) -> int:
    """Rows a row-major grid of ``count`` cells needs. Ceiling division, guarded against a zero
    column count so a pathological width cannot divide by zero."""
    if count <= 0:
        return 0
    per_row = max(1, columns_per_row)
    return -(-count // per_row)


def _rows_needed(
    level: Degradation,
    *,
    list_rows: int,
    has_version: bool,
    notice_rows: int,
    wordmark_rows: int,
) -> int:
    """How many rows the frame occupies at ``level``, before any surplus is distributed.

    ``wordmark_rows`` and ``list_rows`` are passed in rather than derived, because both depend on
    *width* questions this height calculation must respect: on a terminal too narrow for the block
    wordmark the wordmark already costs one row, and pretending it costs five would make the ladder
    give up the version string to buy space that was never occupied.
    """
    rows = wordmark_rows if level < Degradation.TEXT_TITLE else 1
    if has_version and level < Degradation.NO_VERSION:
        rows += 1
    rows += list_rows
    rows += notice_rows
    rows += 1 if level >= Degradation.BARE else 3  # the input box, bare or bordered
    rows += 1  # the status bar
    if level < Degradation.NO_BLANKS:
        rows += 2 * BLOCK_GAP
    return rows


def _plan(state: HomeState, size: Size, *, ascii_only: bool = False) -> _Plan:
    """Resolve every layout decision for one frame. Pure arithmetic; no strings are built here.

    ``ascii_only`` is accepted and unused, deliberately. Every ASCII fallback in this module and in
    :mod:`forgeloop.tui.logo` is a one-column-for-one-column substitution, so none of them can
    change a width and none of them can change the plan. The parameter is here so the seam exists
    the day that stops being true, and so callers never have to special-case which of the two
    functions wants it.

    Two passes, in this order:

    **Width first**, because width answers questions the height ladder needs. Is the block wordmark
    narrower than the terminal? Can the three-column block hold a description of at least
    :data:`MIN_DESCRIPTION_WIDTH` columns? How many grid cells fit on a row once the descriptions
    are gone? Those answers are *not* rungs on the ladder — see the module docstring — they are
    constraints that can remove the same things for a different reason.

    **Height second**, walking the ladder from :attr:`Degradation.FULL` upward and stopping at the
    first rung that fits. Rungs that happen to buy no rows at the current width (``NO_VERSION`` when
    there is no version; ``TEXT_TITLE`` on a terminal already too narrow for the block) are walked
    *through* rather than skipped, which keeps the sequence the documented one and keeps the
    implication "at rung k, every rung below k is also in force" true.

    Trimming (rungs 5 and 6) removes one command at a time in a loop rather than computing a
    subtraction, because in a grid removing one cell does not reliably remove one row — dropping the
    tenth of ten cells from a four-wide grid removes nothing. The loop runs at most once per
    command.

    Once a rung fits, the leftover rows are the surplus. Below :attr:`Degradation.NO_BLANKS` the two
    :data:`BLOCK_GAP` rows are already inside :func:`_rows_needed`; at or above it they are not, and
    the first two surplus rows buy them back. Whatever remains is split one third above the input
    box and two thirds above the wordmark.
    """
    columns, lines = size.columns, size.lines
    commands = tuple(state.commands)
    n_commands = len(commands)
    has_version = bool(state.version.strip())
    notice_rows = 1 if (state.notice and state.notice.strip()) else 0

    # -- width constraints -----------------------------------------------------------------------
    wordmark_fits = logo.width(logo.WORDMARK) <= columns
    wordmark_rows = logo.GLYPH_HEIGHT if wordmark_fits else 1

    available = max(1, columns - 2 * CONTENT_MARGIN)
    cmd_w, desc_w, key_w = _command_columns(commands)

    # The three-column block minus its description column. What is left over is the description's
    # budget; below MIN_DESCRIPTION_WIDTH the column is not worth its gutter.
    description_room = available - (cmd_w + COLUMN_GAP + key_w) - COLUMN_GAP
    descriptions_fit = n_commands > 0 and description_room >= MIN_DESCRIPTION_WIDTH
    description_width = min(desc_w, description_room) if descriptions_fit else 0

    # The compact grid's cell. Two fallbacks of its own, both below the ladder and independent of
    # it: the command name is clamped to the terminal's own width (on a terminal narrower than
    # "/sessions" the name is what gets truncated, and it is truncated HERE rather than by the
    # last-resort net in render_home, so it keeps its colour), and if a cell still cannot hold
    # "/command  chord" side by side the chord column goes. Losing the chord is the right thing to
    # lose: the name is what a user types, and the chord is only the shortcut for it.
    name_width = min(cmd_w, columns)
    show_chords = key_w > 0 and (name_width + COLUMN_GAP + key_w) <= available
    cell_width = name_width + COLUMN_GAP + key_w if show_chords else name_width
    grid_columns = max(1, (available + GRID_GAP) // max(1, cell_width + GRID_GAP))

    def list_rows(level: Degradation, shown: int) -> int:
        compact = (not descriptions_fit) or level >= Degradation.NO_DESCRIPTIONS
        return _grid_rows(shown, grid_columns) if compact else shown

    def needed(level: Degradation, shown: int) -> int:
        return _rows_needed(
            level,
            list_rows=list_rows(level, shown),
            has_version=has_version,
            notice_rows=notice_rows,
            wordmark_rows=wordmark_rows,
        )

    # -- the height ladder -----------------------------------------------------------------------
    level = Degradation.FULL
    while level < Degradation.TRIM_COMMANDS and needed(level, n_commands) > lines:
        level = Degradation(level + 1)

    shown = n_commands
    if needed(level, shown) > lines:
        level = Degradation.TRIM_COMMANDS
        while shown > 0 and needed(level, shown) > lines:
            shown -= 1
    if needed(level, shown) > lines:
        level = Degradation.BARE
        while shown > 0 and needed(level, shown) > lines:
            shown -= 1

    # -- spending the surplus --------------------------------------------------------------------
    # Non-negative for every terminal tall enough to hold the bottom rung; when even that does not
    # fit (one- and two-row terminals) the difference goes negative, is clamped to zero here, and
    # the final clamp in render_home keeps the bottom of the frame instead.
    surplus = max(0, lines - needed(level, shown))
    gap_after_wordmark = BLOCK_GAP if level < Degradation.NO_BLANKS else 0
    gap_before_box = BLOCK_GAP if level < Degradation.NO_BLANKS else 0
    if level >= Degradation.NO_BLANKS:
        # NO_BLANKS gives up the *reservation*, not the concept. A later rung can free far more rows
        # than it needed — NO_DESCRIPTIONS reflows ten list rows into three — and dumping all of them
        # above the wordmark would leave a void on top of a frame whose blocks are touching. So the
        # first two surplus rows buy the rhythm back, before anything is spent on headroom. The gap
        # above the box is bought first because it separates the two blocks a user reads (the list)
        # and acts on (the input); at this rung the level itself guarantees at most one spare row
        # unless a later rung freed more.
        if surplus >= 1:
            gap_before_box += 1
            surplus -= 1
        if surplus >= 1:
            gap_after_wordmark += 1
            surplus -= 1
    extra_above_box = surplus // 3
    gap_before_box += extra_above_box
    top_gap = surplus - extra_above_box

    return _Plan(
        level=level,
        top_gap=top_gap,
        gap_after_wordmark=gap_after_wordmark,
        gap_before_box=gap_before_box,
        commands_shown=shown,
        show_wordmark=wordmark_fits and level < Degradation.TEXT_TITLE,
        show_version=has_version and level < Degradation.NO_VERSION,
        show_descriptions=descriptions_fit and level < Degradation.NO_DESCRIPTIONS,
        show_chords=show_chords,
        boxed_input=level < Degradation.BARE,
        description_width=description_width,
        name_width=name_width,
        cell_width=cell_width,
        grid_columns=grid_columns,
    )


def plan_degradation(state: HomeState, size: Any, *, ascii_only: bool = False) -> Degradation:
    """Which rung of the ladder ``state`` lands on at ``size``, without rendering anything.

    Exposed because the ladder is a *promise* — "the version goes first, then the blank rows, then
    the descriptions, then the wordmark" — and a promise that can only be checked by grepping a
    rendered frame for the absence of things is a promise that quietly stops holding. The test suite
    sweeps the height downward and asserts this function's answer never moves backwards and visits
    the documented rungs in the documented order.

    Also useful to an application that wants to say something honest when the terminal is too small,
    rather than rendering a stump and hoping.
    """
    return _plan(state, _coerce_size(size), ascii_only=ascii_only).level


# =================================================================================================
# Row builders
# =================================================================================================

def _paint(text: str, color: Color, *, bold: bool = False, mode: Optional[ColorMode] = None) -> str:
    """Style one leaf string, and return ``""`` unchanged for an empty one.

    The guard matters more than it looks: :func:`~forgeloop.tui.theme.style` on an empty string
    emits an SGR run and a reset around nothing, which is zero columns wide and therefore invisible
    to the layout, but it puts escape bytes into a row that has no visible content — so an "empty"
    row would not compare equal to ``""`` and a frame diff would show changes that are not there.
    """
    return style(text, fg=color, bold=bold, mode=mode) if text else ""


def _fit(row: str, columns: int) -> str:
    """The last-resort width net: return ``row`` if it fits, otherwise an unstyled truncation of it.

    See the module docstring — this should never fire, and when it does it gives up one row's colour
    to keep the frame from wrapping. It cannot preserve the styling, because slicing a string that
    contains escape sequences correctly needs a parser, and
    :func:`~forgeloop.tui.theme.truncate_visible` documents that the supported order is truncate
    first, style second. Every builder below follows that order; this is the guard for the case
    somebody one day does not.
    """
    return row if visible_len(row) <= columns else truncate_visible(row, columns)


def _centered(plain: str, columns: int) -> Tuple[int, str]:
    """``(left_pad, text)`` for one plain string centred in ``columns``, truncating if it cannot fit.

    Returns the pad separately rather than a padded string so that callers who need several rows to
    share ONE pad — the wordmark block, above all — can take the pad once and apply it uniformly.
    The odd column goes to the right, matching :func:`~forgeloop.tui.theme.pad_to`'s convention and
    :meth:`str.center`'s, so a block centred here and a string centred there cannot disagree by one.
    """
    text = truncate_visible(plain, columns)
    return max(0, (columns - visible_len(text)) // 2), text


def _wordmark_rows(
    state: HomeState, theme: Theme, plan: _Plan, columns: int, *,
    mode: Optional[ColorMode], ascii_only: bool,
) -> List[str]:
    """The wordmark block and the version line beneath it, or the one-row text title.

    The block and the version share a single left pad computed from
    :func:`forgeloop.tui.logo.width`, which is what puts the version under the wordmark's right
    edge: the version row is padded to exactly the block's width with the version flush right inside
    it, so the two only have to agree about the pad.

    Rows are right-stripped before styling. The glyph rows are padded to the block width by the logo
    module (correct for *it* — its caller must be able to treat them as a rigid block), but trailing
    spaces at the end of an emitted line are invisible clutter, and stripping them here is safe
    precisely because the left pad, not the row's own length, is what positions the block.
    """
    rows: List[str] = []
    if plan.show_wordmark:
        block_width = logo.width(logo.WORDMARK)
        pad = " " * max(0, (columns - block_width) // 2)
        for plain in logo.rows(logo.WORDMARK, ascii_only=ascii_only):
            body = plain.rstrip()
            rows.append(pad + _paint(body, theme.foreground, bold=True, mode=mode) if body else "")
        if plan.show_version:
            version = truncate_visible(state.version.strip(), block_width)
            rows.append(pad + _paint(pad_to(version, block_width, align="right"),
                                     theme.dim, mode=mode))
    else:
        left, title = _centered(logo.WORDMARK, columns)
        rows.append(" " * left + _paint(title, theme.foreground, bold=True, mode=mode))
        if plan.show_version:
            # No block to hang the version off, so it is centred under the title on its own row.
            vleft, vtext = _centered(state.version.strip(), columns)
            rows.append(" " * vleft + _paint(vtext, theme.dim, mode=mode))
    return rows


def _wide_command_rows(
    commands: Sequence[Command], theme: Theme, plan: _Plan, columns: int, *,
    mode: Optional[ColorMode],
) -> List[str]:
    """The full three-column list: command, description, chord — one command per row.

    The alignment is the point. ``slash`` is left-aligned in the widest slash's width, the
    description is left-aligned in :attr:`_Plan.description_width`, and the chord is **right**
    -aligned in the widest chord's width. Because every row uses the same three widths and the same
    single left pad, the chords all end on one column and the descriptions all start on one column.
    That is what the reference looks like, and it is exactly what centring the three columns
    independently would destroy.

    Colour follows the theme's own role assignments: the slash command is the ``accent`` — it is the
    thing you can act on, and reserving the accent for actionable text is what keeps the accent
    meaning something — while the description and the chord are ``dim``. Each cell is styled *after*
    it is padded, so the padding is measured on plain text and escapes never enter the arithmetic.
    """
    cmd_w, _, key_w = _command_columns(commands)
    desc_w = plan.description_width
    block = cmd_w + COLUMN_GAP + desc_w + COLUMN_GAP + key_w
    left = " " * max(0, (columns - block) // 2)
    gap = " " * COLUMN_GAP

    rows: List[str] = []
    for c in commands:
        rows.append(left + gap.join((
            _paint(pad_to(c.slash, cmd_w), theme.accent, mode=mode),
            _paint(pad_to(truncate_visible(c.description, desc_w), desc_w), theme.dim, mode=mode),
            _paint(pad_to(c.keybinding, key_w, align="right"), theme.dim, mode=mode),
        )))
    return rows


def _grid_command_rows(
    commands: Sequence[Command], theme: Theme, plan: _Plan, columns: int, *,
    mode: Optional[ColorMode],
) -> List[str]:
    """The compact grid: ``/command  chord`` cells, row-major, several per row.

    Every cell is the same width, so the chords line up down each grid column exactly as they line
    up down the single column of the wide list — the block is still a block, it just has more than
    one column of them. Row-major (reading order) rather than column-major, because the registry's
    order is meaningful (``/help`` first, ``/quit`` last) and column-major would scatter it.

    A partly-filled final row is left-aligned inside the block rather than centred on its own: the
    block's width is the full grid's width, and re-centring the short row would put its first cell
    somewhere no other row's cell starts.

    The cell metrics come from the plan rather than from ``commands``, deliberately: the plan
    measured the FULL registry and decided how many cells fit on a row from that, so a builder that
    re-measured a trimmed list could produce cells narrower than the ones the row count was computed
    against and end up with a different number of rows than the frame reserved.

    ``plan.show_chords`` is false on a terminal too narrow to hold a command and its chord side by
    side; the cell is then the command name alone.
    """
    key_w = plan.cell_width - plan.name_width - COLUMN_GAP if plan.show_chords else 0
    per_row = max(1, plan.grid_columns)
    used = min(per_row, len(commands))
    block = used * plan.cell_width + (used - 1) * GRID_GAP
    left = " " * max(0, (columns - block) // 2)
    gap = " " * COLUMN_GAP
    grid_gap = " " * GRID_GAP

    rows: List[str] = []
    for start in range(0, len(commands), per_row):
        row = commands[start:start + per_row]
        cells: List[str] = []
        for index, c in enumerate(row):
            name = truncate_visible(c.slash, plan.name_width)
            if plan.show_chords:
                cell = _paint(pad_to(name, plan.name_width), theme.accent, mode=mode)
                cell += gap + _paint(pad_to(c.keybinding, key_w, align="right"),
                                     theme.dim, mode=mode)
            else:
                # No chord, so the name's padding exists only to position the cell to its RIGHT.
                # The last cell on a row has nothing to its right, and padding it there emits
                # trailing spaces — invisible clutter that this module promises not to produce, and
                # that `rstrip` could not remove once the pad is inside a styled run. Dropped at the
                # source instead, the same way `_wordmark_rows` strips before it paints.
                padded = name if index == len(row) - 1 else pad_to(name, plan.name_width)
                cell = _paint(padded, theme.accent, mode=mode)
            cells.append(cell)
        rows.append(left + grid_gap.join(cells))
    return rows


def _command_rows(
    state: HomeState, theme: Theme, plan: _Plan, columns: int, *, mode: Optional[ColorMode],
) -> List[str]:
    """Dispatch to the wide list or the compact grid, according to the plan.

    The two builders share no code on purpose. They are different layouts, and the version of this
    function that parameterised one builder into doing both is how you end up with a grid that has a
    description column in it.
    """
    commands = tuple(state.commands)[: plan.commands_shown]
    if not commands:
        return []
    if plan.show_descriptions:
        return _wide_command_rows(commands, theme, plan, columns, mode=mode)
    return _grid_command_rows(commands, theme, plan, columns, mode=mode)


def _notice_row(
    state: HomeState, theme: Theme, columns: int, *, mode: Optional[ColorMode],
) -> List[str]:
    """The optional one-line notice, centred above the input box, in the ``warning`` role.

    ``warning`` rather than ``error`` because a notice is whatever the last action had to say — a
    refusal, a result, a caution — and painting all of it red would make a real failure
    indistinguishable from "that model does not fit here, try the 7B".
    """
    if not (state.notice and state.notice.strip()):
        return []
    left, text = _centered(state.notice.strip(), columns)
    return [" " * left + _paint(text, theme.warning, mode=mode)]


def _input_rows(
    theme: Theme, plan: _Plan, columns: int, *, mode: Optional[ColorMode], ascii_only: bool,
) -> List[str]:
    """The input box: three rows of single-line border around a prompt and a block cursor, or — at
    :attr:`Degradation.BARE` — one unbordered prompt row.

    The box spans the terminal minus :data:`BOX_MARGIN` on each side. If that leaves fewer than four
    columns (a terminal narrower than about eight), the margins are abandoned and the box takes the
    whole width, because a box narrower than its own two corners is not a box.

    The interior is built as plain text and measured before anything is styled, so the fill between
    the cursor and the right border is computed in columns rather than in bytes. The border, the
    prompt and the cursor are then styled as three separate leaves — never as one run — because
    :func:`~forgeloop.tui.theme.style` wraps one run and one reset, and nesting would end the outer
    run at the inner reset.
    """
    chars = ASCII_BOX_CHARS if ascii_only else BOX_CHARS
    cursor = ASCII_CURSOR if ascii_only else CURSOR

    if not plan.boxed_input:
        prompt = truncate_visible(PROMPT, max(0, columns - 1))
        left = " " * min(BOX_MARGIN, max(0, columns - visible_len(prompt) - 1))
        return [_fit(left + _paint(prompt, theme.prompt, mode=mode)
                     + _paint(cursor, theme.cursor, mode=mode), columns)]

    width = columns - 2 * BOX_MARGIN
    if width < 4:
        width = columns
    width = max(2, min(width, columns))
    left = " " * max(0, (columns - width) // 2)
    inner = width - 2

    horizontal = chars["horizontal"] * inner
    top = left + _paint(chars["top_left"] + horizontal + chars["top_right"],
                        theme.border, mode=mode)
    bottom = left + _paint(chars["bottom_left"] + horizontal + chars["bottom_right"],
                           theme.border, mode=mode)

    prompt = truncate_visible(" " + PROMPT, max(0, inner - 1))
    used = visible_len(prompt) + 1  # + the cursor itself
    if used > inner:
        # A box too narrow even for "> " and a cursor. The cursor is the part that says "type here",
        # so the prompt goes and the cursor stays.
        prompt, used = "", 1
    middle = (
        left
        + _paint(chars["vertical"], theme.border, mode=mode)
        + _paint(prompt, theme.prompt, mode=mode)
        + _paint(cursor, theme.cursor, mode=mode)
        + " " * max(0, inner - used)
        + _paint(chars["vertical"], theme.border, mode=mode)
    )
    return [_fit(top, columns), _fit(middle, columns), _fit(bottom, columns)]


def _status_segments(state: HomeState) -> List[Tuple[str, bool]]:
    """The right-hand side of the status bar as ``(text, is_model)`` segments, least important first.

    Three of them, and the order is the order they are given up in as the terminal narrows: the key
    count goes first, then the endpoint, and the model is last because the model is what the status
    bar is *for*. ``is_model`` marks the primary segment so the caller can paint it brighter than
    its companions without re-deriving which one it is.

    When nothing is running there is exactly one segment, :data:`NO_MODEL`, and the endpoint and key
    count are suppressed even if the state carries them — an endpoint with no model behind it is not
    a fact worth putting on screen next to "no model running".
    """
    if not state.running:
        return [(NO_MODEL, False)]
    segments: List[Tuple[str, bool]] = []
    if state.key_count > 0:
        label = "key" if state.key_count == 1 else "keys"
        segments.append((f"{state.key_count} {label}", False))
    if state.endpoint and state.endpoint.strip():
        segments.append((state.endpoint.strip(), False))
    segments.append((str(state.model).strip(), True))
    return segments


def _status_row(
    state: HomeState, theme: Theme, columns: int, *, mode: Optional[ColorMode],
) -> str:
    """The bottom bar: the dim hint on the left, the model flush against the right edge.

    Built by measuring plain text and only then styling, and assembled so that the row's final
    character is the model's final character — the row's right edge IS the terminal's right edge,
    with no trailing space, which is what "right-aligned" has to mean if a test is going to be able
    to assert it.

    Segments are dropped from the left while the right-hand side does not fit, then the hint is
    dropped, and only if the model alone is still too wide is it truncated. That order is the honest
    one: the model is the last thing to go, and it goes to an ellipsis rather than to nothing.
    """
    segments = _status_segments(state)
    joiner = "  "
    while len(segments) > 1 and visible_len(joiner.join(s for s, _ in segments)) > columns:
        segments.pop(0)
    right_plain = joiner.join(s for s, _ in segments)
    if visible_len(right_plain) > columns:
        segments = [(truncate_visible(segments[-1][0], columns), segments[-1][1])]
        right_plain = segments[0][0]

    right = joiner.join(
        _paint(text, theme.foreground if is_model else theme.dim, mode=mode)
        for text, is_model in segments
    )

    room = columns - visible_len(right_plain)
    hint = STATUS_HINT if visible_len(STATUS_HINT) + 1 <= room else ""
    if hint:
        return _fit(_paint(hint, theme.dim, mode=mode) + " " * (room - visible_len(hint)) + right,
                    columns)
    return _fit(" " * max(0, room) + right, columns)


# =================================================================================================
# The frame
# =================================================================================================

def render_home(
    state: HomeState,
    theme: Theme,
    size: Any,
    *,
    mode: Optional[ColorMode] = None,
    ascii_only: bool = False,
) -> str:
    """Render the whole home screen and return it as ONE string of exactly ``size.lines`` rows.

    Pure: no I/O, no clock, no terminal query, no mutation of ``state``. Calling it twice with the
    same arguments returns the same string, byte for byte, which is what the golden-frame tests
    depend on and what makes an off-by-one in the centring a reproducible failure rather than an
    intermittent one.

    ``mode`` selects the colour tier; ``None`` defers to the process-wide tier that
    :mod:`forgeloop.tui.theme` detects once and caches. With ``mode=ColorMode.NONE`` the result
    contains no escape bytes at all and every column position is identical to the coloured render —
    the layout is computed on plain text and the colour is wrapped around it afterwards, never the
    other way round, so ``strip_ansi(coloured) == plain`` holds exactly.

    ``ascii_only=True`` swaps the block wordmark, the box borders and the cursor for ASCII of the
    same width. The application resolves it once with :func:`forgeloop.tui.logo.use_ascii` and
    passes the answer down; the renderer does not ask, because asking means touching ``sys.stdout``.

    The two guarantees this function makes, and that the test suite asserts across a sweep of sizes:
    the result splits into exactly ``size.lines`` rows, and no row is wider than ``size.columns``
    columns as measured by :func:`~forgeloop.tui.theme.visible_len`.

    The final clamp is worth naming. If the assembled frame is *taller* than the terminal — which
    happens below the bottom rung of the ladder, on a terminal of one or two rows — the **bottom** is
    kept, because the bottom is the input and the status bar: the part that lets someone type and
    tells them what is running. If it is somehow shorter, blank rows are inserted at the top, so the
    status bar stays on the last row, where a status bar belongs.
    """
    resolved = _coerce_size(size)
    columns, lines = resolved.columns, resolved.lines
    plan = _plan(state, resolved, ascii_only=ascii_only)

    rows: List[str] = []
    rows.extend([""] * plan.top_gap)
    rows.extend(_wordmark_rows(state, theme, plan, columns, mode=mode, ascii_only=ascii_only))
    rows.extend([""] * plan.gap_after_wordmark)
    rows.extend(_command_rows(state, theme, plan, columns, mode=mode))
    rows.extend([""] * plan.gap_before_box)
    rows.extend(_notice_row(state, theme, columns, mode=mode))
    rows.extend(_input_rows(theme, plan, columns, mode=mode, ascii_only=ascii_only))
    rows.append(_status_row(state, theme, columns, mode=mode))

    if len(rows) > lines:
        rows = rows[-lines:]
    elif len(rows) < lines:
        rows = [""] * (lines - len(rows)) + rows

    return "\n".join(_fit(row, columns) for row in rows)
