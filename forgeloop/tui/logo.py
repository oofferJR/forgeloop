"""The FORGELOOP wordmark: a 5-row block-letter renderer, an ASCII fallback that cannot go ragged,
and the dim version string that sits under the wordmark's right edge.

The reference screen opens on a large block-letter wordmark on a dark field. That is one of the two
things a person sees before they read a single word of the UI, so it has to be right on the machine
they actually have — which on this project means Windows Terminal (where it looks like the
reference) and a plain ``conhost.exe`` on a legacy codepage (where it must still look deliberate).

**How the glyphs work.** Every glyph is a tuple of exactly :data:`GLYPH_HEIGHT` strings of equal
length, drawn with the heavy box-drawing characters ``█`` (U+2588 FULL BLOCK), ``▀`` (U+2580 UPPER
HALF BLOCK) and ``▄`` (U+2584 LOWER HALF BLOCK). Half blocks are used only where they buy a real
curve — the shoulders of ``O``, ``S``, ``G``, the bowl of ``P`` — because a wordmark built purely
from full blocks reads as a grid of rectangles, and one built mostly from half blocks reads as
noise. Glyph widths are per-character rather than uniform, so ``!`` is one column and ``/`` is five;
:func:`width` accounts for that rather than assuming a fixed cell.

**Why the rows come back as a list.** :func:`render` returns rows, not a joined blob. The screen
module centres the wordmark, and centring means computing one left pad for the block and applying
the *same* pad to every row — a block centred row-by-row staggers, because trailing whitespace gets
trimmed by half the tools that touch it and because each row's own width is not the block's width.
Handing back a list makes that mistake impossible to make by accident: every row this module emits
is already padded to exactly :func:`width` columns, so the caller pads once, on the left, and the
wordmark moves as a rigid object.

**The ASCII fallback, and why it cannot break the layout.** A terminal on cp1252 cannot encode
``█``; printing it there yields ``?`` or a ``UnicodeEncodeError`` mid-frame. The fallback is a
mechanical per-character substitution (:data:`ASCII_SUBSTITUTIONS`) applied to the already-built
rows, one column in and one column out. That design is the point: because the substitution is 1:1 on
characters that are all one column wide, the ASCII wordmark is *provably* the same width as the
Unicode one — there is no second glyph table to drift out of sync, and no way for the fallback to
produce rows of differing length.

Full blocks become ``#`` and the half blocks become a SPACE, which looks backwards until you render
it. The half blocks are never mass in these glyphs — they are the *curve*, the cut corner that turns
a rectangle into an ``O``. There is no one-column ASCII character that reads as a half-height bar,
so substituting ``#`` fills the corner back in: ``O`` becomes a solid rectangle indistinguishable
from ``D``, and ``S`` (whose waist is ``▀███▄``) reads as an ``E``. Dropping the half blocks instead
keeps every silhouette correct at the cost of some weight, so the ASCII wordmark is lighter and more
open than the Unicode one, and still unambiguously spells FORGELOOP. The table is a module constant
so that judgement is visible and revisable rather than buried in a function.

Detection is by capability, not by name: we ask ``sys.stdout.encoding`` whether it can encode the
three block characters. Codepage 437 — the original DOS one — *can* (``█`` is 0xDB there), so a
genuinely old console gets the real wordmark, while a cp1252 console gets ASCII. A name-matching
check would have got that backwards.

**Honest limits.**

  * The block-element characters are East Asian width ``A`` (ambiguous). ``forgeloop.tui.theme``
    counts ambiguous as one column, which is what every terminal in a Western locale does. A
    terminal running in a CJK locale may render them double-width, in which case the wordmark is
    twice as wide as :func:`width` reports and the centring is wrong. There is no in-process fix;
    it is stated here so the failure is recognisable.
  * The glyph set is capitals-only by design — :func:`rows` upper-cases its input. A wordmark is
    set in caps; adding lowercase would double the table for a case the UI never asks for.
  * A character with no glyph renders as blank space rather than raising, because a UI must not
    crash over a stray ``%`` in a title. :func:`missing_glyphs` exists so callers and tests can
    assert coverage deliberately instead of discovering a hole visually.
"""
from __future__ import annotations

import sys
from typing import Any, List, Optional, Tuple

from forgeloop.tui.theme import Color, ColorMode, Theme, pad_to, style

__all__ = [
    "GLYPH_HEIGHT",
    "GLYPH_GAP",
    "BLOCK_CHARS",
    "ASCII_SUBSTITUTIONS",
    "BLOCK_GLYPHS",
    "WORDMARK",
    "supports",
    "missing_glyphs",
    "use_ascii",
    "glyph_rows",
    "rows",
    "width",
    "render",
    "version_suffix",
]

#: Rows per glyph. Five is the smallest height at which ``B``, ``E``, ``R`` and ``S`` all keep a
#: distinct middle bar; four collapses them, six wastes vertical space the command list needs.
GLYPH_HEIGHT = 5

#: Blank columns inserted between adjacent glyphs. One column, because the glyphs already carry
#: their own internal air and two columns makes a nine-letter wordmark span most of an 80-column
#: terminal on its own.
GLYPH_GAP = 1

#: The heavy characters the wordmark is drawn with. Used as the encodability probe in
#: :func:`use_ascii` — if a terminal can encode all three, it can render every glyph in the table.
BLOCK_CHARS = ("█", "▀", "▄")  # █ ▀ ▄

#: Unicode block -> ASCII, applied per character to already-built rows. Full block becomes ``#``;
#: the half blocks become a space, because in this glyph set they are cut corners rather than mass —
#: filling them with ``#`` makes ``O`` a solid rectangle and ``S`` read as ``E`` (both verified by
#: rendering, not assumed). One column in, one column out — that is what makes the fallback
#: width-preserving by construction. See the module docstring.
ASCII_SUBSTITUTIONS = {"█": "#", "▀": " ", "▄": " "}

#: The word this module exists to draw. Named so nothing downstream has to spell it, and so the
#: "never OPENCODE" rule has exactly one place it can be violated.
WORDMARK = "FORGELOOP"


# Every value is a tuple of GLYPH_HEIGHT strings of equal length; the module-level self-check at the
# bottom of this file enforces that at import time, so a typo is a hard failure at import rather
# than a ragged banner on somebody's screen.
BLOCK_GLYPHS: dict[str, Tuple[str, ...]] = {
    " ": ("   ",
          "   ",
          "   ",
          "   ",
          "   "),
    "A": ("▄███▄",
          "█   █",
          "█████",
          "█   █",
          "█   █"),
    "B": ("████▄",
          "█   █",
          "████▄",
          "█   █",
          "████▀"),
    "C": ("▄████",
          "█    ",
          "█    ",
          "█    ",
          "▀████"),
    "D": ("████▄",
          "█   █",
          "█   █",
          "█   █",
          "████▀"),
    "E": ("█████",
          "█    ",
          "████ ",
          "█    ",
          "█████"),
    "F": ("█████",
          "█    ",
          "████ ",
          "█    ",
          "█    "),
    "G": ("▄████",
          "█    ",
          "█  ██",
          "█   █",
          "▀████"),
    "H": ("█   █",
          "█   █",
          "█████",
          "█   █",
          "█   █"),
    "I": ("█████",
          "  █  ",
          "  █  ",
          "  █  ",
          "█████"),
    "J": ("█████",
          "    █",
          "    █",
          "█   █",
          "▀███▀"),
    "K": ("█   █",
          "█  █ ",
          "███  ",
          "█  █ ",
          "█   █"),
    "L": ("█    ",
          "█    ",
          "█    ",
          "█    ",
          "█████"),
    "M": ("█   █",
          "██ ██",
          "█ █ █",
          "█   █",
          "█   █"),
    "N": ("█   █",
          "██  █",
          "█ █ █",
          "█  ██",
          "█   █"),
    "O": ("▄███▄",
          "█   █",
          "█   █",
          "█   █",
          "▀███▀"),
    "P": ("████▄",
          "█   █",
          "████▀",
          "█    ",
          "█    "),
    "Q": ("▄███▄",
          "█   █",
          "█   █",
          "█ █ █",
          "▀███▄"),
    "R": ("████▄",
          "█   █",
          "████▀",
          "█  █ ",
          "█   █"),
    "S": ("▄████",
          "█    ",
          "▀███▄",
          "    █",
          "████▀"),
    "T": ("█████",
          "  █  ",
          "  █  ",
          "  █  ",
          "  █  "),
    "U": ("█   █",
          "█   █",
          "█   █",
          "█   █",
          "▀███▀"),
    "V": ("█   █",
          "█   █",
          "█   █",
          "▀█ █▀",
          "  █  "),
    "W": ("█   █",
          "█   █",
          "█ █ █",
          "██ ██",
          "█   █"),
    "X": ("█   █",
          "▀█ █▀",
          "  █  ",
          "▄█ █▄",
          "█   █"),
    "Y": ("█   █",
          "▀█ █▀",
          "  █  ",
          "  █  ",
          "  █  "),
    "Z": ("█████",
          "   █ ",
          "  █  ",
          " █   ",
          "█████"),
    "0": ("▄███▄",
          "█  ██",
          "█ █ █",
          "██  █",
          "▀███▀"),
    "1": ("  █  ",
          " ██  ",
          "  █  ",
          "  █  ",
          "█████"),
    "2": ("████▄",
          "    █",
          " ███ ",
          "█    ",
          "█████"),
    "3": ("████▄",
          "    █",
          " ███ ",
          "    █",
          "████▀"),
    "4": ("█   █",
          "█   █",
          "█████",
          "    █",
          "    █"),
    "5": ("█████",
          "█    ",
          "████▄",
          "    █",
          "████▀"),
    "6": ("▄███▄",
          "█    ",
          "████▄",
          "█   █",
          "▀███▀"),
    "7": ("█████",
          "    █",
          "   █ ",
          "  █  ",
          "  █  "),
    "8": ("▄███▄",
          "█   █",
          "▄███▄",
          "█   █",
          "▀███▀"),
    "9": ("▄███▄",
          "█   █",
          "▀████",
          "    █",
          "▀███▀"),
    ".": ("  ",
          "  ",
          "  ",
          "  ",
          "██"),
    ",": ("  ",
          "  ",
          "  ",
          "██",
          " █"),
    "-": ("    ",
          "    ",
          "████",
          "    ",
          "    "),
    ":": ("  ",
          "██",
          "  ",
          "██",
          "  "),
    "!": ("█",
          "█",
          "█",
          " ",
          "█"),
    "'": ("█",
          "█",
          " ",
          " ",
          " "),
    "/": ("    █",
          "   █ ",
          "  █  ",
          " █   ",
          "█    "),
}

#: What an unknown character renders as: a blank glyph the width of a space. See the module
#: docstring — silence beats a crash in a full-screen UI, and :func:`missing_glyphs` is how a caller
#: finds out on purpose.
_UNKNOWN = BLOCK_GLYPHS[" "]


def _normalise(text: str) -> str:
    """Upper-case the input. The glyph table is capitals-only; doing the fold in one place keeps
    :func:`width` and :func:`rows` from ever disagreeing about what they were asked to draw."""
    return text.upper()


def missing_glyphs(text: str) -> list[str]:
    """The distinct characters of ``text`` that have no glyph, in first-appearance order.

    Callers use this to fail loudly when they care (a test asserting the wordmark is drawable);
    :func:`rows` itself substitutes blanks and carries on."""
    seen: list[str] = []
    for ch in _normalise(text):
        if ch not in BLOCK_GLYPHS and ch not in seen:
            seen.append(ch)
    return seen


def supports(text: str) -> bool:
    """True iff every character of ``text`` has a glyph."""
    return not missing_glyphs(text)


def use_ascii(encoding: Optional[str] = None, *, stream: Any = None) -> bool:
    """Decide whether to fall back to ASCII, by asking whether the sink can ENCODE the block chars.

    The probe is ``"".join(BLOCK_CHARS).encode(encoding)``: a capability question with a definitive
    answer, rather than a guess from the codepage's name. That distinction is load-bearing on
    Windows — codepage 437, the oldest console encoding still in the wild, encodes ``█``/``▀``/``▄``
    natively (they are 0xDB/0xDF/0xDC), so it gets the real wordmark, while the much more modern
    cp1252 cannot and gets ASCII. Any name-based heuristic would have those two exactly backwards.

    Evaluated LIVE against the CURRENT ``sys.stdout`` rather than frozen at import, because the sink
    at import time is routinely not the sink at render time (a captured ``StringIO`` in a test, a
    pipe, a real console). A stream reporting no encoding at all is treated as incapable: that is
    the safe direction, since the alternative is a ``UnicodeEncodeError`` in the middle of a frame.
    """
    if encoding is None:
        target = sys.stdout if stream is None else stream
        encoding = getattr(target, "encoding", None)
    if not encoding:
        return True
    try:
        "".join(BLOCK_CHARS).encode(encoding, errors="strict")
    except (LookupError, UnicodeEncodeError, TypeError, ValueError):
        return True
    return False


def _to_ascii(row: str) -> str:
    """Apply :data:`ASCII_SUBSTITUTIONS` per character. One column in, one column out — this is the
    function that makes "the fallback has the same width" a fact rather than a hope."""
    return "".join(ASCII_SUBSTITUTIONS.get(ch, ch) for ch in row)


def glyph_rows(char: str, *, ascii_only: bool = False) -> Tuple[str, ...]:
    """The :data:`GLYPH_HEIGHT` rows for one character (blank glyph if unknown)."""
    glyph = BLOCK_GLYPHS.get(_normalise(char), _UNKNOWN)
    return tuple(_to_ascii(r) for r in glyph) if ascii_only else glyph


def glyph_width(char: str) -> int:
    """Columns occupied by one glyph. Reads row 0's length because the import-time self-check has
    already proved every row of every glyph is the same length."""
    return len(BLOCK_GLYPHS.get(_normalise(char), _UNKNOWN)[0])


def width(text: str, *, ascii_only: Optional[bool] = None) -> int:
    """Total columns the rendered wordmark occupies: the glyph widths plus :data:`GLYPH_GAP`
    between adjacent glyphs.

    ``ascii_only`` is accepted and IGNORED for the width computation, because the ASCII fallback is
    a 1:1 character substitution and therefore cannot change the width. The parameter exists so
    callers can pass through whatever they resolved without special-casing, and so the claim gets
    tested rather than merely asserted in a comment.
    """
    chars = _normalise(text)
    if not chars:
        return 0
    return sum(glyph_width(c) for c in chars) + GLYPH_GAP * (len(chars) - 1)


def rows(
    text: str,
    *,
    ascii_only: Optional[bool] = None,
    encoding: Optional[str] = None,
    stream: Any = None,
) -> List[str]:
    """The unstyled wordmark as :data:`GLYPH_HEIGHT` rows, every one exactly :func:`width` columns.

    ``ascii_only=None`` means "decide from the sink" via :func:`use_ascii`; pass ``True``/``False``
    to force it (which is how the tests exercise both paths without a terminal).

    Each row is assembled by concatenating the same row index of each glyph with a gap between, then
    padded to the block width. The padding is belt-and-braces — the arithmetic already guarantees
    equal lengths — but it is cheap and it means a future glyph typo shows up as a harmless trailing
    space rather than as a one-column stagger nobody notices until it is in a screenshot.
    """
    if ascii_only is None:
        ascii_only = use_ascii(encoding, stream=stream)
    chars = _normalise(text)
    if not chars:
        return [""] * GLYPH_HEIGHT
    glyphs = [glyph_rows(c, ascii_only=ascii_only) for c in chars]
    gap = " " * GLYPH_GAP
    total = width(text)
    return [pad_to(gap.join(g[r] for g in glyphs), total) for r in range(GLYPH_HEIGHT)]


def render(
    text: str,
    theme: Theme,
    *,
    color: Optional[Color] = None,
    bold: bool = True,
    mode: Optional[ColorMode] = None,
    ascii_only: Optional[bool] = None,
    encoding: Optional[str] = None,
    stream: Any = None,
) -> List[str]:
    """The wordmark as STYLED rows — one styled string per row, ready for the screen to centre.

    Returns a list rather than a joined string on purpose: see the module docstring. The colour
    defaults to ``theme.foreground``, which is what the reference uses — the wordmark is the
    brightest thing on the screen, and reserving the accent for interactive elements (slash
    commands, the focused border) is what keeps the accent meaning "you can act on this".

    Every returned row has ``visible_len(row) == width(text)`` in all three colour tiers, because
    :func:`forgeloop.tui.theme.style` wraps the row whole and
    :func:`forgeloop.tui.theme.visible_len` discounts the escapes. The caller can therefore compute
    one centring pad from :func:`width` and apply it to every row without inspecting them.
    """
    plain = rows(text, ascii_only=ascii_only, encoding=encoding, stream=stream)
    fg = theme.foreground if color is None else color
    return [style(row, fg=fg, bold=bold, mode=mode) for row in plain]


def version_suffix(
    text: str,
    version: str,
    theme: Theme,
    *,
    mode: Optional[ColorMode] = None,
    color: Optional[Color] = None,
) -> str:
    """The dim version line that sits under the wordmark's RIGHT edge, exactly as the reference does.

    Returns ONE styled row whose visible width is :func:`width` of ``text`` — the same width as the
    wordmark rows — with ``version`` flush right inside it. That equality is the whole contract: the
    screen centres the wordmark rows and this row with the identical left pad, and the version lands
    under the final letter without the screen having to know anything about glyph metrics.

    The colour is ``theme.dim``, a specific palette value, rather than the SGR "dim" attribute —
    several terminals ignore SGR 2 entirely, and the version string going full-brightness would pull
    the eye off the wordmark.

    If ``version`` is wider than the wordmark (a very long build identifier under a short word) it
    is returned styled but unpadded, overflowing to the left of the block. Truncating a version
    string would be worse: a half-printed version is actively misleading, and the caller centring
    the block will still keep it on screen.
    """
    block = width(text)
    padded = pad_to(version, block, align="right")
    return style(padded, fg=theme.dim if color is None else color, mode=mode)


def _self_check() -> None:
    """Prove the glyph table's shape at IMPORT time: every glyph has :data:`GLYPH_HEIGHT` rows, all
    of one length, and contains only characters the ASCII substitution knows how to keep at one
    column. A ragged wordmark is a data-entry bug in the table above, and the cheapest possible place
    to catch it is here — before a single frame is drawn — rather than in a screenshot."""
    allowed = set(BLOCK_CHARS) | {" "}
    for char, glyph in BLOCK_GLYPHS.items():
        if len(glyph) != GLYPH_HEIGHT:
            raise AssertionError(f"glyph {char!r} has {len(glyph)} rows, expected {GLYPH_HEIGHT}")
        widths = {len(r) for r in glyph}
        if len(widths) != 1:
            raise AssertionError(f"glyph {char!r} has ragged rows: widths {sorted(widths)}")
        stray = set("".join(glyph)) - allowed
        if stray:
            raise AssertionError(f"glyph {char!r} uses unexpected characters: {sorted(stray)}")


_self_check()
