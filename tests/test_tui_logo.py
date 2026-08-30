"""Batch-16: the block-letter wordmark (forgeloop/tui/logo.py).

Hermetic and fast: nothing here touches a terminal, a console handle or ``sys.stdout``'s real
encoding. The two environmental questions the module asks — "can this sink encode a block
character?" and "which colour tier are we in?" — are both answered by injection (an explicit
``encoding=`` string, an explicit ``mode=``), which is what lets the legacy-codepage fallback be
tested on a UTF-8 development box.

The invariants asserted here are the ones that produce a visibly broken banner if they break:
rows of unequal width (the wordmark shears), a width that disagrees with :func:`width` (the screen
centres it wrong), an ASCII fallback that changes the metrics (the banner jumps when a user's
codepage changes), and a version string that does not land under the wordmark's right edge.
"""
from __future__ import annotations

import io
import string
from dataclasses import replace

import pytest

from forgeloop.tui.logo import (
    ASCII_SUBSTITUTIONS,
    BLOCK_CHARS,
    BLOCK_GLYPHS,
    GLYPH_HEIGHT,
    WORDMARK,
    missing_glyphs,
    render,
    rows,
    supports,
    use_ascii,
    version_suffix,
    width,
)
from forgeloop.tui.theme import TOKYONIGHT, Color, ColorMode, strip_ansi, visible_len

ESC = "\x1b"
WORDS = [WORDMARK, "FORGELOOP", "A", "0123456789", "HELLO WORLD", "V1.2.3-RC1", "I"]


# =================================================================================================
# The glyph table itself
# =================================================================================================

def test_every_glyph_is_rectangular():
    """The import-time self-check already enforces this; asserting it again here is deliberate, so
    that a table typo is reported as a named test failure rather than as a collection error whose
    traceback points at an import."""
    for char, glyph in BLOCK_GLYPHS.items():
        assert len(glyph) == GLYPH_HEIGHT, f"{char!r} has {len(glyph)} rows"
        assert len({len(r) for r in glyph}) == 1, f"{char!r} is ragged: {[len(r) for r in glyph]}"


def test_glyphs_use_only_block_characters_and_spaces():
    allowed = set(BLOCK_CHARS) | {" "}
    for char, glyph in BLOCK_GLYPHS.items():
        assert set("".join(glyph)) <= allowed, f"{char!r} uses something unexpected"


def test_the_alphabet_digits_and_some_punctuation_are_covered():
    for ch in string.ascii_uppercase + string.digits:
        assert ch in BLOCK_GLYPHS, ch
    for ch in " .,-:!'/":
        assert ch in BLOCK_GLYPHS, ch


def test_the_wordmark_is_forgeloop():
    """Naming is fixed. This is ForgeLoop wearing the reference's style, not the reference."""
    assert WORDMARK == "FORGELOOP"
    assert supports(WORDMARK)


def test_lowercase_folds_to_the_caps_glyph_set():
    assert rows("forgeloop", ascii_only=False) == rows("FORGELOOP", ascii_only=False)
    assert width("forgeloop") == width("FORGELOOP")


def test_unknown_characters_render_blank_rather_than_crashing():
    """A UI must not die over a stray ``%`` in a title — but the hole must be discoverable."""
    assert missing_glyphs("A%B") == ["%"]
    assert not supports("A%B")
    assert missing_glyphs("FORGELOOP") == []
    drawn = rows("A%B", ascii_only=False)
    assert len(drawn) == GLYPH_HEIGHT
    assert all(visible_len(r) == width("A%B") for r in drawn)


# =================================================================================================
# Geometry: rows, width, and the agreement between them
# =================================================================================================

@pytest.mark.parametrize("text", WORDS)
@pytest.mark.parametrize("ascii_only", [False, True])
def test_rows_are_all_the_same_width_and_match_width(text, ascii_only):
    drawn = rows(text, ascii_only=ascii_only)
    assert len(drawn) == GLYPH_HEIGHT
    assert len({len(r) for r in drawn}) == 1, "rows must be rectangular or the wordmark shears"
    assert {visible_len(r) for r in drawn} == {width(text)}


def test_width_is_the_sum_of_glyphs_plus_one_gap_between_each():
    # F O R G E L O O P are all five columns wide; eight gaps between nine glyphs.
    assert width("FORGELOOP") == 9 * 5 + 8 == 53
    assert width("A") == 5
    assert width("") == 0
    assert width("!") == 1
    assert width("!!") == 3  # 1 + gap + 1


def test_empty_text_yields_empty_rows_not_a_crash():
    assert rows("", ascii_only=False) == [""] * GLYPH_HEIGHT


def test_the_wordmark_fits_an_80_column_terminal_with_room_to_centre():
    """A banner that cannot be centred on the narrowest terminal anyone still uses is a banner that
    wraps, and a wrapped block wordmark is unreadable."""
    assert width(WORDMARK) <= 76


# =================================================================================================
# The ASCII fallback
# =================================================================================================

def test_use_ascii_asks_whether_the_sink_can_encode_the_blocks():
    assert use_ascii("utf-8") is False
    assert use_ascii("utf-16") is False
    # cp437 — the original DOS codepage — encodes these natively (0xDB/0xDF/0xDC), so a genuinely
    # old console gets the REAL wordmark. A name-based heuristic would have got this backwards.
    assert use_ascii("cp437") is False
    # cp1252, much more modern, cannot. This is the case the fallback exists for.
    assert use_ascii("cp1252") is True
    assert use_ascii("ascii") is True
    assert use_ascii("latin-1") is True


def test_use_ascii_is_safe_when_the_sink_reports_nothing_useful():
    assert use_ascii(None, stream=io.StringIO()) is True        # StringIO has no .encoding
    assert use_ascii("") is True
    assert use_ascii("no-such-codec-12345") is True             # LookupError, not a crash


def test_use_ascii_reads_the_stream_it_is_given():
    class Sink:
        encoding = "cp1252"

    assert use_ascii(None, stream=Sink()) is True
    Sink.encoding = "utf-8"
    assert use_ascii(None, stream=Sink()) is False


def test_the_fallback_triggers_on_a_non_utf_encoding_and_produces_pure_ascii():
    drawn = rows(WORDMARK, encoding="cp1252")
    assert all(ch in ("#", " ") for row in drawn for ch in row)
    assert all(ord(ch) < 128 for row in drawn for ch in row)
    assert all(not set(row) & set(BLOCK_CHARS) for row in drawn)
    # And it is genuinely encodable by the sink that asked for it.
    for row in drawn:
        row.encode("cp1252")


def test_a_utf8_sink_keeps_the_block_characters():
    drawn = rows(WORDMARK, encoding="utf-8")
    assert set("".join(drawn)) & set(BLOCK_CHARS)


def test_the_fallback_has_identical_metrics_to_the_unicode_wordmark():
    """The property the whole 1:1-substitution design exists to guarantee: switching codepages must
    not move the layout by a single column."""
    for text in WORDS:
        uni = rows(text, ascii_only=False)
        asc = rows(text, ascii_only=True)
        assert [visible_len(r) for r in uni] == [visible_len(r) for r in asc]
        assert width(text, ascii_only=True) == width(text, ascii_only=False) == visible_len(uni[0])


def test_the_ascii_substitution_is_one_column_in_one_column_out():
    """This is the mechanism behind the previous test — if a substitution were ever multi-column,
    the fallback could go ragged."""
    for src, dst in ASCII_SUBSTITUTIONS.items():
        assert visible_len(src) == visible_len(dst) == 1


def test_the_ascii_fallback_still_spells_forgeloop_distinguishably():
    """Half blocks become spaces rather than '#' precisely so the silhouettes survive. The cheap
    check: O must not collapse into the same shape as D, which is what filling them in produces."""
    o = rows("O", ascii_only=True)
    d = rows("D", ascii_only=True)
    assert o != d
    assert o[0].strip() != "#" * 5, "a solid top row means the corners were filled in"


# =================================================================================================
# Styled rendering
# =================================================================================================

@pytest.mark.parametrize("mode", list(ColorMode))
def test_render_preserves_the_block_geometry_in_every_colour_tier(mode):
    drawn = render(WORDMARK, TOKYONIGHT, mode=mode, ascii_only=False)
    assert len(drawn) == GLYPH_HEIGHT
    assert {visible_len(r) for r in drawn} == {width(WORDMARK)}
    assert {len(strip_ansi(r)) for r in drawn} == {width(WORDMARK)}


def test_render_emits_no_escape_at_all_with_colour_disabled():
    drawn = render(WORDMARK, TOKYONIGHT, mode=ColorMode.NONE, ascii_only=False)
    assert all(ESC not in row for row in drawn)
    assert drawn == rows(WORDMARK, ascii_only=False)


def test_render_uses_the_theme_foreground_by_default():
    drawn = render("A", TOKYONIGHT, mode=ColorMode.TRUECOLOR, ascii_only=False)
    assert all(row.startswith("\x1b[1;38;2;192;202;245m") for row in drawn)
    assert all(row.endswith("\x1b[0m") for row in drawn)


def test_render_honours_an_explicit_colour_and_the_256_tier():
    drawn = render("A", TOKYONIGHT, color=TOKYONIGHT.accent, bold=False,
                   mode=ColorMode.ANSI256, ascii_only=False)
    assert all(row.startswith("\x1b[38;5;111m") for row in drawn)


def test_render_never_hardcodes_a_palette_it_takes_the_theme_it_is_given():
    """A screen module can re-theme the wordmark without this module changing."""
    other = replace(TOKYONIGHT, name="other", foreground=Color(1, 2, 3))
    drawn = render("A", other, mode=ColorMode.TRUECOLOR, ascii_only=False)
    assert all("38;2;1;2;3" in row for row in drawn)


# =================================================================================================
# The version suffix
# =================================================================================================

def test_version_suffix_is_exactly_as_wide_as_the_wordmark():
    """The contract the screen depends on: one left pad centres the wordmark AND this line, so the
    version lands under the final letter without the screen knowing any glyph metrics."""
    line = version_suffix(WORDMARK, "v0.1.0", TOKYONIGHT, mode=ColorMode.NONE)
    assert visible_len(line) == width(WORDMARK)


def test_version_suffix_is_flush_right():
    line = version_suffix(WORDMARK, "v0.1.0", TOKYONIGHT, mode=ColorMode.NONE)
    assert line.endswith("v0.1.0")
    assert line.strip() == "v0.1.0"
    assert line.startswith(" ")


def test_version_suffix_uses_the_dim_role_not_the_sgr_dim_attribute():
    """SGR 2 is ignored outright by several terminals; the dim ROLE is a colour we control."""
    line = version_suffix(WORDMARK, "v0.1.0", TOKYONIGHT, mode=ColorMode.TRUECOLOR)
    params = line[2:line.index("m")].split(";")      # the opening SGR run, "38;2;86;95;137"
    assert params == ["38", "2", "86", "95", "137"], "no bold/dim attribute, just #565f89"
    assert visible_len(line) == width(WORDMARK)


def test_version_suffix_keeps_its_width_in_the_256_tier():
    line = version_suffix(WORDMARK, "v0.1.0", TOKYONIGHT, mode=ColorMode.ANSI256)
    assert line.startswith("\x1b[38;5;60m")
    assert visible_len(line) == width(WORDMARK)


def test_an_overlong_version_is_kept_whole_rather_than_truncated():
    """A half-printed version string is actively misleading; overflowing to the left is not."""
    long_version = "v0.1.0+build.2026.08.30.deadbeefcafe"
    line = version_suffix("A", long_version, TOKYONIGHT, mode=ColorMode.NONE)
    assert line == long_version
    assert visible_len(line) > width("A")


def test_version_suffix_and_wordmark_line_up_when_centred_as_a_block():
    """The end-to-end property, simulated the way a screen module will do it: one pad for all six
    lines. The version's last column must equal the wordmark's last column."""
    term = 80
    block = width(WORDMARK)
    pad = " " * ((term - block) // 2)
    lines = [pad + r for r in rows(WORDMARK, ascii_only=False)]
    lines.append(pad + version_suffix(WORDMARK, "v0.1.0", TOKYONIGHT, mode=ColorMode.NONE))
    assert len({visible_len(line) for line in lines}) == 1
    assert visible_len(lines[-1]) == visible_len(lines[0])
    assert lines[-1].rstrip().endswith("v0.1.0")


def test_the_whole_banner_is_encodable_by_a_legacy_console():
    """End to end for the conhost-on-cp1252 case: nothing in the rendered banner can raise a
    UnicodeEncodeError mid-frame, which is what a stray block character would do."""
    banner = rows(WORDMARK, encoding="cp1252")
    banner.append(strip_ansi(version_suffix(WORDMARK, "v0.1.0", TOKYONIGHT, mode=ColorMode.NONE)))
    for line in banner:
        line.encode("cp1252")
    assert len({visible_len(line) for line in banner}) == 1
