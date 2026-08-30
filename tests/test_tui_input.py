"""Batch-16: the key reader (``forgeloop/tui/input.py``).

Hermetic in the way that matters for an input layer: **nothing here touches a terminal**. Every test
drives :class:`~forgeloop.tui.input.KeyReader` from a :class:`~forgeloop.tui.input.ScriptedSource`,
and the two real sources are driven against injected ``msvcrt`` / ``termios`` / ``tty`` / ``select``
doubles. No TTY, no subprocess, no sleep, no clock — a scripted timeout is a sentinel in a list, not
a wait.

The defects this file is arranged around are the ones that are invisible until a user hits them:

  * **A swallowed keystroke.** The chord state machine reads a second key; every path out of it must
    either consume that key as part of the chord or push it back to be parsed on its own. A path
    that does neither loses an arrow press, and nobody reports "my down arrow works except right
    after ctrl+x".
  * **A hang.** A lone ``ctrl+x`` must resolve on a deadline, not on the next keystroke. The test
    asserts both the resolution and the *value* of the deadline requested, because a timeout
    constant that exists but is never passed is a comment.
  * **A stray character.** An unrecognised escape sequence or a Windows scan code that is reported
    but not CONSUMED leaks its tail into the input line as typed text. Every "unknown" test asserts
    the source was drained as well as what came back.
  * **A terminal left in raw mode.** The restore path is tested three ways — normal exit, an
    exception in the body, and an exception from ``setraw`` itself — because that is the failure the
    user cannot recover from without closing the window.
  * **Mojibake.** A raw descriptor yields bytes; a UTF-8 character is several of them. And
    ``\\xe0``, the Windows extended-key prefix, is also the letter ``à``, so the two-call path is
    platform-gated and the gate is asserted from both sides.
"""
from __future__ import annotations

import pytest

from forgeloop.tui.input import (
    BRACKETED_PASTE_OFF,
    BRACKETED_PASTE_ON,
    CHORD_LEADER,
    CHORD_TIMEOUT,
    EOF,
    ESCAPE_TIMEOUT,
    KEY_NAMES,
    TIMEOUT,
    Key,
    KeyReader,
    PosixCharSource,
    ScriptedSource,
    WindowsCharSource,
    chord_string,
    raw_mode,
)


# =================================================================================================
# Helpers
# =================================================================================================

def reader(*script, **kwargs) -> KeyReader:
    """A reader over a scripted source. ``windows_special`` defaults to False so the POSIX rules are
    what a test gets unless it asks for the Windows ones — the alternative is a suite whose meaning
    depends on which machine ran it."""
    kwargs.setdefault("windows_special", False)
    return KeyReader(ScriptedSource(list(script)), **kwargs)


def keys(*script, **kwargs):
    """Every key a script produces, up to and including ``eof``."""
    return list(reader(*script, **kwargs).keys())


# =================================================================================================
# Key
# =================================================================================================

def test_key_names_are_a_closed_set():
    """Every name the parser can produce is declared. A name that is emitted but not declared is a
    name a consumer's dispatch table will not have a branch for."""
    produced = {
        k.name
        for k in keys("a", "\r", "\x7f", "\t", "\x1b", TIMEOUT, "\x1b[A", "\x1b[3~",
                      "\x1b[1~", "\x1b[4~", "\x1b[5~", "\x1b[2~", "\x18", "h",
                      "\x1b[200~x\x1b[201~", "\x1b[99Z")
    }
    assert produced <= KEY_NAMES
    # ... and the interesting ones really were produced, so the assertion above is not vacuous.
    assert {"char", "enter", "backspace", "tab", "escape", "up", "delete", "home", "end",
            "pageup", "insert", "chord", "paste", "unknown", "eof"} <= produced


def test_is_char_excludes_modified_characters():
    assert Key("char", "a").is_char
    assert not Key("char", "a", ctrl=True).is_char
    assert not Key("char", "a", alt=True).is_char
    assert not Key("enter").is_char
    assert not Key("char", "").is_char


def test_chord_spelling_matches_the_command_registry():
    from forgeloop.tui.commands import by_keybinding

    key = Key("chord", "h")
    assert key.is_chord and key.chord() == "ctrl+x h" == chord_string("h")
    assert by_keybinding(key.chord()) is not None
    assert Key("char", "h").chord() == ""


def test_key_str_is_human_readable():
    assert str(Key("char", "a", ctrl=True)) == "ctrl+a"
    assert str(Key("char", "f", alt=True)) == "alt+f"
    assert str(Key("char", " ")) == "space"
    assert str(Key("up")) == "up"
    assert str(Key("chord", "m")) == "ctrl+x m"


# =================================================================================================
# ScriptedSource — the seam every other test stands on
# =================================================================================================

def test_scripted_source_expands_strings_and_sticks_at_eof():
    src = ScriptedSource(["ab", "c"])
    assert [src.read_char() for _ in range(3)] == ["a", "b", "c"]
    assert src.read_char() is EOF
    assert src.read_char() is EOF  # sticky, exactly like a closed pipe


def test_scripted_timeout_fires_only_for_a_bounded_read():
    """A blocking read cannot time out, so it steps over the marker. That asymmetry is what lets one
    script drive both the bounded chord read and an ordinary blocking one."""
    src = ScriptedSource([TIMEOUT, "a"])
    assert src.read_char(timeout=0.1) is TIMEOUT
    assert src.read_char() == "a"

    src = ScriptedSource([TIMEOUT, "a"])
    assert src.read_char() == "a"


def test_scripted_source_records_the_timeouts_it_was_asked_for():
    src = ScriptedSource(["a"])
    src.read_char(0.25)
    src.read_char(None)
    assert src.timeouts == [0.25, None]


def test_explicit_eof_in_a_script_is_honoured_early():
    src = ScriptedSource(["a", EOF, "b"])
    assert src.read_char() == "a"
    assert src.read_char() is EOF
    assert src.read_char() is EOF


# =================================================================================================
# Printable characters
# =================================================================================================

def test_printable_ascii():
    assert keys("hi") == [Key("char", "h"), Key("char", "i"), Key("eof")]


@pytest.mark.parametrize("ch", ["é", "ñ", "日", "→", "🙂"])
def test_printable_non_ascii_passes_through_unchanged(ch):
    """The parser is defined on characters, not bytes: whatever a source hands it that is not a
    control character is text."""
    assert keys(ch)[0] == Key("char", ch)


def test_space_is_an_ordinary_character():
    assert keys(" ")[0] == Key("char", " ")


# =================================================================================================
# Named keys
# =================================================================================================

@pytest.mark.parametrize("raw,name", [
    ("\r", "enter"),
    ("\n", "enter"),
    ("\t", "tab"),
    ("\x7f", "backspace"),
    ("\x08", "backspace"),
])
def test_named_control_characters(raw, name):
    """Enter, Tab and Backspace are dispatched by NAME before the generic ctrl+letter rule. The
    terminal sends one byte for both meanings and the keycap's meaning is the right one."""
    assert keys(raw)[0] == Key(name)


def test_bare_escape_resolves_on_the_documented_deadline():
    """``Esc`` with nothing after it is a key in its own right, and it must resolve on a deadline —
    a parser that blocked waiting for the rest of a sequence that is not coming would make Escape
    unusable."""
    src = ScriptedSource(["\x1b", TIMEOUT])
    r = KeyReader(src, windows_special=False)
    assert r.read_key() == Key("escape")
    # The deadline the parser asked for is the constant, not merely a number.
    assert ESCAPE_TIMEOUT in src.timeouts


@pytest.mark.parametrize("seq,expected", [
    ("\x1b[A", Key("up")),
    ("\x1b[B", Key("down")),
    ("\x1b[C", Key("right")),
    ("\x1b[D", Key("left")),
    ("\x1b[H", Key("home")),
    ("\x1b[F", Key("end")),
    ("\x1b[1~", Key("home")),
    ("\x1b[7~", Key("home")),
    ("\x1b[4~", Key("end")),
    ("\x1b[8~", Key("end")),
    ("\x1b[2~", Key("insert")),
    ("\x1b[3~", Key("delete")),
    ("\x1b[5~", Key("pageup")),
    ("\x1b[6~", Key("pagedown")),
])
def test_csi_sequences(seq, expected):
    assert keys(seq)[0] == expected


@pytest.mark.parametrize("seq,expected", [
    ("\x1bOA", Key("up")),
    ("\x1bOB", Key("down")),
    ("\x1bOC", Key("right")),
    ("\x1bOD", Key("left")),
    ("\x1bOH", Key("home")),
    ("\x1bOF", Key("end")),
])
def test_ss3_application_cursor_keys(seq, expected):
    """A terminal (or a tmux) in application-cursor-key mode sends ``ESC O A`` for Up. A parser that
    only knows the CSI form types letters when the arrow keys are pressed."""
    assert keys(seq)[0] == expected


def test_csi_modifier_parameters():
    assert keys("\x1b[1;5C")[0] == Key("right", ctrl=True)
    assert keys("\x1b[1;3D")[0] == Key("left", alt=True)
    assert keys("\x1b[1;7A")[0] == Key("up", ctrl=True, alt=True)
    # Shift is parsed and dropped — the point is that it does not fall through to `unknown`.
    assert keys("\x1b[1;2C")[0] == Key("right")
    assert keys("\x1b[3;5~")[0] == Key("delete", ctrl=True)


def test_unknown_csi_is_consumed_whole_and_reported():
    """Reported so an unhandled key is debuggable; CONSUMED so its tail does not arrive as typed
    text, which is what turns an unbound F5 into a stray ``Z``."""
    r = reader("\x1b[99Z", "a")
    first = r.read_key()
    assert first.name == "unknown" and first.char == "\x1b[99Z"
    assert r.read_key() == Key("char", "a")


def test_unknown_ss3_is_consumed_whole():
    r = reader("\x1bOZ", "a")
    assert r.read_key().name == "unknown"
    assert r.read_key() == Key("char", "a")


# =================================================================================================
# Control chords
# =================================================================================================

@pytest.mark.parametrize("raw,letter", [
    ("\x01", "a"), ("\x03", "c"), ("\x04", "d"), ("\x0b", "k"),
    ("\x15", "u"), ("\x17", "w"), ("\x1a", "z"),
])
def test_ctrl_letter(raw, letter):
    assert keys(raw)[0] == Key("char", letter, ctrl=True)


def test_ctrl_punctuation_uses_the_other_half_of_the_ascii_table():
    """0x00 and 0x1c-0x1f are ``ctrl+@`` and ``ctrl+\\ ] ^ _``: +0x40, not +0x60. Getting this wrong
    turns ctrl+@ into a backtick — a stray character nobody can reproduce on demand."""
    assert keys("\x00", windows_special=False)[0] == Key("char", "@", ctrl=True)
    assert keys("\x1c")[0] == Key("char", "\\", ctrl=True)
    assert keys("\x1f")[0] == Key("char", "_", ctrl=True)


def test_alt_modified_characters_are_an_escape_prefix():
    assert keys("\x1bf")[0] == Key("char", "f", alt=True)
    assert keys("\x1b\x7f")[0] == Key("backspace", alt=True)
    assert keys("\x1b\x01")[0] == Key("char", "a", ctrl=True, alt=True)


def test_escape_followed_by_escape_is_two_escapes():
    """Holding Escape must produce one event per press, not an ``alt+Esc`` nobody pressed."""
    r = reader("\x1b\x1b", TIMEOUT)
    assert r.read_key() == Key("escape")
    assert r.read_key() == Key("escape")


# =================================================================================================
# The two-key chord — the reference's keybindings
# =================================================================================================

def test_chord_resolves_to_a_letter():
    assert keys(CHORD_LEADER, "h")[0] == Key("chord", "h")


def test_chord_letter_is_case_folded():
    """A terminal reporting ``ctrl+x`` then ``H`` (caps lock, or shift) means the same command; the
    registry only knows lowercase."""
    assert keys(CHORD_LEADER, "H")[0] == Key("chord", "h")


def test_lone_chord_leader_resolves_on_the_timeout_and_does_not_hang():
    """The property the whole state machine exists for. A user who presses ctrl+x and stops must see
    something happen — not a UI that waits for a key they are not going to press."""
    src = ScriptedSource([CHORD_LEADER, TIMEOUT])
    r = KeyReader(src, windows_special=False)
    assert r.read_key() == Key("char", "x", ctrl=True)
    assert CHORD_TIMEOUT in src.timeouts, "the chord read must be bounded by the documented constant"


def test_chord_timeout_value_is_configurable_and_is_the_one_passed_down():
    src = ScriptedSource([CHORD_LEADER, TIMEOUT])
    KeyReader(src, chord_timeout=0.4, windows_special=False).read_key()
    assert 0.4 in src.timeouts and CHORD_TIMEOUT not in src.timeouts


def test_chord_followed_by_a_non_letter_pushes_that_key_back():
    """``ctrl+x`` then Down is two events, in that order. A machine that consumed the second key
    would silently eat an arrow press every time someone changed their mind."""
    r = reader(CHORD_LEADER, "\x1b[B")
    assert r.read_key() == Key("char", "x", ctrl=True)
    assert r.read_key() == Key("down")


def test_chord_followed_by_a_digit_pushes_it_back_as_text():
    r = reader(CHORD_LEADER, "7")
    assert r.read_key() == Key("char", "x", ctrl=True)
    assert r.read_key() == Key("char", "7")


def test_chord_interrupted_by_eof_reports_both_events_in_order():
    r = reader(CHORD_LEADER)
    assert r.read_key() == Key("char", "x", ctrl=True)
    assert r.read_key() == Key("eof")


def test_chord_leader_is_configurable():
    r = KeyReader(ScriptedSource(["\x02", "h"]), chord_leader="\x02", windows_special=False)
    assert r.read_key() == Key("chord", "h")


def test_a_chord_resolves_to_a_registry_command():
    """End to end with the registry: every advertised chord parses, and every parsed chord is found.
    A screen that prints a shortcut the reader cannot produce is a screen that lies."""
    from forgeloop.tui.commands import COMMANDS, by_key

    for command in COMMANDS:
        key = keys(CHORD_LEADER, command.key)[0]
        assert key.is_chord
        assert by_key(key.char) is command


# =================================================================================================
# The Windows two-call sequence
# =================================================================================================

@pytest.mark.parametrize("prefix", ["\x00", "\xe0"])
@pytest.mark.parametrize("scan,expected", [
    ("H", Key("up")), ("P", Key("down")), ("K", Key("left")), ("M", Key("right")),
    ("G", Key("home")), ("O", Key("end")), ("R", Key("insert")), ("S", Key("delete")),
    ("I", Key("pageup")), ("Q", Key("pagedown")),
])
def test_windows_special_keys_take_two_calls(prefix, scan, expected):
    """``msvcrt.getwch`` returns a prefix and then, on the NEXT call, the scan code. Both prefixes
    must be accepted for the same code — which one arrives depends on the key and the layout, so
    handling only 0xe0 gives you arrows that work on one machine and not another."""
    assert keys(prefix, scan, windows_special=True)[0] == expected


def test_windows_ctrl_arrows():
    assert keys("\xe0", "s", windows_special=True)[0] == Key("left", ctrl=True)
    assert keys("\xe0", "t", windows_special=True)[0] == Key("right", ctrl=True)
    assert keys("\xe0", "\x93", windows_special=True)[0] == Key("delete", ctrl=True)


def test_windows_unknown_scan_code_is_consumed():
    """An F-key nothing is bound to must not type its scan code. ``\\x00 ;`` is F1; if the ``;`` is
    not consumed the user gets a semicolon in their prompt."""
    r = reader("\x00", ";", "a", windows_special=True)
    assert r.read_key().name == "unknown"
    assert r.read_key() == Key("char", "a")


def test_windows_prefix_truncated_by_eof_reports_both():
    r = reader("\xe0", windows_special=True)
    assert r.read_key().name == "unknown"
    assert r.read_key() == Key("eof")


def test_the_windows_prefix_is_a_letter_everywhere_else():
    """``\\xe0`` is U+00E0, ``à``. On a UTF-8 POSIX terminal it arrives as itself, and a parser that
    always treated it as a prefix would eat the next keystroke every time someone typed French."""
    assert keys("\xe0", windows_special=False)[0] == Key("char", "à")
    assert keys("\xe0", "b", windows_special=False)[:2] == [Key("char", "à"), Key("char", "b")]


def test_windows_special_gate_defaults_to_the_platform():
    import os as _os

    r = KeyReader(ScriptedSource([]))
    assert r.windows_special is (_os.name == "nt")


# =================================================================================================
# Bracketed paste
# =================================================================================================

def test_bracketed_paste_arrives_as_one_key():
    key = keys("\x1b[200~hello world\x1b[201~", windows_special=False)[0]
    assert key == Key("paste", "hello world")


def test_bracketed_paste_keeps_newlines_so_a_multiline_paste_is_one_event():
    """The whole reason bracketed paste is worth supporting: four pasted lines are ONE event whose
    text contains newlines, so the application can decide what a newline means instead of the
    terminal deciding for it by sending four Enters."""
    key = keys("\x1b[200~one\ntwo\nthree\x1b[201~")[0]
    assert key.name == "paste" and key.char == "one\ntwo\nthree"


def test_paste_containing_a_partial_terminator_is_not_truncated():
    """Text that merely starts like the terminator (a document about escape sequences) must survive
    intact. The scan is character-by-character against the terminator, so a failed partial match is
    re-emitted as ordinary text."""
    key = keys("\x1b[200~a\x1b[2b\x1b[201~")[0]
    assert key.char == "a\x1b[2b"


def test_unterminated_paste_ends_at_eof_rather_than_spinning():
    r = reader("\x1b[200~abc")
    key = r.read_key()
    assert key.name == "paste" and key.char == "abc"
    assert r.read_key() == Key("eof")


def test_paste_can_be_disabled_and_then_the_marker_is_just_an_unknown_sequence():
    """The documented alternative path: with bracketing off (or on a source that never sees it, like
    ``msvcrt``), the markers are not special and pasted text is ordinary characters."""
    r = reader("\x1b[200~hi", bracketed_paste=False)
    assert r.read_key().name == "unknown"
    assert [r.read_key(), r.read_key()] == [Key("char", "h"), Key("char", "i")]


def test_paste_mode_sequences_are_the_documented_pair():
    assert BRACKETED_PASTE_ON == "\x1b[?2004h"
    assert BRACKETED_PASTE_OFF == "\x1b[?2004l"


# =================================================================================================
# Iteration and end of input
# =================================================================================================

def test_keys_iterator_yields_eof_last_and_then_stops():
    got = keys("ab")
    assert got == [Key("char", "a"), Key("char", "b"), Key("eof")]


def test_read_key_returns_none_on_a_timeout_rather_than_a_named_key():
    """``None``, not ``Key("timeout")``: a timeout is not something the user did, and giving it a
    name would invite a handler to bind it."""
    r = reader(TIMEOUT, "a")
    assert r.read_key(0.1) is None
    assert r.read_key(0.1) == Key("char", "a")


def test_keys_iterator_skips_timeouts():
    r = reader(TIMEOUT, "a", TIMEOUT)
    assert list(r.keys(timeout=0.1)) == [Key("char", "a"), Key("eof")]


# =================================================================================================
# Raw mode — the restore path
# =================================================================================================

SAVED = ["saved-termios-attributes"]


class FakeTermios:
    """A ``termios`` double that records what it was asked to do."""

    TCSADRAIN = 1
    TCSANOW = 0

    def __init__(self, *, set_raises: bool = False) -> None:
        self.get_calls: list = []
        self.set_calls: list = []
        self.set_raises = set_raises

    def tcgetattr(self, fd):
        self.get_calls.append(fd)
        return SAVED

    def tcsetattr(self, fd, when, attrs):
        self.set_calls.append((fd, when, attrs))
        if self.set_raises:
            raise OSError("terminal went away")


class FakeTty:
    def __init__(self, *, raises: bool = False) -> None:
        self.raw: list = []
        self.raises = raises

    def setraw(self, fd):
        self.raw.append(fd)
        if self.raises:
            raise OSError("cannot set raw")


def test_raw_mode_restores_on_a_normal_exit():
    term, tty = FakeTermios(), FakeTty()
    with raw_mode(3, termios_mod=term, tty_mod=tty):
        assert tty.raw == [3]
        assert term.set_calls == []  # nothing restored while the block is running
    assert term.set_calls == [(3, term.TCSADRAIN, SAVED)]


def test_raw_mode_restores_when_the_body_raises():
    """The case that decides whether a crash costs the user their terminal or nothing at all."""
    term, tty = FakeTermios(), FakeTty()
    with pytest.raises(ValueError, match="boom"):
        with raw_mode(3, termios_mod=term, tty_mod=tty):
            raise ValueError("boom")
    assert term.set_calls == [(3, term.TCSADRAIN, SAVED)]


def test_raw_mode_restores_when_setraw_itself_raises():
    """``tty.setraw`` issues its own ``tcsetattr`` and can fail part way through, leaving some flags
    applied. The attributes are captured BEFORE the attempt precisely so this is recoverable."""
    term, tty = FakeTermios(), FakeTty(raises=True)
    with pytest.raises(OSError, match="cannot set raw"):
        with raw_mode(3, termios_mod=term, tty_mod=tty):
            pytest.fail("the body must not run")
    assert term.set_calls == [(3, term.TCSADRAIN, SAVED)]


def test_raw_mode_restore_never_raises():
    """The restore runs in a ``finally``, usually while another exception is propagating. An error
    here would replace the traceback the user needs with one about a file descriptor."""
    term, tty = FakeTermios(set_raises=True), FakeTty()
    with pytest.raises(ValueError, match="original"):
        with raw_mode(3, termios_mod=term, tty_mod=tty):
            raise ValueError("original")


def test_raw_mode_uses_tcsadrain_so_pending_output_is_not_discarded():
    """The frame that leaves the alternate screen and shows the cursor is already queued when the
    restore happens. ``TCSANOW`` would change the settings out from under it."""
    term, tty = FakeTermios(), FakeTty()
    with raw_mode(3, termios_mod=term, tty_mod=tty):
        pass
    assert term.set_calls[0][1] == term.TCSADRAIN


# =================================================================================================
# The real sources, against doubles
# =================================================================================================

class FakeSelect:
    """A ``select`` double whose answers are scripted per call."""

    def __init__(self, answers) -> None:
        self.answers = list(answers)
        self.calls: list = []

    def select(self, rlist, wlist, xlist, timeout=None):
        self.calls.append(timeout)
        ready = self.answers.pop(0) if self.answers else True
        return (list(rlist) if ready else [], [], [])


def test_posix_source_enters_and_leaves_raw_mode():
    term, tty = FakeTermios(), FakeTty()
    src = PosixCharSource(7, termios_mod=term, tty_mod=tty, select_mod=FakeSelect([]),
                          read=lambda fd, n: b"")
    with src:
        assert tty.raw == [7]
    assert term.set_calls == [(7, term.TCSADRAIN, SAVED)]


def test_posix_source_leaves_raw_mode_when_the_body_raises():
    term, tty = FakeTermios(), FakeTty()
    src = PosixCharSource(7, termios_mod=term, tty_mod=tty, select_mod=FakeSelect([]),
                          read=lambda fd, n: b"")
    with pytest.raises(RuntimeError):
        with src:
            raise RuntimeError("boom")
    assert term.set_calls == [(7, term.TCSADRAIN, SAVED)]


def test_posix_source_decodes_a_multibyte_character_from_single_bytes():
    """A raw descriptor yields BYTES. ``é`` is two of them and ``日`` is three. Reading one byte and
    calling it a character produces mojibake that looks like a font problem."""
    stream = iter("é日".encode("utf-8"))
    src = PosixCharSource(
        7, termios_mod=FakeTermios(), tty_mod=FakeTty(), select_mod=FakeSelect([]),
        read=lambda fd, n: bytes([next(stream)]),
    )
    assert src.read_char() == "é"
    assert src.read_char() == "日"


def test_posix_source_reports_a_timeout_when_select_says_nothing_is_ready():
    sel = FakeSelect([False])
    src = PosixCharSource(7, termios_mod=FakeTermios(), tty_mod=FakeTty(), select_mod=sel,
                          read=lambda fd, n: b"x")
    assert src.read_char(timeout=0.25) is TIMEOUT
    assert sel.calls == [0.25]


def test_posix_source_does_not_re_arm_the_deadline_mid_character():
    """Once the first byte of a sequence has arrived the rest are already in the driver's buffer.
    Treating a partial character as a timeout would hand the parser half a code point."""
    data = iter("é".encode("utf-8"))
    sel = FakeSelect([True])  # exactly one select; a second would raise IndexError-free True anyway
    src = PosixCharSource(7, termios_mod=FakeTermios(), tty_mod=FakeTty(), select_mod=sel,
                          read=lambda fd, n: bytes([next(data)]))
    assert src.read_char(timeout=0.1) == "é"
    assert sel.calls == [0.1], "the continuation byte must not consult select again"


def test_posix_source_reports_eof_on_an_empty_read():
    src = PosixCharSource(7, termios_mod=FakeTermios(), tty_mod=FakeTty(),
                          select_mod=FakeSelect([]), read=lambda fd, n: b"")
    assert src.read_char() is EOF


class FakeMsvcrt:
    def __init__(self, chars="", hits=None) -> None:
        self.chars = list(chars)
        self.hits = list(hits) if hits is not None else None

    def getwch(self):
        return self.chars.pop(0) if self.chars else ""

    def kbhit(self):
        if self.hits is None:
            return bool(self.chars)
        return self.hits.pop(0) if self.hits else False


def test_windows_source_blocking_read():
    src = WindowsCharSource(FakeMsvcrt("ab"))
    assert [src.read_char(), src.read_char()] == ["a", "b"]
    assert src.read_char() is EOF


def test_windows_source_polls_kbhit_for_a_bounded_read():
    """:mod:`msvcrt` has a blocking read and a non-blocking probe and nothing in between, so a
    deadline is a poll loop. Injected sleep and clock so the loop's arithmetic is tested in
    microseconds rather than in seconds."""
    ticks = iter([0.0, 0.0, 0.0, 0.0])
    slept: list = []
    src = WindowsCharSource(
        FakeMsvcrt("z", hits=[False, True]),
        sleep=slept.append,
        clock=lambda: next(ticks),
    )
    assert src.read_char(timeout=1.0) == "z"
    assert slept, "a poll that never sleeps is a spin"


def test_windows_source_bounded_read_gives_up_at_the_deadline():
    ticks = iter([0.0, 5.0])
    src = WindowsCharSource(FakeMsvcrt("", hits=[False]), sleep=lambda s: None,
                            clock=lambda: next(ticks))
    assert src.read_char(timeout=0.1) is TIMEOUT


def test_windows_source_is_a_no_op_context_manager():
    """There is no console mode to save: ``getwch`` bypasses line mode rather than changing it, so
    unlike the POSIX source there is nothing that could be left behind."""
    src = WindowsCharSource(FakeMsvcrt("a"))
    with src as opened:
        assert opened is src
