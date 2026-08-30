"""Batch-16: the interactive loop (``forgeloop/tui/app.py``).

Hermetic, and in a stricter sense than the renderer's tests: this module owns a terminal, a clock
and a socket, so every one of the three is injected here. The size is a lambda, the keys come from a
:class:`~forgeloop.tui.input.ScriptedSource`, the output is a :class:`io.StringIO`, the clock is a
counter, and the "endpoint" is a function that yields strings. No TTY, no thread, no sleep, no
network — the whole suite runs in well under a second and would run identically on a machine with no
console at all.

What the tests are arranged around, in the order the failures hurt:

  * **A terminal left broken.** The alternate screen must be entered exactly once and left exactly
    once, and the *leaving* must happen when the body raises. This is the only failure in the whole
    batch that the user cannot recover from without closing their window, so it is tested against a
    guard driven directly, against a re-entered guard, and against a loop whose renderer explodes.
  * **A UI that lies.** A chat turn with no model behind it must say so and name the fix. The test
    asserts the message reaches the pane AND that nothing that looks like an answer does.
  * **A UI that freezes.** Streaming must render incrementally: the test counts frames and asserts
    that an intermediate one holds a prefix of the reply, which is the difference between "streaming"
    and "waiting, then printing".
  * **A frame that is not the size it claims.** Same invariant ``screen.py`` holds, re-asserted here
    because this module composes rows ``screen.py`` never sees: exactly ``lines`` rows, no row wider
    than ``columns``, over a sweep of sizes crossed with both character sets and both colour tiers.
  * **A cursor in the wrong place.** The editor is character-indexed and the screen is
    column-measured, and every unicode bug in a terminal UI lives in the gap between those two.
"""
from __future__ import annotations

import io
import sys

import pytest

from forgeloop.tui import screen as screen_mod
from forgeloop.tui.app import (
    ALT_SCREEN_ENTER,
    ALT_SCREEN_EXIT,
    CLEAR_SCREEN,
    HIDE_CURSOR,
    NO_MODEL_MESSAGE,
    SHOW_CURSOR,
    App,
    LineEditor,
    Line,
    StreamingChatClient,
    TerminalGuard,
    Transcript,
    _wrap,
    build_chat_client,
    main,
)
from forgeloop.tui.commands import COMMANDS, Command, handlers
from forgeloop.tui.input import CHORD_LEADER, KeyReader, ScriptedSource
from forgeloop.tui.screen import BOX_CHARS, CURSOR, Degradation, PROMPT, Size
from forgeloop.tui.theme import TOKYONIGHT, ColorMode, strip_ansi, visible_len


# =================================================================================================
# Helpers
# =================================================================================================

def make_app(*script, columns=80, lines=24, **kwargs):
    """An :class:`App` wired to a string buffer and a scripted key source.

    Colour is off and the character set is unicode by default, so assertions can be written against
    plain text without ``strip_ansi`` everywhere and without depending on the sink's encoding.
    """
    buffer = kwargs.pop("stream", None) or io.StringIO()
    kwargs.setdefault("mode", ColorMode.NONE)
    kwargs.setdefault("ascii_only", False)
    kwargs.setdefault("version", "v0.1.0")
    kwargs.setdefault("size_provider", lambda: Size(columns, lines))
    if script:
        kwargs.setdefault(
            "reader", KeyReader(ScriptedSource(list(script)), windows_special=False)
        )
    app = App(stream=buffer, **kwargs)
    return app, buffer


def frames(buffer):
    """The frames a run wrote, split on the clear-screen prefix each one carries."""
    raw = buffer.getvalue().replace("\r\n", "\n")
    return [part for part in raw.split(CLEAR_SCREEN)[1:]]


def pane(app) -> str:
    """The transcript as plain text — what the user can read, regardless of wrapping."""
    return "\n".join(line.text for line in app.transcript.all_lines())


class FakeClock:
    """A monotonic clock that advances a fixed step per call, so redraw throttling is exercised
    deterministically instead of by sleeping."""

    def __init__(self, step: float = 1.0) -> None:
        self.now = 0.0
        self.step = step

    def __call__(self) -> float:
        value = self.now
        self.now += self.step
        return value


class FakeChat:
    """A chat endpoint that yields scripted fragments. Records what it was asked."""

    def __init__(self, *pieces, error=None) -> None:
        self.pieces = list(pieces)
        self.error = error
        self.calls: list = []
        self.base_url = "http://127.0.0.1:8080/v1"

    def stream(self, messages):
        self.calls.append([dict(m) for m in messages])
        for piece in self.pieces:
            yield piece
        if self.error is not None:
            raise self.error


# =================================================================================================
# LineEditor
# =================================================================================================

def test_editor_insert_and_cursor():
    ed = LineEditor()
    ed.insert("abc")
    assert (ed.text, ed.cursor) == ("abc", 3)
    ed.left()
    ed.insert("X")
    assert (ed.text, ed.cursor) == ("abXc", 3)


def test_editor_backspace_and_delete_report_whether_anything_went():
    ed = LineEditor("abc")
    ed.left()
    assert ed.backspace() is True and ed.text == "ac"
    assert ed.delete() is True and ed.text == "a"
    assert ed.delete() is False
    ed.home()
    assert ed.backspace() is False


def test_editor_movement_clamps_rather_than_wrapping_or_raising():
    """Left at the start and Right at the end are things users do constantly and by accident. The
    correct response is nothing at all — not an exception, and certainly not a wrap to the other
    end of the line."""
    ed = LineEditor("ab")
    ed.home()
    for _ in range(5):
        ed.left()
    assert ed.cursor == 0
    ed.end()
    for _ in range(5):
        ed.right()
    assert ed.cursor == 2


def test_editor_cursor_is_characters_and_column_is_columns():
    """The distinction the whole class is built on. ``"e\\u0301"`` is two characters and one column,
    and both numbers are right for their own question."""
    ed = LineEditor("é")           # e + combining acute
    assert ed.cursor == 2 and ed.cursor_column() == 1
    ed = LineEditor("日本")               # two double-width characters
    assert ed.cursor == 2 and ed.cursor_column() == 4


def test_editor_edits_a_combining_sequence_by_code_point():
    ed = LineEditor("éx")
    ed.left()
    assert ed.backspace() and ed.text == "ex"


@pytest.mark.parametrize("text", ["héllo", "日本語テスト", "a🙂b", "naïve café"])
def test_editor_round_trips_unicode(text):
    ed = LineEditor()
    for ch in text:
        ed.insert(ch)
    assert ed.text == text
    for _ in text:
        ed.backspace()
    assert ed.text == ""


def test_editor_kill_operations():
    ed = LineEditor("one two three")
    ed.home()
    ed.right(), ed.right(), ed.right()
    assert ed.kill_to_end() == " two three" and ed.text == "one"
    ed = LineEditor("one two three")
    assert ed.kill_to_start() == "one two three" and ed.text == ""


def test_kill_word_skips_trailing_space_first():
    """Without the skip, ctrl+w after a trailing space deletes only the space, which reads as the
    key not working."""
    ed = LineEditor("alpha beta   ")
    assert ed.kill_word() == "beta   "
    assert ed.text == "alpha "


def test_editor_view_does_not_scroll_while_the_caret_fits():
    ed = LineEditor("hello")
    assert ed.view(20) == ("hello", 5)


def test_editor_view_scrolls_to_keep_the_caret_on_the_last_column():
    """Typing reveals text from the right, exactly as a shell does. The caret occupies the last
    column of the box, so the text before it fills ``width - 1``."""
    ed = LineEditor("abcdefghij")
    visible, caret = ed.view(4)
    assert (visible, caret) == ("hij", 3)
    ed.home()
    assert ed.view(4) == ("abcd", 0)


def test_editor_view_is_a_pure_function_of_text_cursor_and_width():
    """No remembered scroll offset, so a resize cannot leave the line scrolled to a position that
    made sense at the old width."""
    ed = LineEditor("abcdefghij")
    ed.cursor = 6
    assert ed.view(4) == ed.view(4)
    assert ed.view(4)[0] == "defg"


def test_editor_view_never_splits_a_wide_glyph():
    """Half a double-width character is not a character; the terminal renders the leftover column as
    garbage and every column to its right shifts. Asserted at both cuts — a viewport whose offset
    lands inside a wide character must start one column late, never one column wrong."""
    ed = LineEditor("日本語")
    for cursor in range(4):
        ed.cursor = cursor
        for width in range(1, 8):
            visible, caret = ed.view(width)
            assert visible_len(visible) <= width
            assert all(ch in "日本語" for ch in visible)
            assert visible in ("", "日", "本", "語", "日本", "本語", "日本語")
            assert 0 <= caret <= width


def test_editor_view_of_zero_width_is_empty_rather_than_an_error():
    assert LineEditor("abc").view(0) == ("", 0)


def test_history_walks_back_and_restores_the_draft():
    """The shell behaviour, and the one whose absence — losing a half-typed line to a stray Up — is
    immediately infuriating."""
    ed = LineEditor()
    for line in ("first", "second"):
        ed.set(line)
        ed.submit()
    ed.set("draft")
    assert ed.history_prev() and ed.text == "second"
    assert ed.history_prev() and ed.text == "first"
    assert ed.history_prev() is False and ed.text == "first"
    assert ed.history_next() and ed.text == "second"
    assert ed.history_next() and ed.text == "draft"
    assert ed.history_next() is False


def test_history_ignores_blanks_and_immediate_repeats():
    ed = LineEditor()
    for line in ("a", "a", "   ", "b"):
        ed.set(line)
        ed.submit()
    assert ed.history == ["a", "b"]


def test_history_is_bounded():
    ed = LineEditor(history_limit=3)
    for i in range(10):
        ed.set(f"cmd{i}")
        ed.submit()
    assert ed.history == ["cmd7", "cmd8", "cmd9"]


def test_submit_returns_the_line_and_empties_the_editor():
    ed = LineEditor("run it")
    assert ed.submit() == "run it"
    assert (ed.text, ed.cursor) == ("", 0)


# =================================================================================================
# Wrapping
# =================================================================================================

def test_wrap_is_greedy_and_measured_in_columns():
    assert _wrap("aaa bbb ccc", 7) == ["aaa bbb", "ccc"]


def test_wrap_measures_double_width_characters_as_two_columns():
    """:func:`textwrap.wrap` measures with ``len()``, so a CJK line comes out twice as wide as the
    box and overflows it. That is why this function exists."""
    rows = _wrap("日本語です", 6)
    assert all(visible_len(r) <= 6 for r in rows)
    assert "".join(rows) == "日本語です"


def test_wrap_hard_breaks_a_word_wider_than_the_box():
    """A URL or a base64 blob must be broken, not left to overflow: overflow wraps in the TERMINAL,
    which displaces every row below it and desynchronises the frame from its own row count."""
    rows = _wrap("x" * 25, 10)
    assert rows == ["x" * 10, "x" * 10, "x" * 5]


def test_wrap_keeps_an_empty_line():
    assert _wrap("", 10) == [""]


# =================================================================================================
# Transcript
# =================================================================================================

def test_transcript_splits_on_newlines():
    t = Transcript()
    t.add("model", "one\ntwo")
    assert t.lines == [Line("model", "one"), Line("model", "two")]


def test_transcript_streams_into_an_open_line():
    t = Transcript()
    t.start("model")
    t.append_delta("hel")
    assert [ln.text for ln in t.all_lines()] == ["hel"]
    t.append_delta("lo\nwor")
    assert [ln.text for ln in t.all_lines()] == ["hello", "wor"]
    t.close()
    assert [ln.text for ln in t.lines] == ["hello", "wor"]


def test_append_delta_without_start_opens_a_line_rather_than_dropping_the_chunk():
    t = Transcript()
    t.append_delta("hi")
    assert [ln.text for ln in t.all_lines()] == ["hi"]


def test_closing_an_empty_open_line_still_records_it():
    """A model that answered with nothing produced a blank turn. Swallowing it would make the
    transcript claim the exchange never happened."""
    t = Transcript()
    t.start("model")
    t.close()
    assert t.lines == [Line("model", "")]


def test_transcript_drops_from_the_front_when_full():
    t = Transcript(limit=3)
    for i in range(6):
        t.add("model", str(i))
    assert [ln.text for ln in t.lines] == ["3", "4", "5"]


def test_transcript_rows_mark_the_role_and_align_continuations():
    """Every marker is two columns, so the text of every line starts in the same column and the pane
    reads as a column of prose rather than as a ragged list."""
    t = Transcript()
    t.add("user", "a b c d e f")
    rows = [strip_ansi(r) for r in t.rows(8, TOKYONIGHT, mode=ColorMode.NONE)]
    assert len(rows) > 1, "the sample must actually wrap for this to mean anything"
    assert rows[0].startswith("> ")
    assert all(r.startswith("  ") for r in rows[1:])
    assert all(visible_len(r) <= 8 for r in rows)


def test_transcript_rows_use_the_error_marker_for_errors():
    t = Transcript()
    t.add("error", "it broke")
    row = strip_ansi(t.rows(40, TOKYONIGHT, mode=ColorMode.NONE)[0])
    assert row == "! it broke"


# =================================================================================================
# The frame
# =================================================================================================

@pytest.mark.parametrize("columns", [60, 80, 100, 200])
@pytest.mark.parametrize("lines", [3, 10, 24, 40])
@pytest.mark.parametrize("ascii_only", [False, True])
@pytest.mark.parametrize("mode", [ColorMode.NONE, ColorMode.TRUECOLOR])
def test_frame_is_exactly_the_terminal_size(columns, lines, ascii_only, mode):
    """The two invariants every terminal UI lives or dies by, re-asserted for the rows this module
    composes (which ``screen.py`` never sees): exactly ``lines`` rows, and no row wider than
    ``columns`` as measured in COLUMNS rather than in bytes."""
    app, _ = make_app(columns=columns, lines=lines, ascii_only=ascii_only, mode=mode)
    app.editor.set("a question with 日本語 in it")
    app.transcript.add("model", "an answer " * 20)
    frame = app.render()
    rows = frame.split("\n")
    assert len(rows) == lines
    assert all(visible_len(r) <= columns for r in rows)


@pytest.mark.parametrize("columns,lines", [(20, 6), (12, 4), (8, 3), (4, 2), (2, 2), (1, 1)])
def test_the_frame_survives_a_pathologically_small_terminal(columns, lines):
    """Sizes nobody opens on purpose and everybody eventually produces by dragging a split too far.
    The frame must still be exactly the size it claims, because a frame that is one row too tall
    scrolls the screen on every redraw and the UI never settles."""
    app, _ = make_app(columns=columns, lines=lines)
    app.editor.set("hello 日本")
    app.transcript.add("model", "x" * 200)
    rows = app.render().split("\n")
    assert len(rows) == lines
    assert all(visible_len(r) <= columns for r in rows)


def test_colour_and_plain_frames_have_identical_columns():
    """Padding computed with ``len()`` on a styled string is the classic cause of a border that only
    comes out ragged once colour is switched on."""
    plain, _ = make_app(mode=ColorMode.NONE)
    coloured, _ = make_app(mode=ColorMode.TRUECOLOR)
    for app in (plain, coloured):
        app.editor.set("hello")
        app.transcript.add("model", "some text")
    assert strip_ansi(coloured.render()) == plain.render()


def test_home_frame_is_the_reference_screen():
    """Empty transcript, empty line: the wordmark, the version under its right edge, the command
    list, the box, the status bar."""
    app, _ = make_app()
    frame = app.render()
    assert "v0.1.0" in frame
    for command in COMMANDS:
        assert command.slash in frame and command.keybinding in frame
    assert BOX_CHARS["top_left"] in frame and BOX_CHARS["bottom_right"] in frame
    assert screen_mod.NO_MODEL in frame.split("\n")[-1]
    assert screen_mod.STATUS_HINT in frame.split("\n")[-1]


def test_the_status_bar_is_screen_render_home_at_one_row():
    """The reuse this module claims, asserted directly. ``render_home``'s documented final clamp
    keeps the BOTTOM of the frame, and the bottom of the frame is the status bar — so a one-row
    render IS the status bar. If that clamp ever changes, this test fails instead of the UI."""
    app, _ = make_app(model="qwen3-8b", endpoint="127.0.0.1:8080", key_count=2)
    state = app.home_state()
    expected = screen_mod.render_home(state, app.theme, Size(80, 1), mode=ColorMode.NONE)
    assert app.render().split("\n")[-1] == expected
    assert "qwen3-8b" in expected and expected.rstrip().endswith("qwen3-8b")


def test_the_splash_is_render_home_with_its_own_tail_sliced_off():
    """The other half of the reuse: the wordmark's centring, the command columns and the whole
    degradation ladder are ``screen.py``'s, not re-implemented here."""
    app, _ = make_app(columns=80, lines=24)
    state = app.home_state()
    boxed = screen_mod.plan_degradation(state, Size(80, 24)) < Degradation.BARE
    home = screen_mod.render_home(state, app.theme, Size(80, 24), mode=ColorMode.NONE).split("\n")
    drop = 1 + (3 if boxed else 1)
    assert app.render().split("\n")[: len(home) - drop] == home[: len(home) - drop]


def test_typed_text_appears_in_the_input_box_with_a_block_cursor():
    app, _ = make_app()
    app.editor.set("hello")
    row = [r for r in app.render().split("\n") if PROMPT + "hello" in r]
    assert row, "the typed line must be inside the box"
    assert row[0].endswith(BOX_CHARS["vertical"])
    assert CURSOR in row[0]


def test_the_cursor_over_a_character_keeps_that_character_visible():
    """A solid block would hide the character under the caret. Reversed video shows both."""
    app, _ = make_app(mode=ColorMode.TRUECOLOR)
    app.editor.set("hello", cursor=1)
    row = [r for r in app.render().split("\n") if "hello" in strip_ansi(r)][0]
    assert "hello" in strip_ansi(row)
    assert CURSOR not in strip_ansi(row), "no block glyph is needed when there is a character"


def test_a_long_line_scrolls_inside_the_box_instead_of_widening_it():
    app, _ = make_app(columns=40)
    app.editor.set("z" * 200)
    rows = app.render().split("\n")
    assert all(visible_len(r) <= 40 for r in rows)
    assert any(r.endswith(BOX_CHARS["vertical"]) for r in rows)


def test_the_transcript_replaces_the_splash_once_there_is_one():
    app, _ = make_app()
    assert "v0.1.0" in app.render()
    app.transcript.add("user", "hello")
    frame = app.render()
    assert "hello" in frame
    assert "v0.1.0" not in frame


def test_the_transcript_is_anchored_to_the_bottom():
    """The newest line is always the last row, which is where a streaming reply is being written."""
    app, _ = make_app(lines=10)
    for i in range(50):
        app.transcript.add("model", f"line {i}")
    body = app.render().split("\n")
    assert "line 49" in "\n".join(body)
    assert "line 0" not in "\n".join(body)


def test_a_two_row_terminal_keeps_the_input_and_the_status_bar():
    """Same rule ``render_home`` applies: when there is not room for everything, keep the parts that
    let someone type and tell them what is running."""
    app, _ = make_app(columns=40, lines=2)
    rows = app.render().split("\n")
    assert len(rows) == 2
    assert screen_mod.NO_MODEL in rows[-1]


# =================================================================================================
# Key handling
# =================================================================================================

def press(app, *script):
    """Feed a script through the real parser and the real handler, without the loop."""
    reader = KeyReader(ScriptedSource(list(script)), windows_special=False)
    while True:
        key = reader.read_key()
        if key is None or key.name == "eof":
            return
        if not app.handle_key(key):
            return


def test_typing_and_editing_through_the_key_parser():
    app, _ = make_app()
    press(app, "hello", "\x1b[D", "\x1b[D", "X")     # left, left, insert
    assert app.editor.text == "helXlo"
    press(app, "\x7f")                                # backspace
    assert app.editor.text == "hello"
    press(app, "\x1b[H", "\x1b[3~")                   # home, delete
    assert app.editor.text == "ello"
    press(app, "\x1b[F", "!")                         # end, insert
    assert app.editor.text == "ello!"


def test_history_through_the_arrow_keys():
    app, _ = make_app()
    press(app, "one\r")
    press(app, "two\r")
    press(app, "\x1b[A")
    assert app.editor.text == "two"
    press(app, "\x1b[A")
    assert app.editor.text == "one"
    press(app, "\x1b[B", "\x1b[B")
    assert app.editor.text == ""


def test_readline_control_chords():
    app, _ = make_app()
    press(app, "hello world", "\x01")     # ctrl+a
    assert app.editor.cursor == 0
    press(app, "\x05")                    # ctrl+e
    assert app.editor.cursor == 11
    press(app, "\x17")                    # ctrl+w
    assert app.editor.text == "hello "
    press(app, "\x15")                    # ctrl+u
    assert app.editor.text == ""


def test_ctrl_c_clears_a_line_and_only_quits_when_there_is_nothing_to_clear():
    """The shell's rule, and what someone's hands will do without being told."""
    app, _ = make_app()
    app.editor.set("half typed")
    assert app.handle_key(_key("char", "c", ctrl=True)) is True
    assert app.editor.text == ""
    assert app.handle_key(_key("char", "c", ctrl=True)) is False


def test_ctrl_d_quits_only_on_an_empty_line():
    """The shell's other rule: ctrl+d is a forward Delete while there is text, and end-of-input only
    when there is not."""
    app, _ = make_app()
    app.editor.set("x", cursor=0)
    assert app.handle_key(_key("char", "d", ctrl=True)) is True
    assert app.editor.text == ""
    assert app.handle_key(_key("char", "d", ctrl=True)) is False


def _key(name, char="", **flags):
    from forgeloop.tui.input import Key

    return Key(name, char, **flags)


def test_escape_clears_the_line():
    app, _ = make_app()
    app.editor.set("oops")
    press(app, "\x1b", )
    assert app.editor.text == ""


def test_unhandled_keys_are_consumed_not_typed():
    """An unbound F5 must not leave its scan code in the prompt."""
    app, _ = make_app()
    assert app.handle_key(_key("unknown", "\x1b[15~")) is True
    assert app.handle_key(_key("pageup")) is True
    assert app.editor.text == ""


def test_tab_completes_a_unique_slash_command():
    app, _ = make_app()
    app.editor.set("/doc")
    press(app, "\t")
    assert app.editor.text == "/doctor "


def test_tab_completes_to_the_common_prefix_and_then_lists():
    app, _ = make_app()
    app.editor.set("/s")
    press(app, "\t")
    assert app.editor.text in ("/se", "/s")   # /serve, /setup, /sessions, /status -> "/s"
    app.editor.set("/se")
    press(app, "\t")
    press(app, "\t")
    assert "/serve" in pane(app) and "/setup" in pane(app)


def test_a_bracketed_paste_becomes_one_line_and_says_so():
    """The input is one line. Collapsing keeps every pasted character and sends one turn; the note
    exists because text that silently loses its line breaks looks like a bug."""
    app, _ = make_app()
    press(app, "\x1b[200~one\ntwo\nthree\x1b[201~")
    assert app.editor.text == "one two three"
    assert "pasted 3 lines" in pane(app)


def test_a_single_line_paste_is_silent():
    app, _ = make_app()
    press(app, "\x1b[200~just this\x1b[201~")
    assert app.editor.text == "just this"
    assert pane(app) == ""


# =================================================================================================
# Dispatch
# =================================================================================================

def test_every_registry_command_has_a_handler():
    """``commands.py`` says the app asserts this. It does, at construction, so a command added to the
    registry without a handler fails on the commit that adds it rather than when someone types it."""
    app, _ = make_app()
    assert set(handlers()) <= set(app._dispatch)


def test_a_command_with_no_handler_is_a_construction_failure():
    extra = COMMANDS + (Command("/nope", "not wired", "ctrl+x z", "no_such_handler"),)
    with pytest.raises(RuntimeError, match="no_such_handler"):
        App(commands=extra, stream=io.StringIO(), size_provider=lambda: Size(80, 24))


def test_slash_help_lists_every_command():
    app, _ = make_app()
    press(app, "/help\r")
    text = pane(app)
    for command in COMMANDS:
        assert command.slash in text and command.description in text


def test_an_unknown_slash_command_says_so_and_points_at_help():
    app, _ = make_app()
    press(app, "/nonsense\r")
    assert "no such command: /nonsense" in pane(app)
    assert "/help" in pane(app)


def test_deferred_commands_name_the_shell_command_that_does_the_job():
    """Honest deferral: the TUI does not print a plausible-looking model table it invented, and it
    does not silently do nothing."""
    app, _ = make_app()
    press(app, "/models\r")
    assert "forgeloop fleet recommend" in pane(app)
    press(app, "/doctor\r")
    assert "forgeloop doctor" in pane(app)


def test_status_without_an_endpoint_says_there_is_none():
    app, _ = make_app()
    press(app, "/status\r")
    assert "no endpoint is configured" in pane(app)


def test_status_with_an_endpoint_reports_it():
    app, _ = make_app(model="qwen3-8b", endpoint="http://127.0.0.1:8080/v1",
                      chat_client=FakeChat())
    press(app, "/status\r")
    assert "qwen3-8b" in pane(app) and "127.0.0.1:8080" in pane(app)


def test_compact_drops_the_context_and_refuses_to_pretend_it_summarised():
    app, _ = make_app(chat_client=FakeChat("hi"))
    press(app, "question\r")
    assert app.messages
    press(app, "/compact\r")
    assert app.messages == []
    assert "nothing was summarised" in pane(app)


def test_quit_stops_the_loop():
    app, _ = make_app()
    assert app.handle_key(_key("char", "q")) is True
    app.editor.clear()
    press(app, "/quit\r")
    assert app.running is False


def test_a_handler_that_raises_becomes_a_visible_error_not_a_crash():
    """A traceback over the user's screen, with the terminal still in raw mode, is the worst
    possible outcome of a bad command."""
    app, _ = make_app()

    def explode(_argument):
        raise ValueError("handler broke")

    app._dispatch["show_help"] = explode
    press(app, "/help\r")
    assert "/help failed: handler broke" in pane(app)
    assert app.running is True


def test_the_chord_runs_the_command_the_home_screen_advertises():
    """Every chord printed on the home screen must work; a screen advertising a shortcut that does
    nothing is worse than no shortcut."""
    app, _ = make_app()
    press(app, CHORD_LEADER, "h")
    assert "/help" in pane(app)


def test_an_unbound_chord_says_so():
    app, _ = make_app()
    press(app, CHORD_LEADER, "z")
    assert "no command is bound to ctrl+x z" in pane(app)


def test_a_lone_chord_leader_does_not_type_anything():
    from forgeloop.tui.input import TIMEOUT

    app, _ = make_app()
    press(app, CHORD_LEADER, TIMEOUT, "a")
    # ctrl+x resolved to a control chord (which does nothing here) and the 'a' was typed normally.
    assert app.editor.text == "a"


# =================================================================================================
# The loop
# =================================================================================================

def test_a_scripted_session_runs_a_command_types_text_and_quits():
    """The end-to-end shape the batch is for: type a command, run it, type text, quit."""
    app, buffer = make_app("/help\r", "hello there\r", CHORD_LEADER, "q")
    assert app.run() == 0
    text = pane(app)
    assert "/help" in text                      # the command ran
    assert "hello there" in text                # the chat turn was recorded
    assert NO_MODEL_MESSAGE in text             # ... and answered honestly
    assert app.running is False
    assert len(frames(buffer)) >= 4, "one frame per keystroke at least"


def test_the_loop_ends_on_end_of_input():
    """A closed pipe ends the loop rather than spinning on it."""
    app, _ = make_app("abc")
    assert app.run() == 0


def test_the_loop_redraws_when_the_terminal_is_resized():
    """The poll, which is the whole mechanism on Windows (no ``SIGWINCH`` exists there) and the
    backstop everywhere else."""
    from forgeloop.tui.input import TIMEOUT

    # The first two probes see the old size (the loop takes one before the first frame and one
    # inside it); every probe after that sees the new one, which is what a drag looks like.
    sizes = [Size(80, 24), Size(80, 24), Size(60, 20)]
    probes = {"n": 0}

    def provider():
        index = min(probes["n"], len(sizes) - 1)
        probes["n"] += 1
        return sizes[index]

    app, buffer = make_app(TIMEOUT, TIMEOUT, size_provider=provider)
    app.run()
    drawn = frames(buffer)
    assert len(drawn) == 2, "one frame at the old size, one more once the size changed"
    # rstrip only: a frame legitimately BEGINS with blank rows (the surplus above the wordmark), and
    # stripping those would be measuring a different frame.
    first = drawn[0].rstrip("\n").split("\n")
    second = drawn[1].split("\n")[:20]
    assert len(first) == 24 and max(len(r) for r in first) == 80
    assert max(len(r) for r in second) == 60, "the frame followed the terminal"


def test_run_without_a_reader_is_a_wiring_error_not_a_hang():
    app, _ = make_app()
    with pytest.raises(RuntimeError, match="KeyReader"):
        app.run()


# =================================================================================================
# Terminal lifetime
# =================================================================================================

def test_guard_enters_and_leaves_exactly_once():
    buffer = io.StringIO()
    guard = TerminalGuard(buffer)
    with guard:
        pass
    out = buffer.getvalue()
    assert out.count(ALT_SCREEN_ENTER) == 1
    assert out.count(ALT_SCREEN_EXIT) == 1
    assert out.count(HIDE_CURSOR) == 1
    assert out.count(SHOW_CURSOR) == 1


def test_guard_leaves_exactly_once_even_when_the_body_raises():
    """A double enter pushes an alternate screen the exit does not pop; a double exit pops the one
    the SHELL was using. Both are recoverable only by the user."""
    buffer = io.StringIO()
    guard = TerminalGuard(buffer)
    with pytest.raises(ValueError, match="boom"):
        with guard:
            raise ValueError("boom")
    out = buffer.getvalue()
    assert out.count(ALT_SCREEN_ENTER) == 1
    assert out.count(ALT_SCREEN_EXIT) == 1
    guard.__exit__(None, None, None)          # a second exit must write nothing
    assert buffer.getvalue() == out


def test_guard_is_idempotent_on_re_entry():
    buffer = io.StringIO()
    guard = TerminalGuard(buffer)
    with guard:
        guard.__enter__()
    assert buffer.getvalue().count(ALT_SCREEN_ENTER) == 1
    assert buffer.getvalue().count(ALT_SCREEN_EXIT) == 1


def test_guard_restores_the_cursor_before_leaving_the_buffer():
    """The cursor is shown before the buffer switch so the terminal that receives it is the same one
    whose cursor we hid."""
    buffer = io.StringIO()
    with TerminalGuard(buffer):
        pass
    out = buffer.getvalue()
    assert out.index(SHOW_CURSOR) < out.index(ALT_SCREEN_EXIT)


def test_guard_exit_never_raises_on_a_closed_stream():
    class Broken(io.StringIO):
        def write(self, text):
            raise OSError("stdout is gone")

    with TerminalGuard(Broken()):
        pass  # must not raise on the way in or out


def test_the_terminal_is_restored_when_the_loop_body_raises():
    """The property that decides whether a bug costs the user their terminal. The exception still
    propagates — swallowing it would hide the bug — but the screen is put back first."""
    app, buffer = make_app("a")

    def explode():
        raise RuntimeError("renderer broke")

    app.size_provider = explode
    with pytest.raises(RuntimeError, match="renderer broke"):
        app.run()
    out = buffer.getvalue()
    assert out.count(ALT_SCREEN_ENTER) == 1
    assert out.count(ALT_SCREEN_EXIT) == 1
    assert out.count(SHOW_CURSOR) == 1


def test_a_keyboard_interrupt_restores_the_terminal_and_returns_130():
    class Interrupting:
        def read_key(self, timeout=None):
            raise KeyboardInterrupt

    app, buffer = make_app()
    app.reader = Interrupting()
    assert app.run() == 130
    out = buffer.getvalue()
    assert out.count(ALT_SCREEN_EXIT) == 1 and out.count(SHOW_CURSOR) == 1


def test_no_alt_screen_still_controls_the_cursor():
    """``--no-alt-screen`` means "leave my scrollback alone", not "stop clearing the screen": that
    mode still runs in raw mode and still needs CR-LF, or the frame walks diagonally off the edge."""
    app, buffer = make_app("a", alt_screen=False)
    app.run()
    out = buffer.getvalue()
    assert ALT_SCREEN_ENTER not in out
    assert HIDE_CURSOR in out and CLEAR_SCREEN in out and "\r\n" in out


def test_frames_are_written_in_one_call():
    """One ``write`` per frame is what makes a frame atomic: there is no state in which half the old
    screen and half the new one are visible."""
    writes: list = []

    class Counting(io.StringIO):
        def write(self, text):
            writes.append(text)
            return len(text)

    app, _ = make_app(stream=Counting())
    app.write_frame()
    assert len(writes) == 1
    assert writes[0].startswith(CLEAR_SCREEN)


# =================================================================================================
# Chat
# =================================================================================================

def test_chat_with_no_model_says_so_and_never_pretends_to_answer():
    app, _ = make_app()
    press(app, "what is a forge loop?\r")
    text = pane(app)
    assert "what is a forge loop?" in text
    assert NO_MODEL_MESSAGE in text
    assert "/serve" in text
    assert app.messages == [], "nothing was sent, so nothing is remembered as sent"


def test_chat_streams_into_the_pane_incrementally():
    """The difference between streaming and "waiting, then printing": an intermediate frame holds a
    PREFIX of the reply."""
    app, buffer = make_app(chat_client=FakeChat("Hel", "lo, ", "world"),
                           clock=FakeClock(), redraw_interval=0.0)
    press(app, "hi\r")
    drawn = frames(buffer)
    assert any("Hel" in f and "world" not in f for f in drawn), "no partial frame was drawn"
    assert "Hello, world" in drawn[-1]
    assert "Hello, world" in pane(app)


def test_chat_redraw_is_throttled_by_the_documented_interval():
    """At the default interval a fast stream must not redraw per chunk; the final redraw still
    happens so the last token never waits for a tick."""
    clock = FakeClock(step=0.0)                     # time never advances
    app, buffer = make_app(chat_client=FakeChat(*"abcdefghij"), clock=clock)
    before = app.frames_written
    press(app, "hi\r")
    # one frame for the question, one at the end. Not ten.
    assert app.frames_written - before <= 3
    assert "abcdefghij" in pane(app)


def test_chat_remembers_the_exchange_and_replays_a_bounded_context():
    chat = FakeChat("ok")
    app, _ = make_app(chat_client=chat, clock=FakeClock(), redraw_interval=0.0)
    press(app, "first\r")
    press(app, "second\r")
    assert [m["content"] for m in app.messages] == ["first", "ok", "second", "ok"]
    sent = chat.calls[-1]
    assert sent[0]["role"] == "system"
    assert sent[-1] == {"role": "user", "content": "second"}


def test_a_failing_endpoint_is_reported_not_swallowed():
    """A chat pane that silently shows nothing after a question is a pane the user will retype
    into, twice, before concluding the program is broken."""
    app, _ = make_app(chat_client=FakeChat("part", error=OSError("connection refused")),
                      clock=FakeClock(), redraw_interval=0.0)
    press(app, "hi\r")
    text = pane(app)
    assert "the model endpoint failed" in text and "connection refused" in text
    assert "part" in text, "what did arrive before the failure is kept"


def test_an_endpoint_that_answers_with_nothing_says_so():
    app, _ = make_app(chat_client=FakeChat(), clock=FakeClock(), redraw_interval=0.0)
    press(app, "hi\r")
    assert "returned no text" in pane(app)
    assert app.messages == [{"role": "user", "content": "hi"}]


def test_blank_input_does_nothing():
    app, _ = make_app(chat_client=FakeChat("x"))
    press(app, "   \r")
    assert app.transcript.lines == [] and app.messages == []


# =================================================================================================
# The streaming client
# =================================================================================================

class FakeResponse:
    def __init__(self, lines) -> None:
        self.lines = list(lines)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __iter__(self):
        return iter(self.lines)


def sse(*events):
    return [f"data: {e}\n".encode("utf-8") for e in events]


def test_streaming_client_parses_server_sent_events():
    captured: list = []

    def opener(request, timeout):
        captured.append((request, timeout))
        return FakeResponse(sse(
            '{"choices":[{"delta":{"content":"Hel"}}]}',
            '{"choices":[{"delta":{"content":"lo"}}]}',
            "[DONE]",
        ))

    client = StreamingChatClient(model="local", base_url="http://x/v1", api_key="k")
    assert list(client.stream([{"role": "user", "content": "hi"}], opener=opener)) == ["Hel", "lo"]
    request, timeout = captured[0]
    assert request.full_url == "http://x/v1/chat/completions"
    assert request.headers["Authorization"] == "Bearer k"
    import json as _json
    assert _json.loads(request.data)["stream"] is True


def test_streaming_client_skips_a_malformed_event_rather_than_losing_the_answer():
    def opener(request, timeout):
        return FakeResponse(sse(
            '{"choices":[{"delta":{"content":"a"}}]}',
            "{not json",
            '{"choices":[{"delta":{"content":"b"}}]}',
        ))

    client = StreamingChatClient(model="local", base_url="http://x/v1")
    assert list(client.stream([], opener=opener)) == ["a", "b"]


def test_streaming_client_tolerates_the_three_shapes_in_the_wild():
    def opener(request, timeout):
        return FakeResponse(sse(
            '{"choices":[{"delta":{"content":"one"}}]}',
            '{"choices":[{"text":"two"}]}',
            '{"choices":[{"message":{"content":"three"}}]}',
            '{"choices":[{"finish_reason":"stop"}]}',
        ))

    client = StreamingChatClient(model="local", base_url="http://x/v1")
    assert list(client.stream([], opener=opener)) == ["one", "two", "three"]


def test_streaming_client_ignores_the_role_only_and_finish_only_frames():
    """llama.cpp's server opens with ``delta: {"role": "assistant"}`` and closes with a frame
    carrying only a ``finish_reason``. Both are normal, both carry no text, and neither must look
    like a failure or produce an empty fragment the pane would redraw for."""
    def opener(request, timeout):
        return FakeResponse(sse(
            '{"choices":[{"delta":{"role":"assistant"},"index":0}]}',
            '{"choices":[{"delta":{"content":"hi"},"index":0}]}',
            '{"choices":[{"delta":{},"finish_reason":"stop","index":0}]}',
            "[DONE]",
        ))

    client = StreamingChatClient(model="local", base_url="http://x/v1")
    assert list(client.stream([], opener=opener)) == ["hi"]


def test_streaming_client_stops_at_done_and_ignores_anything_after_it():
    def opener(request, timeout):
        return FakeResponse(sse(
            '{"choices":[{"delta":{"content":"a"}}]}',
            "[DONE]",
            '{"choices":[{"delta":{"content":"never"}}]}',
        ))

    client = StreamingChatClient(model="local", base_url="http://x/v1")
    assert list(client.stream([], opener=opener)) == ["a"]


def test_streaming_client_sends_no_authorization_header_without_a_key(monkeypatch):
    """A local llama-server launched without a key must not be sent a bearer token, and an empty
    one must not become ``Bearer ``."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    captured: list = []

    def opener(request, timeout):
        captured.append(request)
        return FakeResponse(sse("[DONE]"))

    client = StreamingChatClient(model="local", base_url="http://x/v1")
    list(client.stream([], opener=opener))
    assert "Authorization" not in captured[0].headers


def test_streaming_client_falls_back_when_the_server_ignores_stream_true():
    """Some OpenAI-compatible servers answer with an ordinary JSON body. Yielding it whole beats an
    empty pane and a mystery — and because the fallback only runs when the SSE path produced
    nothing, it can never double-emit a stream that did work."""
    body = '{"choices":[{"message":{"content":"a whole answer"}}]}'

    def opener(request, timeout):
        return FakeResponse([body.encode("utf-8")])

    client = StreamingChatClient(model="local", base_url="http://x/v1")
    assert list(client.stream([], opener=opener)) == ["a whole answer"]


def test_streaming_client_inherits_the_v1_url_rule():
    """``session.openai_base_url`` ends in ``/v1`` and the provider appends ``/chat/completions``.
    That rule has one owner, and this class inherits it rather than restating it."""
    client = StreamingChatClient(model="m", base_url="http://127.0.0.1:8080/v1/")
    assert client._url == "http://127.0.0.1:8080/v1/chat/completions"


def test_build_chat_client_returns_none_without_an_endpoint():
    """``None`` rather than a client that fails on first use: the absence of an endpoint is a state
    the UI reports before someone types a question, not an error it discovers afterwards."""
    assert build_chat_client("", "m") is None
    assert build_chat_client(None, None) is None
    assert build_chat_client("   ", "m") is None
    assert build_chat_client("http://x/v1", None).model == "local"


def test_from_session_uses_the_openai_base_url():
    class StubSession:
        openai_base_url = "http://127.0.0.1:9999/v1"
        base_url = "http://127.0.0.1:9999"
        model_name = "qwen3-8b"

        def key_ids(self):
            return ["k1", "k2"]

    app = App.from_session(StubSession(), stream=io.StringIO(),
                           size_provider=lambda: Size(80, 24))
    assert app.endpoint == "http://127.0.0.1:9999/v1"
    assert app.model == "qwen3-8b" and app.key_count == 2
    assert app.chat_client is not None
    assert app.chat_client.base_url == "http://127.0.0.1:9999/v1"


# =================================================================================================
# The entry point
# =================================================================================================

def test_once_on_a_non_tty_prints_one_frame_and_exits_zero(monkeypatch):
    """What makes a screenshot test possible in CI: with an explicit size the frame is a pure
    function of the arguments, so it can be diffed against a golden file on a machine with no
    terminal at all."""
    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    code = main(["--once", "--columns", "80", "--lines", "24", "--plain"])
    assert code == 0
    text = out.getvalue()
    rows = text.rstrip("\n").split("\n")
    assert len(rows) == 24
    assert all(len(r) <= 80 for r in rows)
    assert "/help" in text and "v0." in text
    assert "\x1b" not in text, "--plain emits no escape bytes at all"
    assert ALT_SCREEN_ENTER not in text


def test_a_non_tty_stdout_prints_a_frame_instead_of_blocking(monkeypatch):
    """The classic way a full-screen CLI hangs a build: escape sequences nobody can see, then a
    blocking read on a stdin that will never produce a keystroke."""
    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    assert main([]) == 0
    assert out.getvalue().count("\n") >= 20


def test_once_is_deterministic(monkeypatch):
    def render_once():
        out = io.StringIO()
        monkeypatch.setattr(sys, "stdout", out)
        main(["--once", "--columns", "72", "--lines", "20", "--plain"])
        return out.getvalue()

    assert render_once() == render_once()


def test_plain_and_coloured_once_frames_have_the_same_columns(monkeypatch):
    def render(args):
        out = io.StringIO()
        monkeypatch.setattr(sys, "stdout", out)
        main(args + ["--once", "--columns", "80", "--lines", "24", "--ascii"])
        return out.getvalue()

    assert strip_ansi(render([])) == render(["--no-color"])


def test_env_vars_point_the_window_at_an_endpoint(monkeypatch):
    from forgeloop.tui.app import ENV_BASE_URL, ENV_MODEL

    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setenv(ENV_BASE_URL, "http://127.0.0.1:8080/v1")
    monkeypatch.setenv(ENV_MODEL, "qwen3-8b")
    assert main(["--once", "--columns", "80", "--lines", "24", "--plain"]) == 0
    assert "qwen3-8b" in out.getvalue(), "the status bar names what is serving"


def test_main_is_reachable_from_the_package_root():
    """The wiring seam a later pass uses: ``forgeloop.tui.main(argv) -> int``, resolved lazily so
    importing the theme still costs nothing."""
    import forgeloop.tui as pkg

    assert pkg.main is main


# =================================================================================================
# The Windows NUL trap: `main` must not decide it is interactive because isatty() said so
# =================================================================================================

def test_main_treats_a_windows_nul_stream_as_non_interactive(monkeypatch):
    """The hang regression, at the level that shipped it.

    ``forgeloop.exe > NUL < NUL`` is what a scheduled task, a service wrapper or `start /b` writes.
    On Windows both handles then answer ``isatty()`` True — NUL is a character device — so `main`
    used to take the interactive path, enter the alternate screen and block forever on a keystroke
    that could not arrive. `main` must now render one frame and return 0, exactly as it does for a
    pipe, and it must never construct a reader.
    """
    class NulStream(io.StringIO):
        """isatty() lies the way NUL lies on Windows."""

        def isatty(self) -> bool:
            return True

    out = NulStream()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stdin", NulStream())
    # NUL is a tty by isatty() but has no console mode behind it.
    monkeypatch.setattr("forgeloop.tui.app.is_interactive_stream", lambda stream: False)

    opened = []
    monkeypatch.setattr(
        "forgeloop.tui.input.open_source",
        lambda stream: opened.append(stream) or (_ for _ in ()).throw(AssertionError("hang")),
    )

    assert main(["--columns", "80", "--lines", "24"]) == 0
    assert not opened, "a non-interactive stream must never be opened for reading"

    frame = strip_ansi(out.getvalue())
    assert frame, "the non-interactive path still prints one frame"
    assert "\x1b[?1049h" not in out.getvalue(), "no alternate screen on a stream nobody can see"
    assert "/help" in frame, "and it is the real home screen, not an empty buffer"


def test_isatty_delegates_to_the_console_aware_probe(monkeypatch):
    """`_isatty` must not call ``stream.isatty()`` itself. That is the bug: on Windows the answer is
    True for NUL, and the whole point of the probe is that this decision needs a second question."""
    from forgeloop.tui import app as app_mod

    seen = []
    monkeypatch.setattr(
        app_mod, "is_interactive_stream", lambda stream: seen.append(stream) or True
    )

    class Liar:
        def isatty(self) -> bool:  # pragma: no cover - must never be consulted directly
            raise AssertionError("_isatty must go through is_interactive_stream")

    liar = Liar()
    assert app_mod._isatty(liar) is True
    assert seen == [liar]
    assert app_mod._isatty(None) is False, "None is settled without probing anything"


# =================================================================================================
# --api-key on a command line
#
# `forgeloop fleet serve --api-key` takes a key ID and REFUSES a key, with a paragraph about a
# command line being public. The TUI's flag of the same name, against the same credential from the
# same keystore, takes the key itself — because a client has to have it. Two flags with one name and
# opposite meanings is a trap; the point of these tests is that it is not a silent one.
# =================================================================================================
def test_a_key_shaped_api_key_argument_is_warned_about_on_stderr(capsys):
    from forgeloop.tui import app as app_mod

    app_mod._warn_key_on_command_line("fl-" + "A" * 43)
    captured = capsys.readouterr()
    assert captured.err.strip() == app_mod.KEY_ON_COMMAND_LINE_WARNING
    assert captured.out == "", "a warning must not contaminate the rendered frame on stdout"
    assert app_mod.ENV_API_KEY in app_mod.KEY_ON_COMMAND_LINE_WARNING, \
        "a warning without the supported alternative is just anxiety"
    assert "revoke" in app_mod.KEY_ON_COMMAND_LINE_WARNING, \
        "the leak has already happened; the only remedy is to withdraw the key"


def test_the_warning_never_repeats_the_key_it_is_warning_about(capsys):
    """The obvious way to write this warning is to name the offending value. That would put the
    credential into a second place — a terminal, a scrollback, whatever ships that scrollback on."""
    from forgeloop.tui import app as app_mod

    secret = "fl-" + "S" * 43
    app_mod._warn_key_on_command_line(secret)
    assert secret not in capsys.readouterr().err


def test_a_value_that_is_not_key_shaped_is_not_warned_about(capsys):
    """The OpenAI SDK refuses an empty api_key, so people pass placeholders to a `--no-auth`
    gateway. Warning about `x` would teach the reader to ignore the warning that matters.

    The predicate is the keystore's own `looks_like_api_key` — the same one the CLI's refusal uses —
    so the two cannot drift into disagreeing about what a key looks like."""
    from forgeloop.tui import app as app_mod

    for harmless in ("x", "not-needed", "sk-someone-elses-token", ""):
        app_mod._warn_key_on_command_line(harmless)
    assert capsys.readouterr().err == ""


def test_the_flags_help_says_the_env_var_is_preferred_and_that_this_one_differs_from_serves():
    from forgeloop.tui import app as app_mod

    action = next(a for a in app_mod.build_parser()._actions if "--api-key" in a.option_strings)
    assert app_mod.ENV_API_KEY in action.help
    assert "key id" in action.help, \
        "the reader has to be told this flag means the opposite of `fleet serve --api-key`"


def test_main_warns_before_it_renders(capsys):
    """Wired, not merely defined — the failure this whole review exists to catch."""
    from forgeloop.tui import app as app_mod

    assert app_mod.main(["--once", "--plain", "--columns", "60", "--lines", "8",
                         "--api-key", "fl-" + "M" * 43]) == 0
    captured = capsys.readouterr()
    assert app_mod.KEY_ON_COMMAND_LINE_WARNING in captured.err
    assert "fl-" + "M" * 43 not in captured.out + captured.err


def test_main_does_not_warn_when_the_key_came_from_the_environment(monkeypatch, capsys):
    """The env var is the route being recommended, so taking it must be quiet."""
    from forgeloop.tui import app as app_mod

    monkeypatch.setenv(app_mod.ENV_API_KEY, "fl-" + "E" * 43)
    assert app_mod.main(["--once", "--plain", "--columns", "60", "--lines", "8"]) == 0
    assert app_mod.KEY_ON_COMMAND_LINE_WARNING not in capsys.readouterr().err
