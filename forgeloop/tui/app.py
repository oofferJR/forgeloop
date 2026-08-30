"""The interactive loop — the thing that turns the home screen into a program you can use.

Everything below this module is pure: :mod:`forgeloop.tui.theme` measures strings,
:mod:`forgeloop.tui.logo` builds a wordmark, :mod:`forgeloop.tui.screen` renders a frame from a
state and a size, :mod:`forgeloop.tui.input` parses characters into keys. None of them own a
terminal, a clock, or a socket. This module owns all three, and it is deliberately the only one that
does — so the layers that can be tested as arithmetic stay testable as arithmetic, and the layer
that talks to the world is small enough to read in one sitting.

**What it is made of.**

:class:`LineEditor`
    The input line, as a value: text, a cursor, a history ring, and a viewport that scrolls
    horizontally when the line outgrows the box. No I/O, no rendering, no key names — it is driven
    by method calls (``insert``, ``backspace``, ``left``), so the whole of "what happens when I type
    é and then press Home" is tested without a key parser or a screen.

:class:`Transcript`
    The scrollback: a list of role-tagged lines plus one *open* line that a streaming reply appends
    to. Wrapping happens at render time against the current width, so a resize reflows rather than
    re-wrapping text that was already broken at the old width.

:class:`StreamingChatClient`
    A subclass of the repo's existing :class:`~forgeloop.providers.openai_compatible.\
OpenAICompatibleProvider` that adds one method: ``stream``. It is a subclass rather than a new
    client because the URL shape (``{base_url}/chat/completions``), the ``/v1`` convention that
    :attr:`forgeloop.fleet.session.Session.openai_base_url` promises, and the bearer-token header
    are rules that must have exactly one owner. Inheriting them means the streaming path cannot
    drift from the blocking one; ``complete()`` is still there, unchanged, for anything that wants a
    whole answer.

:class:`TerminalGuard`
    Enters the alternate screen and hides the cursor on the way in, and restores both on the way
    out — once each, in a ``finally``, whether the body returned, raised, or was interrupted.

:class:`App`
    The loop. Reads a key, changes some state, renders one string, writes it in one call.

**Redraw discipline, stated honestly.** Every frame is a FULL redraw: the entire screen is built as
one string and written with a single ``write()`` followed by a single ``flush()``. There is no
damage model, no dirty-rectangle tracking and no cell diffing, and this docstring is the place that
says so rather than a comment implying otherwise. At this size that is the right trade: an 80x24
frame is under 2 KB before colour and about 6 KB with it, a redraw happens per keystroke and per
streamed chunk, and the arithmetic that a damage model would save is arithmetic that would also be
the source of every "half the screen is from the last frame" bug. The one thing the single write
does buy, and buys unconditionally, is atomicity: a frame cannot be interleaved with anything else
that writes to the terminal, so there is no state in which half of the old screen and half of the
new one are visible.

**Resize, and the platform asymmetry.** POSIX has ``SIGWINCH``; the terminal tells us. Windows has
no such signal — the console reports a size change to nobody — so the size is POLLED, once per
:data:`RESIZE_POLL_SECONDS`, by giving the key read that deadline and checking
:func:`shutil.get_terminal_size` when it expires. The poll runs on both platforms (it costs one
syscall a quarter second, and it is also the backstop for a ``SIGWINCH`` that arrives while we are
blocked inside a ``read``); the signal, where it exists, just makes the redraw immediate instead of
up to a quarter second late.

**What this loop does not do.** It is single-threaded, and while a reply is streaming it is not
reading keys. That is a real limit with a real consequence — a long generation cannot be interrupted
from the keyboard, only by the endpoint finishing or the timeout expiring — and it is stated here
rather than discovered. The fix is a reader thread and a cancellation token, which is a different
design with its own failure modes (a half-written frame from two writers, a torn transcript), and it
belongs in a pass that can test it properly rather than bolted onto this one.

**Wiring.** :func:`main` is the entry point, and it is the whole public surface an integrator needs:
``forgeloop.tui.main(argv) -> int``. Nothing in this package touches ``forgeloop/cli.py``,
``forgeloop/ui.py`` or ``forgeloop/fleet/*``; the CLI subcommand that calls :func:`main` is a later
pass by someone else, and :classmethod:`App.from_session` is the seam for handing this loop a live
:class:`forgeloop.fleet.session.Session` when that pass happens.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from forgeloop import __version__ as _FORGELOOP_VERSION
from forgeloop.providers.openai_compatible import OpenAICompatibleProvider
from forgeloop.tui import input as input_mod
from forgeloop.tui import logo
from forgeloop.tui.commands import COMMANDS, Command, by_key, by_slash, handlers
from forgeloop.tui.input import Key, KeyReader
from forgeloop.tui.screen import (
    ASCII_BOX_CHARS,
    ASCII_CURSOR,
    BOX_CHARS,
    BOX_MARGIN,
    CURSOR,
    Degradation,
    HomeState,
    PROMPT,
    Size,
    plan_degradation,
    render_home,
)
from forgeloop.tui.theme import (
    TOKYONIGHT,
    ColorMode,
    Theme,
    is_interactive_stream,
    pad_to,
    style,
    truncate_visible,
    visible_len,
)

__all__ = [
    "LineEditor",
    "Line",
    "Transcript",
    "StreamingChatClient",
    "TerminalGuard",
    "App",
    "main",
    "build_parser",
    "RESIZE_POLL_SECONDS",
    "STREAM_REDRAW_INTERVAL",
    "HISTORY_LIMIT",
    "MAX_TRANSCRIPT_LINES",
    "ALT_SCREEN_ENTER",
    "ALT_SCREEN_EXIT",
    "HIDE_CURSOR",
    "SHOW_CURSOR",
    "CLEAR_SCREEN",
    "NO_MODEL_MESSAGE",
    "ENV_BASE_URL",
    "ENV_MODEL",
    "ENV_API_KEY",
    "KEY_ON_COMMAND_LINE_WARNING",
]


# =================================================================================================
# Constants — priors, named and justified
# =================================================================================================

#: Seconds between terminal-size polls. See the module docstring for why polling exists at all.
#:
#: A **documented prior**. The upper bound is perceptual: a redraw that lands within about a quarter
#: second of the drag reads as "the window resized", and beyond roughly half a second it reads as
#: "the program is lagging". The lower bound is cost, and it is barely a bound — one
#: :func:`shutil.get_terminal_size` is a single ``ioctl``/``GetConsoleScreenBufferInfo`` — but a
#: poll an order of magnitude faster would wake the process forty times a second to learn nothing.
#: 0.25 s sits at the slow end of "feels immediate", which is where a backstop belongs.
RESIZE_POLL_SECONDS = 0.25

#: Minimum seconds between redraws while a reply streams.
#:
#: Also a prior. A local model emits tens of tokens a second and a chunk can be a single character,
#: so redrawing per chunk would rewrite the screen far more often than a display can show it. 0.05 s
#: caps the redraw rate at 20 frames a second — above the ~15 fps at which text stops looking
#: stepped, below the 60 fps that would only burn bytes on a slow link. Every stream also forces one
#: final redraw when it ends, so the last token is never left waiting for a tick.
STREAM_REDRAW_INTERVAL = 0.05

#: How many submitted lines the Up-arrow history keeps. Bounded because the editor holds them in
#: memory for the life of the process and an unbounded ring is an unbounded leak in a program people
#: leave open all day. 200 is a prior: far more than the handful anybody scrolls back through, small
#: enough to be free.
HISTORY_LIMIT = 200

#: How many transcript lines are kept. Same reasoning as :data:`HISTORY_LIMIT`, one order of
#: magnitude up because a single streamed reply can be a hundred lines. Older lines are dropped from
#: the FRONT, so the scrollback is always the most recent conversation rather than the first one.
MAX_TRANSCRIPT_LINES = 2000

#: Enter the alternate screen buffer. The terminal saves what was on screen; on exit it is put back
#: exactly, so a TUI does not leave a screenful of its own frames in the user's scrollback.
ALT_SCREEN_ENTER = "\x1b[?1049h"

#: Leave the alternate screen buffer, restoring what was there before.
ALT_SCREEN_EXIT = "\x1b[?1049l"

#: Hide the terminal's own cursor. The TUI draws its own block cursor in the input box, and two
#: cursors on screen — one of them in the wrong place — is worse than none.
HIDE_CURSOR = "\x1b[?25l"

#: Show the terminal's cursor again. Leaving this out is the single most user-hostile way for a TUI
#: to exit: the shell comes back with no visible cursor and the user has to type ``reset`` blind.
SHOW_CURSOR = "\x1b[?25h"

#: Cursor to the top-left, then erase everything from there down. Prefixed to every frame so a frame
#: shorter than the last cannot leave the last one's tail visible underneath it.
CLEAR_SCREEN = "\x1b[H\x1b[J"

#: What the TUI says when someone types a chat turn and nothing is serving. It names the command
#: that fixes it. It never answers the question — a chat UI that produces text when no model is
#: attached is a chat UI that will eventually produce a confident answer from nowhere.
NO_MODEL_MESSAGE = (
    "no model is running, so there is nothing to answer you. "
    "start one with /serve, or run `forgeloop fleet serve <model>` in a shell, "
    "then point this window at it with --base-url."
)

#: Environment overrides for the chat target. ``FORGELOOP_*`` only, per the project's naming rule,
#: and ``_TUI_`` in the middle because these belong to this window rather than to the fleet: a later
#: pass that hands :class:`App` a live session must be free to define ``FORGELOOP_BASE_URL`` to mean
#: something broader without silently changing what this window connects to.
ENV_BASE_URL = "FORGELOOP_TUI_BASE_URL"
ENV_MODEL = "FORGELOOP_TUI_MODEL"
ENV_API_KEY = "FORGELOOP_TUI_API_KEY"

#: Fallback terminal size when the sink cannot report one — a pipe, a captured buffer, a CI job with
#: no controlling terminal. 80x24 is the VT100's, and it is the size every terminal emulator still
#: opens at unless told otherwise, which makes it the one guess nobody has to think about.
DEFAULT_SIZE = (80, 24)

#: The system prompt sent with every chat turn. Short on purpose: a local 7B has a small context and
#: a long preamble spends it on instructions instead of on the conversation.
CHAT_SYSTEM_PROMPT = (
    "You are the assistant inside ForgeLoop's terminal UI. Answer in plain text, "
    "concisely, and say when you do not know."
)

#: How many past turns are replayed as context. Bounded because the endpoint is a local model with a
#: context window measured in thousands of tokens, and an unbounded history silently turns into a
#: request the server truncates from the front — which drops the SYSTEM prompt first. 20 messages is
#: a prior: ten exchanges, comfortably inside a 4k window at ordinary lengths.
CONTEXT_MESSAGES = 20


# =================================================================================================
# The line editor
# =================================================================================================

def _column_slice(text: str, start: int, width: int) -> str:
    """The substring of ``text`` occupying columns ``[start, start+width)``.

    Slices by COLUMNS, not by characters, using :func:`~forgeloop.tui.theme.visible_len` — which is
    the only way to cut a line containing CJK or combining marks without shifting everything to its
    right.

    A double-width character straddling EITHER cut is dropped rather than half-printed, and the two
    cases are dropped for the same reason: half of a wide glyph is not a glyph, and a terminal
    handed one renders the leftover column as garbage and shifts every column after it. At the left
    edge that means the slice starts at the first glyph boundary at or after ``start``, so a
    viewport whose offset lands inside a wide character begins one column late rather than one
    column wrong.
    """
    if width <= 0:
        return ""
    out: List[str] = []
    column = 0
    used = 0
    for ch in text:
        w = visible_len(ch)
        if column < start:
            column += w
            continue
        if used + w > width:
            break
        out.append(ch)
        used += w
        column += w
    return "".join(out)


class LineEditor:
    """One line of editable text, as a value. No terminal, no keys, no rendering.

    The cursor is a CHARACTER index in ``0..len(text)``, not a column: an index is what insertion and
    deletion operate on, and a column is a rendering concern that :meth:`view` computes when it is
    asked to. Conflating them is how an editor ends up putting a combining accent on the wrong
    letter — ``"e\\u0301"`` is two characters and one column, and both of those numbers are correct
    for their own question.

    Every movement clamps rather than wrapping or raising. Pressing Left at the start of a line is a
    thing users do constantly and by accident; the correct response is nothing at all.

    History is a ring of submitted lines with a stash for the line being edited. Pressing Up parks
    the draft, walks back through history, and pressing Down all the way forward puts the draft
    back — the behaviour every shell has, and the one whose absence (losing a half-typed line to a
    stray Up) is immediately infuriating.
    """

    def __init__(
        self,
        text: str = "",
        *,
        history: Optional[Sequence[str]] = None,
        history_limit: int = HISTORY_LIMIT,
    ) -> None:
        self.text = text
        self.cursor = len(text)
        self.history: List[str] = list(history or ())
        self.history_limit = max(0, int(history_limit))
        self._index = len(self.history)
        self._draft = ""

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"LineEditor(text={self.text!r}, cursor={self.cursor})"

    # -- mutation --------------------------------------------------------------------------------

    def set(self, text: str, cursor: Optional[int] = None) -> None:
        """Replace the whole line. ``cursor=None`` puts the caret at the end, which is what every
        caller that replaces the text (history recall, a completion) actually wants."""
        self.text = text
        self.cursor = len(text) if cursor is None else self._clamp(cursor)

    def clear(self) -> None:
        self.set("")

    def insert(self, text: str) -> None:
        """Insert at the cursor and move the cursor past it. A no-op for the empty string, so a
        handler can pass through whatever a key carried without a guard of its own."""
        if not text:
            return
        self.text = self.text[: self.cursor] + text + self.text[self.cursor :]
        self.cursor += len(text)

    def backspace(self) -> bool:
        """Delete the character BEFORE the cursor. Returns whether anything was deleted, so a
        handler can distinguish "removed a character" from "was already at the start" — the second
        is the case where some UIs beep and this one does nothing."""
        if self.cursor <= 0:
            return False
        self.text = self.text[: self.cursor - 1] + self.text[self.cursor :]
        self.cursor -= 1
        return True

    def delete(self) -> bool:
        """Delete the character AT the cursor (the Delete key). Returns whether anything went."""
        if self.cursor >= len(self.text):
            return False
        self.text = self.text[: self.cursor] + self.text[self.cursor + 1 :]
        return True

    def kill_to_end(self) -> str:
        """Delete from the cursor to the end and return what went (ctrl+k)."""
        killed = self.text[self.cursor :]
        self.text = self.text[: self.cursor]
        return killed

    def kill_to_start(self) -> str:
        """Delete from the start to the cursor and return what went (ctrl+u)."""
        killed = self.text[: self.cursor]
        self.text = self.text[self.cursor :]
        self.cursor = 0
        return killed

    def kill_word(self) -> str:
        """Delete the word before the cursor (ctrl+w).

        "Word" is the readline definition, and it is defined by what it SKIPS: any run of spaces
        immediately before the cursor goes first, then the run of non-spaces before that. Without
        the first step, ctrl+w after a trailing space deletes only the space, which reads as the key
        not working.
        """
        end = self.cursor
        i = end
        while i > 0 and self.text[i - 1].isspace():
            i -= 1
        while i > 0 and not self.text[i - 1].isspace():
            i -= 1
        killed = self.text[i:end]
        self.text = self.text[:i] + self.text[end:]
        self.cursor = i
        return killed

    # -- movement --------------------------------------------------------------------------------

    def _clamp(self, index: int) -> int:
        return max(0, min(int(index), len(self.text)))

    def left(self) -> None:
        self.cursor = self._clamp(self.cursor - 1)

    def right(self) -> None:
        self.cursor = self._clamp(self.cursor + 1)

    def home(self) -> None:
        self.cursor = 0

    def end(self) -> None:
        self.cursor = len(self.text)

    # -- history ---------------------------------------------------------------------------------

    def remember(self, text: str) -> None:
        """Record a submitted line and reset the history cursor.

        Blank lines are not recorded (there is nothing to recall) and neither is an immediate
        repeat of the previous entry — pressing Up after running the same command twice should walk
        back through *different* commands, not through the same one twice.
        """
        line = text
        if line.strip() and (not self.history or self.history[-1] != line):
            self.history.append(line)
            if self.history_limit and len(self.history) > self.history_limit:
                del self.history[: len(self.history) - self.history_limit]
        self._index = len(self.history)
        self._draft = ""

    def history_prev(self) -> bool:
        """Step one entry back through history. Returns whether the line changed."""
        if self._index <= 0:
            return False
        if self._index == len(self.history):
            self._draft = self.text
        self._index -= 1
        self.set(self.history[self._index])
        return True

    def history_next(self) -> bool:
        """Step one entry forward; past the newest entry, restore the stashed draft."""
        if self._index >= len(self.history):
            return False
        self._index += 1
        self.set(self.history[self._index] if self._index < len(self.history) else self._draft)
        return True

    def submit(self) -> str:
        """Take the current line, record it in history, and leave the editor empty."""
        text = self.text
        self.remember(text)
        self.clear()
        return text

    # -- rendering -------------------------------------------------------------------------------

    def cursor_column(self) -> int:
        """Which COLUMN the caret sits in, counting from the start of the line. Distinct from
        :attr:`cursor`, which counts characters; see the class docstring."""
        return visible_len(self.text[: self.cursor])

    def view(self, width: int) -> Tuple[str, int]:
        """``(visible_text, cursor_column_within_it)`` for a box ``width`` columns wide.

        The viewport is computed fresh from the cursor rather than remembered between calls, which
        makes it a pure function of ``(text, cursor, width)`` — so a resize cannot leave the line
        scrolled to a position that made sense at the old width, and a test can assert the view
        without first replaying the keystrokes that produced it.

        The rule is the simplest one that keeps the caret on screen: while the caret fits in the
        first ``width`` columns nothing scrolls; past that the line scrolls so the caret sits on the
        LAST column. Typing therefore reveals text from the right, which is what a shell does, and
        moving left far enough scrolls back. It is deliberately not a "keep some context ahead of
        the cursor" scheme — that needs hysteresis to avoid oscillating, and hysteresis needs
        remembered state, which is what this function is built to avoid.
        """
        if width <= 0:
            return "", 0
        caret = self.cursor_column()
        offset = 0 if caret < width else caret - width + 1
        return _column_slice(self.text, offset, width), caret - offset


# =================================================================================================
# The scrollback
# =================================================================================================

#: Each transcript role as ``(marker, marker_role, text_role)``, where the roles name fields of
#: :class:`~forgeloop.tui.theme.Theme`.
#:
#: The marker is exactly two columns for every role, without exception, so the text of every line
#: starts in the same column and the pane reads as a column of prose rather than as a ragged list.
#: The marker and the text are coloured SEPARATELY because they answer different questions: a user
#: turn is marked with the accent — the same colour the input box's prompt uses, so the eye connects
#: what was typed with where it was typed — while the text itself stays foreground, because it is
#: prose and prose in an accent colour is hard to read.
_ROLE_STYLES: Dict[str, Tuple[str, str, str]] = {
    "user": ("> ", "accent", "foreground"),
    "model": ("  ", "foreground", "foreground"),
    "system": ("  ", "dim", "dim"),
    "error": ("! ", "error", "error"),
}


@dataclass(frozen=True, slots=True)
class Line:
    """One logical line of scrollback: who said it, and what they said.

    Frozen, and holding UNWRAPPED text. Wrapping is applied at render time against the current
    width, which is what makes a resize reflow the whole pane instead of re-breaking lines that were
    already broken for a narrower terminal — the defect where widening a window leaves every
    paragraph ragged.
    """

    role: str
    text: str


class Transcript:
    """The scrollback pane's model: a list of :class:`Line`, plus one line still being written.

    The open line is what makes streaming work without a special case in the renderer. A reply
    starts as an empty open line; each chunk is appended to it; a chunk containing newlines closes
    the current line and opens the next. The renderer never knows whether the last line is finished.

    Bounded by :data:`MAX_TRANSCRIPT_LINES`, dropping from the front. There is no scroll-back-up
    control yet: the pane always shows the tail, which is where a streaming reply is. Saying so is
    better than a scrollbar that does not move.
    """

    def __init__(self, limit: int = MAX_TRANSCRIPT_LINES) -> None:
        self.lines: List[Line] = []
        self.limit = max(1, int(limit))
        self._open: Optional[str] = None
        self._open_role = "model"

    def __len__(self) -> int:
        return len(self.lines) + (1 if self._open is not None else 0)

    def __bool__(self) -> bool:
        return len(self) > 0

    def _trim(self) -> None:
        if len(self.lines) > self.limit:
            del self.lines[: len(self.lines) - self.limit]

    def add(self, role: str, text: str) -> None:
        """Append text as one or more closed lines. Embedded newlines become separate lines; a
        trailing newline does not create an empty one, because ``"a\\n".splitlines()`` is ``["a"]``
        and that is the behaviour every caller expects."""
        for part in str(text).splitlines() or [""]:
            self.lines.append(Line(role, part))
        self._trim()

    def start(self, role: str = "model") -> None:
        """Open a line for streaming. Closes any line already open, so two overlapping streams
        cannot interleave into one line."""
        self.close()
        self._open_role = role
        self._open = ""

    def append_delta(self, text: str) -> None:
        """Append a streamed chunk to the open line, splitting on newlines as they arrive.

        Opens a line first if none is open, so a caller that forgot :meth:`start` gets a line rather
        than a dropped chunk — losing model output because of a missing call is the worst possible
        way for this to fail.
        """
        if not text:
            return
        if self._open is None:
            self.start(self._open_role)
        buffer = (self._open or "") + text
        parts = buffer.split("\n")
        for part in parts[:-1]:
            self.lines.append(Line(self._open_role, part))
        self._open = parts[-1]
        self._trim()

    def close(self) -> None:
        """Commit the open line, if any. An open line that is empty still becomes a line: a model
        that answered with nothing produced a blank turn, and swallowing it would make the transcript
        claim the exchange never happened."""
        if self._open is None:
            return
        self.lines.append(Line(self._open_role, self._open))
        self._open = None
        self._trim()

    def clear(self) -> None:
        self.lines.clear()
        self._open = None

    def all_lines(self) -> List[Line]:
        """Every line including the open one. The open line is materialised rather than committed,
        so rendering mid-stream does not change the model."""
        out = list(self.lines)
        if self._open is not None:
            out.append(Line(self._open_role, self._open))
        return out

    def rows(
        self, columns: int, theme: Theme, *, mode: Optional[ColorMode] = None
    ) -> List[str]:
        """Every line, wrapped to ``columns`` and styled — the pane's full height, untruncated.

        The caller takes the tail it has room for. Returning everything rather than a window keeps
        this a pure function of ``(lines, columns)``, which is what lets a test assert the wrap
        without also fixing a height.
        """
        out: List[str] = []
        for line in self.all_lines():
            marker, marker_role, text_role = _ROLE_STYLES.get(
                line.role, ("  ", "foreground", "foreground")
            )
            marker_color = getattr(theme, marker_role)
            text_color = getattr(theme, text_role)
            body_width = max(1, columns - visible_len(marker))
            for i, part in enumerate(_wrap(line.text, body_width)):
                # Continuation rows carry blanks where the marker was, so the text stays in one
                # column; the blanks are emitted unstyled because styling whitespace only adds
                # escape bytes to a row a reader would compare against a plain string.
                lead = style(marker, fg=marker_color, mode=mode) if i == 0 else " " * visible_len(marker)
                out.append(lead + (style(part, fg=text_color, mode=mode) if part else ""))
        return out


def _wrap(text: str, width: int) -> List[str]:
    """Greedy word wrap measured in COLUMNS.

    Not :mod:`textwrap`, for one reason that matters: :func:`textwrap.wrap` measures with ``len()``,
    so a line containing CJK is wrapped to twice the width it should be and overflows the box. It
    also drops empty strings, and an empty line in a transcript is a paragraph break the model put
    there on purpose.

    A word longer than ``width`` (a URL, a long path, a base64 blob) is hard-broken at the width
    rather than left to overflow. Overflowing would wrap in the TERMINAL, which displaces every row
    below it and desynchronises the frame from its own row count — the one failure this whole layer
    is arranged to prevent.
    """
    if width <= 0:
        return [""]
    if not text:
        return [""]
    out: List[str] = []
    current = ""
    current_width = 0
    for word in text.split(" "):
        w = visible_len(word)
        if w > width:
            # Flush what we have, then hard-break the oversized word.
            if current:
                out.append(current)
                current, current_width = "", 0
            rest = word
            while visible_len(rest) > width:
                chunk = _column_slice(rest, 0, width)
                if not chunk:  # a single glyph wider than the box; emit it and stop looping
                    chunk = rest[0]
                out.append(chunk)
                rest = rest[len(chunk) :]
            current, current_width = rest, visible_len(rest)
            continue
        extra = w if not current else w + 1
        if current_width + extra > width:
            out.append(current)
            current, current_width = word, w
        else:
            current = word if not current else current + " " + word
            current_width += extra
    out.append(current)
    return out


# =================================================================================================
# Chat over the fleet's own endpoint
# =================================================================================================

class StreamingChatClient(OpenAICompatibleProvider):
    """The repo's OpenAI-compatible provider, plus a streaming read.

    Subclassing rather than writing a third HTTP client is the point. The parent already owns three
    rules that must not be restated anywhere else: the endpoint is ``{base_url}/chat/completions``,
    ``base_url`` has its trailing slash normalised away, and the API key becomes an
    ``Authorization: Bearer`` header when there is one. :attr:`_url` and :meth:`_headers` are
    inherited, so a change to any of those three reaches the streaming path for free — and
    :meth:`complete` is inherited untouched, so anything that wants a whole answer still has one.

    The transport here is stdlib :mod:`urllib.request` only, deliberately unlike the parent's
    guarded preference for ``requests``. Streaming needs an incrementally readable response, and
    ``requests`` only provides one when the caller remembers ``stream=True`` — a difference in
    behaviour depending on whether an optional package happens to be installed is exactly the kind
    of thing that works on the developer's machine and stalls on the user's. One transport, always.

    ``opener`` is injected so tests drive a fake SSE stream. It is called as
    ``opener(request, timeout)`` and must return a context manager yielding an iterable of lines
    (bytes or str) — which is precisely what :func:`urllib.request.urlopen` returns.
    """

    def stream(
        self,
        messages: Sequence[Dict[str, str]],
        *,
        opener: Optional[Callable[[Any, float], Any]] = None,
    ) -> Iterator[str]:
        """Yield reply fragments as the server produces them.

        Server-sent events, which is what the OpenAI streaming shape is: each event is a line
        ``data: {json}``, the stream ends with ``data: [DONE]``, and blank lines separate events. A
        malformed ``data:`` line is SKIPPED rather than raising — one corrupt frame in the middle of
        a good answer should cost that frame, not the answer.

        **The non-streaming fallback is not a guess.** Some OpenAI-compatible servers ignore
        ``"stream": true`` and answer with an ordinary JSON body. Because that body contains no
        ``data:`` lines, this method yields nothing from the SSE path; the whole body is then parsed
        with the parent's own :meth:`_loads` and the single complete answer is yielded as one
        fragment. The UI shows a reply that arrives all at once instead of an empty pane and a
        mystery — and because the fallback only runs when the SSE path produced nothing, it can
        never double-emit a stream that did work.

        No retries. :func:`~forgeloop.providers.retry.with_retries` wraps a callable that can be run
        again from the start; a stream that failed halfway has already yielded fragments the caller
        has already drawn, and replaying it would print them twice. A failed stream is reported to
        the user as a failed stream.
        """
        import urllib.request  # local: keeps module import cost off the theme/logo path

        payload = {
            "model": self.model,
            "messages": [dict(m) for m in messages],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stream": True,
        }
        request = urllib.request.Request(
            self._url,
            data=json.dumps(payload).encode("utf-8"),
            headers={**self._headers(), "Accept": "text/event-stream"},
            method="POST",
        )
        open_it = urllib.request.urlopen if opener is None else opener

        produced = False
        leftovers: List[str] = []
        with open_it(request, self.timeout) as response:
            for raw in response:
                line = raw.decode("utf-8", "replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
                line = line.rstrip("\r\n")
                if not line:
                    continue
                if not line.startswith("data:"):
                    leftovers.append(line)
                    continue
                body = line[len("data:") :].strip()
                if body == "[DONE]":
                    return
                try:
                    event = json.loads(body)
                except json.JSONDecodeError:
                    continue
                for piece in _deltas(event):
                    produced = True
                    yield piece

        if not produced and leftovers:
            data = self._loads("".join(leftovers))
            choices = data.get("choices") if isinstance(data, dict) else None
            if choices:
                text = (choices[0].get("message") or {}).get("content")
                if text:
                    yield str(text)


def _deltas(event: Any) -> Iterator[str]:
    """The text fragments in one streaming event, tolerantly.

    Three shapes are accepted because three shapes are in the wild and they all mean the same thing:
    ``choices[0].delta.content`` (OpenAI's streaming shape and llama.cpp's), ``choices[0].text``
    (the older completions shape some servers still emit for chat), and
    ``choices[0].message.content`` (a server that streamed a single whole message). Anything else
    yields nothing rather than raising: an event carrying only a ``finish_reason`` or a usage block
    is normal and must not look like a failure.
    """
    if not isinstance(event, dict):
        return
    for choice in event.get("choices") or ():
        if not isinstance(choice, dict):
            continue
        delta = choice.get("delta")
        if isinstance(delta, dict) and delta.get("content"):
            yield str(delta["content"])
            continue
        if choice.get("text"):
            yield str(choice["text"])
            continue
        message = choice.get("message")
        if isinstance(message, dict) and message.get("content"):
            yield str(message["content"])


def build_chat_client(
    base_url: Optional[str],
    model: Optional[str],
    *,
    api_key: Optional[str] = None,
    timeout: int = 120,
) -> Optional[StreamingChatClient]:
    """A client for ``base_url``, or ``None`` when there is no endpoint to talk to.

    ``None`` — rather than a client that will fail on first use — is what lets :class:`App` say "no
    model is running" *before* someone types a question and waits for an answer that was never
    coming. The absence of an endpoint is a state the UI reports, not an error it discovers.

    ``model`` defaults to ``"local"`` because llama.cpp's server ignores the field entirely (it
    serves the one model it was launched with) while still requiring it to be present. Naming it
    ``local`` rather than inventing a model identifier keeps the status bar honest: the bar shows
    what the caller told us is running, and this value is not that.
    """
    if not (base_url and str(base_url).strip()):
        return None
    return StreamingChatClient(
        model=(model or "local"),
        base_url=str(base_url).strip(),
        api_key=api_key,
        timeout=timeout,
    )


# =================================================================================================
# Terminal lifetime
# =================================================================================================

class TerminalGuard:
    """Enters the alternate screen and hides the cursor; restores both, exactly once, on the way out.

    The invariant this class exists to hold, and that the tests assert directly: for one guard,
    across any sequence of enters, exits, exceptions and re-exits, the enter sequence is written
    **exactly once** and the exit sequence **exactly once**. A double enter pushes a second alternate
    screen the exit does not pop (the user's shell comes back showing a blank buffer); a double exit
    pops the one the *shell* was using. Both are recoverable only by the user, which is why this is
    a flag and not a hope.

    The exit path never raises. It runs in a ``finally``, frequently while an exception is on its way
    up, and an ``IOError`` from a closed stdout must not replace the traceback the user needs with
    one about a pipe.
    """

    def __init__(
        self,
        stream: Any,
        *,
        alt_screen: bool = True,
        hide_cursor: bool = True,
        bracketed_paste: bool = True,
    ) -> None:
        self.stream = stream
        self.alt_screen = alt_screen
        self.hide_cursor = hide_cursor
        self.bracketed_paste = bracketed_paste
        self.entered = False

    def _sequence(self, entering: bool) -> str:
        parts: List[str] = []
        if entering:
            if self.alt_screen:
                parts.append(ALT_SCREEN_ENTER)
            if self.hide_cursor:
                parts.append(HIDE_CURSOR)
            if self.bracketed_paste:
                parts.append(input_mod.BRACKETED_PASTE_ON)
        else:
            # Reverse order on the way out: paste mode off, cursor back, then leave the buffer. The
            # cursor is shown BEFORE the buffer switch so the terminal that receives it is the same
            # one whose cursor we hid.
            if self.bracketed_paste:
                parts.append(input_mod.BRACKETED_PASTE_OFF)
            if self.hide_cursor:
                parts.append(SHOW_CURSOR)
            if self.alt_screen:
                parts.append(ALT_SCREEN_EXIT)
        return "".join(parts)

    def __enter__(self) -> "TerminalGuard":
        if not self.entered:
            self._write(self._sequence(True))
            self.entered = True
        return self

    def __exit__(self, *exc: Any) -> bool:
        if self.entered:
            self.entered = False
            self._write(self._sequence(False))
        return False  # never swallow; the caller's traceback is the point

    def _write(self, text: str) -> None:
        if not text:
            return
        try:
            self.stream.write(text)
            self.stream.flush()
        except Exception:  # noqa: BLE001 - see the class docstring
            pass


# =================================================================================================
# The application
# =================================================================================================

def default_size() -> Size:
    """The terminal's size, or :data:`DEFAULT_SIZE` when it has none to report."""
    ts = shutil.get_terminal_size(DEFAULT_SIZE)
    return Size(ts.columns, ts.lines)


#: Commands whose real implementation lives in ``forgeloop/fleet/cli.py`` — a file this batch does
#: not own and must not touch. Each maps to the exact shell command that does the job today. The TUI
#: says so and names it; it does not print a plausible-looking table it made up, and it does not
#: silently do nothing. Wiring these to run in-process is a later pass, and when it happens this dict
#: is the list of what is left to wire.
_DEFERRED: Dict[str, str] = {
    "list_models": "forgeloop fleet recommend",
    "serve_model": "forgeloop fleet serve <model>",
    "run_setup": "forgeloop fleet setup",
    "run_doctor": "forgeloop doctor",
}


class App:
    """The interactive loop: state, one renderer, one key handler, one ``run``.

    Constructed with everything it talks to, so a test constructs one with a scripted key source, a
    string buffer, a fixed size and a fake clock, and drives the entire program without a terminal,
    a socket or a sleep. Nothing here reaches for a global.

    The frame is composed of three regions, top to bottom, and the split is what makes both views
    share one input box and one status bar:

    * **The body.** Either the home splash (the block wordmark, the version, the centred command
      list — the reference screen) while the transcript is empty, or the scrollback pane once it is
      not. The splash is not re-implemented here: it is :func:`forgeloop.tui.screen.render_home`
      with its own input box and status bar sliced off the bottom, so the wordmark's centring, the
      command columns and the whole degradation ladder are the ones that module already tests.
    * **The input box**, built here because ``screen.py``'s is a static picture of one — a prompt
      and a block cursor with no text in it — and the interactive one has to carry a line, a caret
      position and a horizontal scroll. It is built from ``screen.py``'s PUBLIC constants
      (:data:`~forgeloop.tui.screen.BOX_CHARS`, :data:`~forgeloop.tui.screen.BOX_MARGIN`,
      :data:`~forgeloop.tui.screen.PROMPT`, :data:`~forgeloop.tui.screen.CURSOR`) rather than by
      reaching into its private row builders, so the two boxes cannot disagree about their texture
      and a refactor there cannot silently reshape this one.
    * **The status bar**, which IS ``screen.py``'s: :func:`~forgeloop.tui.screen.render_home` at a
      height of one row returns exactly the status bar, because its documented final clamp keeps the
      bottom of the frame and the bottom of the frame is the status bar. That reuse is asserted in
      the tests, so if the clamp ever changes the test fails rather than the UI.
    """

    def __init__(
        self,
        *,
        theme: Theme = TOKYONIGHT,
        version: str = "",
        model: Optional[str] = None,
        endpoint: Optional[str] = None,
        key_count: int = 0,
        commands: Sequence[Command] = COMMANDS,
        chat_client: Any = None,
        reader: Optional[KeyReader] = None,
        stream: Any = None,
        size_provider: Callable[[], Size] = default_size,
        mode: Optional[ColorMode] = None,
        ascii_only: Optional[bool] = None,
        cursor_control: bool = True,
        alt_screen: bool = True,
        clock: Callable[[], float] = time.monotonic,
        redraw_interval: float = STREAM_REDRAW_INTERVAL,
        poll_interval: float = RESIZE_POLL_SECONDS,
    ) -> None:
        self.theme = theme
        self.version = version
        self.model = model
        self.endpoint = endpoint
        self.key_count = int(key_count)
        self.commands: Tuple[Command, ...] = tuple(commands)
        self.chat_client = chat_client
        self.reader = reader
        self.stream = sys.stdout if stream is None else stream
        self.size_provider = size_provider
        self.mode = mode
        self.clock = clock
        self.redraw_interval = float(redraw_interval)
        self.poll_interval = float(poll_interval)

        # Resolved ONCE, against the sink we will actually write to, and then passed down. Asking
        # per frame would mean touching the stream's encoding on every keystroke, and the answer
        # cannot change for the life of a process.
        self.ascii_only = logo.use_ascii(stream=self.stream) if ascii_only is None else ascii_only

        #: Whether the frame is written with cursor-control sequences and CR-LF line endings.
        #:
        #: This follows RAW MODE, not the look. An interactive session runs with the terminal in raw
        #: mode, where a bare LF advances a row without returning the carriage — so the frame needs
        #: CR-LF and the leading clear, whatever the colour and glyph settings are. False for
        #: ``--once`` and for a pipe, where the frame is plain text somebody is going to read or
        #: diff and an escape sequence would be noise in a golden file.
        self.cursor_control = cursor_control

        #: Whether to use the alternate screen buffer. Separate from :attr:`cursor_control` because
        #: ``--no-alt-screen`` and ``--plain`` mean "leave my scrollback alone", not "stop clearing
        #: the screen": both still run in raw mode, still need CR-LF, still hide the cursor.
        #: Conflating the two would make those flags print frames diagonally down the terminal.
        #: Gated on ``cursor_control`` as well, because entering an alternate screen you cannot draw
        #: into is worse than not entering one.
        self.alt_screen = alt_screen and cursor_control

        self.editor = LineEditor()
        self.transcript = Transcript()
        self.messages: List[Dict[str, str]] = []
        self.running = True
        self.exit_code = 0
        self.frames_written = 0

        self._last_size: Optional[Size] = None
        self._resized = False
        self._prev_winch: Any = None

        self._dispatch: Dict[str, Callable[[str], None]] = {
            "show_help": self._cmd_help,
            "list_models": self._cmd_deferred("list_models"),
            "serve_model": self._cmd_deferred("serve_model"),
            "run_setup": self._cmd_deferred("run_setup"),
            "show_status": self._cmd_status,
            "run_doctor": self._cmd_deferred("run_doctor"),
            "list_sessions": self._cmd_sessions,
            "show_connect": self._cmd_connect,
            "compact_context": self._cmd_compact,
            "quit": self._cmd_quit,
        }
        expected = set(handlers(self.commands))
        missing = expected - set(self._dispatch)
        if missing:
            # A command added to the registry and not wired here would be a slash command that does
            # nothing when typed. Failing at construction turns that into a test failure on the
            # commit that adds it, which is the only time it is cheap to fix.
            raise RuntimeError(
                "commands with no handler in App: " + ", ".join(sorted(missing))
            )

    # -- construction seams ----------------------------------------------------------------------

    @classmethod
    def from_session(cls, session: Any, **kwargs: Any) -> "App":
        """Build an :class:`App` pointed at a live :class:`forgeloop.fleet.session.Session`.

        The seam for the later pass that wires ``forgeloop tui`` to the fleet. Duck-typed on exactly
        three members — ``openai_base_url``, ``model_name`` and ``key_ids()`` — rather than importing
        the fleet, so importing this module costs nothing, this package keeps its one-way dependency
        on nothing but itself, and a test can pass a stub.

        ``openai_base_url`` and not ``base_url``: the first is the one that ends in ``/v1``, and
        :mod:`forgeloop.providers.openai_compatible` appends ``/chat/completions`` to whatever it is
        given, so the root would produce a 404 that reads like a dead server. That rule belongs to
        ``session.py``; it is obeyed here, not restated.

        No API key is read from the session, because there is none to read: the keystore holds
        digests and can only ever hand back ids. A session behind an authenticating gateway
        therefore needs its key passed in as ``api_key=``, and the key COUNT is shown in the status
        bar so that "the endpoint is up and nothing can reach it" is visible rather than mysterious.
        """
        base = str(getattr(session, "openai_base_url", "") or "")
        name = str(getattr(session, "model_name", "") or "") or None
        kwargs.setdefault("model", name)
        kwargs.setdefault("endpoint", base)
        try:
            kwargs.setdefault("key_count", len(session.key_ids()))
        except Exception:  # noqa: BLE001 - a status read must not stop the UI starting
            pass
        kwargs.setdefault(
            "chat_client",
            build_chat_client(base, name, api_key=kwargs.pop("api_key", None)),
        )
        return cls(**kwargs)

    # -- state -----------------------------------------------------------------------------------

    def home_state(self) -> HomeState:
        """The :class:`~forgeloop.tui.screen.HomeState` for the current frame.

        Rebuilt per render rather than held, because it is a projection of this object's mutable
        fields and a cached copy is a copy that will one day be stale in a screenshot.
        """
        return HomeState(
            version=self.version,
            model=self.model,
            endpoint=self.endpoint,
            key_count=self.key_count,
            commands=self.commands,
        )

    def size(self) -> Size:
        return self.size_provider()

    # -- rendering -------------------------------------------------------------------------------

    def render(self, size: Any = None) -> str:
        """The whole frame as one string of exactly ``size.lines`` rows.

        Pure with respect to the terminal: it reads this object's state and the size it is given,
        and returns a string. Nothing is written, so a test renders a frame and asserts on it, and
        ``--once`` is the same code path as a live redraw.
        """
        resolved = size if isinstance(size, Size) else (
            self.size() if size is None else Size(*size)
        )
        columns, lines = resolved.columns, resolved.lines
        state = self.home_state()
        boxed = plan_degradation(state, resolved, ascii_only=self.ascii_only) < Degradation.BARE

        input_rows = self._input_rows(columns, boxed=boxed)
        status = render_home(
            state, self.theme, Size(columns, 1), mode=self.mode, ascii_only=self.ascii_only
        )

        body_height = lines - len(input_rows) - 1
        if body_height <= 0:
            # A terminal of one or two rows. Keep the bottom — the input line and the status bar are
            # the parts that let someone type and tell them what is running, exactly the rule
            # render_home applies for the same case.
            rows = input_rows + [status]
            return "\n".join(rows[-lines:])

        if len(self.transcript):
            body = self._transcript_rows(columns, body_height)
        else:
            body = self._splash_rows(state, resolved, drop=len(input_rows) + 1)
        body = _fit_height(body, body_height)
        return "\n".join(body + input_rows + [status])

    def _splash_rows(self, state: HomeState, size: Size, *, drop: int) -> List[str]:
        """The home screen with its own input box and status bar sliced off the bottom.

        ``drop`` is that tail's height, and it is the same number of rows this class then puts back,
        so the splash above it keeps the exact vertical rhythm ``render_home`` computed — the
        surplus distribution, the gaps, the degradation rung. Re-implementing the wordmark and the
        command columns here to avoid the slice would mean two centring implementations, and the
        second one would be the one with the off-by-one.
        """
        frame = render_home(
            state, self.theme, size, mode=self.mode, ascii_only=self.ascii_only
        ).split("\n")
        return frame[: max(0, len(frame) - drop)]

    def _transcript_rows(self, columns: int, height: int) -> List[str]:
        """The scrollback's tail, indented to the input box's left edge.

        Anchored to the BOTTOM: the newest line is always the last row, which is where a streaming
        reply is being written. Anchoring to the top would mean a reply scrolls off the bottom while
        the user watches the beginning of it.
        """
        pad = " " * BOX_MARGIN
        width = max(1, columns - 2 * BOX_MARGIN)
        rows = [pad + row for row in self.transcript.rows(width, self.theme, mode=self.mode)]
        return rows[-height:] if len(rows) > height else rows

    def _input_rows(self, columns: int, *, boxed: bool) -> List[str]:
        """The input box, carrying the editor's text and a block cursor.

        The geometry is ``screen.py``'s to the column: the box spans the terminal minus
        :data:`~forgeloop.tui.screen.BOX_MARGIN` each side, falls back to the full width when that
        would leave fewer than four columns, and uses the same characters. What is added here is the
        line itself.

        The cursor is drawn two ways, and both are one column wide so neither can shift the box's
        right border. Over a character it is a reversed cell — the theme's cursor colour as the
        BACKGROUND with the background colour as the text — so the character under the caret stays
        readable, which a solid block would hide. Past the end of the line there is no character to
        reverse, so it is the block glyph itself
        (:data:`~forgeloop.tui.screen.CURSOR`, or :data:`~forgeloop.tui.screen.ASCII_CURSOR` on a
        console that cannot encode it).

        One column of the interior is reserved for that trailing block whether or not it is used.
        The alternative — a width that depends on where the caret is — would make the line reflow
        every time the caret crossed the end, which looks like a rendering fault.
        """
        chars = ASCII_BOX_CHARS if self.ascii_only else BOX_CHARS
        block = ASCII_CURSOR if self.ascii_only else CURSOR

        if not boxed:
            lead = truncate_visible(PROMPT, max(0, columns - 1))
            room = max(0, columns - visible_len(lead) - 1)
            visible, caret = self.editor.view(room)
            return [_fit_row(
                style(lead, fg=self.theme.prompt, mode=self.mode)
                + self._line_with_cursor(visible, caret, block),
                columns,
            )]

        width = columns - 2 * BOX_MARGIN
        if width < 4:
            width = columns
        width = max(2, min(width, columns))
        left = " " * max(0, (columns - width) // 2)
        inner = width - 2

        horizontal = chars["horizontal"] * inner
        top = left + style(chars["top_left"] + horizontal + chars["top_right"],
                           fg=self.theme.border, mode=self.mode)
        bottom = left + style(chars["bottom_left"] + horizontal + chars["bottom_right"],
                              fg=self.theme.border, mode=self.mode)

        lead = truncate_visible(" " + PROMPT, max(0, inner - 1))
        room = max(0, inner - visible_len(lead) - 1)
        visible, caret = self.editor.view(room)
        painted = self._line_with_cursor(visible, caret, block)
        used = visible_len(lead) + max(visible_len(visible), caret + 1)
        middle = (
            left
            + style(chars["vertical"], fg=self.theme.border, mode=self.mode)
            + (style(lead, fg=self.theme.prompt, mode=self.mode) if lead else "")
            + painted
            + " " * max(0, inner - used)
            + style(chars["vertical"], fg=self.theme.border, mode=self.mode)
        )
        return [_fit_row(top, columns), _fit_row(middle, columns), _fit_row(bottom, columns)]

    def _line_with_cursor(self, visible: str, caret: int, block: str) -> str:
        """``visible`` painted with the caret marked at column ``caret``.

        Built as three separately styled leaves — before, the caret cell, after — never as one
        nested run, because :func:`~forgeloop.tui.theme.style` emits one SGR run and one reset and a
        nested one would end the outer run at the inner reset, colouring the rest of the line wrong.
        """
        before = _column_slice(visible, 0, caret)
        rest = visible[len(before) :]
        fg = self.theme.foreground
        if rest:
            at, after = rest[0], rest[1:]
            return (
                (style(before, fg=fg, mode=self.mode) if before else "")
                + style(at, fg=self.theme.background, bg=self.theme.cursor, mode=self.mode)
                + (style(after, fg=fg, mode=self.mode) if after else "")
            )
        return (
            (style(before, fg=fg, mode=self.mode) if before else "")
            + style(block, fg=self.theme.cursor, mode=self.mode)
        )

    # -- writing ---------------------------------------------------------------------------------

    def write_frame(self, size: Any = None) -> str:
        """Render one frame and write it with ONE ``write()`` and ONE ``flush()``.

        Returns the frame it wrote, so a caller (and a test) can assert on the same string the
        terminal got rather than re-rendering and hoping the two agree.

        In cursor-control mode the frame is prefixed with :data:`CLEAR_SCREEN` and its rows are
        joined with CR-LF. Both are required and neither is decoration: without the clear, a frame
        shorter than its predecessor leaves the predecessor's tail on screen; without the carriage
        return, a terminal in raw mode advances a row without returning to column zero, and the
        frame walks diagonally off the right edge.
        """
        frame = self.render(size)
        newline = "\r\n" if self.cursor_control else "\n"
        payload = (CLEAR_SCREEN if self.cursor_control else "") + frame.replace("\n", newline)
        self.stream.write(payload + newline)
        self.stream.flush()
        self.frames_written += 1
        return frame

    # -- key handling ----------------------------------------------------------------------------

    def handle_key(self, key: Key) -> bool:
        """Apply one key. Returns False when the loop should stop.

        The dispatch order matters in one place: the named editing keys are checked before the
        generic "is it a character" test, because Enter, Tab and Backspace are all control
        characters and a generic test would insert them as text.
        """
        name = key.name

        if name == "eof":
            return False
        if name == "paste":
            self._insert_paste(key.char)
            return True
        if name == "chord":
            return self._run_chord(key.char)
        if name == "enter":
            return self._submit(self.editor.submit())
        if name == "backspace":
            self.editor.backspace()
            return True
        if name == "delete":
            self.editor.delete()
            return True
        if name == "left":
            self.editor.left()
            return True
        if name == "right":
            self.editor.right()
            return True
        if name == "home":
            self.editor.home()
            return True
        if name == "end":
            self.editor.end()
            return True
        if name == "up":
            self.editor.history_prev()
            return True
        if name == "down":
            self.editor.history_next()
            return True
        if name == "escape":
            self.editor.clear()
            return True
        if name == "tab":
            self._complete()
            return True
        if name == "char" and key.ctrl:
            return self._control_char(key.char)
        if key.is_char:
            self.editor.insert(key.char)
            return True
        # "unknown", an alt-modified key nothing is bound to, a page key: consumed and ignored. Not
        # inserted as text, which is the failure that turns an unhandled F5 into a stray character.
        return True

    def _control_char(self, letter: str) -> bool:
        """The readline chords every terminal user already has in their fingers.

        ctrl+c and ctrl+d are the two that end the program, and they end it differently on purpose:
        ctrl+c on a non-empty line clears the line (the shell behaviour — an escape hatch from a
        half-typed command) and only quits when there is nothing to clear, while ctrl+d quits only
        on an empty line and is a Delete otherwise, which is also the shell's rule. Neither is a
        guess; both are what someone's hands will do without being told.

        Note that this is reached only for a control character with no NAME — see
        :class:`~forgeloop.tui.input.Key` on why ctrl+m, ctrl+i and ctrl+h cannot arrive here.
        """
        if letter == "c":
            if self.editor.text:
                self.editor.clear()
                return True
            return False
        if letter == "d":
            if not self.editor.text:
                return False
            self.editor.delete()
            return True
        if letter == "a":
            self.editor.home()
        elif letter == "e":
            self.editor.end()
        elif letter == "k":
            self.editor.kill_to_end()
        elif letter == "u":
            self.editor.kill_to_start()
        elif letter == "w":
            self.editor.kill_word()
        elif letter == "b":
            self.editor.left()
        elif letter == "f":
            self.editor.right()
        elif letter == "l":
            pass  # redraw: the loop redraws after every key anyway, so this is already the effect
        return True

    def _insert_paste(self, text: str) -> None:
        """Insert bracketed-paste text into the one-line editor.

        Newlines become spaces, and the transcript says so when there were any. The input is a
        single line — a multi-line buffer is a different widget with its own cursor model — so the
        choice is between collapsing, truncating at the first newline, and sending each line as its
        own turn. Collapsing keeps every character the user pasted and sends one turn, which is what
        someone pasting a four-line stack trace into a question meant. The note exists so the change
        is visible: text that silently loses its line breaks looks like a bug.
        """
        if not text:
            return
        flattened = text.replace("\r\n", "\n").replace("\r", "\n")
        count = flattened.count("\n")
        self.editor.insert(flattened.replace("\n", " ") if count else flattened)
        if count:
            self.transcript.add(
                "system", f"pasted {count + 1} lines; newlines became spaces (this prompt is one line)"
            )

    def _complete(self) -> None:
        """Tab completion, for slash commands only.

        Completes to the longest common prefix of the matching commands, and lists them when the
        prefix is already complete or ambiguous — the shell behaviour. Deliberately does NOT
        complete file paths or model names: a completion that guesses at a filesystem it has not
        read is a completion that inserts a path that does not exist.
        """
        text = self.editor.text
        if not text.startswith("/") or " " in text:
            return
        matches = [c.slash for c in self.commands if c.slash.startswith(text)]
        if not matches:
            return
        if len(matches) == 1:
            self.editor.set(matches[0] + " ")
            return
        common = os.path.commonprefix(matches)
        if len(common) > len(text):
            self.editor.set(common)
        else:
            self.transcript.add("system", "  ".join(matches))

    def _run_chord(self, letter: str) -> bool:
        """Run the command bound to ``ctrl+x <letter>``, or say there is none.

        Looked up through :func:`forgeloop.tui.commands.by_key` rather than a table built here, so
        the chords the home screen PRINTS and the chords that WORK are the same list by
        construction — a screen advertising a shortcut that does nothing is worse than no shortcut.
        """
        command = by_key(letter, self.commands)
        if command is None:
            self.transcript.add("system", f"no command is bound to ctrl+x {letter}")
            return True
        return self._invoke(command, "")

    # -- dispatch --------------------------------------------------------------------------------

    def _submit(self, text: str) -> bool:
        """One submitted line: a slash command, or a chat turn."""
        if not text.strip():
            return True
        if text.lstrip().startswith("/"):
            return self._run_command(text.strip())
        self._chat(text)
        return self.running

    def _run_command(self, text: str) -> bool:
        head, _, rest = text.partition(" ")
        command = by_slash(head, self.commands)
        if command is None:
            self.transcript.add(
                "error", f"no such command: {head} — press ctrl+x h or type /help for the list"
            )
            return True
        return self._invoke(command, rest.strip())

    def _invoke(self, command: Command, argument: str) -> bool:
        """Run a command's handler, converting a raising handler into a visible error.

        A handler that raises must not take the UI down: the user is left staring at a traceback
        where their screen was, with the terminal still in raw mode if the guard's ``finally`` has
        not run yet. The exception's text goes into the transcript, in the error role, and the loop
        continues.
        """
        handler = self._dispatch.get(command.handler)
        if handler is None:  # pragma: no cover - the constructor makes this unreachable
            self.transcript.add("error", f"{command.slash} has no handler")
            return True
        try:
            handler(argument)
        except Exception as exc:  # noqa: BLE001 - see the docstring
            self.transcript.add("error", f"{command.slash} failed: {exc}")
        return self.running

    # -- command handlers ------------------------------------------------------------------------

    def _cmd_help(self, _argument: str) -> None:
        """The command table, in the registry's own words and its own order."""
        self.transcript.add("system", "commands")
        width = max(visible_len(c.slash) for c in self.commands) if self.commands else 0
        for command in self.commands:
            self.transcript.add(
                "system",
                f"{pad_to(command.slash, width)}  {command.description}  ({command.keybinding})",
            )

    def _cmd_deferred(self, handler: str) -> Callable[[str], None]:
        """A handler that names the shell command doing this job today. See :data:`_DEFERRED`."""

        def run(_argument: str) -> None:
            self.transcript.add(
                "system",
                f"not wired into this window yet — run `{_DEFERRED[handler]}` in a shell. "
                "when it is serving, restart with --base-url to chat with it here.",
            )

        return run

    def _cmd_status(self, _argument: str) -> None:
        """What this window knows, and only that.

        It reports the endpoint it was pointed at and whether a chat client exists for it. It does
        NOT probe the endpoint's health, because a status command that blocks for a TCP timeout is a
        status command that makes the UI look hung, and it does not report on models it merely knows
        about — the status bar's rule (see :data:`~forgeloop.tui.screen.NO_MODEL`) applies here too.
        """
        if self.chat_client is None:
            self.transcript.add("system", "no endpoint is configured for this window")
            self.transcript.add("system", "run `forgeloop status` for the project's own status")
            return
        self.transcript.add("system", f"model     {self.model or 'unnamed'}")
        self.transcript.add("system", f"endpoint  {self.endpoint or self.chat_client.base_url}")
        self.transcript.add(
            "system", f"keys      {self.key_count} issued" if self.key_count else "keys      none"
        )
        self.transcript.add("system", "run `forgeloop status` for the project's own status")

    def _cmd_sessions(self, _argument: str) -> None:
        """Local servers ForgeLoop started — honestly, which is to say: the one this window is
        pointed at, if any.

        ForgeLoop keeps no on-disk registry of running servers; a :class:`forgeloop.fleet.session.\
Session` lives and dies with the process that started it. Listing "sessions" by scanning for
        listening ports would report anything on the machine that answers, which is a different and
        much less true statement.
        """
        if self.endpoint:
            self.transcript.add("system", f"this window: {self.endpoint}")
        else:
            self.transcript.add("system", "this window is not pointed at an endpoint")
        self.transcript.add(
            "system",
            "ForgeLoop keeps no registry of running servers — a fleet session lives and dies with "
            "the process that started it, so there is nothing else to list.",
        )

    def _cmd_connect(self, _argument: str) -> None:
        """How to point something else at the same endpoint.

        Prints the base URL and the environment variables this window reads. It never prints a key:
        keys are stored as digests in the fleet keystore and cannot be read back out of it, which is
        the property that makes the keystore worth having.
        """
        if not self.endpoint:
            self.transcript.add("system", "no endpoint configured; start one with /serve")
            return
        self.transcript.add("system", f"base URL   {self.endpoint}")
        self.transcript.add("system", f"env        {ENV_BASE_URL}={self.endpoint}")
        self.transcript.add("system", f"           {ENV_MODEL}={self.model or 'local'}")
        if self.key_count:
            self.transcript.add(
                "system",
                f"           {ENV_API_KEY}=<your key>   "
                f"({self.key_count} issued; ForgeLoop stores digests and cannot show you the key)",
            )

    def _cmd_compact(self, _argument: str) -> None:
        """Free the context: drop the replayed conversation and clear the pane.

        It does not summarise. Summarising means asking a model to compress the history, which needs
        a model, costs a round trip, and produces a summary whose fidelity nobody checked — and
        which would then be replayed as if it were what was said. Dropping the history and saying
        exactly how much was dropped is the honest version of the same button.
        """
        turns = len(self.messages)
        rows = len(self.transcript)
        self.messages.clear()
        self.transcript.clear()
        self.transcript.add(
            "system",
            f"context cleared: {turns} messages and {rows} lines dropped. "
            "nothing was summarised — the history is gone, not compressed.",
        )

    def _cmd_quit(self, _argument: str) -> None:
        """Leave. Any server started elsewhere keeps running, exactly as the registry says."""
        self.running = False

    # -- chat ------------------------------------------------------------------------------------

    def _context(self) -> List[Dict[str, str]]:
        """The messages sent with this turn: the system prompt plus the tail of the conversation.
        The system prompt is prepended each time rather than stored in ``messages``, so trimming the
        tail can never trim it away."""
        tail = self.messages[-CONTEXT_MESSAGES:]
        return [{"role": "system", "content": CHAT_SYSTEM_PROMPT}] + tail

    def _chat(self, text: str) -> None:
        """One chat turn, streamed into the scrollback.

        The order here is the user-visible behaviour: the question is added and the frame is drawn
        BEFORE the request is made, so the screen shows what was asked while the model thinks rather
        than freezing on the previous frame. The reply is then appended chunk by chunk with a redraw
        at most every :attr:`redraw_interval` seconds, and one final redraw when the stream ends so
        the last token never waits for a tick.

        Every failure is reported in the transcript, in the error role, with the exception's own
        text: a connection refused, a 401 from a gateway expecting a key, a body that is not JSON. A
        chat pane that silently shows nothing after a question is a chat pane the user will retype
        into, twice, before concluding the program is broken.
        """
        self.transcript.add("user", text)
        if self.chat_client is None:
            self.transcript.add("error", NO_MODEL_MESSAGE)
            return

        self.messages.append({"role": "user", "content": text})
        self.transcript.start("model")
        self.write_frame()

        pieces: List[str] = []
        last = self.clock()
        try:
            for delta in self.chat_client.stream(self._context()):
                if not delta:
                    continue
                pieces.append(delta)
                self.transcript.append_delta(delta)
                now = self.clock()
                if now - last >= self.redraw_interval:
                    self.write_frame()
                    last = now
        except Exception as exc:  # noqa: BLE001 - every transport failure is reported, not raised
            self.transcript.close()
            self.transcript.add("error", f"the model endpoint failed: {exc.__class__.__name__}: {exc}")
            self.write_frame()
            return

        self.transcript.close()
        reply = "".join(pieces)
        if reply.strip():
            self.messages.append({"role": "assistant", "content": reply})
        else:
            self.transcript.add(
                "error",
                "the endpoint accepted the request and returned no text — "
                "check that a model is actually loaded behind it",
            )
        self.write_frame()

    # -- resize ----------------------------------------------------------------------------------

    def _install_winch(self) -> None:
        """Ask for ``SIGWINCH`` where it exists.

        Windows has no such signal — the console notifies nobody about a resize — so on Windows this
        installs nothing and the poll in :meth:`run` is the whole mechanism. Signals can also only
        be installed from the main thread, so a TUI hosted inside a worker thread quietly falls back
        to the poll rather than raising ``ValueError`` at startup.
        """
        handler = getattr(signal, "SIGWINCH", None)
        if handler is None or threading.current_thread() is not threading.main_thread():
            return
        try:
            self._prev_winch = signal.signal(handler, self._on_winch)
        except (ValueError, OSError):  # pragma: no cover - hosted in an unusual runtime
            self._prev_winch = None

    def _on_winch(self, *_args: Any) -> None:
        """The signal handler. It sets a flag and returns.

        Nothing is rendered here on purpose. A signal handler runs between bytecodes, possibly in
        the middle of building the very frame it would be redrawing, and writing to the stream from
        inside one is how a TUI produces a frame with another frame spliced through its middle.
        """
        self._resized = True

    def _remove_winch(self) -> None:
        handler = getattr(signal, "SIGWINCH", None)
        if handler is None or self._prev_winch is None:
            return
        try:
            signal.signal(handler, self._prev_winch)
        except (ValueError, OSError):  # pragma: no cover
            pass
        self._prev_winch = None

    def _size_changed(self) -> bool:
        """Has the terminal changed size since the last frame? Consumes the ``SIGWINCH`` flag."""
        resized, self._resized = self._resized, False
        current = self.size()
        if current != self._last_size:
            self._last_size = current
            return True
        return resized

    # -- the loop --------------------------------------------------------------------------------

    def run(self) -> int:
        """Read keys and redraw until something says stop. Returns the process exit code.

        The whole body is inside :class:`TerminalGuard`, so the alternate screen is left and the
        cursor is shown on every way out of this function — a return, an exception from a renderer,
        a ``KeyboardInterrupt`` from a SIGINT that arrived while the terminal was not in raw mode.
        ``KeyboardInterrupt`` is caught and turned into exit code 130, the shell's convention for
        "terminated by SIGINT", rather than allowed to print a traceback over a terminal that has
        just been restored.

        In raw mode SIGINT is not delivered at all: ctrl+c arrives as the character 0x03 and is
        handled by :meth:`_control_char`. Both paths therefore exist, they cover different states,
        and neither is redundant.

        The read is given :attr:`poll_interval` as a deadline rather than blocking. That deadline is
        the resize poll (see the module docstring) and it is also what stops a ``SIGWINCH`` that
        arrived during a blocking read from being noticed only at the next keystroke.
        """
        if self.reader is None:
            raise RuntimeError("App.run needs a KeyReader; pass reader= or use main()")
        with TerminalGuard(
            self.stream,
            alt_screen=self.alt_screen,
            hide_cursor=self.cursor_control,
            bracketed_paste=self.cursor_control,
        ):
            self._install_winch()
            try:
                # Inside the guard, deliberately: everything that can raise — the first size probe
                # included — must be on the protected side of it, or a failure before the first
                # frame leaves the terminal in whatever state it was already in.
                self._last_size = self.size()
                self.write_frame()
                while self.running:
                    key = self.reader.read_key(self.poll_interval)
                    if key is None:
                        if self._size_changed():
                            self.write_frame()
                        continue
                    if not self.handle_key(key):
                        break
                    self.write_frame()
            except KeyboardInterrupt:
                self.exit_code = 130
            finally:
                self._remove_winch()
        return self.exit_code


def _fit_row(row: str, columns: int) -> str:
    """Last-resort width net: never let a row be wider than the terminal.

    A row one column too wide wraps in the terminal and displaces every row below it, so the frame
    stops being as tall as it claims. Truncation loses characters, which is bad; wrapping loses the
    whole layout, which is worse. The same net ``screen.py`` puts under its own rows, applied to the
    rows this module builds.
    """
    return row if visible_len(row) <= columns else truncate_visible(row, columns)


def _fit_height(rows: List[str], height: int) -> List[str]:
    """Exactly ``height`` rows: the tail when there are too many, blank rows on TOP when too few.

    Padding at the top rather than the bottom is what keeps the input box against the bottom of the
    screen while the transcript grows upward into the space above it — the layout every terminal
    chat has, and the one where the thing you are typing does not move."""
    if len(rows) > height:
        return rows[-height:]
    return [""] * (height - len(rows)) + rows


# =================================================================================================
# Entry point
# =================================================================================================

def build_parser() -> argparse.ArgumentParser:
    """The command line for ``forgeloop tui``.

    Built as a function so the later wiring pass can either call :func:`main` with an argv or lift
    these arguments into a subparser of ``forgeloop/cli.py`` — a file this batch does not own —
    without either copy drifting from the other.
    """
    parser = argparse.ArgumentParser(
        prog="forgeloop tui",
        description="ForgeLoop's full-screen terminal UI.",
    )
    parser.add_argument("--no-alt-screen", action="store_true",
                        help="draw in the normal buffer; the frames stay in your scrollback")
    parser.add_argument("--plain", action="store_true",
                        help="no colour, ASCII glyphs, no alternate screen — conhost and log-safe")
    parser.add_argument("--once", action="store_true",
                        help="render one frame to stdout and exit; what a screenshot test runs")
    parser.add_argument("--no-color", action="store_true", help="keep the layout, drop the colour")
    parser.add_argument("--ascii", action="store_true",
                        help="ASCII wordmark, borders and cursor even where unicode would encode")
    parser.add_argument("--columns", type=int, default=None,
                        help="render at this width instead of the terminal's (for --once)")
    parser.add_argument("--lines", type=int, default=None,
                        help="render at this height instead of the terminal's (for --once)")
    parser.add_argument("--base-url", default=None,
                        help=f"OpenAI-compatible endpoint ending in /v1 (env {ENV_BASE_URL})")
    parser.add_argument("--model", default=None,
                        help=f"the model name to show and to send (env {ENV_MODEL})")
    parser.add_argument("--api-key", default=None,
                        help=f"bearer token for a gateway that requires one. PREFER "
                             f"{ENV_API_KEY}=<key>: a command line is readable by every process "
                             f"running as you, and your shell writes it to its history. Note this "
                             f"takes the KEY, unlike `forgeloop fleet serve --api-key`, which takes "
                             f"a key id")
    parser.add_argument("--version-label", default=f"v{_FORGELOOP_VERSION}",
                        help="the dim string under the wordmark's right edge")
    return parser


#: What :func:`_warn_key_on_command_line` says. Named so a test can assert on it without pinning
#: prose, and worded to match ``forgeloop fleet serve``'s refusal, because it is the same fact about
#: the same credential.
KEY_ON_COMMAND_LINE_WARNING: str = (
    "warning: --api-key put a credential on this command line, where every other process running "
    "as you can read it (/proc/<pid>/cmdline on Linux, one WMI call on Windows) and where your "
    f"shell has already written it to its history. Use {ENV_API_KEY}=<key> instead, and revoke this "
    "one with `forgeloop fleet key revoke <id>`."
)


def _warn_key_on_command_line(value: str) -> None:
    """Say out loud that ``--api-key <key>`` leaked the key. Never raises, never blocks.

    ``forgeloop fleet serve --api-key`` takes a key **ID** and *refuses* a key, with a paragraph
    explaining that a command line is public. This flag, on the same credential from the same
    keystore, takes the key itself — because a client has to have it, and the environment variable
    is the supported route. Two flags with one name and opposite meanings is already a trap; leaving
    the dangerous one silent would make it a quiet trap.

    A warning and not a refusal, deliberately. The flag is a documented interface of this batch, a
    client genuinely needs the value, and the leak has already happened by the time this runs —
    exiting non-zero would take away the user's session without un-leaking anything. What is
    actionable is "use the env var, and revoke that key", so that is what it says.

    Only fires on something key-SHAPED, using :func:`forgeloop.fleet.keys.looks_like_api_key` — the
    same predicate the CLI's refusal uses, so the two cannot drift. A placeholder like ``x`` against
    a gateway started with ``--no-auth`` is not a credential and gets no warning. If the keystore
    cannot be imported the warning is skipped rather than guessed at: the TUI must run against any
    OpenAI-compatible endpoint, ForgeLoop's or not."""
    try:
        from forgeloop.fleet.keys import looks_like_api_key
    except Exception:  # noqa: BLE001 - the TUI does not require the fleet to be importable
        return
    if looks_like_api_key(value):
        print(KEY_ON_COMMAND_LINE_WARNING, file=sys.stderr)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the TUI. The one function an integrator needs: ``forgeloop.tui.main(argv) -> int``.

    Three ways this returns without ever entering the loop, and all three are deliberate:

    * ``--once`` renders exactly one frame to stdout and returns 0. This is what makes a screenshot
      test possible in CI: with ``--columns``/``--lines`` the frame is a pure function of the
      arguments, so it can be compared against a golden file on a machine with no terminal at all.
    * **stdout is not a TTY** — a pipe, a file, a captured buffer — and the same thing happens. A
      full-screen UI on a pipe would otherwise write escape sequences nobody can see and then block
      forever on a stdin that will never produce a keystroke, which is the classic way a CLI hangs a
      build. Exit code 0, because printing the frame is a correct thing to have done.
    * **stdin is not a TTY**, for the same reason from the other side: there is nothing to read.

    ``--plain`` is the accessible/legacy path — a plain Windows conhost, a terminal with no colour,
    a session someone is going to copy out of — and it is a real path, not a degraded one: no
    colour, ASCII glyphs, no alternate screen. The LAYOUT is identical, because every width in this
    package is computed on plain text before anything is styled and every ASCII substitution is one
    column for one column. What it does not give up is cursor control, because that follows raw mode
    rather than the look: see the ``cursor_control`` argument below.
    """
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    out = sys.stdout

    plain = bool(args.plain)
    mode = ColorMode.NONE if (plain or args.no_color) else None
    ascii_only = True if (plain or args.ascii) else None

    base_url = args.base_url or os.environ.get(ENV_BASE_URL) or ""
    model = args.model or os.environ.get(ENV_MODEL) or None
    api_key = args.api_key or os.environ.get(ENV_API_KEY) or None
    if args.api_key:
        _warn_key_on_command_line(args.api_key)
    client = build_chat_client(base_url, model, api_key=api_key)

    def sized() -> Size:
        base = default_size()
        return Size(args.columns or base.columns, args.lines or base.lines)

    interactive = (
        not args.once
        and _isatty(out)
        and _isatty(getattr(sys, "stdin", None))
    )

    app = App(
        version=args.version_label,
        model=model if client is not None else None,
        endpoint=base_url or None,
        chat_client=client,
        stream=out,
        size_provider=sized,
        mode=mode,
        ascii_only=ascii_only,
        # Cursor control follows RAW MODE, not the look. An interactive session is in raw mode, and
        # in raw mode a bare LF advances a row without returning the carriage — so even --plain
        # needs CR-LF and the clear, or the frame walks diagonally off the right edge. What --plain
        # actually gives up is colour, block glyphs and the alternate screen.
        cursor_control=interactive,
        alt_screen=not args.no_alt_screen and not plain,
    )

    if not interactive:
        out.write(app.render() + "\n")
        out.flush()
        return 0

    source = input_mod.open_source(sys.stdin)
    with source as opened:  # raw mode on POSIX; a no-op on Windows. Restored either way.
        app.reader = KeyReader(opened)
        return app.run()


def _isatty(stream: Any) -> bool:
    """Is ``stream`` a terminal a human is sitting at? False for anything that cannot answer, which
    is the safe direction: a stream that does not know what it is gets the non-interactive path, and
    the non-interactive path cannot hang.

    Delegates to :func:`forgeloop.tui.theme.is_interactive_stream` rather than calling ``isatty()``
    here, because on Windows ``isatty()`` is True for ``NUL`` — it is a character device — and
    trusting it makes ``forgeloop.exe > NUL < NUL`` enter the alternate screen and block forever on
    a keystroke that cannot arrive. See that function for the mechanism and the measurement.
    """
    if stream is None:
        return False
    return is_interactive_stream(stream)


if __name__ == "__main__":  # pragma: no cover - module-as-script convenience
    raise SystemExit(main())
