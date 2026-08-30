"""Reading keys — the half of a TUI that has to be right on three operating systems at once.

Rendering a frame is arithmetic on a string; the test suite can prove it. Reading a key is a
conversation with a device driver, and it is where terminal UIs actually break. This module exists
to make that conversation small, injectable and reversible:

**Small.** Everything above this layer speaks :class:`Key` — a name, a character, and two modifier
flags. Nothing above this layer ever sees a ``0x1b``, a ``\\xe0`` prefix byte, or a CSI parameter
list. There is exactly one parser, and it is a pure function of a character stream.

**Injectable.** The character stream is a :class:`CharSource`: one method, ``read_char(timeout)``.
:class:`ScriptedSource` implements it from a list, so the whole parser — the Windows two-call
prefix, the ``ctrl+x`` chord, the chord's timeout, bracketed paste — is tested without a terminal,
without a subprocess and without a clock. The real sources (:class:`WindowsCharSource`,
:class:`PosixCharSource`) contain no parsing at all; they are the only code in the package that
touches a device, and they are correspondingly boring.

**Reversible.** A TUI that leaves the terminal in raw mode when it crashes is a TUI whose user has
to close the window: no echo, no line editing, no visible cursor, and ``reset`` unusable because
they cannot see what they are typing. :func:`raw_mode` therefore restores the saved ``termios``
attributes in a ``finally``, restores them even when ``tty.setraw`` itself is what raised, and is
tested for exactly those two cases against injected ``termios``/``tty`` doubles — so the restore
path has coverage on a Windows dev box where the real modules do not exist.

**The two-key chord.** The reference's keybindings are ``ctrl+x h``, ``ctrl+x m``, ``ctrl+x q`` —
a leader key followed by a letter. That shape is chosen (in :mod:`forgeloop.tui.commands`) because
a bare ``ctrl+<letter>`` collides with what the terminal itself has already claimed: ``ctrl+c``,
``ctrl+z``, ``ctrl+s``, ``ctrl+q``. A leader costs one extra keystroke and buys the whole alphabet.

The parser implements it as a two-state machine with **a timeout, not a block**. After the leader
it waits :data:`CHORD_TIMEOUT` for a second key. If one arrives and it is a letter, the pair
resolves to ``Key("chord", "h")``. If nothing arrives, the leader resolves to a plain
``ctrl+x`` — the UI does not sit there looking dead while someone works out why their keyboard
stopped. If something arrives that is *not* a letter, the leader resolves to ``ctrl+x`` and the
second key is pushed back and re-parsed from scratch, so ``ctrl+x`` followed by an arrow key
produces ``ctrl+x`` and then an arrow, not a swallowed arrow.

**Paste.** Two paths, and the difference is worth stating rather than papering over:

* Where the terminal supports **bracketed paste** (xterm, Windows Terminal, iTerm2, VS Code's
  terminal, ...), the application writes :data:`BRACKETED_PASTE_ON`, the terminal then wraps pasted
  text in ``ESC [ 200 ~`` / ``ESC [ 201 ~``, and this parser returns the whole thing as ONE
  ``Key("paste", text)``. A multi-line paste is then a single event whose ``char`` contains
  newlines, and the application decides what a newline means — which is the only way "paste four
  lines into the prompt" can avoid sending four separate turns.
* Where it does not — most importantly the :mod:`msvcrt` path below, because ``getwch`` reads the
  console's *translated key* stream and never sees the bracketing sequence at all — **paste arrives
  as ordinary characters**. There is no marker, no timing signal that can be trusted, and nothing
  this module can do to recover the distinction. The consequence is concrete and must be documented
  rather than discovered: pasting three lines into the input line types line one, presses Enter,
  types line two, presses Enter, and so on — three sent turns, not one three-line turn. That is a
  property of the console API, not a bug in the parser, and the honest fix (a Windows console input
  source built on ``ReadConsoleInputW`` with ``ENABLE_VIRTUAL_TERMINAL_INPUT``) is a different
  source class, not a change to this one.

Writing :data:`BRACKETED_PASTE_ON` unconditionally is nonetheless safe on both paths, which is why
the application does it without a platform test: where the terminal honours it the parser returns
one ``paste`` key, and where the source never sees the markers the request simply has no effect on
what arrives. There is no third outcome in which the markers reach the parser and are mistaken for
text — the parser recognises them wherever they turn up.

**What this module deliberately does not do.** It does not decide what a key *means* — no command
lookup, no editing. It does not own the terminal's lifetime; :func:`raw_mode` is a context manager
the application enters, so the application's ``finally`` is the one that runs. And it never guesses
at a key it did not recognise: an unparsed sequence comes back as ``Key("unknown")`` carrying the
raw characters, which shows up in a debug view rather than as a mystery action.
"""
from __future__ import annotations

import os
import sys
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Deque, Iterator, List, Optional, Protocol, Sequence

__all__ = [
    "Key",
    "CharSource",
    "ScriptedSource",
    "WindowsCharSource",
    "PosixCharSource",
    "KeyReader",
    "TIMEOUT",
    "EOF",
    "CHORD_LEADER",
    "CHORD_TIMEOUT",
    "ESCAPE_TIMEOUT",
    "WINDOWS_POLL_INTERVAL",
    "MAX_PASTE_CHARS",
    "BRACKETED_PASTE_ON",
    "BRACKETED_PASTE_OFF",
    "KEY_NAMES",
    "raw_mode",
    "open_source",
    "chord_string",
]


# =================================================================================================
# Constants — every one of them a stated prior
# =================================================================================================

#: The chord leader, as the byte a terminal actually delivers: ``ctrl+x`` is 0x18 (ASCII CAN).
#: :data:`forgeloop.tui.commands.LEADER` is the same key spelled for a human.
CHORD_LEADER = "\x18"

#: How long the parser waits for the second key of a chord, in seconds.
#:
#: A **documented prior, not a measurement.** The bound it has to respect at the bottom is human:
#: someone reaching for the ``h`` in ``ctrl+x h`` takes a couple of hundred milliseconds, and a
#: timeout under that would break the chord for anyone who is not already fluent in it. The bound at
#: the top is also human: an accidental ``ctrl+x`` must resolve into *something visible* before the
#: user concludes the program has hung, and a second of no response is already long enough to
#: prompt a second keypress. One second sits between those two and errs toward the slower typist,
#: because the cost of the two errors is not symmetric — a chord that misses is a wrong action, and
#: a leader that resolves late is a small pause.
CHORD_TIMEOUT = 1.0

#: How long the parser waits, after an ``ESC``, for the rest of an escape sequence — in seconds.
#:
#: Also a prior, and it separates two cases that are genuinely distinguishable by timing and by
#: nothing else. When a terminal reports an arrow key it writes ``ESC [ A`` as one burst; the three
#: characters are in the same read from the driver and arrive microseconds apart. When a human
#: presses ``Esc`` and then ``a``, the gap is a tenth of a second at the very fastest. 50 ms is
#: comfortably above the first and comfortably below the second.
#:
#: The honest limit: over a slow or congested link — ssh on a bad connection, a serial console — a
#: sequence's bytes *can* straddle the window, and then an arrow key is read as ``Esc`` followed by
#: ``[`` and ``A``. Every terminal application that reads raw escape sequences has this failure
#: mode; the alternative (wait indefinitely for a sequence that may never come) makes a bare ``Esc``
#: unusable, which is worse.
ESCAPE_TIMEOUT = 0.05

#: Seconds between :func:`msvcrt.kbhit` polls when a Windows read is given a deadline.
#:
#: :mod:`msvcrt` offers a blocking read and a non-blocking "is anything there" and nothing between,
#: so a bounded read is a poll loop. 10 ms is a prior chosen for two reasons: it is an order of
#: magnitude below the ~100 ms at which a person perceives input lag, so the latency it adds is
#: invisible; and at 100 wakeups a second the loop's cost is nil next to the redraw it is waiting to
#: trigger. It is not tuned against a measurement, and it does not need to be — anything in the
#: 1-20 ms range would behave identically.
WINDOWS_POLL_INTERVAL = 0.01

#: Upper bound on the characters absorbed by one bracketed paste, as a safety valve.
#:
#: The terminal promises to close a paste with ``ESC [ 201 ~``. If it does not — a terminal bug, a
#: connection that dropped mid-paste, a source that lied — the reader would otherwise consume
#: characters until the process died. A million characters is far more than any plausible paste into
#: a prompt and small enough to stay bounded memory. On hitting it the paste is returned with what
#: was read; the text is not silently truncated to nothing.
MAX_PASTE_CHARS = 1_000_000

#: Ask the terminal to bracket pasted text. The application writes this on entry, and
#: :data:`BRACKETED_PASTE_OFF` on exit, in the same ``finally`` that leaves the alternate screen —
#: leaving a terminal in bracketed-paste mode makes every later paste in that window print the
#: markers as literal text.
BRACKETED_PASTE_ON = "\x1b[?2004h"

#: Turn bracketed paste back off. See :data:`BRACKETED_PASTE_ON`.
BRACKETED_PASTE_OFF = "\x1b[?2004l"

#: Every ``Key.name`` this parser can produce. Exposed so a test can assert the set is closed rather
#: than checking the names it happened to think of, and so a consumer's dispatch table can be
#: checked against it.
KEY_NAMES = frozenset({
    "char", "enter", "backspace", "tab", "escape",
    "up", "down", "left", "right",
    "home", "end", "delete", "insert", "pageup", "pagedown",
    "chord", "paste", "eof", "unknown",
})


class _Sentinel:
    """A named singleton. Two of these exist (:data:`TIMEOUT`, :data:`EOF`) and both are compared by
    identity, so a source can signal "nothing arrived" and "the stream is finished" without either
    of them colliding with a real character — including the genuinely readable ``"\\x00"``, which is
    exactly the byte Windows uses as a special-key prefix and would be catastrophic to confuse with
    end-of-input."""

    __slots__ = ("_name",)

    def __init__(self, name: str) -> None:
        self._name = name

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return self._name


#: Returned by :meth:`CharSource.read_char` when the deadline passed with no character available.
TIMEOUT = _Sentinel("TIMEOUT")

#: Returned by :meth:`CharSource.read_char` when the input stream has ended — the pipe closed, the
#: script ran out, the user pressed ctrl+d on an empty line. Distinct from :data:`TIMEOUT`, because
#: one means "ask again" and the other means "stop asking".
EOF = _Sentinel("EOF")


# =================================================================================================
# The parsed key
# =================================================================================================

@dataclass(frozen=True, slots=True)
class Key:
    """One key press, after parsing.

    Frozen because a key is a fact about something that already happened; a handler that mutated one
    would be editing history, and the same object may be examined by several dispatch layers.
    Slotted because the loop allocates one per keystroke and there is no reason to carry a
    ``__dict__``.

    ``name``  one of :data:`KEY_NAMES`. ``"char"`` means an ordinary character is in ``char``;
              every other value is a named key and ``char`` carries whatever is specific to it.
    ``char``  the character for ``name == "char"``; the chord's letter for ``"chord"``; the whole
              pasted text for ``"paste"``; the raw, unrecognised characters for ``"unknown"``;
              empty otherwise.
    ``ctrl``  the control modifier. Note that ``ctrl+m``, ``ctrl+i`` and ``ctrl+h`` are NOT
              reachable: the terminal delivers them as 0x0d, 0x09 and 0x08, which are Enter, Tab and
              Backspace, and no software on this side of the driver can tell them apart. That is a
              property of ASCII, stated here so nobody spends an afternoon binding ``ctrl+m``.
    ``alt``   the alt/meta modifier, which terminals report as an ``ESC`` prefix.
    """

    name: str
    char: str = ""
    ctrl: bool = False
    alt: bool = False

    @property
    def is_char(self) -> bool:
        """True for an ordinary, unmodified printable character — the only kind a line editor
        inserts. A ``ctrl``- or ``alt``-modified character is a command, not text, and answering
        False here is what keeps ``alt+f`` from typing an ``f``."""
        return self.name == "char" and not self.ctrl and not self.alt and bool(self.char)

    @property
    def is_chord(self) -> bool:
        """True for a completed two-key chord; ``char`` is its final letter."""
        return self.name == "chord"

    def chord(self, leader: str = "ctrl+x") -> str:
        """This key as a chord string, e.g. ``"ctrl+x h"`` — the exact spelling
        :func:`forgeloop.tui.commands.by_keybinding` matches against. Empty for a key that is not a
        chord, so a caller can test the string rather than the name."""
        return f"{leader} {self.char}" if self.is_chord else ""

    def __str__(self) -> str:
        """A human spelling, for a status line or a debug view: ``ctrl+a``, ``alt+f``, ``up``,
        ``ctrl+x h``."""
        if self.name == "chord":
            return self.chord()
        prefix = ("ctrl+" if self.ctrl else "") + ("alt+" if self.alt else "")
        if self.name == "char":
            return prefix + (self.char if self.char != " " else "space")
        return prefix + self.name


def chord_string(letter: str, leader: str = "ctrl+x") -> str:
    """``chord_string("h")`` -> ``"ctrl+x h"``. One place that knows the spelling, so the parser and
    the command registry cannot drift apart over a space."""
    return f"{leader} {letter}"


# =================================================================================================
# Character sources
# =================================================================================================

class CharSource(Protocol):
    """Where characters come from. One method, and the seam the whole module is built around.

    ``read_char(timeout)`` returns ONE character, or :data:`TIMEOUT` if ``timeout`` seconds passed
    with nothing available, or :data:`EOF` if the stream has ended. ``timeout=None`` means block
    until something arrives (or the stream ends) — a blocking read never returns :data:`TIMEOUT`.

    One character, not a buffer, because the parser's state machine is defined on characters and a
    source that returned "whatever was available" would push the buffering problem up into the
    parser where it would have to be solved again for every platform.
    """

    def read_char(self, timeout: Optional[float] = None) -> Any: ...


class ScriptedSource:
    """A :class:`CharSource` backed by a list. The reason every test in this area is hermetic.

    The script is a sequence of single characters, multi-character strings (expanded into their
    characters, so ``"\\x1b[A"`` can be written as one readable item), and the :data:`TIMEOUT`
    sentinel where the test wants a deadline to expire.

    :data:`TIMEOUT` in the script is honoured only by a **bounded** read: a blocking read
    (``timeout=None``) cannot time out by definition, so it steps over the sentinel and returns the
    next real character. That asymmetry is not a convenience — it is what lets one script drive both
    the chord timeout (a bounded read) and the ordinary key loop (which may block) without the test
    having to know which reads the parser chose to bound.

    When the script is exhausted every further read returns :data:`EOF`, which is what a closed pipe
    does, so a loop driven by a script terminates the same way a loop driven by a real terminal does
    rather than by running off the end of a list.
    """

    def __init__(self, script: Sequence[Any] = ()) -> None:
        self._queue: Deque[Any] = deque()
        self.extend(script)
        #: Every timeout value the parser asked for, in order. Tests assert on this to prove the
        #: chord path used :data:`CHORD_TIMEOUT` and the escape path used :data:`ESCAPE_TIMEOUT` —
        #: which is the difference between "the timeout constant exists" and "the timeout is used".
        self.timeouts: List[Optional[float]] = []

    def extend(self, script: Sequence[Any]) -> None:
        """Append more script. Strings are expanded per character; sentinels are appended whole."""
        for item in script:
            if isinstance(item, str):
                self._queue.extend(item)
            else:
                self._queue.append(item)

    @property
    def remaining(self) -> int:
        """How many script items are unread. A test asserting the parser consumed exactly what it
        should have consumed checks this rather than reaching into the deque."""
        return len(self._queue)

    def read_char(self, timeout: Optional[float] = None) -> Any:
        self.timeouts.append(timeout)
        while self._queue:
            item = self._queue.popleft()
            if item is TIMEOUT:
                if timeout is None:
                    continue  # a blocking read cannot time out; step over the marker
                return TIMEOUT
            if item is EOF:
                self._queue.appendleft(EOF)  # EOF is sticky, exactly like a closed pipe
                return EOF
            return item
        return EOF


class WindowsCharSource:
    """Characters from the Windows console via :mod:`msvcrt`.

    ``msvcrt.getwch`` reads one *wide* character from the console without echoing it and without
    waiting for a newline — which is the whole of what raw mode buys on POSIX, already done, with no
    console mode to save and therefore nothing to restore. That asymmetry is why this class has no
    ``__enter__``/``__exit__`` that do anything: there is no state to leak.

    A bounded read is a poll, because :mod:`msvcrt` has exactly two primitives — a blocking
    ``getwch`` and a non-blocking ``kbhit`` — and nothing that takes a deadline. See
    :data:`WINDOWS_POLL_INTERVAL`.

    ``msvcrt`` and ``sleep`` are injected so the poll loop's arithmetic can be tested on any
    platform against a double, rather than being the one path nobody runs until it is in front of a
    user.
    """

    def __init__(
        self,
        msvcrt_mod: Any = None,
        *,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if msvcrt_mod is None:  # pragma: no cover - import path exercised only on Windows
            import msvcrt as msvcrt_mod  # type: ignore[no-redef]
        self._msvcrt = msvcrt_mod
        self._sleep = sleep
        self._clock = clock

    def __enter__(self) -> "WindowsCharSource":
        return self

    def __exit__(self, *exc: Any) -> bool:
        return False

    def read_char(self, timeout: Optional[float] = None) -> Any:
        if timeout is None:
            return self._getwch()
        deadline = self._clock() + max(0.0, timeout)
        while True:
            if self._msvcrt.kbhit():
                return self._getwch()
            if self._clock() >= deadline:
                return TIMEOUT
            self._sleep(WINDOWS_POLL_INTERVAL)

    def _getwch(self) -> Any:
        """One character, or :data:`EOF`.

        ``getwch`` returns ``"\\x04"`` for ctrl+d and ``"\\x1a"`` for ctrl+z; neither is end of
        input at this layer (ctrl+z is the console's own EOF only in *cooked* mode, and ctrl+d means
        nothing to Windows at all), so both are passed through as control characters and it is the
        application that decides ctrl+d on an empty line means "quit". A genuine failure of the read
        — a console handle that went away — is reported as :data:`EOF`, because a source that raises
        into the middle of a parse leaves the parser holding a half-consumed sequence.
        """
        try:
            ch = self._msvcrt.getwch()
        except (OSError, ValueError):  # pragma: no cover - a detached console
            return EOF
        return ch if ch else EOF


class PosixCharSource:
    """Characters from a POSIX terminal file descriptor, in raw mode, decoded incrementally.

    Three things this does that a naive ``sys.stdin.read(1)`` does not:

    * **Raw mode**, entered on ``__enter__`` and restored on ``__exit__`` via :func:`raw_mode`, so
      keys arrive per keystroke instead of per line and are not echoed twice (once by the driver,
      once by our own redraw).
    * **A bounded read**, via :func:`select.select`, which is what makes both the chord timeout and
      the Windows-less resize poll possible without a thread.
    * **Incremental UTF-8 decoding.** A raw descriptor yields BYTES, and a character outside ASCII
      is two to four of them. Reading one byte and calling it a character corrupts every accented
      letter, every CJK character and every emoji — and it corrupts them *silently*, producing
      mojibake that looks like a font problem. An incremental decoder is fed one byte at a time and
      asked for a character; it returns nothing until the sequence is complete.

    ``termios``, ``tty``, ``select`` and the read function are injected for the same reason as in
    :class:`WindowsCharSource`: the module has to be testable where those modules do not exist.
    """

    def __init__(
        self,
        fd: Optional[int] = None,
        *,
        termios_mod: Any = None,
        tty_mod: Any = None,
        select_mod: Any = None,
        read: Optional[Callable[[int, int], bytes]] = None,
        encoding: str = "utf-8",
    ) -> None:
        if fd is None:  # pragma: no cover - depends on a real stdin
            fd = sys.stdin.fileno()
        self.fd = fd
        self._termios = termios_mod
        self._tty = tty_mod
        self._select = select_mod
        self._read = read if read is not None else os.read
        import codecs  # local: only this class needs it

        self._decoder = codecs.getincrementaldecoder(encoding)(errors="replace")
        self._restore: Optional[Callable[[], None]] = None

    def __enter__(self) -> "PosixCharSource":
        self._restore = _enter_raw(self.fd, termios_mod=self._termios, tty_mod=self._tty)
        return self

    def __exit__(self, *exc: Any) -> bool:
        restore, self._restore = self._restore, None
        if restore is not None:
            restore()
        return False

    def _selector(self) -> Any:
        if self._select is None:  # pragma: no cover - import path
            import select as select_mod

            self._select = select_mod
        return self._select

    def read_char(self, timeout: Optional[float] = None) -> Any:
        """One decoded character.

        The loop is per BYTE, and it deliberately does not re-arm the timeout for the continuation
        bytes of a multi-byte character: once the first byte of a sequence has arrived the rest are
        already in the driver's buffer, and treating a partial character as a timeout would hand the
        parser half a code point.
        """
        while True:
            if timeout is not None:
                ready, _, _ = self._selector().select([self.fd], [], [], timeout)
                if not ready:
                    return TIMEOUT
            try:
                data = self._read(self.fd, 1)
            except (OSError, ValueError):  # pragma: no cover - descriptor closed under us
                return EOF
            if not data:
                return EOF
            text = self._decoder.decode(data)
            if text:
                return text[0]
            timeout = None  # mid-character: the remaining bytes are already there


# =================================================================================================
# Raw mode — the restore path
# =================================================================================================

def _enter_raw(
    fd: int, *, termios_mod: Any = None, tty_mod: Any = None
) -> Callable[[], None]:
    """Put ``fd`` into raw mode and return the callable that puts it back.

    Split out from :func:`raw_mode` so that a class holding a descriptor for the length of a session
    (:class:`PosixCharSource`) and a caller wrapping a block (:func:`raw_mode`) share one
    implementation of the part that matters — the saved attributes and the restore.

    The ordering is the whole point. ``tcgetattr`` runs FIRST and its result is captured BEFORE
    ``setraw`` is attempted, so a ``setraw`` that fails half way through — it issues its own
    ``tcsetattr``, which can leave some flags applied — is still recoverable. If ``setraw`` raises,
    the attributes are restored here and the exception is re-raised: the caller gets the failure and
    the terminal gets its settings back, rather than one or the other.
    """
    if termios_mod is None:  # pragma: no cover - import path, POSIX only
        import termios as termios_mod  # type: ignore[no-redef]
    if tty_mod is None:  # pragma: no cover
        import tty as tty_mod  # type: ignore[no-redef]

    saved = termios_mod.tcgetattr(fd)

    def restore() -> None:
        """Restore the saved attributes. Never raises: this runs in a ``finally``, often while
        another exception is propagating, and an error here would replace the exception the user
        needs to read with one about a descriptor. A restore that cannot happen — the terminal is
        already gone — has nothing to save anyway."""
        try:
            termios_mod.tcsetattr(fd, termios_mod.TCSADRAIN, saved)
        except Exception:  # noqa: BLE001 - see the docstring
            pass

    try:
        tty_mod.setraw(fd)
    except BaseException:
        restore()
        raise
    return restore


@contextmanager
def raw_mode(fd: int, *, termios_mod: Any = None, tty_mod: Any = None) -> Iterator[None]:
    """Run a block with ``fd`` in raw mode, restoring the previous attributes unconditionally.

    ``TCSADRAIN`` rather than ``TCSANOW`` on the way out: it lets the bytes already queued for the
    terminal — the escape sequence that leaves the alternate screen and shows the cursor, most
    importantly — drain before the settings change underneath them.

    The ``finally`` is the entire contract. It runs on a normal exit, on an exception, on
    ``KeyboardInterrupt``, and on ``SystemExit``, which is why the restore is not attached to a
    handler for any particular one of them. What it cannot survive is ``SIGKILL`` or a hard process
    crash; nothing in-process can, and the recovery for that is ``stty sane``.
    """
    restore = _enter_raw(fd, termios_mod=termios_mod, tty_mod=tty_mod)
    try:
        yield
    finally:
        restore()


def open_source(stream: Any = None) -> CharSource:
    """The right :class:`CharSource` for this machine, unopened.

    Windows gets :class:`WindowsCharSource` (nothing to enter, nothing to restore); everything else
    gets :class:`PosixCharSource` bound to ``stream``'s descriptor, which the caller must use as a
    context manager so raw mode is entered and left. Chosen on ``os.name`` rather than
    ``sys.platform`` because the question is which console API exists, and ``os.name == "nt"`` is
    exactly that question.

    Raises ``OSError`` when ``stream`` has no file descriptor — a pipe, a ``StringIO``, a captured
    stdout. That is the correct place for the failure: an application that reached here with a pipe
    has skipped its own non-TTY guard, and the alternative (a source that returns EOF forever) would
    turn a wiring mistake into a UI that starts and immediately exits for no visible reason.
    """
    if os.name == "nt":  # pragma: no cover - platform branch
        return WindowsCharSource()
    target = sys.stdin if stream is None else stream  # pragma: no cover
    return PosixCharSource(target.fileno())  # pragma: no cover


# =================================================================================================
# The parser
# =================================================================================================

# Control characters that have a NAME. Dispatched before the generic ctrl+letter rule, because the
# terminal gives us one byte for both and the named meaning is the one every keyboard prints on the
# keycap: 0x0d is Enter (not ctrl+m), 0x09 is Tab (not ctrl+i), 0x08 is Backspace (not ctrl+h).
_NAMED_CONTROL = {
    "\r": Key("enter"),
    "\n": Key("enter"),
    "\t": Key("tab"),
    "\x08": Key("backspace"),
    "\x7f": Key("backspace"),
}

# ``ESC [`` final byte -> key, for the sequences with no numeric parameter.
_CSI_FINAL = {
    "A": "up", "B": "down", "C": "right", "D": "left",
    "H": "home", "F": "end",
}

# ``ESC [ <n> ~`` -> key. The duplicates are real: 1 and 7 are both Home and 4 and 8 are both End,
# because xterm and the VT220 disagreed and both spellings survive in terminals shipping today.
_CSI_TILDE = {
    1: "home", 2: "insert", 3: "delete", 4: "end",
    5: "pageup", 6: "pagedown", 7: "home", 8: "end",
}

# ``ESC O <final>`` — "SS3", what a terminal in application-cursor-key mode sends for the arrows and
# the Home/End cluster. A TUI that only parses the CSI forms works until someone's terminal (or
# their tmux) turns that mode on, and then the arrow keys type letters.
_SS3_FINAL = {
    "A": "up", "B": "down", "C": "right", "D": "left",
    "H": "home", "F": "end",
}

# The Windows two-call table: ``getwch`` returns "\x00" or "\xe0" and the NEXT call returns the scan
# code below. Two prefixes, not one, and which arrives depends on the key and the keyboard layout —
# the extended (grey) keys report 0xe0 and the numeric-keypad forms report 0x00 — so both must be
# accepted for the same scan code or the arrows work on one machine and not another.
_WINDOWS_SPECIAL = {
    "H": Key("up"), "P": Key("down"), "K": Key("left"), "M": Key("right"),
    "G": Key("home"), "O": Key("end"),
    "R": Key("insert"), "S": Key("delete"),
    "I": Key("pageup"), "Q": Key("pagedown"),
    # ctrl+arrow and ctrl+Home/End, which conhost reports as their own scan codes rather than as a
    # modifier on the plain key.
    "s": Key("left", ctrl=True), "t": Key("right", ctrl=True),
    "\x8d": Key("up", ctrl=True), "\x91": Key("down", ctrl=True),
    "w": Key("home", ctrl=True), "u": Key("end", ctrl=True),
    "\x93": Key("delete", ctrl=True),
}

# CSI modifier parameter -> (shift, alt, ctrl). The wire value is a 1-based bitmask: subtract one and
# bit 0 is shift, bit 1 is alt, bit 2 is ctrl. Shift is parsed and then dropped, because
# :class:`Key` has no shift flag: for a printable character shift is already in the character, and
# for a named key ForgeLoop binds nothing to shift. Parsing it anyway is what stops ``ESC [ 1 ; 6 C``
# (shift+ctrl+right) from falling through to ``unknown``.
def _modifiers(param: int) -> tuple:
    bits = max(0, param - 1)
    return (bool(bits & 1), bool(bits & 2), bool(bits & 4))


class KeyReader:
    """Turns a character stream into :class:`Key` events. The one parser in the package.

    Holds two small pieces of state and no others:

    * ``_pending`` — keys already parsed but not yet handed out. Needed because one *read* can
      produce two *keys*: an EOF discovered while waiting for the second half of a chord has to be
      delivered after the ``ctrl+x`` it interrupted, not instead of it.
    * ``_pushback`` — one character read but not consumed. Needed because a chord that turns out not
      to be a chord must re-parse its second character from the top, and that character may itself
      be the start of a multi-character sequence.

    Both are strictly bounded (one queue entry, one character), so the reader cannot accumulate a
    backlog that outlives the keystroke that created it.
    """

    def __init__(
        self,
        source: CharSource,
        *,
        chord_leader: str = CHORD_LEADER,
        chord_timeout: float = CHORD_TIMEOUT,
        escape_timeout: float = ESCAPE_TIMEOUT,
        bracketed_paste: bool = True,
        windows_special: Optional[bool] = None,
    ) -> None:
        self.source = source
        self.chord_leader = chord_leader
        self.chord_timeout = chord_timeout
        self.escape_timeout = escape_timeout
        self.bracketed_paste = bracketed_paste
        #: Whether ``\\x00``/``\\xe0`` begin a two-call special key. Platform-gated, and the gate is
        #: not optional: ``\\xe0`` is also U+00E0, the letter ``à``. On a UTF-8 POSIX terminal that
        #: character arrives as itself, and a parser that always treated it as a prefix would eat
        #: the next keystroke every time a French speaker typed a word. Defaults to the platform and
        #: is overridable so a test can drive the Windows path anywhere.
        self.windows_special = (os.name == "nt") if windows_special is None else windows_special
        self._pending: Deque[Key] = deque()
        self._pushback: Optional[str] = None

    # -- character plumbing ----------------------------------------------------------------------

    def _next_char(self, timeout: Optional[float] = None) -> Any:
        """The next character, honouring the pushback slot first. A pushed-back character is already
        in hand, so it is returned regardless of ``timeout`` — a deadline governs waiting for the
        device, and there is nothing to wait for."""
        if self._pushback is not None:
            ch, self._pushback = self._pushback, None
            return ch
        return self.source.read_char(timeout)

    def _push_back(self, ch: str) -> None:
        if self._pushback is not None:  # pragma: no cover - a parser bug, not an input
            raise RuntimeError("KeyReader pushback slot is already occupied")
        self._pushback = ch

    # -- the public read -------------------------------------------------------------------------

    def read_key(self, timeout: Optional[float] = None) -> Optional[Key]:
        """The next key, or ``None`` if ``timeout`` seconds passed with nothing to report.

        ``None`` rather than a ``Key("timeout")`` because a timeout is not something the user did:
        the application's loop uses it to check the terminal size and redraw, and giving it a name
        in :data:`KEY_NAMES` would invite a handler to bind it.

        End of input is a real event and does get a name — ``Key("eof")`` — because "the pipe
        closed" and "nothing happened yet" call for opposite responses and a loop that confused them
        would either spin forever or quit on an idle second.
        """
        if self._pending:
            return self._pending.popleft()
        ch = self._next_char(timeout)
        if ch is TIMEOUT:
            return None
        if ch is EOF:
            return Key("eof")
        return self._dispatch(ch)

    def keys(self, timeout: Optional[float] = None) -> Iterator[Key]:
        """Keys until end of input, as an iterator. Timeouts are skipped rather than yielded, so a
        caller that wants them uses :meth:`read_key` directly; a caller that just wants keystrokes
        gets a clean ``for key in reader.keys():``. The ``eof`` key IS yielded before the iterator
        stops, so a loop can act on it (save, warn) rather than discovering the loop merely ended.
        """
        while True:
            key = self.read_key(timeout)
            if key is None:
                continue
            yield key
            if key.name == "eof":
                return

    # -- the state machine -----------------------------------------------------------------------

    def _dispatch(self, ch: str) -> Key:
        """One character in, one key out (with anything extra queued in ``_pending``).

        The order of these branches is the parse, and each earlier branch is a character the later
        branches would otherwise claim: the chord leader is a control character, the named controls
        are control characters, and the Windows prefixes are ``\\x00``/``\\xe0`` which the generic
        rules would turn into nonsense.
        """
        if ch == self.chord_leader:
            return self._read_chord()
        named = _NAMED_CONTROL.get(ch)
        if named is not None:
            return named
        if ch == "\x1b":
            return self._read_escape()
        if self.windows_special and ch in ("\x00", "\xe0"):
            return self._read_windows_special(ch)
        code = ord(ch)
        if code < 0x20:
            # 0x00..0x1f, minus the named ones handled above. The ASCII table read backwards, not a
            # convention this module invented: ctrl+a is 0x01 ... ctrl+z is 0x1a, so adding 0x60
            # recovers the letter; ctrl+@ is 0x00 and ctrl+\ ] ^ _ are 0x1c-0x1f, so those five add
            # 0x40 instead. Getting the second group wrong turns ctrl+@ into a backtick, which is
            # the kind of bug that only ever shows up as "sometimes it types a stray character".
            if code == 0 or 0x1c <= code <= 0x1f:
                return Key("char", chr(code + 0x40), ctrl=True)
            return Key("char", chr(code + 0x60), ctrl=True)
        return Key("char", ch)

    def _read_chord(self) -> Key:
        """The two-key chord, with its timeout. See the module docstring.

        Three outcomes, and each is a different thing the user did:

        * a letter within :data:`CHORD_TIMEOUT` -> the chord fired;
        * nothing within the timeout -> they pressed ``ctrl+x`` and stopped, so ``ctrl+x`` is what
          happened, and the UI must say so rather than wait;
        * something that is not a letter -> ``ctrl+x`` happened AND so did that key, in that order,
          so the second character is pushed back to be parsed from the top.

        End of input while waiting is the third case with the queue instead of the pushback slot:
        the ``ctrl+x`` is returned now and ``eof`` is delivered next, so no event is lost.
        """
        nxt = self._next_char(self.chord_timeout)
        bare = Key("char", "x", ctrl=True)
        if nxt is TIMEOUT:
            return bare
        if nxt is EOF:
            self._pending.append(Key("eof"))
            return bare
        if len(nxt) == 1 and nxt.isascii() and nxt.isalpha():
            return Key("chord", nxt.lower())
        self._push_back(nxt)
        return bare

    def _read_escape(self) -> Key:
        """``ESC``, and whatever it turned out to be the start of.

        Four outcomes: a bare Escape (nothing followed within :data:`ESCAPE_TIMEOUT`), a CSI
        sequence (``ESC [``), an SS3 sequence (``ESC O``), or an alt-modified key (anything else,
        because that is exactly how terminals encode alt — as an ``ESC`` prefix).

        ``ESC`` followed by another ``ESC`` is reported as a bare Escape with the second one pushed
        back, so holding Escape produces one event per press rather than an ``alt+Esc`` nobody
        pressed.
        """
        nxt = self._next_char(self.escape_timeout)
        if nxt is TIMEOUT:
            return Key("escape")
        if nxt is EOF:
            self._pending.append(Key("eof"))
            return Key("escape")
        if nxt == "[":
            return self._read_csi()
        if nxt == "O":
            return self._read_ss3()
        if nxt == "\x1b":
            self._push_back(nxt)
            return Key("escape")
        if len(nxt) == 1 and ord(nxt) >= 0x20 and nxt != "\x7f":
            return Key("char", nxt, alt=True)
        # An alt-modified control character (alt+ctrl+a and friends). Parse the control part with
        # the ordinary rules and add the alt flag, rather than reporting `unknown` for a chord that
        # is perfectly well-formed.
        inner = self._dispatch(nxt)
        return Key(inner.name, inner.char, ctrl=inner.ctrl, alt=True)

    def _read_csi(self) -> Key:
        """``ESC [ <params> <final>``.

        Reads parameter and intermediate bytes until a final byte in ``@``-``~`` arrives, which is
        the ECMA-48 rule and therefore terminates every well-formed sequence including the ones this
        parser has never heard of. An unknown sequence is CONSUMED and reported as
        ``Key("unknown")`` carrying its raw text: consuming it is what stops its tail leaking out as
        a burst of typed characters, and reporting it is what makes an unhandled key debuggable
        instead of invisible.

        Reads here are blocking. A CSI sequence's bytes are written by the terminal in one go, so
        the wait is for something already sent; bounding it would only add a way to split a sequence
        that was never going to be split. End of input mid-sequence ends the sequence.
        """
        raw: List[str] = []
        while True:
            ch = self._next_char()
            if ch is EOF or ch is TIMEOUT:
                self._pending.append(Key("eof"))
                return Key("unknown", "\x1b[" + "".join(raw))
            raw.append(ch)
            if "@" <= ch <= "~":
                break
            if len(raw) > 32:  # a runaway sequence; nothing legitimate is this long
                return Key("unknown", "\x1b[" + "".join(raw))

        final = raw[-1]
        body = "".join(raw[:-1])
        params = _parse_params(body)

        if self.bracketed_paste and final == "~" and params and params[0] == 200:
            return self._read_paste()

        shift, alt, ctrl = _modifiers(params[1]) if len(params) >= 2 else (False, False, False)
        del shift  # parsed to be consumed, not stored; see _modifiers

        name = _CSI_FINAL.get(final)
        if name is not None:
            return Key(name, ctrl=ctrl, alt=alt)
        if final == "~" and params:
            name = _CSI_TILDE.get(params[0])
            if name is not None:
                return Key(name, ctrl=ctrl, alt=alt)
        return Key("unknown", "\x1b[" + body + final)

    def _read_ss3(self) -> Key:
        """``ESC O <final>`` — application cursor keys. One character, no parameters."""
        ch = self._next_char()
        if ch is EOF or ch is TIMEOUT:
            self._pending.append(Key("eof"))
            return Key("unknown", "\x1bO")
        name = _SS3_FINAL.get(ch)
        return Key(name) if name else Key("unknown", "\x1bO" + ch)

    def _read_paste(self) -> Key:
        """Everything up to ``ESC [ 201 ~``, as one ``Key("paste", text)``.

        The scan is character-by-character against the six-character terminator rather than a buffer
        search, because the terminator can straddle any read and a search that only looked at the
        current chunk would miss it. Pasted text containing the terminator's own prefix (a document
        about escape sequences, say) is handled correctly for the same reason: a partial match that
        fails is emitted as ordinary text.

        Bounded by :data:`MAX_PASTE_CHARS`, and terminated by end of input, so a terminal that never
        closes the bracket costs one bounded read rather than the process.
        """
        terminator = "\x1b[201~"
        out: List[str] = []
        match = 0
        while len(out) < MAX_PASTE_CHARS:
            ch = self._next_char()
            if ch is EOF or ch is TIMEOUT:
                self._pending.append(Key("eof"))
                break
            if ch == terminator[match]:
                match += 1
                if match == len(terminator):
                    break
                continue
            if match:
                # The partial match was ordinary text after all. Re-emit what was held back, then
                # reconsider this character as a possible fresh start of the terminator.
                out.extend(terminator[:match])
                match = 1 if ch == terminator[0] else 0
                if match:
                    continue
            out.append(ch)
        return Key("paste", "".join(out))

    def _read_windows_special(self, prefix: str) -> Key:
        """The second half of a Windows two-call special key.

        ``getwch`` reports ``"\\x00"`` or ``"\\xe0"`` and then the scan code on the NEXT call; the
        pair is produced by the console driver in one go, so this read blocks rather than waiting on
        a deadline for something that is already queued. An unrecognised scan code (the function
        keys, which ForgeLoop binds nothing to) is consumed and reported as ``unknown`` — consumed
        being the important half, since letting the scan code through would type an ``H`` when
        someone pressed F1.
        """
        ch = self._next_char()
        if ch is EOF or ch is TIMEOUT:
            self._pending.append(Key("eof"))
            return Key("unknown", prefix)
        key = _WINDOWS_SPECIAL.get(ch)
        return key if key is not None else Key("unknown", prefix + ch)


def _parse_params(body: str) -> List[int]:
    """CSI parameter bytes -> integers. ``"1;5"`` -> ``[1, 5]``; an empty field is 0, which is the
    ECMA-48 default; anything non-numeric (a private-mode ``?``, an intermediate) yields an empty
    list so the caller falls through to ``unknown`` rather than acting on a misread parameter."""
    if not body:
        return []
    out: List[int] = []
    for field in body.split(";"):
        if field == "":
            out.append(0)
            continue
        if not field.isdigit():
            return []
        out.append(int(field))
    return out
