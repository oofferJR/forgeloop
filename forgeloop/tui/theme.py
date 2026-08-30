"""The TUI's colour system: semantic roles, three-tier terminal capability detection, SGR emission,
and the one function in the whole TUI that is allowed to measure a string.

This module exists because a terminal UI has exactly two ways to look broken, and both of them are
caused by code that reached for the obvious primitive instead of the correct one:

  1. **Hardcoded colour.** A screen module that writes ``"\\x1b[38;2;122;162;247m"`` inline has
     welded one palette and one colour depth into the layout code. Re-theming then means a
     find-and-replace across the codebase, and a 256-colour terminal gets garbage. So screens never
     name a colour; they name a *role* — ``theme.accent``, ``theme.dim``, ``theme.error`` — and this
     module decides what bytes that role turns into on the terminal that is actually attached.
  2. **Padding computed with ``len()``.** ``len()`` on a coloured string counts the escape bytes.
     ``"".ljust()`` on a string containing a CJK character under-counts by one column per character.
     Either one produces the classic ragged TUI border, and it always shows up *only* on someone
     else's terminal. :func:`visible_len` is the single owner of "how wide will this print", and
     every layout calculation in :mod:`forgeloop.tui` must go through it or one of the two helpers
     built on it (:func:`pad_to`, :func:`truncate_visible`). That rule is the whole reason the
     function lives here next to the styling, rather than in a utilities module nobody reads.

**The three tiers, and why three.** Terminals do not have a colour capability spectrum; they have
three usefully-different behaviours, and code that models more than three tiers is modelling noise:

  * **truecolor** (24-bit) — ``COLORTERM`` is ``truecolor`` or ``24bit``, or we recognise the
    terminal by another marker (Windows Terminal, VS Code). The palette is emitted exactly:
    ``ESC[38;2;R;G;Bm``. This is the only tier where the reference screenshot is reproduced
    faithfully, because the tokyonight palette is a set of specific 24-bit values.
  * **256-colour** — ``ESC[38;5;Nm`` with ``N`` the nearest index, *computed* by
    :func:`nearest_xterm256` from the palette's actual geometry rather than looked up in a table
    somebody typed by hand. A hand-tabled mapping is a set of magic numbers that silently rots the
    moment the theme changes; a computed one re-derives itself for any new colour and can be
    asserted against in a test.
  * **no colour** — ``NO_COLOR`` is set, ``TERM=dumb``, the stream is not a TTY (piped, captured by
    pytest, redirected to a file), or Windows refused to give us virtual-terminal processing. Not
    one escape byte is emitted. Critically, the *layout still has to be right*: every width in the
    TUI comes from :func:`visible_len`, which returns the same number whether or not the string was
    styled, so the plain-text render is the coloured render with the colour removed and nothing
    else moved. That property is what makes ``forgeloop tui | tee log.txt`` produce a readable file.

**Windows.** Windows is the development box and the primary target, and it is the only platform
where emitting a correct escape sequence is not sufficient. ``conhost.exe`` ignores ANSI unless the
process opts in per-handle via ``SetConsoleMode(handle, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING)``
— the flag is ``0x0004`` — and Python's stdlib exposes no wrapper for it, so we call it through
``ctypes``. :func:`enable_windows_vt` does that, and its failure path is the interesting one: if the
call fails (a very old build, a redirected handle, a ctypes import that is blocked) and nothing else
suggests the terminal understands ANSI, :func:`detect_color_mode` returns
:attr:`ColorMode.NONE` rather than spraying ``←[38;2;122;162;247m`` across the user's screen. A
wrong guess in the optimistic direction is unreadable; a wrong guess in the pessimistic direction is
merely plain. We take the pessimistic one.

**Honest limits.**

  * The 16 ANSI system colours (indices 0-15) are deliberately excluded from the 256-colour search
    space. Their RGB values are whatever the user's terminal profile says they are, so "nearest" is
    undefined for them; matching against assumed values would make our output depend on somebody's
    theme file. We search the 6x6x6 cube (16-231) and the 24-step grey ramp (232-255), whose values
    *are* fixed by the xterm specification.
  * That cube is coarse in dark, desaturated blues — its lowest non-zero channel level is 95. The
    tokyonight border ``#3b4261`` therefore quantises to a neutral grey (index 239) on a 256-colour
    terminal. That is the xterm palette's limitation faithfully reported, not an approximation bug;
    the test asserts the index so that the day it changes, someone has to look at it.
  * Character width uses ``unicodedata.east_asian_width``: ``W``/``F`` are two columns, everything
    else is one. Terminals genuinely disagree about ``A`` (ambiguous) characters and about emoji,
    and there is no way to be right for all of them from inside the process — we count ambiguous as
    one column, which is correct in a Western locale and wrong in a CJK one. This is a documented
    prior, not a measurement.
  * Nested styling is not supported: :func:`style` wraps its argument in one SGR run and one reset.
    Passing an already-styled string produces a run that ends early at the inner reset. Style the
    leaf strings, then compose.
"""
from __future__ import annotations

import os
import re
import sys
import unicodedata
from contextlib import contextmanager
from dataclasses import dataclass, fields
from enum import Enum
from typing import Any, Iterator, Mapping, Optional, Protocol, Sequence, Tuple

__all__ = [
    "Color",
    "ColorMode",
    "Theme",
    "TOKYONIGHT",
    "RESET",
    "ENABLE_VIRTUAL_TERMINAL_PROCESSING",
    "detect_color_mode",
    "get_color_mode",
    "set_color_mode",
    "reset_color_mode",
    "color_mode",
    "enable_windows_vt",
    "is_interactive_stream",
    "nearest_xterm256",
    "sgr_params",
    "style",
    "strip_ansi",
    "visible_len",
    "pad_to",
    "truncate_visible",
]


# =================================================================================================
# Colour values
# =================================================================================================

@dataclass(frozen=True, slots=True)
class Color:
    """One 24-bit RGB colour.

    Frozen (themes are constants and must not be mutated by a screen that thinks it is being clever)
    and slotted (a TUI creates no colours at runtime, but the frozen+slots pair also makes the class
    hashable and cheap, which matters because :func:`nearest_xterm256` is memoised on it).
    """

    r: int
    g: int
    b: int

    def __post_init__(self) -> None:
        for name in ("r", "g", "b"):
            v = getattr(self, name)
            if not isinstance(v, int) or not 0 <= v <= 255:
                raise ValueError(f"Color.{name} must be an int in 0..255, got {v!r}")

    @classmethod
    def from_hex(cls, value: str) -> "Color":
        """Parse ``#rrggbb`` / ``rrggbb`` / ``#rgb``. The short form expands each nibble
        (``#abc`` -> ``#aabbcc``), which is the CSS rule and the one everyone expects."""
        s = value.strip().lstrip("#")
        if len(s) == 3:
            s = "".join(ch * 2 for ch in s)
        if len(s) != 6:
            raise ValueError(f"not a hex colour: {value!r}")
        try:
            return cls(int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
        except ValueError as exc:  # non-hex digits
            raise ValueError(f"not a hex colour: {value!r}") from exc

    @property
    def hex(self) -> str:
        """Lowercase ``#rrggbb``. Used in tests and in ``forgeloop tui --dump-theme``-style output;
        never used to emit an escape sequence (that is :func:`sgr_params`' job)."""
        return f"#{self.r:02x}{self.g:02x}{self.b:02x}"

    @property
    def rgb(self) -> Tuple[int, int, int]:
        return (self.r, self.g, self.b)


# =================================================================================================
# The theme: semantic roles only
# =================================================================================================

@dataclass(frozen=True, slots=True)
class Theme:
    """A named set of SEMANTIC roles. Screens ask for meaning; this maps meaning to pixels.

    The roles are chosen to cover exactly what the reference screen needs and nothing more:

    ``background``  the field the whole screen sits on.
    ``foreground``  primary text, and the wordmark.
    ``dim``         de-emphasised text: the version string, command descriptions, the status hint.
    ``accent``      the one colour that draws the eye: slash commands, the focused border.
    ``border``      the single-line box around the input.
    ``prompt``      the ``>`` in the input box.
    ``cursor``      the block cursor.
    ``success`` / ``warning`` / ``error``   state colours.
    ``selection``   the background of a highlighted row.

    Adding a role here is cheap; adding a colour literal to a screen module is a bug. If a screen
    needs a shade that has no role, the fix is a new role in this dataclass with a name that says
    what it *means*, not a hex value at the call site.
    """

    name: str
    background: Color
    foreground: Color
    dim: Color
    accent: Color
    border: Color
    prompt: Color
    cursor: Color
    success: Color
    warning: Color
    error: Color
    selection: Color

    def roles(self) -> dict[str, Color]:
        """Every colour role as ``{name: Color}`` (``name`` itself excluded). Used by tests and by
        any future ``--dump-theme``; iterating :func:`dataclasses.fields` keeps this honest when a
        role is added, rather than a hand-maintained list that drifts."""
        return {f.name: getattr(self, f.name) for f in fields(self) if f.name != "name"}


# The tokyonight palette. Eight of these are the PUBLISHED tokyonight values (the "night" variant
# popularised by folke/tokyonight.nvim, and the palette visible in the reference screenshot):
#
#     background  #1a1b26   (bg)
#     foreground  #c0caf5   (fg)
#     dim         #565f89   (comment)
#     accent      #7aa2f7   (blue)
#     border      #3b4261   (fg_gutter)
#     success     #9ece6a   (green)
#     warning     #e0af68   (yellow)
#     error       #f7768e   (red)
#
# ``prompt`` and ``cursor`` introduce no new numbers: they are role ASSIGNMENTS of two of the eight
# above (prompt = the blue accent, cursor = the foreground), which is how the reference renders them.
#
# ``selection`` is the ONE value here that is not sourced from the published palette. #283457 is a
# CHOSEN-BY-EYE prior: a desaturated navy sitting between ``background`` and ``border`` so a
# highlighted row reads as lifted without competing with the accent. It is documented as a prior
# precisely so nobody cites it back as canonical tokyonight.
TOKYONIGHT = Theme(
    name="tokyonight",
    background=Color.from_hex("#1a1b26"),
    foreground=Color.from_hex("#c0caf5"),
    dim=Color.from_hex("#565f89"),
    accent=Color.from_hex("#7aa2f7"),
    border=Color.from_hex("#3b4261"),
    prompt=Color.from_hex("#7aa2f7"),
    cursor=Color.from_hex("#c0caf5"),
    success=Color.from_hex("#9ece6a"),
    warning=Color.from_hex("#e0af68"),
    error=Color.from_hex("#f7768e"),
    selection=Color.from_hex("#283457"),  # chosen-by-eye prior, see comment above
)


# =================================================================================================
# Capability tiers
# =================================================================================================

class ColorMode(Enum):
    """How much colour the attached terminal can be trusted with.

    Ordered by capability so ``mode >= ColorMode.ANSI256``-style comparisons could be added later;
    today the code branches on identity, which is clearer than an ordering nobody reads.
    """

    NONE = 0
    ANSI256 = 1
    TRUECOLOR = 2


RESET = "\x1b[0m"

#: ``ENABLE_VIRTUAL_TERMINAL_PROCESSING`` from ``consoleapi.h``. The console handle must have this
#: bit set before conhost interprets ANSI rather than printing it.
ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004

_STD_OUTPUT_HANDLE = -11
_STD_ERROR_HANDLE = -12
_INVALID_HANDLE_VALUE = -1

# Terminals that support 24-bit colour but do not always advertise it through COLORTERM. Each entry
# is a recognition marker, not a guess: WT_SESSION is injected by Windows Terminal, ConEmuANSI /
# ANSICON by their respective conhost wrappers, and TERM_PROGRAM by the terminal itself.
_TRUECOLOR_ENV_MARKERS = ("WT_SESSION",)
_TRUECOLOR_TERM_PROGRAMS = ("vscode", "iterm.app", "wezterm", "hyper", "ghostty")
# Wrappers that make a legacy conhost understand ANSI without VT processing being set by us.
_ANSI_WRAPPER_MARKERS = ("ANSICON", "ConEmuANSI")


class ConsoleApi(Protocol):
    """The three Win32 console calls we need, behind a seam.

    The seam exists for exactly one reason: ``ctypes.windll`` cannot be exercised hermetically. A
    test that wants to assert "VT enabling failed, so we degraded to plain text" must be able to say
    so on any platform, in-process, without touching a real console handle. So the ctypes code lives
    in :class:`_CtypesConsoleApi` and everything above it takes a :class:`ConsoleApi`.
    """

    def std_handle(self, which: int) -> int: ...
    def get_mode(self, handle: int) -> Optional[int]: ...
    def set_mode(self, handle: int, mode: int) -> bool: ...


class _CtypesConsoleApi:
    """The real thing: ``GetStdHandle`` / ``GetConsoleMode`` / ``SetConsoleMode`` via ctypes.

    Every method swallows every exception and reports failure as ``None``/``False``. That is
    deliberate and not lazy error handling: there is no failure of this API that should ever crash
    a UI. A handle that is a pipe, a build of Windows without VT, a locked-down environment where
    ``ctypes.windll`` raises — all of them mean the same thing to the caller ("no ANSI here"), and
    the caller already has a correct plain-text path for that answer.
    """

    def __init__(self) -> None:
        import ctypes  # local import: nothing on a non-Windows box should pay for this

        self._ctypes = ctypes
        self._k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]

    def std_handle(self, which: int) -> int:
        try:
            return int(self._k32.GetStdHandle(which))
        except Exception:  # noqa: BLE001 — see class docstring
            return _INVALID_HANDLE_VALUE

    def get_mode(self, handle: int) -> Optional[int]:
        try:
            mode = self._ctypes.c_ulong()
            if not self._k32.GetConsoleMode(handle, self._ctypes.byref(mode)):
                return None
            return int(mode.value)
        except Exception:  # noqa: BLE001
            return None

    def set_mode(self, handle: int, mode: int) -> bool:
        try:
            return bool(self._k32.SetConsoleMode(handle, mode))
        except Exception:  # noqa: BLE001
            return False


def enable_windows_vt(
    *,
    api: Optional[ConsoleApi] = None,
    os_name: Optional[str] = None,
    handle_ids: Sequence[int] = (_STD_OUTPUT_HANDLE, _STD_ERROR_HANDLE),
) -> bool:
    """Turn on ANSI interpretation for the Windows console. Returns True iff at least one handle
    now has ``ENABLE_VIRTUAL_TERMINAL_PROCESSING`` set.

    Mechanism: for each standard handle, read its current console mode and write it back with
    ``0x0004`` OR-ed in. Reading first and OR-ing matters — clobbering the mode with a bare
    ``0x0004`` would switch off line input, echo and wrap for the rest of the process, which is a
    fun bug to find. A handle whose mode cannot be read is not a console (it is a pipe or a file):
    we skip it, which is correct, because a redirected stream never needed VT in the first place.

    Success is defined as "at least one" rather than "all", because redirecting only stdout while
    leaving stderr on the console (or the reverse) is completely normal and should still get colour
    on whichever handle is still a console.

    Idempotent: a handle that already has the bit set is written back unchanged and still counts as
    success. Cheap enough to call on every detection; we call it once and cache the mode instead.

    ``api``/``os_name`` are injection seams for the tests, not public configuration.
    """
    if (os_name if os_name is not None else os.name) != "nt":
        return False
    if api is None:
        try:
            api = _CtypesConsoleApi()
        except Exception:  # noqa: BLE001 — no ctypes, no windll, no console: all mean "no"
            return False

    ok = False
    for which in handle_ids:
        handle = api.std_handle(which)
        if handle in (0, _INVALID_HANDLE_VALUE):
            continue
        mode = api.get_mode(handle)
        if mode is None:
            continue  # not a console handle (redirected) — nothing to enable
        if api.set_mode(handle, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING):
            ok = True
    return ok


def _is_tty(stream: Any) -> bool:
    """True iff ``stream`` claims to be a terminal. A stream with no ``isatty`` (a ``StringIO`` in a
    test, some logging shims) is treated as not-a-terminal, which is the safe answer: it means the
    render is being captured, and a captured render must be plain."""
    try:
        return bool(stream.isatty())
    except Exception:  # noqa: BLE001 — a broken/closed stream is not a terminal
        return False


def is_interactive_stream(
    stream: Any,
    *,
    api: Optional[ConsoleApi] = None,
    os_name: Optional[str] = None,
    handle_for_fd: Any = None,
) -> bool:
    """True iff ``stream`` is a terminal a human is actually sitting at.

    On POSIX this is exactly ``isatty()``. On Windows it is ``isatty()`` **and** a second question,
    because ``isatty()`` alone is not merely imprecise there — it is wrong in a way that hangs the
    process.

    Windows' C runtime implements ``_isatty`` as "is this file descriptor a *character device*",
    and ``NUL`` — the Windows equivalent of ``/dev/null`` — is a character device. So the completely
    ordinary ``forgeloop.exe > NUL < NUL`` that a scheduled task, a service wrapper, a CI step or a
    ``start /b`` writes gets ``isatty() is True`` on both streams. An application that trusts that
    answer concludes it has a terminal, enters the alternate screen, and blocks forever on a
    keystroke that cannot arrive: there is no user, and on Windows the key read goes to the console
    rather than to the redirected stdin, so it does not even get an EOF to stop on. That is the
    classic way a CLI hangs a build, and ``isatty()`` cannot see it coming.

    ``GetConsoleMode`` is the discriminator, and the only one available: it succeeds for a real
    console handle and fails for ``NUL``, for a pipe and for a file, which is precisely the
    distinction wanted. Measured on Windows 10, ``> NUL < NUL`` reports ``isatty=True`` and
    ``GetConsoleMode=False`` on both handles.

    Failure is resolved towards **non-interactive** at every step — no descriptor, no ``msvcrt``, no
    ``ctypes``, a raising ``windll`` — because the two wrong answers are not equally bad. Calling a
    real terminal non-interactive costs a user one printed frame instead of a UI, and they can see
    that and re-run it. Calling ``NUL`` a terminal costs them a process that never exits.

    ``api``/``os_name``/``handle_for_fd`` are injection seams for the tests, matching
    :func:`enable_windows_vt`; nothing outside the tests passes them.
    """
    if not _is_tty(stream):
        return False
    if (os_name if os_name is not None else os.name) != "nt":
        return True

    if handle_for_fd is None:  # pragma: no cover - import path, Windows only
        try:
            import msvcrt  # noqa: PLC0415 - Windows-only, and only on the Windows branch

            handle_for_fd = msvcrt.get_osfhandle
        except Exception:  # noqa: BLE001 — no msvcrt means we cannot prove it is a console
            return False

    try:
        fd = stream.fileno()
    except Exception:  # noqa: BLE001 — a wrapper with no descriptor cannot be probed
        return False

    if api is None:
        try:
            api = _CtypesConsoleApi()
        except Exception:  # noqa: BLE001 — no ctypes, no windll: cannot prove it is a console
            return False

    try:
        handle = handle_for_fd(fd)
    except Exception:  # noqa: BLE001 — a closed or non-OS descriptor
        return False
    if handle in (0, _INVALID_HANDLE_VALUE):
        return False
    return api.get_mode(handle) is not None


def detect_color_mode(
    env: Optional[Mapping[str, str]] = None,
    stream: Any = None,
    *,
    os_name: Optional[str] = None,
    vt_enabler: Any = None,
) -> ColorMode:
    """Decide which of the three tiers this process should emit. Pure function of ``env``, the
    stream's TTY-ness, and (on Windows) whether VT processing could be enabled.

    Precedence, in order, and each step is a deliberate choice rather than an accident of writing
    the ``if`` chain in some order:

    1. **FORCE_COLOR wins over everything else here**, NO_COLOR included. It is the explicit escape
       hatch a human or a CI pipeline reaches for when the auto-detection is wrong, and an escape
       hatch that can be vetoed by an unrelated variable in the environment is not an escape hatch.
       Values: ``0``/``false``/``no``/``off`` disable colour outright; ``3``/``truecolor``/``24bit``
       demand 24-bit; ``1`` and ``2`` demand colour at the 256 tier (we have no 16-colour tier, so
       chalk's level 1 lands on our lowest colour tier); any other value, including empty, means
       "colour on, you pick the tier" and falls through to step 5. Setting it skips EVERY veto below
       — steps 2, 3, 4 and the Windows one.
    2. **NO_COLOR**, present and non-empty, disables colour. That is the informal standard at
       no-color.org: presence is the signal, the value is irrelevant. An empty ``NO_COLOR=`` is
       treated as unset, which is the standard's own carve-out and also the only way a user can
       clear it in a shell that cannot unset variables.
    3. ``TERM=dumb`` disables colour. It is the one TERM value that means "this thing cannot do
       anything".
    4. **Not a TTY disables colour.** Piped, redirected, or captured by pytest: the bytes are going
       into a file or another program, and escape sequences in a log file are noise.
    5. Tier selection. ``COLORTERM`` in ``{truecolor, 24bit}`` is the only portable positive signal
       for 24-bit, so it is checked first; then the recognised terminals (Windows Terminal via
       ``WT_SESSION``, and ``TERM_PROGRAM`` for VS Code / iTerm / WezTerm / Hyper / Ghostty).
       Everything else that got this far gets :attr:`ColorMode.ANSI256`. That default is
       conservative on purpose: 256-colour indices have been near-universal for two decades, and a
       terminal that only speaks 16 will map the index down to its nearest system colour on its own
       — the failure is a slightly-off shade, not garbage on screen.

    Windows gets one extra step between 4 and 5: colour is only offered if VT processing could
    actually be enabled, or if something in the environment (Windows Terminal, ANSICON, ConEmu, an
    explicitly-set TERM) says ANSI already works. If neither holds we return
    :attr:`ColorMode.NONE`, because a legacy conhost prints unhandled escapes literally and a screen
    full of ``←[0m`` is strictly worse than plain text.

    ``FORCE_COLOR`` skips the Windows veto too, for the same reason it skips the others. We still
    *attempt* to enable VT in that case, because doing so is what makes the escapes the user demanded
    actually render; we simply do not let the attempt's failure change the answer.
    """
    env = os.environ if env is None else env
    stream = sys.stdout if stream is None else stream
    os_name = os.name if os_name is None else os_name

    forced: Optional[ColorMode] = None
    forced_on = False
    if "FORCE_COLOR" in env:
        raw = str(env.get("FORCE_COLOR", "")).strip().lower()
        if raw in ("0", "false", "no", "off", "none"):
            return ColorMode.NONE
        forced_on = True
        if raw in ("3", "truecolor", "24bit", "24-bit"):
            forced = ColorMode.TRUECOLOR
        elif raw in ("1", "2", "16", "256"):
            forced = ColorMode.ANSI256
        # any other value (including "") => colour on, tier decided below
    else:
        if str(env.get("NO_COLOR", "")).strip() != "":
            return ColorMode.NONE

    if not forced_on:
        if str(env.get("TERM", "")).strip().lower() == "dumb":
            return ColorMode.NONE
        if not _is_tty(stream):
            return ColorMode.NONE

    if os_name == "nt":
        already_ansi = (
            any(m in env for m in _TRUECOLOR_ENV_MARKERS)
            or any(m in env for m in _ANSI_WRAPPER_MARKERS)
            or str(env.get("TERM", "")).strip() != ""
        )
        if not already_ansi:
            enabler = enable_windows_vt if vt_enabler is None else vt_enabler
            # Attempted even when forced: enabling VT is what makes the escapes render. Only the
            # VETO is skipped for an explicit FORCE_COLOR, never the attempt.
            if not enabler() and not forced_on:
                # conhost that will not interpret ANSI. Plain text, laid out correctly.
                return ColorMode.NONE

    if forced is not None:
        return forced

    colorterm = str(env.get("COLORTERM", "")).strip().lower()
    if colorterm in ("truecolor", "24bit", "24-bit"):
        return ColorMode.TRUECOLOR
    if any(m in env for m in _TRUECOLOR_ENV_MARKERS):
        return ColorMode.TRUECOLOR
    if str(env.get("TERM_PROGRAM", "")).strip().lower() in _TRUECOLOR_TERM_PROGRAMS:
        return ColorMode.TRUECOLOR
    return ColorMode.ANSI256


# ---------------------------------------------------------------------------------------------
# Process-wide mode, with an explicit override for tests and for --no-color flags
# ---------------------------------------------------------------------------------------------

_MODE: Optional[ColorMode] = None


def get_color_mode() -> ColorMode:
    """The mode in force for this process, detected on first use and cached.

    Cached because detection touches the environment and, on Windows, a Win32 call; a TUI redraws
    tens of times a second and must not re-probe the console on every cell it paints. Cached rather
    than resolved at import so that a caller can set ``FORCE_COLOR``/``NO_COLOR`` (or call
    :func:`set_color_mode` from a ``--no-color`` flag) before the first render and still be obeyed.
    """
    global _MODE
    if _MODE is None:
        _MODE = detect_color_mode()
    return _MODE


def set_color_mode(mode: Optional[ColorMode]) -> None:
    """Pin the mode (``None`` restores auto-detection on next use). This is what a ``--no-color``
    CLI flag calls, and what tests use to render deterministically."""
    global _MODE
    _MODE = mode


def reset_color_mode() -> None:
    """Forget the cached mode so the next :func:`get_color_mode` re-detects."""
    set_color_mode(None)


@contextmanager
def color_mode(mode: ColorMode) -> Iterator[ColorMode]:
    """Temporarily pin the mode. Restores the *previous* pin (including "unpinned"), so nesting and
    test ordering cannot leak a mode into an unrelated test."""
    global _MODE
    previous = _MODE
    _MODE = mode
    try:
        yield mode
    finally:
        _MODE = previous


# =================================================================================================
# 256-colour approximation — computed, never tabled
# =================================================================================================

#: The six channel levels of the xterm 6x6x6 colour cube. Fixed by the xterm specification: the
#: steps are NOT evenly spaced (0, then 95, then +40 each), which is exactly why a linear
#: ``round(v / 255 * 5)`` mapping — the usual shortcut — is wrong for dark colours.
_CUBE_LEVELS: Tuple[int, ...] = (0, 95, 135, 175, 215, 255)

#: The 24-step grey ramp: index 232+i is the grey ``8 + 10*i``. It is finer than the cube's own
#: greys, so desaturated colours frequently land here — which is why it must be searched too.
_GREY_STEPS: Tuple[int, ...] = tuple(8 + 10 * i for i in range(24))


def _xterm256_palette() -> Tuple[Tuple[int, Tuple[int, int, int]], ...]:
    """The searchable part of the xterm-256 palette: the 216-entry cube and the 24-entry grey ramp.

    Indices 0-15 are excluded — see the module docstring. Built once and cached on the function; it
    is 240 tuples, and rebuilding it inside a nearest-neighbour search would be the only slow thing
    in this module."""
    cached = getattr(_xterm256_palette, "_cached", None)
    if cached is not None:
        return cached
    entries: list[Tuple[int, Tuple[int, int, int]]] = []
    for i in range(216):
        r, g, b = i // 36, (i // 6) % 6, i % 6
        entries.append((16 + i, (_CUBE_LEVELS[r], _CUBE_LEVELS[g], _CUBE_LEVELS[b])))
    for i, v in enumerate(_GREY_STEPS):
        entries.append((232 + i, (v, v, v)))
    result = tuple(entries)
    _xterm256_palette._cached = result  # type: ignore[attr-defined]
    return result


def _redmean_distance(a: Tuple[int, int, int], b: Tuple[int, int, int]) -> int:
    """Riemersma's "redmean" low-cost approximation to perceptual colour distance.

    Plain Euclidean distance in RGB is not what an eye does — it treats a green error and a blue
    error as equally visible, which they are not. Redmean weights the channels by the mean red level
    of the two colours, and it is the standard cheap stand-in for a real CIE Lab distance:

        r_mean = (r1 + r2) / 2
        d = (2 + r_mean/256) * dR^2 + 4 * dG^2 + (2 + (255 - r_mean)/256) * dB^2

    Implemented in INTEGER arithmetic (the ``>> 8`` is the ``/256``), so the result is exactly
    reproducible on every platform and every Python build. Float arithmetic here would let two
    palette entries tie or swap on a different FPU, and the mapping would stop being deterministic —
    which is the one property a test can actually pin down.
    """
    r1, g1, b1 = a
    r2, g2, b2 = b
    rmean = (r1 + r2) // 2
    dr, dg, db = r1 - r2, g1 - g2, b1 - b2
    return (((512 + rmean) * dr * dr) >> 8) + 4 * dg * dg + (((767 - rmean) * db * db) >> 8)


def nearest_xterm256(color: Color) -> int:
    """The xterm-256 index whose colour is perceptually closest to ``color``.

    Computed by exhaustive search over the 240 fixed palette entries with :func:`_redmean_distance`,
    ties broken by the lower index. 240 integer distance computations is nothing, it runs once per
    distinct colour thanks to the cache, and — unlike a hand-written table — it keeps working when
    somebody adds a role or writes a second theme.

    Determinism is a contract here, not a nice-to-have: the tests assert exact indices for the
    tokyonight palette, so a change to the metric or the search space is a change somebody has to
    look at rather than a silently-different shade on a user's terminal.
    """
    cache: dict[Color, int] = getattr(nearest_xterm256, "_cache", None)  # type: ignore[assignment]
    if cache is None:
        cache = {}
        nearest_xterm256._cache = cache  # type: ignore[attr-defined]
    hit = cache.get(color)
    if hit is not None:
        return hit

    target = color.rgb
    best_index = 16
    best_distance: Optional[int] = None
    for index, rgb in _xterm256_palette():
        d = _redmean_distance(target, rgb)
        if best_distance is None or d < best_distance:
            best_distance, best_index = d, index
    cache[color] = best_index
    return best_index


def xterm256_rgb(index: int) -> Tuple[int, int, int]:
    """The RGB the given index resolves to, for the cube and grey ramp only (16-255).

    Exists so a test can assert how *close* the approximation landed rather than only which index it
    picked — "index 111" is unfalsifiable, "index 111 is within 13 per channel of #7aa2f7" is not.
    Raises for 0-15, because those are the user-configurable system colours and this module refuses
    to pretend it knows their values."""
    if 16 <= index <= 231:
        i = index - 16
        return (_CUBE_LEVELS[i // 36], _CUBE_LEVELS[(i // 6) % 6], _CUBE_LEVELS[i % 6])
    if 232 <= index <= 255:
        return (_GREY_STEPS[index - 232],) * 3
    raise ValueError(
        f"index {index} is outside the fixed part of the xterm-256 palette (16-255); "
        "indices 0-15 are terminal-configurable and have no defined RGB"
    )


# =================================================================================================
# SGR emission
# =================================================================================================

def sgr_params(color: Color, mode: ColorMode, *, background: bool = False) -> list[str]:
    """The SGR parameters that select ``color`` as foreground (or background) in ``mode``.

    Returned as a list of strings so callers can join several attributes into ONE escape sequence
    (``ESC[1;38;2;122;162;247m``) instead of emitting one sequence per attribute. That is not
    micro-optimisation: fewer, shorter sequences mean fewer bytes across a slow SSH link and a
    smaller diff when a test compares rendered output.

    ``ColorMode.NONE`` returns an empty list — the no-colour tier is implemented by producing no
    parameters, not by post-processing a coloured string.
    """
    if mode is ColorMode.NONE:
        return []
    base = "48" if background else "38"
    if mode is ColorMode.TRUECOLOR:
        return [base, "2", str(color.r), str(color.g), str(color.b)]
    return [base, "5", str(nearest_xterm256(color))]


def style(
    text: str,
    *,
    fg: Optional[Color] = None,
    bg: Optional[Color] = None,
    bold: bool = False,
    dim: bool = False,
    mode: Optional[ColorMode] = None,
) -> str:
    """Wrap ``text`` in one SGR run and one reset. The only place in the TUI that writes an escape.

    Returns ``text`` UNCHANGED when nothing would be emitted — no colour tier, or no attributes
    requested. This is load-bearing rather than an optimisation: it guarantees that the no-colour
    render is byte-identical to the plain string, so ``visible_len(style(s, ...)) == visible_len(s)``
    holds in every tier and the layout cannot shift between them.

    ``bold`` and ``dim`` are the SGR attributes 1 and 2. Prefer ``fg=theme.dim`` over ``dim=True``
    for de-emphasised text: SGR 2 is honoured inconsistently (several terminals ignore it, a few
    render it as a different shade of the *terminal's* choosing), whereas the theme's dim role is a
    specific colour we control. ``dim=True`` remains available for the cases where a shade of the
    caller's own colour is wanted.

    ``mode`` overrides the process-wide mode; it exists so a test can render all three tiers in one
    process without touching global state, and so a future split-render (a log copy without colour)
    is a parameter rather than a refactor.
    """
    active = get_color_mode() if mode is None else mode
    if active is ColorMode.NONE:
        return text

    params: list[str] = []
    if bold:
        params.append("1")
    if dim:
        params.append("2")
    if fg is not None:
        params.extend(sgr_params(fg, active))
    if bg is not None:
        params.extend(sgr_params(bg, active, background=True))
    if not params:
        return text
    return "\x1b[" + ";".join(params) + "m" + text + RESET


# =================================================================================================
# Measuring — the single owner of "how wide will this print"
# =================================================================================================

# CSI sequences (colour, cursor movement, erase), OSC sequences (window title, hyperlinks —
# terminated by BEL or ST), and the shorter escape forms. Everything matched here occupies zero
# columns on screen, which is the entire reason the regex exists.
#
# The last two branches are wider than the "ESC plus one of @-_" rule most strip-ANSI regexes use,
# and deliberately so: DECSC/DECRC — save and restore cursor — are ``ESC 7`` and ``ESC 8``, whose
# second byte is 0x37/0x38 and therefore BELOW that range. A screen module that saves the cursor
# around a redraw would have had every one of its widths over-counted by two. The final byte of a
# two-character escape is 0x30-0x7E (the Fp/Fe/Fs ranges together), and the nF form puts one or more
# intermediates (0x20-0x2F) before it, as in ``ESC ( B``. Alternation order matters: the well-formed
# CSI and OSC branches are tried first, so a plain ``[`` or ``]`` only reaches the short branches
# when the sequence was malformed anyway.
_ANSI_RE = re.compile(
    r"""
    \x1b
    (?:
        \[ [0-?]* [ -/]* [@-~]          # CSI: ESC [ params intermediates final
      | \] .*? (?: \x07 | \x1b \\ )     # OSC: ESC ] ... BEL | ST
      | [ -/]+ [0-~]                    # nF:  ESC intermediates final   (ESC ( B)
      | [0-~]                           # Fp/Fe/Fs two-character escape  (ESC 7, ESC M, ESC c)
    )
    """,
    re.VERBOSE | re.DOTALL,
)


def strip_ansi(text: str) -> str:
    """``text`` with every escape sequence removed. Exposed because a plain-text export (a log
    copy, a ``--dump`` of the rendered screen, a test assertion about content rather than colour)
    needs the characters without the styling, and re-deriving this regex elsewhere would guarantee
    the two copies diverge."""
    return _ANSI_RE.sub("", text)


def visible_len(text: str) -> int:
    """How many terminal COLUMNS ``text`` occupies. The single owner of width in this TUI.

    Three corrections over ``len()``, and every one of them corresponds to a real way a border comes
    out ragged:

    * **Escape sequences are zero columns.** ``len("\\x1b[38;2;1;2;3mX\\x1b[0m")`` is 20; it prints
      one column. Any padding computed on the raw length of a coloured string is wrong by the length
      of the colour, which is why coloured TUIs so often look fine until someone turns colour on.
    * **East Asian wide characters are two columns.** ``unicodedata.east_asian_width`` returning
      ``W`` (wide) or ``F`` (fullwidth) means the terminal advances the cursor twice. A model name
      or a file path with CJK in it silently overflows a box padded with ``len()``.
    * **Combining marks and format characters are zero columns.** A combining acute (``Mn``), an
      enclosing mark (``Me``), a zero-width joiner or a variation selector (``Cf``) attach to the
      previous character and advance the cursor not at all, so ``"e\\u0301"`` is two code points and
      one column.

    Control characters (category ``Cc``) also count zero, including TAB. That is not a claim that a
    tab is invisible — it is a refusal to guess: a tab's width depends on where the cursor already
    is and where the terminal's tab stops are, neither of which a pure function of the string can
    know. The TUI must never emit a tab; counting it as zero makes a stray one show up as a visibly
    broken layout in a test rather than as a subtly-off one in production.

    Limits, stated plainly: ambiguous-width characters (``A``) are counted as one column, which is
    right in a Western locale and wrong in a CJK one; and emoji sequences that a modern terminal
    renders as a single double-width glyph (a ZWJ family, a flag) are counted per-component, which
    can under- or over-count depending on the terminal's font. Both are documented priors. No
    in-process function can do better, because the answer depends on the font the user chose.
    """
    width = 0
    for ch in _ANSI_RE.sub("", text):
        if unicodedata.combining(ch):
            continue
        category = unicodedata.category(ch)
        if category in ("Mn", "Me", "Cf", "Cc"):
            continue
        width += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return width


def pad_to(text: str, width: int, *, align: str = "left", fill: str = " ") -> str:
    """Pad ``text`` to ``width`` COLUMNS using :func:`visible_len`. The styled-string-safe
    replacement for ``str.ljust`` / ``rjust`` / ``center``.

    ``align`` is ``left``, ``right`` or ``center``; ``center`` puts the odd column on the right, the
    same convention ``str.center`` uses, so a block centred row-by-row cannot stagger. Text already
    at or over ``width`` is returned untouched — padding never truncates, because silently losing
    content is worse than one over-long row, and :func:`truncate_visible` exists for when the caller
    genuinely means "cut it".
    """
    if fill == "" or visible_len(fill) != 1:
        raise ValueError("fill must be exactly one column wide")
    deficit = width - visible_len(text)
    if deficit <= 0:
        return text
    if align == "left":
        return text + fill * deficit
    if align == "right":
        return fill * deficit + text
    if align == "center":
        left = deficit // 2
        return fill * left + text + fill * (deficit - left)
    raise ValueError(f"align must be left/right/center, got {align!r}")


def truncate_visible(text: str, width: int, *, ellipsis: str = "...") -> str:
    """Cut ``text`` to at most ``width`` columns, appending ``ellipsis`` when anything was lost.

    Escape-aware in the only way that matters for the plain-ANSI path: it counts columns with the
    same rules as :func:`visible_len` and it never splits an escape sequence in half — the sequences
    are removed before cutting, so the result is unstyled. Callers therefore truncate FIRST and
    style SECOND, which is the correct order anyway (styling a truncated string is trivial; slicing
    a styled one correctly needs a full parser, and a TUI that needs one has a design problem).

    A ``width`` too small to hold the ellipsis yields a hard cut with no ellipsis rather than a
    string wider than requested — the invariant "never wider than ``width``" is the one downstream
    layout depends on.
    """
    plain = strip_ansi(text)
    if visible_len(plain) <= width:
        return plain
    if width <= 0:
        return ""
    marker = ellipsis if visible_len(ellipsis) < width else ""
    budget = width - visible_len(marker)
    out: list[str] = []
    used = 0
    for ch in plain:
        w = visible_len(ch)
        if used + w > budget:
            break
        out.append(ch)
        used += w
    return "".join(out) + marker
