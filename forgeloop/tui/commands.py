"""The TUI's command registry: ten slash commands, their descriptions, their chords, and the name
of the handler each one dispatches to. **Data only** — this module renders nothing and calls
nothing.

**Why a data module rather than a table inside the screen.** The command list is consumed twice, by
two layers that must never disagree: the home screen *draws* it (three aligned columns, centred as
a block), and the application layer *dispatches* it (a typed ``/models``, or the ``ctrl+x m`` chord,
has to reach the same code). If the screen owned the list, the app would grow a second copy, and the
second copy is the one that rots — a command renamed in the drawing but not in the dispatch is a key
that visibly exists and silently does nothing. One tuple, read by both, makes that class of bug
unrepresentable. It also makes the registry assertable: :func:`_self_check` runs at import and turns
a duplicate chord or a malformed slash into an ``ImportError`` on the developer's machine rather
than a collision the user discovers by pressing a key.

**Why the handler is a string.** :attr:`Command.handler` names a handler; it is not a function
object. A callable here would mean this module importing the application layer, and the application
layer already imports this module to know what commands exist — an import cycle, resolved in every
codebase that hits it by the ugly local-import-inside-a-function trick. A name is late-bound: the
app builds ``{command.handler: method}`` once and looks up, so the cycle never forms, the registry
stays importable by anything (a test, a docs generator, a shell-completion script) without dragging
a terminal application into the process, and an unimplemented handler is a ``KeyError`` at wiring
time with the missing name printed in it.

**The commands are ForgeLoop's, not the reference's.** The layout is borrowed from the screenshot;
the content is this project's. There is no ``/editor`` here because ForgeLoop does not open editors.
Every entry below maps to something ForgeLoop actually does today:

    ``/models``   the fleet's recommender — which models *this* machine can run well
    ``/serve``    download-if-needed, launch, hold the endpoint open
    ``/setup``    the existing conversational setup that walks a bare machine to a running model
    ``/status``   project and fleet state
    ``/doctor``   environment and optional-dependency check
    ``/sessions`` the local servers ForgeLoop has running right now
    ``/connect``  the API-key recipes for OpenAI- and Anthropic-shaped clients
    ``/compact``  summarise the transcript and give the context window back

**The chord form, and the rule that assigns the letters.** Every binding is ``ctrl+x <letter>`` — a
*leader chord*, exactly as the reference uses. A leader is the right shape for an application that
lives inside someone else's terminal: single ``ctrl+`` keys are heavily spoken for (``ctrl+c``,
``ctrl+d``, ``ctrl+z``, ``ctrl+s`` flow control, ``ctrl+w`` word-erase) and stealing one breaks a
habit the user has had for twenty years. ``ctrl+x`` is the classic leader (Emacs, GNU screen's
cousin ``ctrl+a``) and costs one keystroke to reach ten commands instead of ten scarce keys.

The letter is not chosen by taste. The rule is: **scan the command's own name left to right and take
the first letter no earlier command has claimed.** ``/serve`` takes ``s``; ``/setup``, arriving
later, finds ``s`` taken and takes ``e``; ``/status`` finds ``s`` and ``t`` and takes ``t``;
``/sessions`` walks ``s-e-s-s-i`` and takes ``i``; ``/compact`` finds ``c`` claimed by ``/connect``
and takes ``o``. That rule is mechanical, so it is *checked* (:func:`_self_check`) rather than
trusted, and it is order-dependent by construction — which is the honest limit worth stating:
**reordering :data:`COMMANDS` can change a keybinding**, and the self-check will fail loudly at
import when it does. Registry order is also display order, so the two facts are the same fact.

**Honest limits.**

  * ``ctrl+x`` is not free everywhere either — some terminal multiplexers and a few IDE-embedded
    terminals intercept it. Nothing in this process can detect that; the fix is a user-configurable
    leader, which this registry does not have yet. Stated so it is a known gap and not a surprise.
  * The single-letter chord space is 26 wide. Ten commands fit comfortably; a registry that grows
    past the alphabet will need a second leader or two-letter chords, and the self-check will be the
    thing that says so — it raises rather than silently reusing a letter.
  * Descriptions are capped at :data:`MAX_DESCRIPTION_WIDTH` columns. That is a *layout* budget, not
    an editorial one: the home screen centres command, description and chord as one block, and the
    block has to survive an 60-column terminal with the descriptions intact. The check is here, next
    to the text it constrains, because a description edited to 60 columns would otherwise be
    discovered as a truncated row in a screenshot.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

from forgeloop.tui.theme import visible_len

__all__ = [
    "Command",
    "COMMANDS",
    "LEADER",
    "MAX_DESCRIPTION_WIDTH",
    "KEYBINDING_RE",
    "SLASH_RE",
    "by_slash",
    "by_keybinding",
    "by_key",
    "by_handler",
    "slashes",
    "keybindings",
    "handlers",
    "mnemonic_letters",
]

#: The leader every chord starts with. See the module docstring for why it is ``ctrl+x`` and not a
#: bare ``ctrl+<letter>``.
LEADER = "ctrl+x"

#: Widest description the home screen's three-column block is designed to hold. Chosen from the
#: narrowest terminal the screen promises to render fully: at 60 columns the block has 56 columns to
#: work with, and ``len("/sessions") + 2 + D + 2 + len("ctrl+x h")`` = ``21 + D`` must fit, so
#: ``D <= 35``. 35 is that arithmetic, not a round number someone liked.
MAX_DESCRIPTION_WIDTH = 35

#: A chord is the leader, one space, one lowercase ASCII letter. Anchored on both ends so a trailing
#: space or a two-letter tail is a failure rather than a silently-wider column.
KEYBINDING_RE = re.compile(r"^ctrl\+x [a-z]$")

#: A slash command is ``/`` then lowercase ASCII, digits and hyphens. Deliberately narrow: the
#: command is also matched against what a user types, and a registry that allowed uppercase or
#: whitespace would need a normalisation policy nobody would agree on.
SLASH_RE = re.compile(r"^/[a-z][a-z0-9-]*$")


@dataclass(frozen=True, slots=True)
class Command:
    """One entry: what the user types, what the screen says it does, the chord, and the handler name.

    ``frozen=True`` because the registry is a constant and a screen that "just tweaks" a description
    at render time would make two terminals disagree about the same command. ``slots=True`` because
    it costs nothing and removes ``__dict__``, so a stray ``cmd.hidden = True`` from some future
    feature raises instead of creating an attribute only half the code knows about.
    """

    slash: str
    description: str
    keybinding: str
    handler: str

    @property
    def name(self) -> str:
        """The command without its leading slash — ``/models`` -> ``models``. This is the string the
        mnemonic rule scans, and the one a user may legitimately type without the slash."""
        return self.slash.lstrip("/")

    @property
    def key(self) -> str:
        """The chord's final letter — ``ctrl+x m`` -> ``m``. Split from the right so it keeps
        working if the leader ever grows a second token."""
        return self.keybinding.rsplit(" ", 1)[-1]


# The registry. Order is display order AND the order the mnemonic rule runs in — see the module
# docstring. Descriptions are written as the screen shows them: lowercase, no full stop, one clause.
COMMANDS: Tuple[Command, ...] = (
    Command("/help", "show every command and its key", f"{LEADER} h", "show_help"),
    Command("/models", "models this machine can run well", f"{LEADER} m", "list_models"),
    Command("/serve", "launch a local model endpoint", f"{LEADER} s", "serve_model"),
    Command("/setup", "walk from bare machine to running", f"{LEADER} e", "run_setup"),
    Command("/status", "what is running right now", f"{LEADER} t", "show_status"),
    Command("/doctor", "check this machine and its deps", f"{LEADER} d", "run_doctor"),
    Command("/sessions", "local servers ForgeLoop started", f"{LEADER} i", "list_sessions"),
    Command("/connect", "API keys and client recipes", f"{LEADER} c", "show_connect"),
    Command("/compact", "summarise and free the context", f"{LEADER} o", "compact_context"),
    Command("/quit", "leave; the server keeps running", f"{LEADER} q", "quit"),
)


# =================================================================================================
# Lookups
# =================================================================================================

def _index(commands: Sequence[Command] = COMMANDS) -> Dict[str, Command]:
    """``{slash: Command}`` for ``commands``. Rebuilt per call rather than cached at module scope:
    the registry has ten entries, the app builds its own dispatch table once at startup, and a
    module-level cache would go stale for a caller that passes a filtered list."""
    return {c.slash: c for c in commands}


def by_slash(text: str, commands: Sequence[Command] = COMMANDS) -> Optional[Command]:
    """Look a command up by what the user typed. ``None`` when there is no such command.

    Tolerant in exactly two ways, both of them things a human does without thinking: the leading
    slash is optional (``models`` finds ``/models``) and surrounding whitespace is stripped. It is
    NOT tolerant of case or of prefixes — ``/mod`` does not match ``/models``. Prefix matching is a
    completion feature, and a *dispatcher* that guesses is a dispatcher that one day runs ``/quit``
    when the user meant ``/q``-something-else.
    """
    key = str(text).strip()
    if not key:
        return None
    if not key.startswith("/"):
        key = "/" + key
    return _index(commands).get(key)


def by_keybinding(chord: str, commands: Sequence[Command] = COMMANDS) -> Optional[Command]:
    """Look a command up by its full chord string, e.g. ``"ctrl+x m"``. Whitespace-normalised so
    ``"ctrl+x  m"`` and ``"ctrl+x m "`` both resolve; case-folded because a key-event source that
    reports ``"Ctrl+X M"`` is a formatting difference, not a different key."""
    normalised = " ".join(str(chord).strip().lower().split())
    for c in commands:
        if c.keybinding == normalised:
            return c
    return None


def by_key(letter: str, commands: Sequence[Command] = COMMANDS) -> Optional[Command]:
    """Look a command up by the chord's final letter alone — what an event loop has in hand after it
    has already consumed the leader. Case-folded; anything that is not exactly one character
    returns ``None`` rather than matching loosely."""
    ch = str(letter).strip().lower()
    if len(ch) != 1:
        return None
    for c in commands:
        if c.key == ch:
            return c
    return None


def by_handler(name: str, commands: Sequence[Command] = COMMANDS) -> Optional[Command]:
    """Reverse lookup, handler name -> command. Used when something else in the app has run a
    handler and wants to name it back to the user in the command's own words."""
    for c in commands:
        if c.handler == name:
            return c
    return None


def slashes(commands: Sequence[Command] = COMMANDS) -> Tuple[str, ...]:
    """Every slash command, in display order. For completion and for ``/help``."""
    return tuple(c.slash for c in commands)


def keybindings(commands: Sequence[Command] = COMMANDS) -> Tuple[str, ...]:
    """Every chord, in display order."""
    return tuple(c.keybinding for c in commands)


def handlers(commands: Sequence[Command] = COMMANDS) -> Tuple[str, ...]:
    """Every handler name, in display order. The app asserts its dispatch table covers exactly this
    set, which is how a command added here but not wired up becomes a startup failure."""
    return tuple(c.handler for c in commands)


def mnemonic_letters(commands: Sequence[Command] = COMMANDS) -> Tuple[str, ...]:
    """Apply the mnemonic rule to ``commands`` and return the letter it assigns to each.

    The rule, stated once and implemented once: scan the command's own name left to right and take
    the first letter no earlier command has claimed; if the name offers nothing free, fall back to
    the first free letter of the alphabet. Exposed publicly (rather than hidden inside
    :func:`_self_check`) so that adding a command is a two-step with a machine on the other end —
    call this, read off the letter, write it down — instead of a guess that the import-time check
    then rejects.
    """
    claimed: set[str] = set()
    out: list[str] = []
    for c in commands:
        letter = ""
        for ch in c.name:
            if ch.isalpha() and ch not in claimed:
                letter = ch
                break
        if not letter:
            for ch in "abcdefghijklmnopqrstuvwxyz":
                if ch not in claimed:
                    letter = ch
                    break
        claimed.add(letter)
        out.append(letter)
    return tuple(out)


# =================================================================================================
# Import-time self-check
# =================================================================================================

def _self_check(commands: Sequence[Command] = COMMANDS) -> None:
    """Prove the registry's shape before anything can draw or dispatch it.

    Six properties, each of which corresponds to a visible failure if it is violated: a malformed
    slash (a command nobody can type), a malformed chord (a column of a different width, so the
    keybindings stop forming a clean right edge), a duplicate slash or chord or handler (two rows
    that fight over one input), an over-long description (a truncated row on a narrow terminal), and
    a letter that does not follow the documented mnemonic rule (a binding nobody can predict).

    Runs at import, deliberately. The alternative — a test — catches it one command later, and only
    if someone runs the suite; an ``ImportError`` catches it the first time anything touches the TUI.
    """
    seen_slash: set[str] = set()
    seen_chord: set[str] = set()
    seen_handler: set[str] = set()
    for c in commands:
        if not SLASH_RE.match(c.slash):
            raise AssertionError(f"malformed slash command: {c.slash!r}")
        if not KEYBINDING_RE.match(c.keybinding):
            raise AssertionError(f"{c.slash}: malformed keybinding {c.keybinding!r}")
        if not c.description.strip():
            raise AssertionError(f"{c.slash}: empty description")
        # Measured with visible_len, never len(): the descriptions are ASCII today, but the budget
        # is a COLUMN budget, and the day someone writes one with an accented character in it the
        # two functions stop agreeing. There is one owner of width in this TUI; this is it.
        if visible_len(c.description) > MAX_DESCRIPTION_WIDTH:
            raise AssertionError(
                f"{c.slash}: description is {visible_len(c.description)} columns, "
                f"the block budget is {MAX_DESCRIPTION_WIDTH}"
            )
        if not c.handler.isidentifier():
            raise AssertionError(f"{c.slash}: handler {c.handler!r} is not an identifier")
        for value, bucket, label in (
            (c.slash, seen_slash, "slash command"),
            (c.keybinding, seen_chord, "keybinding"),
            (c.handler, seen_handler, "handler"),
        ):
            if value in bucket:
                raise AssertionError(f"duplicate {label}: {value!r}")
            bucket.add(value)

    expected = mnemonic_letters(commands)
    for c, letter in zip(commands, expected):
        if c.key != letter:
            raise AssertionError(
                f"{c.slash}: keybinding is {c.keybinding!r} but the mnemonic rule assigns "
                f"{LEADER!r} + {letter!r}; either fix the binding or move the entry"
            )


_self_check()
