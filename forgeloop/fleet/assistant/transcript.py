"""The setup transcript — a redacted, append-only, local-only record of one guided setup.

**Why this exists.** A guided setup is the one part of ForgeLoop that can fail in front of somebody
who has no idea what any of it means. When it goes wrong — the download stalls at 80%, the server
starts and immediately dies, the assistant loops on a tool and gives up — the person cannot describe
what happened, because they were never shown the machinery. This file is what they can send instead:
every tool call, every tool result, every confirmation and its answer, and the assistant's own words,
in order, with timestamps. It is the difference between "it didn't work" and a diagnosis.

**It never leaves this machine.** Nothing in this module transmits anything. It writes JSON Lines
under the fleet cache (``~/.forgeloop/fleet/logs/assistant/``, honouring ``FORGELOOP_HOME``) and
reads them back; there is no upload, no telemetry hook, no network import. If a user chooses to send
a transcript to somebody, that is a copy-and-paste they perform themselves, which is exactly the
level of consent the file deserves. :data:`PRIVACY_NOTE` is the sentence a surface should print when
it tells the user the log exists.

**It is redacted before it is written, not after.** :func:`redact` runs on every record on the way to
the file, so a credential never lands on disk in the first place — a post-hoc scrubber would leave a
window in which the secret is sitting in a file, and would do nothing at all for the copy already
flushed. The rule for *what* is credential-shaped is not invented here: it is
:func:`forgeloop.fleet.security.is_credential_like`, the same predicate that decides which
environment variables are withheld from a launched inference process. Reusing the predicate rather
than copying its word lists is the point — a term added to
:data:`forgeloop.fleet.security.CREDENTIAL_SUBSTRINGS` protects launched processes and setup
transcripts in the same commit, and there is no second list to forget.

**Resume, because a 20 GB download is not something to restart.** :meth:`Transcript.resume` reads a
log back into (a) the canonical message list, so a new conversation carries its own history, and (b)
a :class:`~forgeloop.fleet.assistant.loop.Goal` rebuilt by replaying the recorded TOOL RESULTS
through :meth:`~forgeloop.fleet.assistant.loop.Goal.observe` — the very same method the live loop
uses. That identity is deliberate: a separate "restore progress" routine would eventually disagree
with the live derivation and the user would have no way to tell which one was lying. A setup
interrupted after the weights landed comes back knowing the weights landed. The surface that offers
this is ``forgeloop setup --resume``; :func:`forgeloop.fleet.cli._setup_resume` is the one caller,
and :meth:`forgeloop.fleet.cli.Deps.make_transcript` is what hands it the reopened log.

**One file per run.** :meth:`Transcript.open` stamps its default name with the UTC time, and that
matters more than it looks: the log is APPEND-ONLY, so a fixed name would make every setup this
machine ever runs share one file — unbounded growth, two sessions indistinguishable inside it, and a
replay that rebuilds progress from every run that ever happened rather than from the last one.

**Honest limits.**

* Redaction is *name*-shaped plus five *value* shapes. It catches ``HF_TOKEN=...``,
  ``{"api_key": "..."}`` (as a real mapping AND as serialised text), ``--api-key ...``,
  ``Authorization: Bearer ...`` and the five common vendor token prefixes. It will NOT
  catch a secret with no name and no recognizable prefix — a bare 40-character hex string in a
  sentence is indistinguishable from a commit hash, and a scrubber that redacted every long
  hex-looking run would destroy the model file digests this log exists to record. The mitigation is
  structural rather than textual: the assistant tool surface has no shell, no file read and no
  arbitrary HTTP, so the only credentials that can reach a tool result are ones ForgeLoop itself put
  there, and it does not put any there.
* The vendor-prefix rules carry a LENGTH FLOOR (16-20 characters after the prefix), so a short
  string that merely starts ``sk-`` is left alone. That is deliberate — ``sk-` is three characters
  and ``sk-learn`` is a word — but it means a test canary shorter than a real key will read as a
  leak when it is only a rule declining to guess. Real keys from every vendor listed are far above
  the floor.
* Redaction over-fires in the safe direction, exactly as :mod:`forgeloop.fleet.security` documents
  for the same predicate. Anything named ``session``, ``auth`` or ``cookie`` is redacted whether or
  not it was secret. A transcript is a debugging aid; losing a field is cheap, leaking one is not.
* A resumed conversation carries the REDACTED history, because that is the only history on disk.
  That is a feature — a credential that appeared once is not re-injected into a model's context —
  but it means a resumed transcript is not byte-identical to the live one it came from.
* The log records what the loop *emitted*. It is not a wire capture: it does not contain the system
  prompt, the few-shot examples, the raw provider payloads or token counts. Those belong to the
  backend, and putting a provider's raw response in a user-facing file is how prompts leak.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from forgeloop.fleet import cache as cache_mod
from forgeloop.fleet.assistant.loop import (
    EVENT_ASSISTANT,
    EVENT_CONFIRMATION,
    EVENT_TOOL_CALL,
    EVENT_TOOL_RESULT,
    EVENT_USER,
    Event,
    Goal,
)
from forgeloop.fleet import keys as _keys
from forgeloop.fleet.security import is_credential_like
from forgeloop.fleet.types import FleetError

__all__ = [
    "BARE_TOKEN_PATTERNS",
    "FORMAT_VERSION",
    "MAX_STRING_CHARS",
    "MAX_VALUE_DEPTH",
    "PRIVACY_NOTE",
    "REDACTED",
    "Resumed",
    "Transcript",
    "TranscriptError",
    "latest",
    "redact",
    "redact_text",
    "replay_events",
    "transcript_dir",
]


class TranscriptError(FleetError):
    """Raised only for a caller error — an unwritable directory, an impossible name."""


#: The sentence a surface prints when it tells the user the log exists. Exported so the wording is
#: written once and cannot drift between the CLI and this module.
PRIVACY_NOTE: str = (
    "ForgeLoop keeps a log of this setup on this computer so a failure can be diagnosed later. "
    "It stays on this computer — nothing is sent anywhere — and anything that looks like a "
    "password or key is replaced before it is written."
)

#: What a redacted value is replaced with. A visible marker rather than deletion, so a reader can
#: tell the difference between "there was a secret here" and "this field was empty".
REDACTED: str = "[redacted]"

#: Bumped when the record shape changes in a way a reader has to know about. Written into the
#: opening record so a future reader can refuse, or adapt to, a log it does not understand.
FORMAT_VERSION: int = 1

#: Characters kept per string. A tool result can legitimately be large (a plan carries every
#: rejected candidate); a runaway model generation can be enormous. The cut is marked.
MAX_STRING_CHARS: int = 20_000

#: How deep :func:`redact` will walk. Beyond it a value is replaced with a marker. Tool results come
#: from :func:`forgeloop.fleet.assistant.tools.invoke`, which already guarantees plain JSON-safe
#: data, so this is a guard against a pathological structure rather than an expected case.
MAX_VALUE_DEPTH: int = 12

#: How many suffixed names :meth:`Transcript.open` will try within one second before giving up and
#: appending to the last of them. Sized for "a person or a script started several setups quickly",
#: not for a fork bomb.
_NAME_COLLISION_LIMIT: int = 50

#: Default names this PROCESS has already handed out. The file behind a name does not exist until
#: its first record, so the on-disk check alone cannot tell two ``open()`` calls in the same second
#: apart. Module state is the smallest thing that can: it is write-only-grow, holds nothing but
#: paths this process chose, and is never read by anything else. It is deliberately NOT a
#: reservation on disk — see :meth:`Transcript.open` for why an empty log is worse.
_ISSUED_NAMES: set = set()


# =============================================================================================
# Redaction
#
# The NAME rule is security.py's, called rather than copied. The VALUE rules below are the only
# literal patterns this module owns, and they exist for the one case a name rule cannot cover: a
# token sitting in a sentence with nothing next to it.
# =============================================================================================
#: Vendor token shapes that identify themselves. Five entries, each anchored on a prefix the vendor
#: publishes as stable, with a length floor that keeps them off ordinary prose. This list is
#: deliberately short: every addition is a new way to destroy legitimate content, and the general
#: case (an unnamed, unprefixed secret) is not solvable by pattern matching at all — see the module
#: docstring for why the real mitigation is structural.
BARE_TOKEN_PATTERNS: Tuple[re.Pattern, ...] = (
    re.compile(r"\bhf_[A-Za-z0-9]{16,}"),                    # Hugging Face user access token
    re.compile(r"\bsk-(?:ant-)?[A-Za-z0-9_\-]{16,}"),        # OpenAI / Anthropic API key
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),             # GitHub personal / OAuth / app token
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),                     # AWS access key id
    re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}"),          # Slack token
    # ForgeLoop's own endpoint key. IMPORTED, not written here: `forgeloop.fleet.keys` mints these
    # and therefore owns the shape, and a sixth hand-written prefix in this file is a sixth thing to
    # remember to change. Its own module docstring named this list as the place its pattern ought to
    # be wired in and recorded the omission as "a real, current gap"; Batch 14 shipped a keystore
    # that hands users a `fl-` credential to paste around, so the gap is now one an assistant
    # transcript can actually fall into. The strict (32-character-floor) pattern is the right one
    # here: every real key is 43 characters, and a transcript is prose, where over-redaction
    # destroys content a user needs.
    _keys.BARE_KEY_RE,                                       # ForgeLoop fleet endpoint key
)

#: HTTP authentication schemes. A credential written as ``Authorization: Bearer <token>`` puts a
#: SCHEME WORD between the name and the secret, and a value rule that stops at the first space
#: redacts the word ``Bearer`` and leaves the token — which is the single most common shape a
#: credential takes in a header dump, a curl line or a proxy error body. The scheme is kept in the
#: output (it is not secret and it tells a reader what kind of credential was there); what follows
#: it is what goes.
_AUTH_SCHEME_WORDS: Tuple[str, ...] = ("Bearer", "Basic", "Digest", "Token", "ApiKey", "Bot",
                                       "OAuth")
#: The words above as one case-insensitive alternation. Built rather than written with ``(?i:...)``
#: because that inline-flag-group syntax needs Python 3.11 and this package supports 3.10, and
#: written as a generator rather than by hand so adding a scheme is one word in the tuple above.
_AUTH_SCHEMES: str = "(?:" + "|".join(
    "".join(f"[{ch.upper()}{ch.lower()}]" for ch in word) for word in _AUTH_SCHEME_WORDS) + ")"

#: Splits a matched value into ``(scheme, rest)`` when it began with one. Compiled once.
_SCHEME_HEAD_RE = re.compile(rf"^({_AUTH_SCHEMES})[ \t]+")

#: The value half of both pair rules, shared so the two cannot drift. In order: a scheme word plus
#: its token, a double-quoted run, a single-quoted run, then a bare run.
#:
#: The bare run excludes quotes and braces as well as the obvious terminators. Without that, an
#: INNOCENT outer key swallowed a secret inner one: in the text ``{"nested": {"token": "sk-..."}}``
#: the bare run matched ``{"token":`` as ``nested``'s value, consumed the inner name along with it,
#: and the scanner resumed past the only pair that mattered. Refusing to start a bare value on a
#: brace or a quote costs nothing real (a value that opens with one is structured, not a scalar) and
#: leaves each nested name to be matched on its own.
_VALUE_RE: str = (
    rf"(?P<value>{_AUTH_SCHEMES}[ \t]+\S{{1,4096}}"
    r"|\"[^\"\n]{0,4096}\"|'[^'\n]{0,4096}'|[^\s,;)}\]{\[\"']{1,4096})"
)

#: ``NAME = value`` / ``NAME: value``, quoted or not, with the NAME optionally quoted itself. The
#: NAME is captured and then tested with :func:`forgeloop.fleet.security.is_credential_like`; this
#: regex decides only where a name/value pair *is*, never which ones are secret.
#:
#: The optional quote around the name is what makes a serialised JSON object work when it arrives as
#: TEXT rather than as a dict — ``{"api_key": "sk-..."}`` inside an error message, a captured
#: command line, or a provider's response body. :func:`redact` walks real mappings and redacts them
#: by key, so the dict case never reaches this rule; the string case is exactly the one that used to
#: pass straight through, and the module docstring claims both are covered.
_ASSIGNMENT_RE = re.compile(
    r"(?P<quote>[\"']?)(?P<name>[A-Za-z_][A-Za-z0-9_.\-]{0,63})(?P=quote)"
    r"(?P<sep>\s*[:=]\s*)"
    + _VALUE_RE
)

#: ``--flag value`` / ``--flag=value``. Command lines are how a token most often appears without a
#: colon, and the launcher's ``extra_args`` is a real place one could be sitting.
_FLAG_RE = re.compile(
    r"(?P<quote>)(?P<name>--[A-Za-z][A-Za-z0-9_.\-]{0,63})"
    r"(?P<sep>[ =])"
    rf"(?P<value>{_AUTH_SCHEMES}[ \t]+\S{{1,4096}}"
    r"|\"[^\"\n]{0,4096}\"|'[^'\n]{0,4096}'|\S{1,4096})"
)


def _normalize_name(name: str) -> str:
    """A flag or field name in the shape :func:`is_credential_like` expects.

    ``--api-key`` and ``api.key`` and ``API_KEY`` are the same name written three ways, and only the
    third one matches security.py's word lists. Normalizing here rather than widening those lists
    keeps the lists readable and keeps this module from owning a second copy of them."""
    return str(name).lstrip("-").replace("-", "_").replace(".", "_").upper()


def _redact_pair(match: "re.Match") -> str:
    """Replacement for one ``name sep value`` match: keep the name, drop the value if it is secret.

    The name's own quotes are put back so a redacted JSON fragment still reads as one. The SCHEME
    word, when there was one, is kept in front of the marker: ``Authorization: Bearer [redacted]``
    says more to whoever reads the log than ``Authorization: [redacted]`` and gives away nothing."""
    if not is_credential_like(_normalize_name(match.group("name"))):
        return match.group(0)
    quote = match.group("quote") or ""
    value = match.group("value") or ""
    scheme = _SCHEME_HEAD_RE.match(value)
    tail = f"{scheme.group(1)} {REDACTED}" if scheme is not None else REDACTED
    return f"{quote}{match.group('name')}{quote}{match.group('sep')}{tail}"


def redact_text(text: str) -> str:
    """Redact key-shaped material inside one string.

    Three passes, cheapest-to-reason-about first: flag-style pairs, then assignment-style pairs, then
    the bare vendor token shapes. Order matters only in that the pair rules run before the bare
    rules, so ``HF_TOKEN=hf_abc...`` is redacted once as a pair rather than leaving the name attached
    to a second marker."""
    out = str(text)
    out = _FLAG_RE.sub(_redact_pair, out)
    out = _ASSIGNMENT_RE.sub(_redact_pair, out)
    for pattern in BARE_TOKEN_PATTERNS:
        out = pattern.sub(REDACTED, out)
    return out


def redact(value: Any, *, _depth: int = 0) -> Any:
    """Return ``value`` with anything key-shaped removed. The explicit gate every write passes.

    Two rules, applied everywhere:

    1. **A mapping key that names a credential loses its value entirely.** ``{"hf_token": "..."}``
       becomes ``{"hf_token": "[redacted]"}`` whatever the value's type — a dict under a key called
       ``credentials`` is not walked, it is replaced. Walking it would mean deciding which of its
       leaves were secret, and the key already answered that.
    2. **Every string is passed through :func:`redact_text`**, wherever it sits — a top-level field,
       a list element, a value under an innocent key. A secret does not become safe by being nested.

    Numbers, booleans and ``None`` pass through untouched: they cannot carry a key and rewriting
    them would corrupt the very fields :meth:`Transcript.resume` reads to rebuild progress (an
    ``installed: true`` that came back as a string would silently stop resuming from working).

    Anything that is not JSON data is stringified and then redacted. Records reaching here come from
    :func:`forgeloop.fleet.assistant.tools.invoke`, which guarantees plain data, so that arm is a
    net rather than a path."""
    if _depth > MAX_VALUE_DEPTH:
        return "[too deeply nested to record]"
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        text = redact_text(value)
        if len(text) > MAX_STRING_CHARS:
            return text[:MAX_STRING_CHARS] + "[...truncated by ForgeLoop's setup log]"
        return text
    if isinstance(value, Mapping):
        out: Dict[str, Any] = {}
        for key, item in value.items():
            name = str(key)
            if is_credential_like(_normalize_name(name)):
                out[name] = REDACTED
                continue
            out[name] = redact(item, _depth=_depth + 1)
        return out
    if isinstance(value, (list, tuple, set, frozenset)):
        ordered = sorted(value, key=repr) if isinstance(value, (set, frozenset)) else list(value)
        return _redact_sequence([redact(item, _depth=_depth + 1) for item in ordered])
    return redact(str(value), _depth=_depth + 1)


def _redact_sequence(items: List[Any]) -> List[Any]:
    """Apply the ONE rule a per-element scrub cannot see: ``["--api-key", "<secret>"]``.

    A command line split into a list separates the name from the value, so neither element is
    key-shaped on its own and both survive :func:`redact_text` untouched. That is the shape an
    ``argv`` or an ``extra_args`` takes, and it is the reason :data:`_FLAG_RE` exists at all — it
    just cannot fire once the space has become a comma.

    Deliberately narrow: it only looks at an element that is entirely a credential-like NAME (a
    ``--flag`` or a bare ``API_KEY``), and it only replaces the single element after it. Over-firing
    costs one list entry in a diagnostic; under-firing costs a key. No tool envelope in
    :mod:`forgeloop.fleet.assistant.tools` currently carries an argv, so today this is a net rather
    than a path — which is the right time to put it in."""
    out = list(items)
    for index, item in enumerate(out[:-1]):
        if not isinstance(item, str):
            continue
        bare = item.strip()
        if not bare or len(bare) > 66:
            continue
        if not re.fullmatch(r"-{0,2}[A-Za-z_][A-Za-z0-9_.\-]*", bare):
            continue
        if is_credential_like(_normalize_name(bare)) and isinstance(out[index + 1], str):
            out[index + 1] = REDACTED
    return out


# =============================================================================================
# Where transcripts live
# =============================================================================================
def transcript_dir(root: Optional[Path] = None, env: Optional[Mapping[str, str]] = None,
                   *, create: bool = True) -> Path:
    """``<fleet cache>/logs/assistant``, created if needed.

    Under ``logs`` rather than beside it because :data:`forgeloop.fleet.cache.SUBDIRS` is a closed
    set that :func:`forgeloop.fleet.cache.subdir` enforces, and a setup transcript is a captured log
    of a run — the same category as the runtime stdout already kept there. Its own subdirectory
    keeps it from being confused with a llama.cpp log by anybody clearing space.

    ``create=False`` computes the path without touching the disk. That exists for :func:`latest`,
    which is a QUESTION ("is there an earlier setup?") and had been answering it by creating three
    directories on a machine that had never run one. A read that writes is a read you cannot put in
    a status line, and it made ``forgeloop`` leave a cache tree behind on a box where nothing had
    ever been set up."""
    # `logs_dir` always creates; `subdir` is the one that takes the switch, and it is the function
    # `logs_dir` itself calls — so this is the same path by the same rule, not a second spelling.
    base = cache_mod.subdir("logs", root, env, create=create) / "assistant"
    if create:
        base.mkdir(parents=True, exist_ok=True)
    return base


_UNSAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_name(name: str) -> str:
    """A filename component from arbitrary text. Empty when nothing usable survives.

    Names come from a host, not from a model, but they are sanitized anyway: this is the only string
    in the assistant subsystem that becomes part of a path, and a rule that holds regardless of who
    supplied it is one fewer thing to re-audit when a future surface passes a user's own words
    through."""
    cleaned = _UNSAFE_NAME_RE.sub("-", str(name or "")).strip("-.")
    return cleaned[:64]


def latest(root: Optional[Path] = None,
           env: Optional[Mapping[str, str]] = None) -> Optional[Path]:
    """The most recently modified transcript, or ``None``.

    What ``forgeloop setup --resume`` uses when it is given no name. Ties break on the name so the
    answer is deterministic on a filesystem with coarse timestamps — which Windows, on a fast run,
    genuinely has.

    Creates nothing. A question about whether an earlier setup exists must be answerable on a
    machine that has never run one without leaving a cache tree behind as the side effect of
    asking."""
    try:
        entries = [p for p in transcript_dir(root, env, create=False).iterdir()
                   if p.is_file() and p.suffix == ".jsonl"]
    except OSError:
        return None
    if not entries:
        return None
    return max(entries, key=lambda p: (p.stat().st_mtime_ns, p.name))


# =============================================================================================
# Resume
# =============================================================================================
@dataclass(frozen=True)
class Resumed:
    """Everything recoverable from a transcript: the conversation, and what was actually achieved."""

    path: Path
    #: The raw records, redacted as they were written, in file order.
    records: Tuple[Dict[str, Any], ...] = ()
    #: The canonical message list, rebuilt so a new conversation carries its own history.
    messages: List[Dict[str, Any]] = field(default_factory=list)
    #: Progress, rebuilt by replaying the recorded tool results through :meth:`Goal.observe`.
    goal: Goal = field(default_factory=Goal)
    user_turns: int = 0
    tool_calls: int = 0
    #: Lines that could not be parsed. Almost always exactly one — the half-written last line of a
    #: log whose process was killed, which is precisely the case resume exists for.
    skipped_lines: int = 0
    started_at: float = 0.0
    last_at: float = 0.0

    @property
    def empty(self) -> bool:
        """True when there was nothing to resume from.

        Judged on the CONVERSATION, not on the file's byte count. A log can hold records and still
        carry nothing to pick up — an opening header and no exchange is what a run that died before
        its first turn leaves behind — and "picking up an earlier setup (0 messages, 0 actions)" is
        a worse answer than "there is nothing to pick up"."""
        return not (self.messages or self.user_turns or self.tool_calls)

    def summary(self) -> str:
        """What a surface prints when it offers to pick up where the last run stopped."""
        if self.empty:
            return "There is no earlier setup to pick up from."
        lines = [
            f"Picking up an earlier setup ({self.user_turns} message"
            f"{'' if self.user_turns == 1 else 's'}, {self.tool_calls} action"
            f"{'' if self.tool_calls == 1 else 's'}).",
            "What was already done, according to ForgeLoop's own record of what ran:",
            self.goal.summary(),
        ]
        if self.skipped_lines:
            lines.append(f"  ({self.skipped_lines} line"
                         f"{'' if self.skipped_lines == 1 else 's'} of the log could not be read "
                         f"and were skipped; the run was probably interrupted mid-write)")
        return "\n".join(lines)


# =============================================================================================
# The transcript itself
# =============================================================================================
class Transcript:
    """An append-only, redacted JSONL log of one setup conversation.

    ::

        log = Transcript.open("setup")
        convo = Conversation(backend, deps, transcript=log, confirm=ask)

    One record per line, one line per :class:`~forgeloop.fleet.assistant.loop.Event`, written and
    flushed as it happens. **Append-only and flushed-per-record** is the whole design: the failure
    this file exists to explain is frequently a crash, a kill, or a machine that ran out of memory
    partway through loading 20 GB of weights, and a buffered writer would lose exactly the last few
    records — the ones that say what went wrong. The cost is one file open per event, which for a
    conversation of a few dozen events is not measurable next to the things it is logging.

    The file handle is not held open between writes on purpose. A long setup can sit idle for an hour
    while a download runs; holding an open handle across that means a locked file on Windows and a
    log that a user cannot open to look at while they wait."""

    def __init__(self, path: Path, *,
                 clock: Callable[[], float] = time.time,
                 redactor: Callable[[Any], Any] = redact) -> None:
        """
        :param path: the ``.jsonl`` file. Its parent is created on first write.
        :param clock: injectable ``() -> float`` for timestamps, so tests are deterministic.
        :param redactor: injectable, so a test can PROVE redaction is on the write path by
            substituting one — and so a host with a stricter policy can supply its own. Substituting
            a weaker one is a decision the host is making explicitly and visibly, which is the only
            acceptable way for that to be possible at all.
        """
        self.path = Path(path)
        self.clock = clock
        self.redactor = redactor
        self._opened = False

    # -- construction ------------------------------------------------------------------------
    @classmethod
    def open(cls, name: str = "", *, root: Optional[Path] = None,
             env: Optional[Mapping[str, str]] = None,
             clock: Callable[[], float] = time.time,
             redactor: Callable[[Any], Any] = redact) -> "Transcript":
        """A NEW transcript under the fleet cache, named ``<name>.jsonl`` or stamped with the time.

        The default name is UTC-stamped to the second, which sorts chronologically as text and
        contains nothing about the machine or the user. A caller that wants to reopen a specific run
        passes the name back in — that is the only way this method returns a path that already
        exists.

        **A default name that is already taken gets a suffix**, because a stamp is only granular to
        the second and this method's contract is "a log of THIS run". Two setups started inside one
        second would otherwise append into one file, which is the same defect as the fixed
        ``setup.jsonl`` name that preceded this, just rarer and therefore harder to notice.

        "Taken" is checked against two things, because the file does not exist yet — it is created
        lazily, on the first record, and reserving it here would leave an empty log behind every
        time somebody Ctrl-Cs at the greeting. So: a name already on DISK (a previous run) and a
        name already handed out by THIS process (a caller that opened two in one second, which is
        every test that does so and any script driving setups in a loop). Neither check alone is
        enough and together they cover every case that is not two processes racing on the same
        machine inside one second, which the timestamp's own granularity makes unreachable to fix
        here."""
        stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime(clock()))
        given = _safe_name(name)
        base = transcript_dir(root, env)
        if given:
            return cls(base / f"{given}.jsonl", clock=clock, redactor=redactor)
        for suffix in ("",) + tuple(f"-{n}" for n in range(2, _NAME_COLLISION_LIMIT + 1)):
            candidate = base / f"setup-{stamp}{suffix}.jsonl"
            key = str(candidate)
            if not candidate.exists() and key not in _ISSUED_NAMES:
                _ISSUED_NAMES.add(key)
                return cls(candidate, clock=clock, redactor=redactor)
        # Every name in this second is taken, which means something is spinning. Append to the last
        # rather than raise: a missing log must never be the reason a setup does not start.
        return cls(base / f"setup-{stamp}-{_NAME_COLLISION_LIMIT}.jsonl",
                   clock=clock, redactor=redactor)

    @classmethod
    def resume_latest(cls, *, root: Optional[Path] = None,
                      env: Optional[Mapping[str, str]] = None,
                      clock: Callable[[], float] = time.time,
                      redactor: Callable[[Any], Any] = redact) -> Optional["Transcript"]:
        """The most recent transcript as a reopened, appendable log — or ``None`` if there is none."""
        found = latest(root, env)
        if found is None:
            return None
        return cls(found, clock=clock, redactor=redactor)

    # -- writing -----------------------------------------------------------------------------
    def record(self, event: Any) -> None:
        """Append one event. Redacts first, always.

        Accepts a :class:`~forgeloop.fleet.assistant.loop.Event` or any mapping. Everything else is
        a caller error and raises, because a transcript that silently swallowed the wrong type would
        produce a log that looks complete and is not — the worst possible outcome for a file whose
        only job is to be trusted after a failure."""
        if isinstance(event, Event):
            body = event.to_dict()
        elif isinstance(event, Mapping):
            body = dict(event)
        elif hasattr(event, "to_dict") and callable(event.to_dict):
            body = dict(event.to_dict())
        else:
            raise TranscriptError(
                f"Transcript.record wants an Event or a mapping, got {type(event).__name__}")
        self._write({"at": round(float(self.clock()), 3), **body})

    def note(self, kind: str, **fields: Any) -> None:
        """Append a record this module's own callers make — the opening header, a host's marker."""
        self._write({"at": round(float(self.clock()), 3), "kind": str(kind), **fields})

    def start(self, *, backend: Optional[Mapping[str, Any]] = None,
              tools: Optional[Sequence[str]] = None) -> None:
        """Write the opening record: the format version, and which brain and tools were in play.

        Worth its own line because "which backend was driving" is the first question anybody asks
        about a setup that behaved oddly, and by the time the log is read the environment that chose
        it is long gone."""
        self.note("open", format=FORMAT_VERSION, backend=dict(backend or {}),
                  tools=list(tools or []), privacy=PRIVACY_NOTE)

    def _write(self, record: Mapping[str, Any]) -> None:
        """The one place bytes reach the disk. Redaction is here so it cannot be routed around."""
        safe = self.redactor(dict(record))
        try:
            line = json.dumps(safe, sort_keys=True, default=str, ensure_ascii=False)
        except (TypeError, ValueError) as exc:  # pragma: no cover - redact() returns JSON data
            line = json.dumps({"at": record.get("at", 0.0), "kind": "note",
                               "code": "unserializable_record", "text": str(exc)})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # newline="\n" so a transcript written on Windows is byte-identical to one written anywhere
        # else. A log that differs by platform is a log two people cannot diff.
        with open(self.path, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(line + "\n")
            handle.flush()
        self._opened = True

    # -- reading -----------------------------------------------------------------------------
    def read(self) -> Tuple[List[Dict[str, Any]], int]:
        """``(records, skipped_lines)``. Never raises for a damaged or missing file.

        Unparseable lines are counted and skipped rather than fatal. That is not leniency for its own
        sake: the expected damage is a truncated final line from a process that was killed, and
        refusing to read a log because its last line is half-written would break resume in exactly
        the case resume is for."""
        records: List[Dict[str, Any]] = []
        skipped = 0
        try:
            text = self.path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return [], 0
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                parsed = json.loads(line)
            except ValueError:
                skipped += 1
                continue
            if isinstance(parsed, dict):
                records.append(parsed)
            else:
                skipped += 1
        return records, skipped

    def resume(self) -> Resumed:
        """Rebuild the conversation and the progress state machine from this log.

        Messages are reconstructed in the canonical (OpenAI) shape the loop uses, so a fresh
        :class:`~forgeloop.fleet.assistant.loop.Conversation` handed them continues rather than
        restarts. Progress is reconstructed by replaying the recorded tool-result envelopes through
        :meth:`~forgeloop.fleet.assistant.loop.Goal.observe` — the same code the live loop ran, so a
        resumed setup and the setup it resumes cannot disagree about what was achieved.

        Confirmations are deliberately NOT replayed as consent. A recorded yes says a person agreed
        to one download at one moment; it is not a standing permission, and re-granting it from a
        file would turn a log into an authorization token. The resumed conversation asks again if it
        needs to — and usually does not need to, because the thing that was agreed to has already
        happened and the state machine knows it."""
        records, skipped = self.read()
        messages: List[Dict[str, Any]] = []
        observations: List[Tuple[str, Optional[Mapping[str, Any]]]] = []
        user_turns = 0
        tool_calls = 0

        for record in records:
            kind = str(record.get("kind") or "")
            if kind == EVENT_USER:
                messages.append({"role": "user", "content": str(record.get("text") or "")})
                user_turns += 1
            elif kind == EVENT_ASSISTANT:
                messages.append({"role": "assistant", "content": str(record.get("text") or "")})
            elif kind == EVENT_TOOL_CALL:
                tool_calls += 1
                entry = {
                    "id": str(record.get("call_id") or f"call_{tool_calls}"),
                    "type": "function",
                    "function": {
                        "name": str(record.get("tool") or ""),
                        "arguments": json.dumps(record.get("arguments") or {}, sort_keys=True,
                                                default=str),
                    },
                }
                if not messages or messages[-1].get("role") != "assistant":
                    # A tool call whose narration turn carried no text: the loop still appended an
                    # assistant message for it, but an empty one is not written to the log. Recreate
                    # the hook so the wire shape stays legal (both dialects require the request turn
                    # to precede its results).
                    messages.append({"role": "assistant", "content": ""})
                messages[-1].setdefault("tool_calls", []).append(entry)
            elif kind == EVENT_TOOL_RESULT:
                envelope = record.get("result")
                envelope = envelope if isinstance(envelope, Mapping) else {}
                name = str(record.get("tool") or "")
                messages.append({
                    "role": "tool",
                    "tool_call_id": str(record.get("call_id") or ""),
                    "name": name,
                    "content": json.dumps(envelope, sort_keys=True, default=str),
                })
                observations.append((name, envelope))
            elif kind == EVENT_CONFIRMATION:
                continue  # see the docstring: a recorded yes is not a standing permission

        times = [float(r.get("at") or 0.0) for r in records if isinstance(r.get("at"), (int, float))]
        return Resumed(
            path=self.path,
            records=tuple(records),
            messages=messages,
            goal=Goal.replay(observations),
            user_turns=user_turns,
            tool_calls=tool_calls,
            skipped_lines=skipped,
            started_at=min(times) if times else 0.0,
            last_at=max(times) if times else 0.0,
        )

    # -- odds and ends -----------------------------------------------------------------------
    @property
    def exists(self) -> bool:
        """Is there a file on disk yet? A transcript is created lazily, on its first record."""
        return self.path.is_file()

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Transcript({str(self.path)!r})"


def replay_events(records: Iterable[Mapping[str, Any]]) -> List[Event]:
    """Turn stored records back into :class:`~forgeloop.fleet.assistant.loop.Event` objects.

    For a surface that wants to *re-render* an old setup — print it back the way it looked, rather
    than resume it. Unknown fields are dropped rather than passed through, so a log written by a
    newer ForgeLoop cannot inject an attribute into an older ``Event``."""
    known = {"kind", "text", "tool", "call_id", "arguments", "result", "ok", "granted", "stage",
             "code", "turn"}
    out: List[Event] = []
    for record in records:
        if not isinstance(record, Mapping) or not record.get("kind"):
            continue
        fields = {k: v for k, v in record.items() if k in known}
        fields["kind"] = str(fields.get("kind") or "")
        if "arguments" in fields and not isinstance(fields["arguments"], dict):
            fields.pop("arguments")
        if "result" in fields and not isinstance(fields["result"], dict):
            fields.pop("result")
        try:
            out.append(Event(**fields))
        except TypeError:  # pragma: no cover - `known` already filters the field set
            continue
    return out
