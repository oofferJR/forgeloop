"""Fleet keystore — issuing, storing, verifying and revoking the local endpoint's API keys.

Batches 12-13 got a model running at ``http://127.0.0.1:PORT/v1``. That endpoint has no
authentication at all, which is survivable exactly as long as nothing else can reach it. The moment
ForgeLoop offers that endpoint to *other* software — an editor plugin, an agent framework, a RAG
tool, anything built against the OpenAI or Anthropic SDKs — it needs the one thing every one of
those clients already knows how to send: an API key. This module owns those keys and nothing else.
No sockets, no HTTP, no subprocess, no GPU. It answers four questions and persists the answers:

* **Issue.** :func:`generate` mints ``fl-`` + :data:`KEY_ENTROPY_BYTES` bytes of
  :mod:`secrets` randomness and hands the plaintext back **exactly once**.
* **Store.** :class:`KeyStore` persists a SHA-256 digest and metadata to ``<cache_root>/keys.json``.
  A stolen keystore yields no usable key.
* **Verify.** :meth:`KeyStore.verify` turns a presented string into a record or ``None``, in
  :func:`hmac.compare_digest` and along a code path whose shape does not depend on whether the key
  exists.
* **Revoke.** :meth:`KeyStore.revoke` is effective on the next request, because verification reads
  the file every time. That is the entire reason a ForgeLoop gateway exists in front of
  llama-server: ``llama-server --api-key-file`` reads its keys **once, at startup**, so revoking a
  key there means restarting the model.

**Why the record cannot hold the plaintext, structurally.** :class:`ApiKey` is declared
``@dataclass(frozen=True, slots=True)``. ``slots=True`` means instances have no ``__dict__``, so
``record.plaintext = secret`` raises ``AttributeError`` — there is nowhere to put it. ``frozen=True``
means the declared fields cannot be reassigned either. A nullable ``plaintext: Optional[str] = None``
field would have been the obvious design and it is not good enough, for a reason worth stating
plainly: *a field that is usually None is a field that is sometimes not*. It would be populated on
the creation path (the one path that legitimately has the secret), and from that moment the value
would travel wherever the record travels — into ``to_dict``, into the JSON file, into a ``--json``
dump, into a repr in a traceback, into whatever a caller decided to log. Every one of those leaks
would then have to be prevented by discipline, and the discipline would have to hold for every
future edit by every future contributor. "Cannot" is a property of the type; "does not" is a
property of today's code. This module chooses the first, and :func:`generate` returns the plaintext
as a *separate return value* precisely so that the only thing holding it is the caller's own local
variable.

**Why SHA-256 and not bcrypt/scrypt/argon2.** Password hashes are slow on purpose because passwords
are drawn from a small, guessable distribution: the attack is a dictionary, and the defence is to
make each dictionary entry expensive. An API key here is 256 bits of CSPRNG output. There is no
dictionary. An attacker holding the digest must search a 2^256 space, and multiplying the cost of
each attempt by 100,000 changes "infeasible" into "infeasible". What a slow KDF *would* change is
the cost of the hot path: :meth:`KeyStore.verify` runs on **every request** through the gateway, and
a 100 ms KDF on a local endpoint that answers in 40 ms is a self-inflicted denial of service. There
is also no per-key salt, for the same reason: a salt defeats precomputation over a small input
space, and a 256-bit random key has no such space. All of this stops being true the day someone
lets a *user-chosen* string be a key. It must not become possible — see :func:`generate`, which is
the only way to mint one, and which never accepts a caller-supplied secret.

**Why the ``fl-`` prefix.** Not decoration. A key that is recognizable is a key a secret scanner can
find — git pre-commit hooks, GitHub push protection, CI log scrubbers and ForgeLoop's own
:data:`forgeloop.fleet.assistant.transcript.BARE_TOKEN_PATTERNS` all work by matching *published,
stable prefixes* (``hf_``, ``sk-``, ``ghp_``, ``AKIA``, ``xox``). An unprefixed 43-character base64
blob is indistinguishable from a hash, a nonce or a file id, so nothing can flag it and a leak stays
invisible. The prefix trades a trivial amount of obscurity for the ability to *detect the leak that
already happened*, which is the trade every vendor on that list has also made. :data:`BARE_KEY_RE`
is this module's contribution of that pattern, and as of Batch 14 the transcript scrubber imports it
rather than restating it, so a ForgeLoop key pasted into a transcript is caught by SHAPE and not
only by the ``name = value`` rules. :data:`KEYISH_RE` is the deliberately broader sibling used by
:func:`redact_keys` for log lines, where over-redaction is free; the gateway's access logger calls
that rather than keeping a copy.

**Fail-closed everywhere.** A corrupt ``keys.json`` is quarantined and reported as *empty*, which
means every key stops working until the user re-issues one. That is deliberate and it is the only
defensible direction: an authentication store that fails **open** on a parse error hands the
endpoint to whoever can corrupt a file. An ``expires_at`` that cannot be parsed counts as expired,
not as "no expiry". An unknown key, a revoked key, an expired key and a malformed key all return the
same ``None`` with the same shape of work behind it.

**Honest limits.**

* *This is not constant-time in the strong sense, and cannot be.* CPython is not a constant-time
  language: dict iteration, string interning, allocation, GC and the JSON parse in front of the
  comparison all vary with the data. What :meth:`KeyStore.verify` guarantees, and what
  ``tests/test_fleet_keys.py`` asserts structurally, is narrower and checkable: the digest is
  computed before anything is compared, **exactly one** :func:`hmac.compare_digest` call happens per
  stored record, there is no ``break``/``return`` inside the comparison loop, and the
  revocation/expiry check runs on the same shape of object whether or not anything matched. The real
  defence against a guessing attack is 256 bits of entropy; timing uniformity is the belt to that
  pair of braces.
* *File permissions are best-effort and much weaker on Windows.* See :func:`_restrict_file`.
* *Verification reads the file on every call.* A few hundred bytes per key and one ``open()`` per
  request, in exchange for revocation that takes effect immediately. A cache would need an
  invalidation story and would reintroduce exactly the staleness that made us put a gateway in front
  of llama-server in the first place.
* *Two processes writing at the same millisecond can still have one win.* Same read-modify-write
  plus atomic-replace story as :class:`forgeloop.fleet.cache.ConfigStore`, and the same honest
  caveat: this is a file for one user's machine, not a database.
* *Usage counters are advisory.* They are updated after the fact by whoever handled the request; a
  crash between serving and recording loses a count. They are for "which key is my editor using",
  not for billing.

PURE STDLIB.
"""
from __future__ import annotations

import hashlib
import contextlib
import hmac
import json
import logging
import os
import re
import secrets
import threading
import time
from collections.abc import Mapping as _ABCMapping
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from forgeloop.fleet.cache import _quarantine, cache_root
from forgeloop.fleet.types import FleetError
from forgeloop.fleet.util import PathLike, short_hash, write_json, write_text_atomic

LOG = logging.getLogger("forgeloop.fleet.keys")

EnvMap = Mapping[str, str]


class KeyStoreError(FleetError):
    """Raised for a caller mistake in this module — a bad name, a bad scope, a duplicate key.

    Subclasses :class:`~forgeloop.fleet.types.FleetError` so the whole provisioning path is still
    one ``except`` for a caller, matching ``TranscriptError`` and ``LaunchError``.

    **No exception raised from this module ever carries a plaintext key in its message.** That is
    not a convention, it is checked: the only function that ever holds a plaintext is
    :func:`generate` (which validates the *shape* and reports the offending *character class*, never
    the value) and :func:`write_api_key_file` (which reports positions and counts). An exception
    message is a string that ends up in a log, a traceback, a bug report and an LLM transcript, and
    a credential in one is a credential in all four."""


# =============================================================================================
# Constants
# =============================================================================================
#: The prefix every ForgeLoop key carries. See the module docstring: this exists so a leaked key is
#: *findable* by a scanner. Chosen short and lowercase with a hyphen so it cannot be mistaken for a
#: vendor prefix already in circulation (``sk-``, ``hf_``, ``ghp_``, ``xox``-, ``AKIA``).
KEY_PREFIX: str = "fl-"

#: Bytes of randomness handed to :func:`secrets.token_urlsafe`. 32 bytes = **256 bits**, encoded as
#: 43 URL-safe base64 characters. Not a tunable: it is the standard "as strong as the hash behind
#: it" figure, it matches the 256-bit output of :data:`HASH_ALGORITHM`, and there is no adversary
#: model in which the difference between 256 and 512 bits of a CSPRNG matters while the difference
#: in a pasted string's length does.
KEY_ENTROPY_BYTES: int = 32

#: Characters :func:`secrets.token_urlsafe` can emit. Enforced on every minted key (see
#: :func:`generate`) because it is what makes the llama.cpp ``--api-key-file`` format safe: a key
#: containing a newline would forge extra keys, a leading ``#`` would silently become a comment and
#: a **disappear**, and a comma would split into two keys under ``--api-key``'s CSV parser. None of
#: those characters are in this set, so none of those failures can be reached.
_TOKEN_RE = re.compile(r"\A[A-Za-z0-9_\-]+\Z")

#: The digest algorithm. Named in the record (:attr:`ApiKey.hash_alg`) rather than assumed, so a
#: future move to SHA-3 or BLAKE2 can be a migration instead of a guess about what old rows mean.
HASH_ALGORITHM: str = "sha256"

#: Characters in the public key id. 12 hex chars = 48 bits over a store that will hold tens of keys.
KEY_ID_CHARS: int = 12

#: The scanner pattern for a ForgeLoop key sitting bare in text, offered for reuse (see the module
#: docstring). The 32-character floor is a deliberate trade: a real key is 43 characters, so this
#: never misses one, while ``fl-my-long-descriptive-branch`` in ordinary prose stays untouched. The
#: cost is that a *deliberately short* key minted by an injected test ``rng`` is not matched — which
#: is correct, because a test key is not a secret.
BARE_KEY_RE = re.compile(r"\bfl-[A-Za-z0-9_\-]{32,}")

#: The **log scrubber's** pattern, deliberately broader than :data:`BARE_KEY_RE`, and the one
#: :func:`redact_keys` uses. Two differences, each with a reason:
#:
#: * a **6**-character floor rather than 32, because a log line is not prose. Over-redacting
#:   ``fl-something`` in an access log costs a reader nothing; under-redacting a short key minted by
#:   an injected ``rng`` — which is exactly what a test or a scripted deployment produces — writes a
#:   working credential into a terminal, a scrollback and whatever ships that scrollback onward.
#: * ``fl_`` as well as ``fl-``, because :func:`generate` will never emit it but a user who
#:   hand-edited a key file or a tool that normalised a hyphen might, and the cost of the extra
#:   alternative is one more harmless mask.
#:
#: The strict pattern is for deciding *"is this string a real key?"* (:func:`looks_like_api_key`);
#: this one is for deciding *"could this be one? then do not print it."* Two questions, two
#: patterns, both here — which is the point. Until this batch the gateway carried its own private
#: copy of this regex and the two were free to drift.
KEYISH_RE = re.compile(r"\bfl[-_][A-Za-z0-9_\-]{6,}")

#: What :func:`redact_keys` puts in a key's place. Keeps the ``fl-`` so a reader can tell that a
#: ForgeLoop key was removed rather than some other token.
KEY_REDACTION: str = "fl-<redacted>"

#: Filename under the fleet cache root. Deliberately at the root and not in one of
#: :data:`forgeloop.fleet.cache.SUBDIRS`: that tuple is a closed set owned by ``cache.py`` and
#: policed by :func:`~forgeloop.fleet.cache.subdir`, and the keystore is not one of those five
#: categories of regenerable cache. It is the one file here the user cannot regenerate.
KEYS_FILENAME: str = "keys.json"

#: Bumped when the on-disk shape changes incompatibly. Written into the file header AND into every
#: record, so a future loader can migrate rather than guess.
KEYS_SCHEMA_VERSION: int = 1

#: Suffix of the advisory lock file that serialises read-modify-write across PROCESSES. See
#: :func:`_locked`. It holds nothing — it exists only to be locked — and it is created 0600 inside
#: the already-0700 keystore directory.
LOCK_SUFFIX: str = ".lock"

#: How long :meth:`KeyStore._read` keeps retrying a *transient* read failure before giving up and
#: reporting the store as empty. On Windows, ``os.replace`` briefly locks the destination, so a
#: reader that lands in that window gets ``PermissionError`` — and "empty" means every key stops
#: working, so treating a 30-microsecond sharing violation as "this store has no keys" would 401 a
#: legitimate request for no reason. Corruption is still fail-closed; only I/O is retried.
READ_RETRY_S: float = 0.5

#: Sleep between those retries.
READ_RETRY_INTERVAL_S: float = 0.01

#: How long :func:`_acquire` waits for the cross-process lock before giving up and proceeding
#: unlocked. Generous, because the only thing on the other side is another ForgeLoop process
#: holding it for the microseconds a small JSON rewrite takes; bounded, because a peer that wedged
#: while holding it must not make ``forgeloop fleet key new`` hang forever.
LOCK_WAIT_S: float = 5.0

#: Poll interval while waiting. See :func:`_acquire` for why this is not the OS's own blocking mode
#: on Windows.
LOCK_SPIN_INTERVAL_S: float = 0.002

#: Process-wide locks, one per resolved keystore path. Two :class:`KeyStore` instances pointing at
#: the same file — which is the normal case, since every method constructs its own view of the
#: world — must contend for the same lock, so the lock cannot live on the instance.
_PATH_LOCKS: Dict[str, threading.RLock] = {}
_PATH_LOCKS_GUARD = threading.Lock()

#: Memoised ``str(path) -> str(resolved path)``, so the ``realpath`` syscall behind
#: :func:`_path_lock` is paid once per spelling rather than on every authentication.
_RESOLVED_PATHS: Dict[str, str] = {}


def _path_lock(path: Path) -> threading.RLock:
    """The process-wide lock for one keystore path. Created on first use.

    Keyed on the RESOLVED path so that two :class:`KeyStore` objects spelling the same file
    differently — one built from ``root=``, one from ``path=``, one through a symlinked cache
    directory — contend for the same lock rather than for two that protect nothing.

    ``resolve()`` is a syscall (``realpath``) and this runs on the read path of every
    authentication, so the resolution is memoised on the spelling. The mapping is one small string
    per keystore path a process ever touches, which is one."""
    raw = str(path)
    with _PATH_LOCKS_GUARD:
        key = _RESOLVED_PATHS.get(raw)
        if key is None:
            try:
                key = str(path.resolve() if path.is_absolute() else path.absolute())
            except OSError:  # pragma: no cover - an unresolvable path still deserves a lock
                key = raw
            _RESOLVED_PATHS[raw] = key
        lock = _PATH_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _PATH_LOCKS[key] = lock
        return lock


@contextlib.contextmanager
def _file_lock(path: Path):
    """Best-effort EXCLUSIVE advisory lock on ``<path>.lock``, held for the block. Never raises.

    This is the half of the story a thread lock cannot tell. ForgeLoop genuinely runs two processes
    against one keystore — a gateway serving requests and stamping ``last_used_at``, and a second
    terminal running ``forgeloop fleet key revoke`` — and read-modify-write across processes without
    a lock has a failure mode that is not merely a lost counter:

    1. the gateway reads the records (the key is active),
    2. the CLI reads, sets ``revoked_at``, writes,
    3. the gateway writes back the copy it read in step 1 — **and the revocation is gone**.

    The key then keeps working, which is the exact opposite of the property the whole gateway design
    rests on. A lock around the read *and* the write closes that window.

    ``fcntl.flock`` on POSIX, ``msvcrt.locking`` on Windows; both are stdlib and neither is
    available everywhere (a network filesystem may refuse, a stripped build may lack the module).
    Failure to lock is logged at debug and the block runs anyway — degrading to the previous
    last-writer-wins behaviour is strictly better than refusing to issue a key because a lock file
    could not be created."""
    lock_path = path.with_name(path.name + LOCK_SUFFIX)
    fd = -1
    locked = False
    try:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            # os.open with an explicit mode rather than open() + chmod: the mode applies at
            # CREATION on POSIX, so there is no window and no second syscall on the hot path. The
            # file is empty and always will be — it exists to be locked, not to be read — so even
            # if the mode is ignored (Windows) nothing is disclosed by it.
            fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        except OSError as exc:  # pragma: no cover - unwritable cache directory
            LOG.debug("keys: no lock file at %s (%s); continuing unlocked", lock_path, exc)
            fd = -1
        if fd >= 0:
            locked = _acquire(fd)
        yield
    finally:
        if fd >= 0:
            if locked:
                _release(fd)
            with contextlib.suppress(OSError):
                os.close(fd)


def _acquire(fd: int) -> bool:
    """Take the OS lock on the lock file descriptor. Returns whether it was taken. Never raises.

    **A bounded spin on the non-blocking mode, on both platforms** — two different reasons that
    want the same shape:

    * Windows, because ``msvcrt.locking``'s blocking mode (``LK_LOCK``) is documented to retry 10
      times at **one-second** intervals. A contended lock therefore costs a whole second even though
      the holder is finished in microseconds. Measured with three processes writing one keystore:
      two of them got ONE update through in eight seconds while the third got seventeen —
      starvation, not serialisation. ``LK_NBLCK`` in a :data:`LOCK_SPIN_INTERVAL_S` loop turns the
      same wait into microseconds.
    * POSIX, because a blocking ``flock`` waits *forever*. The kernel queue is fairer than a spin
      and that is a real advantage, but it is not worth ``forgeloop fleet key new`` hanging with no
      output because another process wedged while holding the file. Contention here is a couple of
      processes each holding the lock for one small JSON rewrite, so the fairness a blocking wait
      buys is worth little and the bound is worth a lot.

    Bounded by :data:`LOCK_WAIT_S`, after which this gives up and returns ``False``: the caller then
    proceeds unlocked, which is exactly the pre-lock behaviour and a far better answer than blocking
    a user's command forever."""
    deadline = time.monotonic() + max(0.0, LOCK_WAIT_S)
    try:
        if os.name == "nt":
            import msvcrt

            def attempt() -> None:
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            def attempt() -> None:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

        while True:
            try:
                attempt()
                return True
            except OSError:
                if time.monotonic() >= deadline:
                    LOG.debug("keys: keystore lock busy for %.1fs; continuing unlocked",
                              LOCK_WAIT_S)
                    return False
                time.sleep(LOCK_SPIN_INTERVAL_S)
    except (ImportError, ValueError) as exc:  # pragma: no cover - platform dependent
        LOG.debug("keys: could not lock the keystore (%s); continuing unlocked", exc)
        return False


def _release(fd: int) -> None:
    """Drop the OS lock. Never raises — the descriptor is about to be closed either way."""
    try:
        if os.name == "nt":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_UN)
    except (OSError, ImportError, ValueError):  # pragma: no cover - platform dependent
        pass

#: How long a revoked record is kept before :meth:`KeyStore.prune` will remove it. **A prior, not a
#: measurement**: 30 days is chosen so that a revoked key is still visible in ``fleet keys list``
#: through a monthly review, which is the only thing the retained record is good for — the key
#: itself stopped working the instant it was revoked. Callers that want a different policy pass
#: ``keep_revoked_s``.
DEFAULT_REVOKED_RETENTION_S: float = 30.0 * 24 * 3600

#: Ceiling on a key's human label. Long enough for "opencode on the desktop, read-only", short
#: enough that a table stays a table.
MAX_NAME_CHARS: int = 128

#: A scope name. Lowercase, no spaces, no punctuation beyond ``.:_-`` — so a scope can be printed in
#: a log line, put in a JSON array and compared with ``==`` without anybody needing to think about
#: normalisation.
_SCOPE_RE = re.compile(r"\A[a-z0-9][a-z0-9._:-]{0,63}\Z")

#: Suggested scope vocabulary. Deliberately NOT enforced — the gateway that consumes these decides
#: what a scope means, and a keystore that rejects an unknown scope would have to be edited every
#: time the gateway grew a capability. Named here so the spellings do not drift.
SCOPE_CHAT: str = "chat"
SCOPE_MODELS: str = "models"
SCOPE_ADMIN: str = "admin"

#: Header written at the top of a ``--api-key-file``. Every line starts with ``#`` at **column
#: zero**, which is exactly what llama.cpp requires — see :func:`write_api_key_file` for the
#: verbatim upstream condition. No timestamp: the output is deterministic so the file diffs cleanly
#: and a test can assert on it.
API_KEY_FILE_HEADER: Tuple[str, ...] = (
    "# ForgeLoop-managed API keys for llama.cpp --api-key-file.",
    "# One key per line. Lines whose FIRST character is '#' are comments.",
    "# Generated by ForgeLoop; do not edit by hand, and do not commit this file.",
    "# These are PLAINTEXT keys. ForgeLoop's own keystore holds only hashes.",
)


# =============================================================================================
# Time
# =============================================================================================
def _utc_stamp(epoch: float) -> str:
    """Format an epoch seconds value as ``2026-08-29T14:03:11Z``.

    Same spelling :func:`forgeloop.fleet.cache._utc_now` uses, so timestamps across the fleet's
    JSON files sort and compare as plain strings.

    Every stamping path in this module funnels through here, which is why the range check lives
    here too. ``time.gmtime`` raises a bare ``OverflowError`` (or ``OSError`` on Windows, or
    ``ValueError`` for NaN) for a value outside the platform's ``time_t``, and a user who types
    ``--expires-in 100000000000`` — seconds where they meant days — would otherwise get one of
    those escaping a package whose whole contract is that its failures are
    :class:`~forgeloop.fleet.types.FleetError`. Converted here, once, with a message that names the
    actual mistake."""
    try:
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(float(epoch)))
    except (OverflowError, OSError, ValueError) as exc:
        raise KeyStoreError(
            f"keys: {epoch!r} is not a representable point in time ({exc}). If this came from "
            f"an expiry, note that it is measured in SECONDS.") from exc


def _utc_now() -> str:
    """Now, as an ISO-8601 UTC string. The only unconditional clock read in this module.

    Every function that stamps a record takes an injectable ``now``, so no test depends on wall
    time."""
    return _utc_stamp(time.time())


def _parse_utc(stamp: Optional[str]) -> Optional[float]:
    """Parse an ISO-8601 UTC stamp back to epoch seconds; ``None`` when it cannot be parsed.

    Written by hand rather than with :meth:`datetime.datetime.fromisoformat` because that method
    only learned to accept a trailing ``Z`` in Python 3.11 and this package supports 3.10 — the
    exact-format path is tried first and the tolerant path is the fallback, so a hand-edited
    ``2026-08-29T14:03:11+00:00`` still loads.

    A naive value is *assumed UTC*, which is right because everything this module writes is UTC and
    says so with a ``Z``. The ``None`` return is load-bearing: :meth:`ApiKey.is_expired` treats an
    unparseable expiry as EXPIRED, so a corrupted timestamp denies access rather than granting
    it forever."""
    text = str(stamp or "").strip()
    if not text:
        return None
    candidate = text[:-1] if text.endswith("Z") else text
    try:
        parsed = datetime.strptime(candidate, "%Y-%m-%dT%H:%M:%S")
    except ValueError:
        try:
            parsed = datetime.fromisoformat(candidate)
        except ValueError:
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


# =============================================================================================
# Filesystem permissions
# =============================================================================================
def _secure_dir(directory: Path) -> None:
    """Create ``directory`` and make it owner-only (0700) where the OS supports it. Never raises.

    This is not cosmetic — it is what actually closes the hole that ``0600 on the file`` leaves
    open. :func:`~forgeloop.fleet.util.write_text_atomic` writes a sibling temp file and
    ``os.replace``\\ s it into position, and that temp file is created with the process umask (0644 on
    POSIX). Chmod-ing the *result* therefore leaves a window, however short, in which a
    world-readable file containing the keystore exists on disk. Chmod-ing the *directory* to 0700
    removes the window entirely: on POSIX, a process without execute permission on the directory
    cannot open a path inside it whatever the file's own mode says. That is why this function
    exists rather than a lone chmod on the target."""
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:  # pragma: no cover - depends on filesystem
        LOG.warning("keys: cannot create %s (%s)", directory, exc)
        return
    if os.name == "nt":
        return
    try:
        os.chmod(directory, 0o700)
    except OSError as exc:  # pragma: no cover - depends on filesystem
        LOG.debug("keys: could not restrict directory %s (%s)", directory, exc)


def _restrict_file(path: Path) -> None:
    r"""Make ``path`` readable and writable by its owner only (0600). Never raises.

    **What this gives you on POSIX.** Exactly what it says: mode ``0600``. Combined with
    :func:`_secure_dir`'s ``0700`` on the parent, another user on the machine cannot read the
    keystore or the generated ``--api-key-file``, and root still can — as always.

    **What this gives you on Windows, honestly.** Much less, and it is important not to pretend
    otherwise. Windows has no POSIX mode bits; ``os.chmod`` on Windows only toggles the
    **read-only attribute** and ignores everything else in the mode — passing ``0o600`` does not
    make the file owner-only, it makes it writable, which is a no-op for our purposes. Access is
    governed by the file's **ACL**, which the file inherits from its parent directory, and this
    module does not set an explicit DACL (doing so from pure Python means ``ctypes`` against
    ``advapi32`` or shelling out to ``icacls``, and this package is stdlib-only and does not spawn
    processes to protect a file it could instead put somewhere safe).

    In practice on the default path that inheritance is adequate: ``%LOCALAPPDATA%`` on a normal
    Windows profile grants access to the owning user, SYSTEM and Administrators, and not to other
    interactive users. The failure case is real and worth naming: if ``FORGELOOP_HOME`` is pointed
    at a directory with a permissive ACL — a shared drive, ``C:\Temp``, a synced folder — the
    keystore inherits *that*, and nothing in this function will tell you. **On Windows, the security
    of the keystore is the security of the directory you put it in.** The mitigation is to leave the
    cache root at its default. The compensating control is the one that does not depend on the
    filesystem at all: the file holds only digests.

    Always best-effort, never fatal. A keystore that cannot be tightened is still a keystore that
    works; refusing to run because a chmod failed would break exactly the locked-down and exotic
    filesystems where this is most likely to fail and least likely to matter."""
    try:
        os.chmod(path, 0o600)
    except OSError as exc:  # pragma: no cover - depends on filesystem/platform
        LOG.debug("keys: could not restrict %s (%s)", path, exc)


def _atomic_write_text(path: Path, text: str) -> Path:
    """Atomically write ``text`` to ``path`` with LF endings and 0600, via a sibling temp + replace.

    The **mechanism** is :func:`~forgeloop.fleet.util.write_text_atomic`, which is the package's one
    implementation of the temp-name/replace/cleanup dance — the same one
    :func:`~forgeloop.fleet.util.write_json` uses for :meth:`KeyStore._write` a few lines below. It
    used to be a hand-copied "line-for-line mirror" of ``write_json`` here, with a comment saying
    the two must not drift; a comment is not a mechanism, so now there is only one copy. What this
    module adds is the two things a *credential* file needs and a JSON cache does not:

    ``newline="\\n"`` is not a style choice. llama.cpp reads this file with ``std::getline``, which
    splits on ``\\n`` and **does not strip a trailing ``\\r``**. A CRLF file written on Windows and
    read by a llama-server on Linux (or in WSL, or in a container over a bind mount) would register
    every key with an invisible carriage return on the end, and every request would then fail
    authentication with no diagnosable reason. Writing LF is correct on both platforms because
    Windows text-mode reads translate ``\\r\\n`` to ``\\n`` and leave a lone ``\\n`` alone.

    ``before_replace=_restrict_file`` tightens the TEMP file to 0600 before it is moved into place,
    so the finished file is never visible at the process umask even for an instant; the second
    :func:`_restrict_file` after the replace is the belt to that brace, for a platform where the
    mode does not survive the move."""
    _secure_dir(path.parent)
    write_text_atomic(path, text, newline="\n", before_replace=_restrict_file)
    _restrict_file(path)
    return path


# =============================================================================================
# Hashing and identity
# =============================================================================================
def key_digest(plaintext: Any) -> str:
    """The stored digest for a presented key: hex SHA-256 of its UTF-8 bytes.

    Total: any input at all produces a 64-character hex string, including ``None``, an empty string
    and a bytes object. That totality is a security property, not laziness —
    :meth:`KeyStore.verify` must be able to hash whatever arrived over HTTP and then compare it,
    with no validation step in front that could return early and leak, through timing, that the
    presented value was not even key-shaped.

    No salt and no key-stretching; see the module docstring for why both are the right call for a
    256-bit CSPRNG secret and would be badly wrong for a user-chosen one."""
    if isinstance(plaintext, (bytes, bytearray)):
        raw = bytes(plaintext)
    else:
        raw = str("" if plaintext is None else plaintext).encode("utf-8", "surrogatepass")
    return hashlib.new(HASH_ALGORITHM, raw).hexdigest()


def key_id_for(digest: str) -> str:
    """The public id for a key, derived from its digest: 12 hex characters.

    A *hash of the hash* (via :func:`~forgeloop.fleet.util.short_hash`) rather than a slice of the
    digest itself. Slicing would be safe in practice — a 48-bit window onto a SHA-256 of a 256-bit
    random secret does not help anyone brute-force it — but "the public id is a piece of the stored
    secret material" is a sentence nobody should have to reason about twice. Hashing again makes the
    id unarguably independent, costs one microsecond, and keeps it deterministic so the same key
    always has the same id.

    The id is safe to print, log, put in a URL and paste into a bug report. It is **not** a
    credential and cannot be used to authenticate: possessing it does not let you produce the key."""
    return short_hash(str(digest), length=KEY_ID_CHARS)


def looks_like_api_key(text: Any) -> bool:
    """True when ``text`` contains something shaped like a ForgeLoop key. See :data:`BARE_KEY_RE`.

    Used to refuse a *label* that is actually a pasted key (:meth:`KeyStore.create`), which is a
    real and common accident — the terminal shows the key exactly once, the user copies it, and the
    next prompt asking for a name receives it. Labels are printed everywhere ids are, so a key in a
    label is a key in every future ``fleet keys list``.

    Shape-matching only, and therefore imperfect in the usual direction: it cannot recognise a key
    that has been truncated, re-encoded or mangled, and no pattern can. The structural protections
    are what this module actually relies on."""
    return bool(BARE_KEY_RE.search(str(text or "")))


def redact_keys(text: Any, replacement: str = KEY_REDACTION) -> str:
    """Mask anything key-shaped in ``text``. The one masker for ForgeLoop keys in the package.

    Called by :func:`forgeloop.fleet.gateway.server.scrub` before an access line is logged, and
    reachable by anything else that is about to print a string that might have passed near a key.

    It lives **here**, in the module that decides what a key looks like, rather than next to each
    caller. The gateway used to carry its own ``_KEYISH`` regex, and it had already drifted from
    this module's: a different prefix set and a different length floor, in a file whose author had
    no reason to know :data:`BARE_KEY_RE` existed. Two patterns for "what is a ForgeLoop key" is
    exactly the duplication that ends with the log scrubber missing the shape the minter started
    emitting last release.

    A **backstop, never the mechanism.** Nothing that handles a key should be putting it in a
    string in the first place — the gateway reads the presented key into a local, hands it to
    :meth:`KeyStore.verify`, and drops it. This exists for the next place somebody formats a
    request into a line."""
    return KEYISH_RE.sub(replacement, str(text))


# =============================================================================================
# Records
# =============================================================================================
@dataclass(frozen=True, slots=True)
class KeyUsage:
    """Per-key accounting: how many requests, how many tokens. **Numbers only, forever.**

    Every field is an ``int``. There is no field that can hold a prompt, a completion, a model
    name, a URL, an error message or a user id, and that is the whole design — the guarantee "no
    prompt or completion text is ever recorded" is enforced by there being nowhere to record it,
    not by a caller remembering not to. :meth:`KeyStore.record_usage` is the only writer and it
    accepts only integers (it raises on anything else rather than coercing, so a caller who passes
    a string gets an error instead of ``"hello"`` quietly becoming part of the store).

    This follows the same discipline as :func:`forgeloop.fleet.cache.redact`, which drops
    ``BenchmarkResult.error`` wholesale and replaces it with a boolean because "runtime error text
    can and does echo the prompt". The lesson generalises: the way to guarantee text does not leak
    is to have no place to put text, and where a place is unavoidable, to allowlist the fields that
    may exist rather than to scrub the ones that may not.

    Frozen and slotted like :class:`ApiKey`; updates produce a new instance via
    :func:`dataclasses.replace`."""

    requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        """Prompt + completion. A property, not a field, so the two can never disagree on disk."""
        return int(self.prompt_tokens) + int(self.completion_tokens)

    def to_dict(self) -> Dict[str, int]:
        """The persisted shape. Written out by hand — see :meth:`ApiKey.to_dict`."""
        return {
            "requests": int(self.requests),
            "prompt_tokens": int(self.prompt_tokens),
            "completion_tokens": int(self.completion_tokens),
        }

    @classmethod
    def from_dict(cls, data: Any) -> "KeyUsage":
        """Decode leniently: anything not a plain non-negative integer becomes ``0``.

        The asymmetry with the write path is deliberate. :meth:`KeyStore.record_usage` **raises** on
        a non-integer, because that is a live caller trying to put something in the store and the
        thing being defended is that no text gets in. Decoding is the opposite situation: the bad
        value is already on disk and cannot be un-written, and the question is what it should cost.
        A counter is advisory (see the module docstring), so a garbled one costs a counter. Raising
        here would propagate into :meth:`ApiKey.from_dict` and make :meth:`KeyStore._read` drop the
        whole record — losing the user a **working key** because a request count was a string."""
        if not isinstance(data, _ABCMapping):
            return cls()
        return cls(
            requests=_count_or_zero(data.get("requests")),
            prompt_tokens=_count_or_zero(data.get("prompt_tokens")),
            completion_tokens=_count_or_zero(data.get("completion_tokens")),
        )


@dataclass(frozen=True, repr=False, slots=True)
class ApiKey:
    """One issued key, as stored: identity, policy, accounting, and a digest. **Never a secret.**

    ``frozen=True, slots=True`` is the load-bearing part of the declaration and the module docstring
    explains it at length: ``slots`` removes the instance ``__dict__`` so no attribute that is not
    declared here can be attached, and ``frozen`` stops the declared ones being reassigned. The
    result is that ``record.plaintext = key`` **raises at the line that wrote it**, in every
    environment, forever — as opposed to an ``Optional[str] = None`` field, which would make "the
    record does not carry the secret" a claim about the current control flow rather than a property
    of the type.

    One implementation detail, stated because a test would otherwise encode a version-specific
    accident: *which* exception that assignment raises depends on the CPython version. Reassigning a
    declared field is always ``dataclasses.FrozenInstanceError``. Attaching an **undeclared** one is
    ``AttributeError`` on a plain slotted class, but on the CPython versions where
    ``frozen=True, slots=True`` generates a ``__setattr__`` that closes over the *pre-slots* class
    object (3.12.2, the interpreter this is developed against, among others), the fallthrough
    ``super(cls, self).__setattr__`` raises ``TypeError`` instead. Both block the write and in
    neither case does the attribute come into existence — ``hasattr(record, "plaintext")`` stays
    ``False``. Nothing may depend on the type, so the test asserts the *outcome*.

    Field notes worth having:

    * ``id`` — public, short, derived from the digest by :func:`key_id_for`. This is what goes in
      logs, tables, ``--json`` output and revocation commands. It authenticates nothing.
    * ``key_hash`` — the SHA-256 hex of the plaintext. Not a secret in the sense the key is (it
      cannot be replayed), but it is not printed either: :meth:`public_dict` omits it and
      :meth:`__repr__` never shows it, because a digest in a log is a target for an offline attack
      the day somebody weakens :func:`generate`.
    * ``hash_alg`` — recorded so a future move to a different digest can be a *migration* rather
      than a guess about what old rows mean. **It is deliberately not used to select the algorithm
      at verification time.** :meth:`KeyStore.verify` always hashes with :data:`HASH_ALGORITHM`.
      Reading an algorithm name out of the file and then honouring it is the JWT ``alg``-confusion
      bug wearing different clothes: it lets whoever can write the file choose the primitive, and
      the interesting choices are the weak ones. As written, a record whose ``hash_alg`` disagrees
      simply fails to verify — which is the fail-closed direction and is exactly the signal that a
      migration is due.
    * ``scopes`` — a tuple, because the record is frozen and hashable. **Empty means unrestricted.**
      That is a footgun and it is chosen deliberately: the alternative (empty means "deny
      everything") would make every key issued without an explicit scope silently useless, which is
      a worse and much more confusing failure. :meth:`allows` is the single place the rule lives.
    * There is no stored plaintext *prefix* — no ``fl-abc…`` teaser of the sort GitHub shows next to
      a token. It would make keys easier to tell apart in a list, and it would put real key material
      in the file, weakening the one claim this store makes without qualification: *a stolen
      keys.json contains nothing that can be presented to anything.* Keys are told apart by ``id``
      and ``name``.
    """

    id: str = ""
    name: str = ""
    key_hash: str = ""
    hash_alg: str = HASH_ALGORITHM
    created_at: str = ""
    last_used_at: Optional[str] = None
    expires_at: Optional[str] = None
    revoked_at: Optional[str] = None
    scopes: Tuple[str, ...] = ()
    usage: KeyUsage = field(default_factory=KeyUsage)
    schema_version: int = KEYS_SCHEMA_VERSION

    # -- presentation --------------------------------------------------------------------------
    def __repr__(self) -> str:
        """A repr with no digest in it.

        The generated dataclass repr would print ``key_hash='9f86d0…'``, and a repr is precisely
        what ends up in a traceback, a ``print(record)`` during debugging, a pytest assertion diff
        and an LLM transcript. The digest is not replayable, so this is defence in depth rather
        than a fix for a leak — but it costs four lines and removes a whole class of "how did that
        get into the log" from the future."""
        state = "revoked" if self.revoked_at else "active"
        return (f"ApiKey(id={self.id!r}, name={self.name!r}, {state}, "
                f"scopes={list(self.scopes)!r})")

    # -- policy --------------------------------------------------------------------------------
    def is_expired(self, *, now: Optional[float] = None) -> bool:
        """True when this key has an expiry and that expiry has arrived.

        Boundary: ``now >= expires_at`` is expired, so a key with a one-hour life is dead at exactly
        one hour rather than one second later. **An expiry that cannot be parsed counts as
        expired** — a corrupted or hand-edited timestamp must deny access, not silently become "no
        expiry" and grant it forever."""
        if not self.expires_at:
            return False
        deadline = _parse_utc(self.expires_at)
        if deadline is None:
            LOG.warning("keys: key %s has an unreadable expires_at; treating it as expired",
                        self.id)
            return True
        moment = time.time() if now is None else float(now)
        return moment >= deadline

    def is_revoked(self) -> bool:
        """True once :meth:`KeyStore.revoke` has stamped this record. Irreversible by design."""
        return bool(self.revoked_at)

    def is_usable(self, *, now: Optional[float] = None) -> bool:
        """Not revoked and not expired. The single predicate :meth:`KeyStore.verify` consults."""
        return not self.is_revoked() and not self.is_expired(now=now)

    def allows(self, scope: str) -> bool:
        """Whether this key carries ``scope``. An empty ``scopes`` tuple allows everything.

        The one place the "empty means unrestricted" rule is implemented, so a gateway route that
        forgets the rule cannot invent a different one. Comparison is exact: scopes are normalised
        to lowercase at creation (:func:`_clean_scopes`), so there is no case folding to get wrong
        here."""
        if not self.scopes:
            return True
        return str(scope).strip().lower() in self.scopes

    # -- serialisation -------------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        """The persisted shape, written out **field by field on purpose**.

        This module does not use :func:`forgeloop.fleet.types.dc_to_dict` for the same reason it
        does not use a nullable plaintext field: an automatic encoder persists whatever attributes
        exist, so adding an attribute would silently add it to the file. Here, a new field reaches
        ``keys.json`` only when somebody writes a line in this method — which is a moment at which
        the question "should this be on disk?" gets asked."""
        return {
            "id": self.id,
            "name": self.name,
            "key_hash": self.key_hash,
            "hash_alg": self.hash_alg,
            "created_at": self.created_at,
            "last_used_at": self.last_used_at,
            "expires_at": self.expires_at,
            "revoked_at": self.revoked_at,
            "scopes": list(self.scopes),
            "usage": self.usage.to_dict(),
            "schema_version": int(self.schema_version),
        }

    def public_dict(self) -> Dict[str, Any]:
        """The shape safe for ``--json``, a table, a log line or an HTTP response body.

        :attr:`key_hash` and :attr:`hash_alg` are omitted. Nothing downstream needs them and
        ``--json`` output is piped, pasted and committed. Callers rendering keys for a human or a
        machine should use this method; ``to_dict`` is for the store."""
        return {
            "id": self.id,
            "name": self.name,
            "created_at": self.created_at,
            "last_used_at": self.last_used_at,
            "expires_at": self.expires_at,
            "revoked_at": self.revoked_at,
            "revoked": self.is_revoked(),
            "scopes": list(self.scopes),
            "usage": self.usage.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Any) -> "ApiKey":
        """Decode one stored record. Reads a **fixed** list of fields and ignores everything else.

        Two consequences, both deliberate:

        * **Version skew survives.** A ``keys.json`` written by a newer ForgeLoop carrying an extra
          field loads here, minus the field it does not know. (:func:`forgeloop.fleet.types.dc_from_dict`
          would raise; that strictness is right for a config cache the user can delete and wrong
          for the file that holds their credentials.)
        * **Injection does not.** A hand-edited or attacker-edited file containing
          ``"plaintext": "fl-…"`` cannot put it on the record — there is no field for it and no
          ``**data`` splat here. The value is read past and dropped on the next write.

        Raises :class:`KeyStoreError` for a structurally wrong record (not a mapping, missing or
        empty ``key_hash``), which :meth:`KeyStore._read` catches to skip that row while keeping
        the rest.

        The ``key_hash`` hex check is load-bearing beyond tidiness: :func:`hmac.compare_digest`
        accepts two ``str`` arguments only when both are ASCII-only, and raises ``TypeError``
        otherwise. A hand-edited file with a non-ASCII character in a digest would therefore make
        :meth:`KeyStore.verify` raise instead of returning ``None`` — turning a bad row into a 500
        on the gateway. Validating the shape here means the value that reaches ``compare_digest``
        is always hex."""
        if not isinstance(data, _ABCMapping):
            raise KeyStoreError(f"keys: expected an object per key, got {type(data).__name__}")
        digest = str(data.get("key_hash") or "").strip().lower()
        if not digest:
            raise KeyStoreError("keys: record has no key_hash")
        if not re.fullmatch(r"[0-9a-f]{32,128}", digest):
            raise KeyStoreError("keys: record key_hash is not a hex digest")
        return cls(
            id=str(data.get("id") or key_id_for(digest)),
            name=str(data.get("name") or ""),
            key_hash=digest,
            hash_alg=str(data.get("hash_alg") or HASH_ALGORITHM),
            created_at=str(data.get("created_at") or ""),
            last_used_at=_opt_str(data.get("last_used_at")),
            expires_at=_opt_str(data.get("expires_at")),
            revoked_at=_opt_str(data.get("revoked_at")),
            scopes=_clean_scopes(data.get("scopes") or ()),
            usage=KeyUsage.from_dict(data.get("usage")),
            schema_version=_count_or_zero(data.get("schema_version")) or KEYS_SCHEMA_VERSION,
        )


#: A stand-in record used by :meth:`KeyStore.verify` when nothing matched, so that the
#: revocation/expiry check runs on the same shape of object either way and the "not found" path does
#: not skip work the "found" path does. Its expiry is a fixed far-future stamp specifically so the
#: timestamp *parse* also happens on both paths. It is never returned — :meth:`KeyStore.verify`
#: gates its return on ``matched is not None``, not on this object's usability — and its digest is
#: all zeros, which no SHA-256 of anything will ever equal.
_DECOY_KEY = ApiKey(
    id="0" * KEY_ID_CHARS,
    name="",
    key_hash="0" * 64,
    created_at="1970-01-01T00:00:00Z",
    expires_at="9999-12-31T23:59:59Z",
)


# =============================================================================================
# Small validators
# =============================================================================================
def _opt_str(value: Any) -> Optional[str]:
    """``None`` for None/empty, otherwise the stripped string. Keeps ``""`` out of the record.

    An empty string in ``revoked_at`` would be falsy and behave correctly today, and would be a
    landmine the first time somebody writes ``if record.revoked_at is not None``."""
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _as_count(value: Any, label: str) -> int:
    """Coerce to a non-negative ``int``, or raise :class:`KeyStoreError`.

    Strict on type — a ``str`` raises rather than being parsed — because this is the gate in front
    of :class:`KeyUsage`, and the property being defended is that **no text can enter the store**.
    ``bool`` is rejected too: ``True`` is an ``int`` in Python and ``requests=True`` silently
    meaning "one request" is the kind of accident that makes accounting untrustworthy.

    Negative values clamp to zero rather than raising. A counter is monotonic; a caller passing -5
    is trying (or accidentally managing) to erase evidence of use, and the useful response is to
    ignore it, not to fail the request that was otherwise fine."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise KeyStoreError(f"keys: {label} must be an integer, got {type(value).__name__}")
    return value if value > 0 else 0


def _count_or_zero(value: Any) -> int:
    """The lenient half of :func:`_as_count`, for decoding a counter that is already on disk."""
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return value if value > 0 else 0


def _clean_name(name: Any) -> str:
    """Validate and normalise a key's human label.

    Rejects: empty/whitespace-only, longer than :data:`MAX_NAME_CHARS`, anything containing a
    control character (a newline in a label breaks every one-line log record that prints it and is
    the cheapest log-injection there is), and anything that :func:`looks_like_api_key` recognises —
    because pasting the key into the name prompt is a real accident and the result would be a
    credential printed in every listing forever."""
    text = " ".join(str(name or "").split())
    if not text:
        raise KeyStoreError("keys: a key needs a name (e.g. 'opencode on this laptop')")
    if len(text) > MAX_NAME_CHARS:
        raise KeyStoreError(f"keys: name is {len(text)} characters, limit is {MAX_NAME_CHARS}")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text):
        raise KeyStoreError("keys: name contains a control character")
    if looks_like_api_key(text):
        raise KeyStoreError(
            "keys: that name looks like an API key. Names are printed in every listing; "
            "give the key a label instead (e.g. 'opencode on this laptop').")
    return text


def _clean_scopes(scopes: Any) -> Tuple[str, ...]:
    """Normalise scopes to a sorted, de-duplicated, lowercase tuple. Raises on a malformed one.

    Sorted and de-duplicated so ``("chat", "models")`` and ``("models", "chat", "chat")`` are the
    same key policy and the same bytes on disk — a policy whose meaning depends on the order it was
    typed in is a policy nobody can review."""
    if isinstance(scopes, (str, bytes)):
        raise KeyStoreError("keys: scopes must be a sequence of strings, not a single string")
    if not isinstance(scopes, (list, tuple, set, frozenset)):
        raise KeyStoreError(f"keys: scopes must be a sequence, got {type(scopes).__name__}")
    out = set()
    for scope in scopes:
        text = str(scope or "").strip().lower()
        if not _SCOPE_RE.fullmatch(text):
            raise KeyStoreError(
                f"keys: {text!r} is not a valid scope (lowercase, [a-z0-9._:-], 1-64 chars)")
        out.add(text)
    return tuple(sorted(out))


# =============================================================================================
# Generation
# =============================================================================================
def generate(name: str, *, scopes: Sequence[str] = (), expires_in_s: Optional[float] = None,
             rng: Optional[Callable[[int], str]] = None,
             now: Optional[float] = None) -> Tuple[ApiKey, str]:
    """Mint a key. Returns ``(record, plaintext)`` — and the plaintext is returned **once, here**.

    The plaintext is a separate return value rather than a field on the record, and that is the
    entire enforcement mechanism for "shown exactly once": the caller's local variable is the only
    thing in the process that holds it, the record that gets persisted has nowhere to put it, and
    the moment the caller drops the variable the value is gone from ForgeLoop for good. There is no
    recovery path and there deliberately is not one — "I lost my key, print it again" is answered
    by issuing a new one and revoking the old.

    **Entropy.** The default ``rng`` is :func:`secrets.token_urlsafe`, called with
    :data:`KEY_ENTROPY_BYTES` = 32, i.e. **32 bytes = 256 bits** from the OS CSPRNG
    (``BCryptGenRandom`` on Windows, ``getrandom(2)`` on Linux), rendered as 43 URL-safe base64
    characters. With the :data:`KEY_PREFIX` the printed key is 46 characters. ``secrets`` and not
    ``random``: :mod:`random` is a Mersenne Twister whose entire internal state is recoverable from
    624 outputs, which is a fine property for a simulation and a catastrophic one for a credential.

    **``rng`` is injectable so tests can be deterministic**, and that injection point is also the
    one way to create a weak key, so it is worth being explicit: the *caller* who passes ``rng``
    owns the entropy of what comes out. This function does not second-guess the length — a test
    that wants ``fl-AAAA`` should get ``fl-AAAA`` — but it does enforce the **character set**
    (:data:`_TOKEN_RE`), because that is not about strength, it is about the key remaining
    representable. A token containing a newline would forge additional entries in a
    ``--api-key-file``; a leading ``#`` would turn a key into a comment and make it silently stop
    working; a comma would split into two under llama.cpp's CSV parsing of ``--api-key``. None of
    those characters can come out of ``token_urlsafe``, and this check is what keeps that true for
    an injected ``rng`` as well.

    ``expires_in_s`` is seconds from ``now``; ``None`` means the key does not expire. A
    non-positive value raises rather than creating an already-dead key, because a key that never
    works is a support ticket, not a security feature.

    Raises :class:`KeyStoreError` for a bad name, a bad scope, a non-positive ``expires_in_s``, or
    an ``rng`` that returns something unusable. The error message names the *problem*, never the
    generated value."""
    label = _clean_name(name)
    scope_tuple = _clean_scopes(scopes)
    source: Callable[[int], str] = secrets.token_urlsafe if rng is None else rng

    try:
        token = source(KEY_ENTROPY_BYTES)
    except TypeError as exc:
        raise KeyStoreError(
            f"keys: rng must be callable as rng(nbytes) -> str, like secrets.token_urlsafe ({exc})"
        ) from exc
    if not isinstance(token, str):
        raise KeyStoreError(
            f"keys: rng returned {type(token).__name__}, expected str "
            f"(secrets.token_urlsafe returns str; secrets.token_bytes does not)")
    if not _TOKEN_RE.fullmatch(token):
        # Deliberately does NOT echo the token: this is the one function in the package that holds
        # a plaintext, and an exception message is a log line waiting to happen.
        raise KeyStoreError(
            f"keys: rng returned a {len(token)}-character token containing characters outside "
            f"[A-Za-z0-9_-]; a key must survive llama.cpp's --api-key-file line format")

    plaintext = f"{KEY_PREFIX}{token}"
    digest = key_digest(plaintext)
    moment = time.time() if now is None else float(now)

    expires_at: Optional[str] = None
    if expires_in_s is not None:
        try:
            span = float(expires_in_s)
        except (TypeError, ValueError) as exc:
            raise KeyStoreError(f"keys: expires_in_s must be a number of seconds ({exc})") from exc
        # NaN fails every comparison, so `span <= 0` would let it through to a ValueError deep in
        # time.gmtime. Checked for explicitly rather than relied upon not to happen.
        if not (span > 0) or span != span:
            raise KeyStoreError(
                f"keys: expires_in_s must be a positive number of seconds (got {span}); pass "
                f"None for a key that does not expire")
        expires_at = _utc_stamp(moment + span)

    record = ApiKey(
        id=key_id_for(digest),
        name=label,
        key_hash=digest,
        hash_alg=HASH_ALGORITHM,
        created_at=_utc_stamp(moment),
        last_used_at=None,
        expires_at=expires_at,
        revoked_at=None,
        scopes=scope_tuple,
        usage=KeyUsage(),
        schema_version=KEYS_SCHEMA_VERSION,
    )
    return record, plaintext


# =============================================================================================
# KeyStore
# =============================================================================================
class KeyStore:
    """The persisted set of issued keys, at ``<cache_root>/keys.json``.

    Shaped after :class:`forgeloop.fleet.cache.ConfigStore` on purpose, down to the corrupt-file
    behaviour, because a user debugging ForgeLoop should find one story about how its JSON stores
    behave rather than two:

    * One small JSON file, not a file per key. Atomic replace comes free from
      :func:`~forgeloop.fleet.util.write_json`; "list every key" is a read, not a directory walk.
    * **Every public method re-reads the file.** Two ForgeLoop processes (one serving, one issuing
      a key from another terminal) is a normal situation, and an in-memory copy held across a
      long-running gateway would write back a stale view and silently resurrect a revoked key. This
      is also what makes revocation take effect on the very next request — the property the whole
      gateway design rests on.
    * A corrupt file is quarantined and reported as EMPTY. **Empty means every key stops working**,
      which is the correct direction for an authentication store: failing open would let anybody who
      can corrupt a file into the endpoint.

    It is not a database. Two processes writing in the same millisecond can still have one win.
    Documented, not hidden — same caveat, same reason as ``ConfigStore``.

    The file and its directory are tightened to 0600/0700 where the OS supports it; read
    :func:`_restrict_file` before believing that means much on Windows."""

    def __init__(self, root: Optional[Path] = None, env: Optional[EnvMap] = None,
                 path: Optional[Path] = None) -> None:
        if path is not None:
            self.path = Path(path)
        elif root is not None:
            self.path = Path(root) / KEYS_FILENAME
        else:
            self.path = cache_root(env) / KEYS_FILENAME

    # -- io ------------------------------------------------------------------------------------
    def _read(self) -> Dict[str, ApiKey]:
        """Load every record. A corrupt file is quarantined and reported as empty, never raised.

        Four failure levels, four responses — the same ladder
        :meth:`forgeloop.fleet.cache.ConfigStore._read` uses:

        * File missing -> ``{}``. Normal: no keys have been issued yet.
        * File unreadable (permissions, a directory in its place) -> warn, ``{}``. Not quarantined,
          because we could not read it and therefore cannot know it is corrupt.
        * Not JSON, or not the expected shape -> quarantine the file, warn, ``{}``.
        * One record unparseable -> skip that record, keep the rest. One bad row must not cost the
          user every other key they hold.

        Quarantine reuses :func:`forgeloop.fleet.cache._quarantine` rather than reimplementing it,
        so both stores name their casualties identically (``keys.json.corrupt-<hash-of-content>``,
        deterministic so re-reading the same broken file twice does not breed copies). The
        quarantined file inherits the original's mode through ``os.replace`` and in any case sits
        inside the 0700 directory. Reaching for an underscore-prefixed name in a sibling module is
        a real coupling and is the deliberate choice: the alternative is a second quarantine
        convention, and two different names for "ForgeLoop moved your broken file somewhere" is
        worse for the person who has to find it than one shared private helper is for us."""
        text = self._read_text()
        if text is None:
            return {}
        try:
            data = json.loads(text)
        except ValueError as exc:
            LOG.warning("keys: %s is not valid JSON (%s); quarantining", self.path, exc)
            _quarantine(self.path, text)
            return {}
        if not isinstance(data, _ABCMapping) or not isinstance(data.get("keys"), _ABCMapping):
            LOG.warning("keys: %s has an unexpected shape; quarantining", self.path)
            _quarantine(self.path, text)
            return {}

        out: Dict[str, ApiKey] = {}
        for stored_id, raw in data["keys"].items():
            try:
                record = ApiKey.from_dict(raw)
            except (FleetError, TypeError, ValueError) as exc:
                LOG.warning("keys: dropping unreadable key record %s (%s)", stored_id, exc)
                continue
            out[record.id] = record
        return out

    def _read_text(self) -> Optional[str]:
        """The raw file, or ``None`` when there is nothing readable there. **Retries transient I/O.**

        A missing file is ``None`` immediately — that is the normal cold state, not a failure.

        Anything else gets :data:`READ_RETRY_S` of retries before it is given up on, and the reason
        is specific rather than defensive: on Windows, ``os.replace`` briefly holds the destination,
        so a reader that lands inside another writer's replace window gets ``PermissionError``
        (WinError 5/32) on a file that is perfectly readable a millisecond later. The caller treats
        an unreadable store as EMPTY, and empty means **every key stops working** — so without this
        retry a busy endpoint spuriously 401s a legitimate request every time the gateway's own
        usage mirroring happens to swap the file underneath a ``verify()``. Measured on this
        machine before the fix: 3 spurious empties in 969 concurrent reads.

        Failing closed is still the behaviour for a store that is genuinely unreadable (a
        permission problem, a directory in its place) — the retry only changes how long we wait
        before believing it. Corruption is not retried at all: that is decided by the caller on the
        text this returns, and a corrupt file does not become valid by being read twice.

        The read is taken under the process-wide lock — the same one every writer holds — so that
        ForgeLoop's own threads never make each other fail. That matters on Windows specifically:
        a reader holding the file open is what makes another thread's ``os.replace`` return
        ``ERROR_ACCESS_DENIED``, so serialising the two is not lock-for-tidiness, it is the thing
        that stops one gateway worker's ``verify()`` from breaking another's usage write. Not the
        *file* lock: a read is microseconds and opening and locking a second file for each one
        would cost more than it saves, and a stale read is handled by the fact that every public
        method re-reads."""
        deadline = time.monotonic() + max(0.0, READ_RETRY_S)
        last: Optional[OSError] = None
        while True:
            try:
                with _path_lock(self.path):
                    return self.path.read_text(encoding="utf-8")
            except FileNotFoundError:
                return None
            except OSError as exc:
                last = exc
                if time.monotonic() >= deadline:
                    break
                time.sleep(READ_RETRY_INTERVAL_S)
        LOG.warning("keys: cannot read %s (%s); treating as empty", self.path, last)
        return None

    def _write(self, records: Mapping[str, ApiKey]) -> None:
        """Atomically replace the store, id-sorted, then tighten permissions.

        Reuses :func:`~forgeloop.fleet.util.write_json` — the package has exactly one atomic-JSON
        implementation and this is not going to be the second. The directory is made 0700 *before*
        the write so that ``write_json``'s sibling temp file is never reachable by another user
        even for the instant it exists at the process umask; the 0600 on the finished file is the
        belt to that.

        Callers must hold :meth:`_exclusive`. This method does not take the lock itself, because
        every write in this class is the second half of a read-modify-write and a lock taken only
        around the write would protect nothing."""
        _secure_dir(self.path.parent)
        payload = {
            "schema_version": KEYS_SCHEMA_VERSION,
            "keys": {key_id: records[key_id].to_dict() for key_id in sorted(records)},
        }
        write_json(self.path, payload)
        _restrict_file(self.path)

    @contextlib.contextmanager
    def _exclusive(self):
        """Hold both locks for a read-modify-write. Re-entrant within a thread.

        Two locks, because there are two kinds of concurrent writer and neither one covers the
        other:

        * :func:`_path_lock` — a process-wide ``RLock`` keyed on the resolved path. ForgeLoop's own
          :class:`forgeloop.fleet.gateway.Gateway` is a ``ThreadingHTTPServer`` that mirrors per-key
          counters into this store from **every worker thread**, and before this lock existed those
          threads raced each other through ``_read``/``_write`` and lost all but one update.
        * :func:`_file_lock` — an advisory OS lock, for the second ForgeLoop *process*. See that
          function for the revocation-resurrection sequence it prevents.

        The order is always process lock then file lock, so the pair cannot deadlock against
        itself, and the ``RLock`` means a mutating method may call another one."""
        with _path_lock(self.path):
            with _file_lock(self.path):
                yield

    def _update(self, key_id: str, mutate: Callable[[ApiKey], ApiKey]) -> Optional[ApiKey]:
        """Read, apply ``mutate`` to one record, write, return the new record (``None`` if absent).

        The single read-modify-write funnel. Every mutating method goes through it so there is one
        place that touches the file and one place that holds the locks — and the read and the write
        are inside the *same* critical section, which is the whole point: a mutation that reads
        outside the lock can write back a record another writer already changed."""
        with self._exclusive():
            records = self._read()
            current = records.get(str(key_id))
            if current is None:
                return None
            updated = mutate(current)
            records[updated.id] = updated
            self._write(records)
            return updated

    # -- api -----------------------------------------------------------------------------------
    def create(self, name: str, *, scopes: Sequence[str] = (),
               expires_in_s: Optional[float] = None,
               rng: Optional[Callable[[int], str]] = None,
               now: Optional[float] = None) -> Tuple[ApiKey, str]:
        """Mint a key, persist the record, and return ``(record, plaintext)``.

        Thin over :func:`generate` — the generation policy lives there and this adds only
        persistence, so a caller that wants a key without a store (a one-shot ``--api-key-file``
        for a throwaway server) can call ``generate`` directly.

        Refuses to overwrite an existing id. With a real ``rng`` a collision is a 2^-256 event and
        this branch is unreachable; with an *injected* ``rng`` that returns a constant it is the
        first thing a test hits, and the important property is that the second call raises instead
        of silently replacing the first key's record — which would revoke a working key by
        accident and leave no trace of it."""
        record, plaintext = generate(name, scopes=scopes, expires_in_s=expires_in_s, rng=rng,
                                     now=now)
        with self._exclusive():
            records = self._read()
            if record.id in records:
                raise KeyStoreError(
                    f"keys: a key with id {record.id} already exists; refusing to overwrite it "
                    f"(if you injected an rng, it returned a value it had returned before)")
            records[record.id] = record
            self._write(records)
        return record, plaintext

    def list(self, *, include_revoked: bool = True,
             now: Optional[float] = None) -> List[ApiKey]:
        """Every stored record, oldest first (ties broken by id, so the order is deterministic).

        ``include_revoked=True`` by default: a revoked key is exactly what somebody running
        ``fleet keys list`` after an incident wants to see, and hiding it by default would make the
        listing look like nothing ever happened. ``now`` is accepted for symmetry with the rest of
        the API and does not filter — an *expired* key is still listed, because "why did my key
        stop working" is answered by seeing it there with a date on it, not by its absence."""
        records = [r for r in self._read().values()
                   if include_revoked or not r.is_revoked()]
        return sorted(records, key=lambda r: (r.created_at, r.id))

    def get(self, key_id: str) -> Optional[ApiKey]:
        """One record by its public id, or ``None``. Never a lookup path for authentication."""
        return self._read().get(str(key_id))

    def revoke(self, key_id: str, *, now: Optional[float] = None) -> Optional[ApiKey]:
        """Stamp a key revoked. Returns the updated record, or ``None`` if the id is unknown.

        Idempotent: revoking an already-revoked key returns it unchanged, keeping the **original**
        revocation time. Overwriting it would rewrite the audit trail, and the first revocation is
        the one that matters.

        The record is kept, not deleted. It costs a few hundred bytes and it is the only remaining
        evidence that the key existed; :meth:`prune` removes it later on a schedule. The key stops
        working immediately — on the next :meth:`verify`, which reads this file."""
        stamp = _utc_stamp(time.time() if now is None else float(now))

        def mutate(record: ApiKey) -> ApiKey:
            if record.revoked_at:
                return record
            return replace(record, revoked_at=stamp)

        return self._update(key_id, mutate)

    def prune(self, *, now: Optional[float] = None,
              keep_revoked_s: float = DEFAULT_REVOKED_RETENTION_S) -> List[ApiKey]:
        """Remove dead records. Returns what was removed, oldest first.

        Two rules, and only two:

        * **Expired** keys go immediately. The record has no further use: the key already fails
          :meth:`verify`, and unlike a revocation there is no incident for it to be evidence of.
        * **Revoked** keys go once they have been revoked for longer than ``keep_revoked_s``
          (default :data:`DEFAULT_REVOKED_RETENTION_S`, a documented prior, not a measurement). A
          revoked record whose ``revoked_at`` cannot be parsed is kept, not removed — when in doubt
          about an audit record, keep it.

        Pruning is never required for correctness. An expired or revoked key does not authenticate
        whether or not its record is still on disk; this only keeps the listing readable. That is
        why nothing calls it automatically."""
        moment = time.time() if now is None else float(now)
        retention = max(0.0, float(keep_revoked_s))
        removed: List[ApiKey] = []
        with self._exclusive():
            records = self._read()
            kept: Dict[str, ApiKey] = {}
            for key_id, record in records.items():
                if record.is_expired(now=moment):
                    removed.append(record)
                    continue
                if record.is_revoked():
                    revoked_at = _parse_utc(record.revoked_at)
                    if revoked_at is not None and moment - revoked_at >= retention:
                        removed.append(record)
                        continue
                kept[key_id] = record

            if removed:
                self._write(kept)
        return sorted(removed, key=lambda r: (r.created_at, r.id))

    def verify(self, plaintext: Any, *, now: Optional[float] = None) -> Optional[ApiKey]:
        """Authenticate a presented string. Returns the record, or ``None``. **The hot path.**

        What is guaranteed, precisely — this is the list ``tests/test_fleet_keys.py`` asserts
        against the parsed syntax tree of this method rather than against a stopwatch:

        1. The presented value is hashed **before** anything is compared, unconditionally, with no
           validation in front of it. There is no "does it start with ``fl-``?" check and there must
           never be one: a prefix test that returns early would answer "is this even one of ours?"
           in measurably less time than a real comparison, which is a free oracle.
        2. :func:`hmac.compare_digest` performs **exactly one** comparison per stored record, and
           the loop contains no ``break``, ``continue`` or ``return``. The number of comparisons
           depends on how many keys exist, never on which key was presented. A wrong key, an unknown
           key, an empty string and ``None`` all cost the same number of comparisons as the correct
           key does.
        3. The first match wins, and "first" is decided with a non-short-circuiting ``&`` rather
           than ``and`` so that a match does not change the work done on the remaining records.
        4. The revocation/expiry check runs on a record either way: when nothing matched, it runs
           against :data:`_DECOY_KEY`, whose ``expires_at`` is populated specifically so the
           timestamp parse happens on that path too. The return is gated on ``matched is not None``,
           so the decoy can never be handed back.

        **Why there is no timing assertion in the tests.** Because it would be a flaky test that
        proves nothing. Measuring a microsecond-scale difference requires thousands of samples and a
        quiet machine; CI has neither. A GC pause, a noisy neighbour on a shared runner, CPU
        frequency scaling or the JSON read landing in cache versus not will each move the
        measurement by more than the effect being measured, so the test would fail randomly on
        correct code — and, worse, *pass* on incorrect code whenever the noise happened to swamp a
        real early return. Asserting the structure (no early exit, one compare per record) is
        checkable, deterministic, and is the actual property the mitigation depends on.

        **What is not guaranteed.** CPython is not a constant-time language and this method is not
        constant-time in the sense a cryptographic library means it. The dict iteration, the string
        allocations, the JSON parse and the garbage collector all vary with the data. The defence
        that actually stops a guessing attack is the 256 bits of entropy in the key; this method's
        uniformity removes the *cheap* oracle — "does this key exist?" — and no more.

        This method has **no side effects**: it does not stamp ``last_used_at`` and does not touch
        usage counters. Recording is the caller's decision (:meth:`touch`, :meth:`record_usage`),
        because a verification that wrote to disk would turn every unauthenticated probe into a
        write and hand an attacker a way to grow the file."""
        presented = key_digest(plaintext)
        records = self._read()

        matched: Optional[ApiKey] = None
        for record in records.values():
            hit = hmac.compare_digest(record.key_hash, presented)
            # `&` and not `and`: bitwise on two bools does not short-circuit, so the work done per
            # record is identical whether or not an earlier record already matched.
            first_hit = hit & (matched is None)
            matched = record if first_hit else matched

        candidate = matched if matched is not None else _DECOY_KEY
        usable = candidate.is_usable(now=now)
        return candidate if (matched is not None and usable) else None

    def touch(self, key_id: str, *, now: Optional[float] = None) -> Optional[ApiKey]:
        """Record that a key was used just now. Returns the updated record, or ``None``.

        Separate from :meth:`verify` (which is deliberately side-effect free) and separate from
        :meth:`record_usage` (which also counts). Use this when a request was authenticated but
        there is nothing to count — a ``/v1/models`` listing, a health probe, a streaming request
        that failed before any token existed."""
        stamp = _utc_stamp(time.time() if now is None else float(now))
        return self._update(key_id, lambda record: replace(record, last_used_at=stamp))

    def record_usage(self, key_id: str, *, requests: int = 1, prompt_tokens: int = 0,
                     completion_tokens: int = 0,
                     now: Optional[float] = None) -> Optional[ApiKey]:
        """Add to a key's counters and stamp ``last_used_at``. The **only** writer of usage.

        One method, so there is one place to audit. Look at the signature: every parameter other
        than the key id and the injectable clock is an ``int``, and each one goes through
        :func:`_as_count`, which **raises** on a ``str`` instead of coercing it. There is no
        parameter through which a prompt, a completion, a system message, a model name, a URL or an
        error string could arrive, and :class:`KeyUsage` has no field one could be stored in. The
        guarantee "no prompt or completion text is ever recorded against a key" is therefore a
        property of the types, not a rule a caller has to remember.

        This is the same discipline as :func:`forgeloop.fleet.cache.redact`, which refuses to carry
        ``BenchmarkResult.error`` at all — on the stated grounds that runtime error text echoes the
        prompt and no regex can reliably tell the two apart — and replaces it with a boolean. Where
        that function allowlists the fields that may leave the machine, this one allowlists the
        fields that may exist in the first place.

        Counters saturate at zero: negative arguments are clamped rather than rejected, so a caller
        with an off-by-one in its own token accounting cannot drive a count negative and cannot
        erase history. Returns ``None`` for an unknown id — a request authenticated against a key
        that was pruned mid-flight is a normal race, not an error worth raising into a response
        path."""
        add_requests = _as_count(requests, "requests")
        add_prompt = _as_count(prompt_tokens, "prompt_tokens")
        add_completion = _as_count(completion_tokens, "completion_tokens")
        stamp = _utc_stamp(time.time() if now is None else float(now))

        def mutate(record: ApiKey) -> ApiKey:
            usage = KeyUsage(
                requests=record.usage.requests + add_requests,
                prompt_tokens=record.usage.prompt_tokens + add_prompt,
                completion_tokens=record.usage.completion_tokens + add_completion,
            )
            return replace(record, usage=usage, last_used_at=stamp)

        return self._update(key_id, mutate)

    def clear(self) -> None:
        """Delete the store file. For tests and for a caller resetting the endpoint completely.

        Every key stops working. There is no undo, and no ``fleet keys`` subcommand should map to
        this without a confirmation — revoking a key you can still see is recoverable understanding;
        deleting the file is not.

        Takes the same locks as every other writer, so it cannot land between another writer's read
        and its write and be silently undone by it."""
        with self._exclusive():
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass
            except OSError as exc:  # pragma: no cover - permissions
                LOG.warning("keys: could not remove %s (%s)", self.path, exc)


# =============================================================================================
# llama.cpp --api-key-file
# =============================================================================================
def write_api_key_file(keys: Iterable[str], path: PathLike) -> Path:
    r"""Write plaintext keys in llama.cpp's ``--api-key-file`` format. Returns the path.

    **This takes PLAINTEXTS, and it cannot take a :class:`ApiKey`.** That is the whole shape of the
    problem, so it is worth stating without hedging: the keystore holds only digests, digests are
    one-way, and therefore **no key that exists only in ``keys.json`` can ever be written to this
    file.** There is no code path that recovers a plaintext from the store, and adding one would
    mean storing the plaintext, which would give up the single unqualified promise this module
    makes. Passing an ``ApiKey`` here raises with that explanation rather than doing something
    surprising.

    **How the launcher gets a usable key, then.** The plaintext returned by
    :meth:`KeyStore.create` is held in memory by the session that created it, for the life of that
    session, and handed here at launch time. Concretely: ``fleet serve`` mints (or is given) a key,
    keeps the string in a local variable, writes this file, starts llama-server pointed at it, and
    drops the variable when the session ends. It is **never re-read from disk** — not from
    ``keys.json`` (which cannot produce it) and not from this file either, which exists for
    llama-server's benefit and should be deleted when the server stops. A restart that needs the
    same key needs the user to supply it again, or a new key.

    **Why bother, when the ForgeLoop gateway already authenticates?** Defence in depth. The gateway
    binds the network-facing port; llama-server binds loopback behind it. Without this file, any
    process on the machine — or anything that finds a way past the gateway — can talk to
    llama-server directly with no credential at all. With it, llama-server refuses too. The
    limitation that keeps this from being the *primary* control is that llama-server reads its keys
    **once, at startup**: a key revoked in ``keys.json`` stops working at the gateway on the next
    request, and keeps working against llama-server until the server is restarted. Two layers with
    different revocation latencies, and the fast one in front.

    **Why a file and not ``--api-key K``.** A command line is public. On Linux it is
    ``/proc/<pid>/cmdline``, readable by any process of the same user and by anything that can run
    ``ps``; on Windows it is one ``WMI``/``NtQueryInformationProcess`` call away and every process
    lister shows it; and it lands in ForgeLoop's own captured launch logs. A 0600 file is the
    documented alternative and the only defensible one. (The env-var route,
    ``LLAMA_API_KEY``/``LLAMA_ARG_API_KEY_FILE``, is closed off separately: the launcher's
    environment is built by :func:`forgeloop.fleet.security.sandbox_env`, whose allowlist admits
    only ``LLAMA_ARG_``-prefixed names and whose credential denylist —
    :data:`~forgeloop.fleet.security.CREDENTIAL_SUBSTRINGS`, which contains ``API_KEY`` — drops
    anything key-shaped that got through.)

    **The format, verified against the installed build (llama.cpp b10588) and its source.** The
    upstream parser is::

        while (std::getline(key_file, key)) {
            if (!key.empty() && key[0] != '#') {
                params.api_keys.push_back(key);
            }
        }

    Three consequences drive everything this function does:

    * A comment is recognised only when ``#`` is the **first character** of the line. There is no
      trimming, so ``"  # note"`` would be registered as a *valid API key* spelled ``"  # note"``.
      Every line in :data:`API_KEY_FILE_HEADER` is asserted to start at column zero.
    * There is no whitespace or ``\r`` stripping, so line endings must be LF — see
      :func:`_atomic_write_text`. A CRLF file read by a Linux llama-server yields keys with a
      trailing carriage return and an authentication failure with no visible cause.
    * Empty lines are skipped, so blank-line spacing is safe.

    Refuses an empty key list. An empty file is not "no restriction expressed", it is
    ``params.api_keys`` staying empty, which makes llama-server accept **every** request — the
    exact opposite of what a caller writing an api-key file intends. Failing loudly beats silently
    disabling authentication.

    Duplicates are dropped, order is preserved, and the file is written atomically at 0600 inside a
    0700 directory (with the Windows caveat in :func:`_restrict_file`)."""
    target = Path(path)

    cleaned: List[str] = []
    seen = set()
    for index, item in enumerate(keys):
        if isinstance(item, ApiKey):
            raise KeyStoreError(
                "keys: write_api_key_file needs the plaintext key, not the ApiKey record. The "
                "keystore holds only a hash and cannot recover it; pass the string returned by "
                "KeyStore.create() and held in memory since.")
        if not isinstance(item, str):
            raise KeyStoreError(
                f"keys: key #{index} is a {type(item).__name__}, expected the plaintext string")
        text = item.strip()
        if not text:
            raise KeyStoreError(f"keys: key #{index} is empty")
        if not text.startswith(KEY_PREFIX):
            raise KeyStoreError(
                f"keys: key #{index} does not start with {KEY_PREFIX!r}; refusing to write "
                f"something that is not a ForgeLoop key into a ForgeLoop-managed key file")
        if not _TOKEN_RE.fullmatch(text[len(KEY_PREFIX):]):
            # Positions and classes only; the value never reaches the message.
            raise KeyStoreError(
                f"keys: key #{index} contains characters outside [A-Za-z0-9_-] and cannot be "
                f"written one-per-line for llama.cpp")
        if text in seen:
            continue
        seen.add(text)
        cleaned.append(text)

    if not cleaned:
        raise KeyStoreError(
            "keys: refusing to write an empty --api-key-file. llama-server treats a file with no "
            "keys as 'no keys configured' and then accepts every request unauthenticated.")

    for line in API_KEY_FILE_HEADER:
        if not line.startswith("#"):  # pragma: no cover - guards a constant, asserted in tests
            raise KeyStoreError(
                f"keys: header line {line!r} does not begin with '#' at column 0 and llama.cpp "
                f"would register it as a valid API key")

    body = "\n".join([*API_KEY_FILE_HEADER, *cleaned]) + "\n"
    return _atomic_write_text(target, body)


def read_api_key_file(path: PathLike) -> List[str]:
    """Parse a ``--api-key-file`` back into keys, exactly as llama.cpp would. **Tests only.**

    A deliberate re-implementation of the four lines of upstream C++ quoted in
    :func:`write_api_key_file`: split on ``\\n``, drop empty lines, drop lines whose first character
    is ``#``, keep everything else **verbatim including surrounding whitespace**. Written to be
    faithful rather than sensible — it does not strip, because llama.cpp does not strip, and the
    only thing this function is good for is letting a test assert what llama-server would actually
    have loaded.

    It exists here and not in the test file so that the parser and the writer sit next to each
    other and cannot drift. **Nothing in ForgeLoop's runtime path calls it**, and nothing should:
    the launcher must use the plaintext it already holds in memory, never re-read a secret from
    disk. Returns plaintext keys, so a caller that ignores that advice has at least been told."""
    # newline="" disables universal-newline translation, so a stray "\r" survives into the parsed
    # key exactly as it would for llama.cpp. Path.read_text() only grew a newline= parameter in
    # 3.13 and this package supports 3.10, hence the explicit open().
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        text = handle.read()
    out: List[str] = []
    # Split on "\n" only, and do NOT strip a trailing "\r". std::getline keeps the carriage return
    # as part of the key on a CRLF file, so reproducing that is the point: a test can then SEE the
    # corruption a CRLF write would cause instead of having this parser quietly repair it.
    for line in text.split("\n"):
        if not line or line[0] == "#":
            continue
        out.append(line)
    return out


__all__ = [
    "API_KEY_FILE_HEADER", "BARE_KEY_RE", "DEFAULT_REVOKED_RETENTION_S", "HASH_ALGORITHM",
    "KEYISH_RE", "KEYS_FILENAME", "KEYS_SCHEMA_VERSION", "KEY_ENTROPY_BYTES", "KEY_ID_CHARS",
    "KEY_PREFIX", "KEY_REDACTION",
    "MAX_NAME_CHARS", "SCOPE_ADMIN", "SCOPE_CHAT", "SCOPE_MODELS",
    "ApiKey", "KeyStore", "KeyStoreError", "KeyUsage",
    "generate", "key_digest", "key_id_for", "looks_like_api_key", "redact_keys",
    "read_api_key_file", "write_api_key_file",
]
