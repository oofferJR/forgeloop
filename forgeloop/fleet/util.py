"""Fleet shared helpers — formatting, hashing, and atomic JSON, with no opinions of their own.

This is the bottom of the ``forgeloop/fleet`` import graph: it imports nothing from the package
(``types`` imports ``util``, never the reverse) and nothing outside the stdlib. Everything here is
pure and deterministic, because the fleet planner's ranking path must produce byte-identical output
for byte-identical input — a "why did it pick a different config this time?" bug is unfalsifiable if
the formatting layer can wobble.

What lives here and why it is correct:

* **Byte formatting.** :func:`fmt_bytes` divides by 1024 but prints the familiar ``KB/MB/GB``
  labels. That is a deliberate, honestly-stated compromise, not sloppiness: everything the user
  will compare our output against — ``nvidia-smi``, Windows Task Manager, ``free -h``, the size
  column on a GGUF download page — reports binary quantities, and half of them print them with SI
  labels. Writing ``18.3 GiB`` next to a driver that says ``18.3 GB`` for the same bytes would
  invite the reader to think the two disagree. So: **a "GB" printed by the fleet always means
  2^30 bytes.**

* **Missing-vs-zero.** Every formatter maps ``None`` to ``"?"`` rather than to ``0``. The fleet's
  hardware detection is best-effort and partial by design (no ``pynvml``? no PCIe width. Locked-down
  box? no measured bandwidth), and a zero would silently become an input to a feasibility decision.
  ``"?"`` is a value the reader can act on; ``0.0 GB/s`` is a lie.

* **Hashing.** :func:`short_hash` is the single hashing convention for the whole package —
  hardware fingerprints, benchmark-cache config keys, catalog entry ids. Parts are stringified and
  joined with U+001F (unit separator), a character that cannot appear in a path, a quant name, or a
  repo id, so ``("a", "b")`` and ``("ab",)`` can never collide by concatenation. It is truncated
  sha256: 12 hex chars = 48 bits, which is collision-safe for the thousands of entries a cache on
  one machine will ever hold, and short enough to print in a table. It is NOT a security primitive
  and must never be used to authenticate a downloaded file — that is sha256-in-full's job.

* **Atomic writes.** :func:`write_text_atomic` writes a sibling temp file and ``os.replace``\\ s it
  into position. ``os.replace`` is atomic on POSIX and on Windows (``MoveFileEx`` with
  ``REPLACE_EXISTING``) *for paths on the same volume*, which a sibling temp always is. This
  matters because the fleet's caches are written mid-benchmark: a Ctrl-C between ``open("w")`` and
  the last ``write`` would otherwise leave a truncated ``models.json`` that poisons every later run.
  :func:`write_json` and :func:`forgeloop.fleet.keys.write_api_key_file` are both thin wrappers
  over it — there is exactly ONE implementation of the temp-name/replace/cleanup dance in the
  package, and this is it. Writers of the same path within one process are serialized there too,
  because on Windows a unique temp name is *not* enough to make concurrent replaces succeed; the
  measurements behind that sentence are in the function's own docstring.

Limitations, stated plainly: :func:`human_duration` and :func:`bar` are cosmetic and lossy (they
round, and ``bar`` quantises to 1/8th of a cell); nothing here validates that the numbers it is
handed are meaningful — a measured GB/s and a spec-sheet guess format identically, so the CALLER is
responsible for labelling which is which (see ``types.QuantProfile.measured`` and
``types.PerfPrediction.basis`` for how the package tracks that distinction in the data model).
"""
from __future__ import annotations

import itertools
import json
import math
import os
import threading
import time
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Union

# --------------------------------------------------------------------------------------------
# Binary size constants. Named so call sites read as prose ("4 * GIB") instead of 4294967296.
# --------------------------------------------------------------------------------------------
KIB: int = 1024
MIB: int = 1024 * KIB
GIB: int = 1024 * MIB
TIB: int = 1024 * GIB

# Unit ladder for fmt_bytes. See the module docstring for why these are SI labels over a 1024 base.
_BYTE_UNITS = ("B", "KB", "MB", "GB", "TB", "PB", "EB")

# Eighth-block glyphs for bar(); index i draws i/8ths of a cell. Index 0 is unused (no partial).
_EIGHTHS = " ▏▎▍▌▋▊▉"
_FULL_BLOCK = "█"
_EMPTY_BLOCK = "░"

PathLike = Union[str, "os.PathLike[str]", Path]

#: Per-call suffix for :func:`write_text_atomic`'s sibling temp file. ``itertools.count().__next__``
#: is a single C-level operation, so concurrent threads get distinct values without a lock; the pid
#: in the same name is what separates processes. Module state, not a side effect: creating a counter
#: touches nothing outside this module.
_TMP_SEQ = itertools.count()


def _finite(x: Any) -> Optional[float]:
    """Coerce ``x`` to a finite float, or None if it is None / non-numeric / NaN / inf.

    Every formatter funnels through this so that a detector returning ``float('nan')`` (an easy
    accident when dividing two unknown counters) prints ``"?"`` rather than ``"nan GB"``."""
    if x is None or isinstance(x, bool):
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return v


def fmt_bytes(n: Optional[float], digits: int = 1) -> str:
    """Format a byte count as ``"18.3 GB"``. Binary divisor (1024), SI-looking label, 1 decimal.

    ``None`` / NaN / infinity -> ``"?"``. Sub-KB values print as whole bytes (``"512 B"``, not
    ``"512.0 B"``) because a fractional byte is nonsense. Negative values keep their sign, which
    is load-bearing: the planner formats *deficits* (``fmt_bytes(fits - needed)``) and a headroom
    of ``"-2.1 GB"`` must not silently read as ``"2.1 GB"``."""
    v = _finite(n)
    if v is None:
        return "?"
    sign = "-" if v < 0 else ""
    v = abs(v)
    idx = 0
    while v >= 1024.0 and idx < len(_BYTE_UNITS) - 1:
        v /= 1024.0
        idx += 1
    if idx == 0:
        return f"{sign}{int(v)} B"
    return f"{sign}{v:.{digits}f} {_BYTE_UNITS[idx]}"


def fmt_tps(x: Optional[float], digits: int = 1) -> str:
    """Format a token rate as ``"12.4 tok/s"``; ``None``/non-finite -> ``"?"``.

    Note this says nothing about whether the number was MEASURED or PREDICTED — callers must print
    that separately (``PerfPrediction.basis``). A predicted rate formatted as if it were observed is
    exactly the failure mode this repo refuses to ship."""
    v = _finite(x)
    if v is None:
        return "?"
    return f"{v:.{digits}f} tok/s"


def pct(x: Optional[float], digits: int = 0) -> str:
    """Format a FRACTION (0.734) as a percentage (``"73%"``). ``None``/non-finite -> ``"?"``.

    Takes a fraction, not an already-multiplied percentage — the fleet computes ratios everywhere
    (VRAM used / VRAM total, offloaded layers / total layers) and multiplying at the call site is
    where off-by-100 bugs breed."""
    v = _finite(x)
    if v is None:
        return "?"
    return f"{v * 100.0:.{digits}f}%"


def clamp(v: float, lo: float, hi: float) -> float:
    """Clamp ``v`` into ``[lo, hi]``. NaN clamps to ``lo`` (a NaN must never escape into a score).

    Raises ValueError if ``lo > hi`` — an inverted range is a caller bug, and silently swapping the
    bounds would hide it."""
    lo_f, hi_f = float(lo), float(hi)
    if lo_f > hi_f:
        raise ValueError(f"clamp: lo ({lo_f}) must be <= hi ({hi_f})")
    try:
        vf = float(v)
    except (TypeError, ValueError):
        return lo_f
    if math.isnan(vf):
        return lo_f
    return lo_f if vf < lo_f else (hi_f if vf > hi_f else vf)


def short_hash(*parts: Any, length: int = 12) -> str:
    """Deterministic 12-char sha256 hex over ``parts``, joined by U+001F.

    The one hashing convention for the package (fingerprints, config keys, cache ids). Parts are
    ``str()``-ed, so callers must pass an already-canonical representation (e.g. ``json.dumps(...,
    sort_keys=True)``) if the input is a mapping — a raw ``dict``'s ``str()`` is insertion-ordered
    and would make the hash depend on how the dict was built.

    Truncated, therefore NOT a content-authentication primitive. Never use it to verify a
    downloaded weight file."""
    if length < 1 or length > 64:
        raise ValueError(f"short_hash: length must be in [1, 64] (got {length})")
    blob = "\x1f".join(str(p) for p in parts)
    return sha256(blob.encode("utf-8")).hexdigest()[:length]


def read_json(path: PathLike, default: Any = None) -> Any:
    """Read UTF-8 JSON from ``path``; return ``default`` if the file does not exist.

    A missing file is a normal state (first run, cold cache) and returns ``default``. A file that
    exists but is unreadable or malformed RAISES (``OSError`` / ``json.JSONDecodeError``) — silently
    treating corruption as "cold cache" would quietly discard a benchmark the user paid minutes of
    wall-clock for, and they should be told instead."""
    p = Path(path)
    if not p.exists():
        return default
    return json.loads(p.read_text(encoding="utf-8"))


#: How long :func:`_replace_with_retry` keeps trying a replace that Windows refused because a
#: reader has the destination open, and how long it sleeps between attempts. Half a second is far
#: longer than any read this package performs (they are all a few kilobytes of JSON) and far shorter
#: than a person waiting on a command would notice.
REPLACE_RETRY_S: float = 0.5
REPLACE_RETRY_INTERVAL_S: float = 0.005


#: One lock per write target, keyed on the absolute path as a string. Created on first use and kept
#: for the life of the process: it is one small entry per file this process ever writes atomically,
#: which is a handful.
#:
#: Keyed on the ABSOLUTE path rather than on the spelling, so ``Path("keys.json")`` and
#: ``Path("/home/x/keys.json")`` contend for the same lock instead of for two that protect nothing.
#: Not ``resolve()``: that is a syscall, this is on the write path of every cache update, and the
#: symlink case it would additionally catch does not arise for files this package creates in
#: directories it creates. :func:`forgeloop.fleet.keys._path_lock` makes the opposite trade for its
#: own lock — it resolves, and memoises the result — because a keystore reached through a symlinked
#: cache root is a configuration a user can actually produce with ``FORGELOOP_HOME``.
_TARGET_LOCKS: "dict[str, threading.RLock]" = {}
_TARGET_LOCKS_GUARD = threading.Lock()


def _target_lock(path: Path) -> "threading.RLock":
    """The process-wide lock for one write target. See :func:`write_text_atomic` for why.

    ``RLock`` and not ``Lock``: ``before_replace`` is a caller-supplied callable, and a caller whose
    hook writes something through this same function would deadlock on a plain mutex. Reentrancy
    costs nothing and removes a footgun that would only fire in somebody else's code."""
    key = str(path if path.is_absolute() else path.absolute())
    with _TARGET_LOCKS_GUARD:
        lock = _TARGET_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _TARGET_LOCKS[key] = lock
        return lock


def _tmp_name_for(path: Path) -> Path:
    """The sibling temp path for one write of ``path``. **A different one on every call.**

    Named as a function so the uniqueness property can be asserted directly rather than inferred
    from the absence of a race. See :func:`write_text_atomic` for why per-process was not enough."""
    return path.with_name(f"{path.name}.tmp-{os.getpid()}-{next(_TMP_SEQ):x}")


def _replace_with_retry(src: Path, dst: Path) -> None:
    """``os.replace``, retrying a Windows sharing violation for :data:`REPLACE_RETRY_S`.

    On POSIX ``rename(2)`` does not care that somebody has the destination open — the directory
    entry is swapped and the reader keeps reading the old inode. Windows is not like that: unless
    every open handle was opened with ``FILE_SHARE_DELETE`` (and CPython's ``open()`` does not),
    ``MoveFileEx(..., REPLACE_EXISTING)`` fails with ``ERROR_ACCESS_DENIED``, which Python raises as
    :class:`PermissionError`. So on Windows a perfectly ordinary reader makes a perfectly ordinary
    writer fail, and the fleet has readers and writers on the same files by design: the gateway
    authenticates against ``keys.json`` on every request while mirroring that request's counters
    back into it, and a second terminal running ``forgeloop fleet key list`` reads it too.

    Retrying is the whole fix, because the condition is transient by construction — those readers
    hold the file for microseconds. Only :class:`PermissionError` is retried; a real
    :class:`OSError` (a full disk, a read-only volume, a vanished directory) is not transient and is
    raised immediately, so a genuine failure still fails fast and loudly."""
    deadline = time.monotonic() + max(0.0, REPLACE_RETRY_S)
    while True:
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(REPLACE_RETRY_INTERVAL_S)


def write_text_atomic(path: PathLike, text: str, *, newline: Optional[str] = None,
                      before_replace: Optional[Callable[[Path], None]] = None) -> Path:
    """Atomically write ``text`` to ``path`` as UTF-8; create parents; return the path.

    **The package's one atomic-write implementation.** Writes ``<name>.tmp-<pid>-<seq>`` alongside
    the target and ``os.replace``\\ s it in, so a reader never observes a half-written file and a
    crash mid-write leaves the previous version intact. The temp file is a sibling (same directory,
    therefore same volume), which is what makes ``os.replace`` atomic on Windows as well as POSIX.
    On failure the temp file is removed.

    **Concurrent writers of the SAME path are serialized here, and the temp name is unique per
    call.** Two separate problems, and it is worth being exact about which fixes what, because an
    earlier version of this docstring credited the wrong one:

    * *The name.* It used to be ``<name>.tmp-<pid>`` alone, which is unique per *process* and
      therefore NOT unique per *call*: two threads of one process writing the same target both
      opened and wrote the same temp path, so the bytes that landed could be a mixture of two
      documents. That is the quiet failure, and ``<seq>`` is what removes it.
    * *The replace.* Making the name unique does **not** on its own make concurrent writes succeed
      on Windows, and measuring says so plainly. 480 threads writing one target on this machine:
      ``.tmp-<pid>`` + plain ``os.replace`` → 480 failures; per-call name + plain ``os.replace`` →
      458; per-call name + :func:`_replace_with_retry` → 455. ``MoveFileEx`` onto a destination
      another thread is replacing fails with ``PermissionError`` whatever the source is called, and
      480 threads outlast the retry window. **With the per-path lock below: 0 of 480.**

    So the lock is the mechanism and the unique name is the correctness condition underneath it.
    Both are needed: the lock only covers one process, and a second ForgeLoop process is exactly
    what :func:`_replace_with_retry` is for.

    The caller ForgeLoop actually has is :class:`forgeloop.fleet.gateway.Gateway`, which mirrors
    per-key counters into :class:`forgeloop.fleet.keys.KeyStore` from every worker thread. That path
    happened to be safe already because :meth:`~forgeloop.fleet.keys.KeyStore._update` holds its own
    per-path lock around the read-modify-write — but that is a property of *that* caller, and
    "atomic" in this function's name is a promise to every caller. The lock lives here so the
    promise is one.

    :func:`write_json` is this function plus ``json.dumps``, and
    :func:`forgeloop.fleet.keys.write_api_key_file` is this function plus a permission tightening.
    Both used to carry their own copy of the temp-name/replace/cleanup dance, described in their
    own docstrings as a "line-for-line mirror" that must not drift. A comment is not a mechanism;
    this function is.

    ``newline`` is passed to :meth:`io.open`. The default (``None``) is universal-newlines
    translation, which is what every JSON cache here has always used. ``"\\n"`` forces LF on
    Windows too, which is what a file destined for a POSIX-style line reader needs — llama.cpp
    reads ``--api-key-file`` with ``std::getline``, which splits on ``\\n`` and does **not** strip a
    trailing ``\\r``, so a CRLF key file registers every key with an invisible carriage return and
    every request then fails authentication for no diagnosable reason.

    ``before_replace`` is called with the **temp** path just before the replace, for a caller that
    must have the finished file's permissions in place from the instant it becomes visible — the
    keystore tightens to 0600 there so its temp file is never readable by another user even for the
    moment it exists at the process umask."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with _target_lock(p):
        tmp = _tmp_name_for(p)
        try:
            with tmp.open("w", encoding="utf-8", newline=newline) as handle:
                handle.write(text)
            if before_replace is not None:
                before_replace(tmp)
            _replace_with_retry(tmp, p)
        except BaseException:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise
    return p


def write_json(path: PathLike, data: Any, indent: int = 2) -> Path:
    """Atomically write ``data`` as UTF-8 JSON to ``path``; create parents; return the path.

    Thin over :func:`write_text_atomic`, which owns the temp-file-and-replace mechanism; this adds
    only the serialization and the trailing newline."""
    return write_text_atomic(path, json.dumps(data, indent=indent, ensure_ascii=False) + "\n")


def human_duration(seconds: Optional[float]) -> str:
    """Format a duration for humans: ``"820 ms"``, ``"4.2 s"``, ``"1m 12s"``, ``"2h 5m"``.

    ``None``/non-finite -> ``"?"``. Lossy by design (this is display, never arithmetic) — anything
    under a millisecond collapses to ``"<1 ms"``, and negatives keep their sign so a clock-skew bug
    shows up as ``"-3.0 s"`` instead of vanishing."""
    v = _finite(seconds)
    if v is None:
        return "?"
    sign = "-" if v < 0 else ""
    v = abs(v)
    if v < 0.001:
        return "0 ms" if v == 0 else f"{sign}<1 ms"
    if v < 1.0:
        return f"{sign}{v * 1000.0:.0f} ms"
    if v < 60.0:
        return f"{sign}{v:.1f} s"
    if v < 3600.0:
        return f"{sign}{int(v // 60)}m {int(v % 60)}s"
    if v < 86400.0:
        return f"{sign}{int(v // 3600)}h {int((v % 3600) // 60)}m"
    return f"{sign}{int(v // 86400)}d {int((v % 86400) // 3600)}h"


def bar(fraction: Optional[float], width: int = 10) -> str:
    """A ``width``-cell unicode meter for a fraction in [0, 1]: ``"████████░░"``.

    Sub-cell resolution via the eighth-block glyphs (U+258F..U+2589), so 0.05 on a 10-cell bar is
    visibly non-empty instead of rounding to nothing. Always returns exactly ``width`` characters
    (padded with U+2591 light shade), so bars in a column line up. Out-of-range and ``None`` inputs
    clamp rather than raise — a meter is decoration and must never take down a CLI print."""
    if width < 1:
        raise ValueError(f"bar: width must be >= 1 (got {width})")
    v = _finite(fraction)
    f = 0.0 if v is None else clamp(v, 0.0, 1.0)
    eighths = int(round(f * width * 8))
    full, rem = divmod(eighths, 8)
    out = _FULL_BLOCK * full
    if rem:
        out += _EIGHTHS[rem]
    return out.ljust(width, _EMPTY_BLOCK)


def probe_spawn_kwargs() -> "dict[str, Any]":
    """The ``subprocess`` keyword arguments EVERY short-lived fleet probe must be spawned with.

    Still pure — it reads ``os.name`` and returns a dict; it does not spawn anything. It lives here
    because three modules spawn probe children (:func:`forgeloop.fleet.hardware.default_runner` for
    ``nvidia-smi``/``lscpu``/``wmic``, :func:`forgeloop.fleet.bench._default_memory_runner` for the
    per-sample VRAM query, :func:`forgeloop.fleet.runtimes.llamacpp.default_runner` for
    ``llama-server --version``) and the policy must not differ between them:

    * ``stdin=DEVNULL`` — a probe that inherits the CLI's stdin can swallow a keystroke the user
      meant for ForgeLoop, or block forever waiting on a terminal that will never type at it.
    * ``CREATE_NO_WINDOW`` on Windows — without it every probe FLASHES a console window. That is
      merely ugly for the one-shot ``fleet scan``, and intolerable for the benchmark, which samples
      VRAM on a timer and would strobe a window across the user's screen for the whole run.

    Only two of the three carried these flags before this was one function; the two that did not
    were the two that spawn most often. That is the entire argument for it being one function.

    Does NOT cover ``Popen`` of a long-lived SERVER — that needs its own process group and a log
    file, which is a different job with deliberately different flags
    (:func:`forgeloop.fleet.runtimes.llamacpp._default_spawn`)."""
    import subprocess

    kwargs: "dict[str, Any]" = {"stdin": subprocess.DEVNULL}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return kwargs


def join_nonempty(parts: Iterable[Optional[str]], sep: str = " ") -> str:
    """Join the truthy items of ``parts`` with ``sep``, dropping ``None`` and empty strings.

    Small but pervasive: fleet output lines are assembled from optional fragments ("4.2 tok/s",
    maybe a caveat, maybe a bar) and this keeps the double-space / trailing-separator bugs out of
    every call site."""
    return sep.join(p for p in parts if p)


__all__ = [
    "KIB", "MIB", "GIB", "TIB",
    "bar", "clamp", "fmt_bytes", "fmt_tps", "human_duration", "join_nonempty",
    "pct", "probe_spawn_kwargs", "read_json", "short_hash", "write_json",
]
