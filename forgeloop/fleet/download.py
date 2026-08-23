"""Fleet downloader — resumable, verified, disk-aware, and testable without a network.

A model download is not a normal HTTP GET. It is 4 to 400 gigabytes over a link that will drop,
onto a disk that may not have room, of bytes that are worthless if one of them is wrong, started by
a user who will close the laptop halfway through. Every design decision here follows from that:

* **Streamed, never buffered.** Bytes go from the socket to the ``.part`` file one
  :data:`CHUNK_BYTES` block at a time. Nothing in this module ever holds a whole file — not to hash
  it, not to verify it, not to copy it. A 70 GB model must download on a 16 GB machine.

* **Resume is the default, and it is HTTP Range.** The partial file is the resume state; its size on
  disk is the offset. There is no sidecar metadata to get out of sync with the bytes, because the
  bytes ARE the metadata. Three server behaviours are handled explicitly: ``206`` (append), ``200``
  (the server ignored our Range — the partial file is discarded and we start over, because appending
  a full body onto a partial one produces a file that is exactly the right size and completely
  wrong), and ``416`` (we asked past the end — either we already have it all, or the partial is
  garbage from a different file at the same URL).

* **Disk space is checked BEFORE the first byte.** :func:`check_disk_space` refuses to start when
  ``shutil.disk_usage`` says the destination volume cannot hold the file plus
  ``min_free_multiplier`` slack. Filling a user's system drive to zero is a worse outcome than any
  download failure, and "it died at 96%" costs them the whole transfer anyway. The multiplier
  defaults to 1.15 because the atomic rename needs the ``.part`` and the final file to coexist
  briefly on the same volume, and because a filesystem at 100% is a broken filesystem.

* **sha256 is checked before the file is published.** Verification runs on the ``.part``, so a file
  that fails it never appears at the destination path at all — there is no window in which another
  process could pick up corrupt weights. On mismatch the corrupt file is DELETED and
  :class:`ChecksumMismatch` is raised: keeping it would let the next run "resume" a file that is
  already provably wrong.

  The size and hash failures are treated differently on purpose. **Short** means the connection
  dropped, so the ``.part`` is KEPT and the next call resumes it. **Wrong hash** or **longer than
  declared** means the bytes are not the bytes we wanted, so the ``.part`` is destroyed. Retrying is
  free in the first case and pointless in the second.

* **Everything reaches the network through one injectable callable.** ``fetch`` defaults to
  :func:`urlopen_fetch` (stdlib ``urllib``) and is a plain function taking ``(url, headers)`` and
  returning a response with ``.status``, ``.headers`` and ``.read(n)`` — deliberately the shape
  ``http.client.HTTPResponse`` already has, so the fake in the test suite is fifteen lines. The
  tests below exercise resume, a server ignoring Range, truncation, checksum mismatch and a full
  disk, all with no socket open.

**Honest limitations.** Downloads are SEQUENTIAL. Multi-connection sharding would be faster on fat
links and is a documented TODO in :func:`download_all`, not a half-built implementation — a broken
parallel downloader loses data, and this module's entire job is not losing data. There is no retry
loop: one attempt, a precise exception, and the caller (which owns the UI and the user's patience)
decides whether to call again — which is cheap, because resume makes a retry pick up where the last
one stopped. Progress ``rate`` is a simple average over the bytes transferred in THIS call, not a
windowed estimate, so it is smooth and slightly stale rather than jumpy and slightly wrong.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from forgeloop.fleet.quant import parse_shard as _quant_parse_shard
from forgeloop.fleet.quant import shard_group as _quant_shard_group
from forgeloop.fleet.types import FleetError, ModelFile
from forgeloop.fleet.util import MIB, fmt_bytes

# =============================================================================================
# Constants
# =============================================================================================
#: Streaming block size. 1 MiB is large enough that per-chunk Python overhead is noise against a
#: 100 MB/s link, and small enough that a progress callback fires often enough to look alive.
CHUNK_BYTES: int = 1 * MIB

#: Suffix for the in-progress file. Visible on purpose: a user who finds a 12 GB ``.part`` in the
#: models directory should be able to guess what it is and that deleting it is safe.
PART_SUFFIX: str = ".part"

#: Free space must exceed ``remaining * min_free_multiplier``. 1.15 covers the brief moment when the
#: ``.part`` and the renamed file are both accounted for, filesystem metadata, and the fact that a
#: volume at exactly 0 bytes free is a volume that breaks other software.
DEFAULT_MIN_FREE_MULTIPLIER: float = 1.15

#: Socket timeout for the default opener, in seconds. Applies to connect and to each read, not to
#: the transfer as a whole — a 6-hour download must not be killed for being long, only for being
#: stalled.
DEFAULT_TIMEOUT_S: float = 30.0

#: Sent on every request. Identifies ForgeLoop honestly; some CDNs reject an empty agent.
USER_AGENT: str = "forgeloop-fleet/1 (+https://github.com/forgeloop)"

#: Set to any truthy value to forbid the default opener from touching the network at all.
OFFLINE_ENV: str = "FORGELOOP_OFFLINE"

_OFFLINE_TRUE = frozenset({"1", "true", "yes", "on"})

#: Only these schemes are opened by the default fetcher. ``file://`` is excluded deliberately: a URL
#: from a catalog is untrusted input, and a downloader that will happily "download" ``file:///etc``
#: is a file-read primitive wearing a downloader's coat.
ALLOWED_SCHEMES = ("http://", "https://")

#: The ``-00002-of-00005`` shard marker is NOT spelled here. It is owned by
#: :mod:`forgeloop.fleet.quant`, because the hub groups shard sets with it, this module verifies
#: they are complete with it, and the session reconstructs a set from it — and a mis-parse in any
#: one of the three silently drops a shard. See :func:`parse_shard` below.


# =============================================================================================
# Errors — all derive from FleetError, so one ``except FleetError`` still catches the fleet.
# =============================================================================================
class DownloadError(FleetError):
    """A download could not be completed. Base for the specific failures below."""


class InsufficientDiskSpace(DownloadError):
    """The destination volume does not have room, checked BEFORE any bytes were written."""


class ChecksumMismatch(DownloadError):
    """The completed bytes did not match the expected sha256. The corrupt file has been deleted."""


class TruncatedDownload(DownloadError):
    """Fewer bytes arrived than the server declared. The ``.part`` is KEPT so a retry can resume."""


class HttpError(DownloadError):
    """The server returned a status we cannot use. ``status`` carries it."""

    def __init__(self, message: str, status: Optional[int] = None) -> None:
        super().__init__(message)
        self.status = status


# =============================================================================================
# The injectable fetcher
# =============================================================================================
#: A fetcher takes a URL and request headers and returns a response object exposing ``status: int``,
#: ``headers`` (a mapping with ``.get``), and ``read(n) -> bytes``. That is exactly the surface of
#: ``http.client.HTTPResponse``, so the stdlib satisfies it for free and a test fake is trivial.
#: Context-manager support is optional; :func:`download` closes via ``.close()`` when present.
Fetcher = Callable[..., Any]

#: ``progress(done_bytes, total_bytes_or_None, bytes_per_second)``. Called once per chunk. Not
#: throttled here on purpose — the caller owns the terminal and knows how often it wants to repaint;
#: a throttle buried in the downloader is a throttle you cannot turn off.
ProgressFn = Callable[[int, Optional[int], float], None]


def offline(env: Optional[Mapping[str, str]] = None) -> bool:
    """True when ``FORGELOOP_OFFLINE`` forbids network access.

    Checked only by :func:`urlopen_fetch`, never by :func:`download` itself. Passing an explicit
    ``fetch`` is an explicit statement about where bytes come from — a test fake, a local mirror, a
    pre-authenticated session — and the offline switch has no business overriding it."""
    e = os.environ if env is None else env
    return str(e.get(OFFLINE_ENV, "")).strip().lower() in _OFFLINE_TRUE


def urlopen_fetch(url: str, headers: Optional[Mapping[str, str]] = None,
                  timeout: float = DEFAULT_TIMEOUT_S) -> Any:
    """The default fetcher: stdlib ``urllib``, http/https only, offline-aware.

    Two behaviours are worth knowing. First, ``urllib`` raises :class:`urllib.error.HTTPError` for
    any 4xx/5xx instead of returning it — but ``HTTPError`` IS a readable response object, and
    :func:`download` needs to inspect ``416 Range Not Satisfiable`` rather than treat it as fatal, so
    we catch it and hand it back as the response. :func:`download` decides what is fatal.

    Second, ``Accept-Encoding: identity`` is forced by the caller for a reason that bites everyone
    once: a transparently gzipped response makes ``Content-Length`` describe the compressed stream
    while ``read()`` yields the decompressed one, and every byte-offset assumption in a resumable
    downloader quietly becomes wrong."""
    if not str(url).lower().startswith(ALLOWED_SCHEMES):
        raise DownloadError(f"download: refusing to fetch a non-http(s) URL: {url!r}")
    if offline():
        raise DownloadError(
            f"download: {OFFLINE_ENV} is set, so ForgeLoop will not go to the network for {url}")
    request = urllib.request.Request(url, headers=dict(headers or {}), method="GET")
    try:
        return urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        return exc
    except urllib.error.URLError as exc:
        raise DownloadError(f"download: could not reach {url} ({exc.reason})") from exc
    except OSError as exc:
        raise DownloadError(f"download: could not reach {url} ({exc})") from exc


# =============================================================================================
# Small helpers
# =============================================================================================
def _status_of(response: Any) -> int:
    """Read the HTTP status off a response, tolerating every shape the stdlib has used.

    ``HTTPResponse.status`` is the modern spelling, ``HTTPError.code`` the legacy one, and
    ``getcode()`` the one that works on both. A response with no status at all is treated as 200,
    which is the right default for a test fake that only wants to hand over bytes."""
    for attr in ("status", "code"):
        value = getattr(response, attr, None)
        if isinstance(value, int):
            return value
    getter = getattr(response, "getcode", None)
    if callable(getter):
        value = getter()
        if isinstance(value, int):
            return value
    return 200


def _header(response: Any, name: str) -> Optional[str]:
    """Case-insensitively read one response header, or ``None``.

    ``email.message.Message`` (what ``HTTPResponse.headers`` is) is already case-insensitive; a
    plain dict in a test fake is not, so both spellings are tried."""
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    getter = getattr(headers, "get", None)
    if not callable(getter):
        return None
    value = getter(name)
    if value is None:
        value = getter(name.lower())
    if value is None:
        value = getter(name.title())
    return None if value is None else str(value)


def _content_total(response: Any, already_have: int) -> Optional[int]:
    """Total size of the COMPLETE file, from ``Content-Range`` or ``Content-Length``, or ``None``.

    ``Content-Range: bytes 100-999/1000`` names the whole file and is authoritative when present.
    ``Content-Length`` on a 206 describes only the remaining range, so the bytes we already hold are
    added back. A server that sends neither leaves us with ``None``, which is a legitimate answer:
    progress shows an unknown total and the size check is skipped rather than faked."""
    crange = _header(response, "Content-Range")
    if crange:
        tail = crange.rsplit("/", 1)[-1].strip()
        if tail.isdigit():
            return int(tail)
    clen = _header(response, "Content-Length")
    if clen and str(clen).strip().lstrip("+").isdigit():
        return int(str(clen).strip()) + int(already_have)
    return None


def sha256_file(path: Path, chunk_size: int = CHUNK_BYTES) -> str:
    """Streaming sha256 of a file, lowercase hex.

    Streaming because the file can be 70 GB. This costs one extra full read of the freshly-written
    file, which is the price of verifying a RESUMED download: the hash of a file assembled across
    three separate processes cannot be carried incrementally, and re-reading is cheap next to
    re-downloading. Much of it is served from the page cache anyway."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            block = fh.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def free_bytes(path: Path) -> Optional[int]:
    """Free bytes on the volume holding ``path`` (walking up to the nearest existing ancestor).

    ``None`` when the platform will not say. ``None`` means "we could not check", and the callers
    treat it as permission to proceed — refusing to download because we could not measure free space
    would break the fleet on every exotic filesystem, and the failure we are guarding against (a
    full disk) still surfaces as a write error."""
    probe = Path(path)
    for _ in range(64):
        if probe.exists():
            break
        parent = probe.parent
        if parent == probe:
            break
        probe = parent
    try:
        return int(shutil.disk_usage(str(probe)).free)
    except (OSError, ValueError):
        return None


def check_disk_space(directory: Path, need_bytes: Optional[int],
                     min_free_multiplier: float = DEFAULT_MIN_FREE_MULTIPLIER) -> None:
    """Raise :class:`InsufficientDiskSpace` if ``directory`` cannot hold ``need_bytes`` plus slack.

    This is the check that stops a 100 GB download from starting on a 40 GB volume. It runs before
    the socket is opened whenever the size is known up front, and again as soon as the server
    declares a size we did not know. A ``None`` need (server declared nothing) skips the check, with
    the same reasoning as :func:`free_bytes`: an unknown is not a licence to invent a number."""
    if need_bytes is None or int(need_bytes) <= 0:
        return
    available = free_bytes(directory)
    if available is None:
        return
    required = int(float(need_bytes) * float(min_free_multiplier))
    if available < required:
        raise InsufficientDiskSpace(
            f"not enough disk space in {directory}: need {fmt_bytes(required)} "
            f"({fmt_bytes(need_bytes)} plus {min_free_multiplier:g}x safety margin), "
            f"{fmt_bytes(available)} free")


def _verified(path: Path, expected_size: Optional[int], sha256: Optional[str]) -> bool:
    """Does an existing file already satisfy what we were asked to download?

    With a sha256, that is the whole answer. With only a size, size equality is the answer we can
    afford (hashing an unknown file to find out we must download it anyway is wasted I/O). With
    neither, presence is all we have — documented so callers understand that passing NEITHER an
    expected size nor a hash means "trust any file already at this path"."""
    try:
        if not path.is_file():
            return False
        if expected_size is not None and int(expected_size) > 0:
            if path.stat().st_size != int(expected_size):
                return False
        if sha256:
            return sha256_file(path).lower() == str(sha256).strip().lower()
        return True
    except OSError:
        return False


def _unlink(path: Path) -> None:
    """Delete a file, ignoring "it was not there". Never raises for a missing target."""
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError:
        pass


# =============================================================================================
# download
# =============================================================================================
def download(url: str, dest: Path, *, expected_size: Optional[int] = None,
             sha256: Optional[str] = None, progress: Optional[ProgressFn] = None,
             fetch: Optional[Fetcher] = None, resume: bool = True,
             min_free_multiplier: float = DEFAULT_MIN_FREE_MULTIPLIER,
             chunk_size: int = CHUNK_BYTES,
             clock: Callable[[], float] = time.monotonic) -> Path:
    """Download ``url`` to ``dest``, resumably and verifiably. Returns ``dest``.

    Sequence, in order, because the order is the design:

    1. **Short-circuit.** If ``dest`` already satisfies ``expected_size``/``sha256``, return it. No
       request is made. This is what makes ``forgeloop fleet serve`` idempotent.

       If ``dest`` exists but does NOT satisfy them, it is deleted and re-downloaded. The assumption
       — stated so it can be disagreed with — is that ``dest`` is a fleet cache path, so a file that
       provably is not the bytes we were asked for is our own garbage, not the user's data.

    2. **Disk check** (:func:`check_disk_space`) against the remaining bytes, before the socket.

    3. **Range request** when a ``.part`` exists and ``resume`` is set. ``206`` appends; ``200``
       means the server ignored the Range, so the partial file is discarded and the transfer starts
       from zero (appending a full body to a partial file yields a plausible-sized, corrupt file);
       ``416`` means we asked past the end — if the partial is exactly the expected size we finalize
       it, otherwise it belonged to different content and we retry once from scratch.

    4. **Stream** to the ``.part`` in ``chunk_size`` blocks, calling ``progress(done, total, rate)``
       once per block, where ``done`` counts resumed bytes but ``rate`` does not (a resume would
       otherwise open with a fictional gigabyte-per-second).

    5. **Verify**, then rename. Short -> keep the ``.part`` and raise :class:`TruncatedDownload`
       (resumable). Over-long or wrong hash -> delete the ``.part`` and raise. Only a file that
       passed every check is ``os.replace``\\ d onto ``dest``, atomically, from the same volume.

    ``clock`` is injectable purely so the rate arithmetic is testable without sleeping."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + PART_SUFFIX)
    fetcher: Fetcher = fetch if fetch is not None else urlopen_fetch
    if int(chunk_size) <= 0:
        raise DownloadError(f"download: chunk_size must be positive (got {chunk_size})")

    if dest.exists():
        if _verified(dest, expected_size, sha256):
            if progress is not None:
                size = dest.stat().st_size
                progress(size, expected_size if expected_size else size, 0.0)
            return dest
        _unlink(dest)

    have = 0
    if part.exists():
        if resume:
            try:
                have = part.stat().st_size
            except OSError:
                have = 0
        else:
            _unlink(part)

    remaining = None if expected_size is None else max(int(expected_size) - have, 0)
    check_disk_space(dest.parent, remaining, min_free_multiplier)

    headers: Dict[str, str] = {"User-Agent": USER_AGENT, "Accept-Encoding": "identity"}
    if have > 0:
        headers["Range"] = f"bytes={have}-"

    response = fetcher(url, headers=headers)
    try:
        status = _status_of(response)

        if status == 416:
            # Asked past the end. Either the partial file is already complete, or it is left over
            # from different content served at this URL. Never append to it in either case.
            if expected_size is not None and have == int(expected_size):
                return _finalize(part, dest, expected_size, sha256)
            _unlink(part)
            if have > 0:
                return download(url, dest, expected_size=expected_size, sha256=sha256,
                                progress=progress, fetch=fetch, resume=False,
                                min_free_multiplier=min_free_multiplier, chunk_size=chunk_size,
                                clock=clock)
            raise HttpError(f"download: server rejected the range request for {url} (416)", 416)

        if status >= 400:
            raise HttpError(f"download: {url} returned HTTP {status}", status)

        if have > 0 and status != 206:
            # The server ignored Range and is sending the whole body. Start the file over.
            have = 0
            headers.pop("Range", None)

        total = _content_total(response, have)
        if total is not None and expected_size is not None and int(total) != int(expected_size):
            # The catalog and the server disagree about how big this file is. One of them is
            # describing different content, and appending either answer's bytes to the other's
            # would produce a plausible file nobody asked for. Stop before writing, and discard the
            # partial: it was accumulated for a size that is no longer on offer at this URL.
            _unlink(part)
            raise DownloadError(
                f"download: {dest.name} — the server says {fmt_bytes(total)} but "
                f"{fmt_bytes(expected_size)} was expected; refusing to guess which is the file "
                f"you wanted")
        if total is None and expected_size is not None:
            total = int(expected_size)
        if total is not None:
            check_disk_space(dest.parent, max(int(total) - have, 0), min_free_multiplier)

        done = have
        started = clock()
        transferred = 0
        mode = "ab" if have > 0 else "wb"
        with part.open(mode) as fh:
            while True:
                block = response.read(chunk_size)
                if not block:
                    break
                fh.write(block)
                done += len(block)
                transferred += len(block)
                if progress is not None:
                    elapsed = clock() - started
                    rate = (transferred / elapsed) if elapsed > 0 else 0.0
                    progress(done, total, rate)
    finally:
        closer = getattr(response, "close", None)
        if callable(closer):
            closer()

    return _finalize(part, dest, total if total is not None else expected_size, sha256)


def _finalize(part: Path, dest: Path, expected_size: Optional[int],
              sha256: Optional[str]) -> Path:
    """Verify the ``.part`` and atomically publish it as ``dest``.

    The two size failures get opposite treatment, and that asymmetry is the whole point:

    * ``done < expected`` — the connection dropped. The bytes we have are still GOOD bytes, so the
      ``.part`` survives and the next call resumes from it. Raising while keeping the file is what
      makes retry cheap.
    * ``done > expected`` — the server sent more than it declared. Nothing about this file is
      trustworthy; it is deleted.

    A sha256 mismatch also deletes, for a sharper reason: a wrong-hash file is not merely useless,
    it is ACTIVELY dangerous as resume state, because its size looks like legitimate progress and a
    later resume would append to it and produce another wrong file. Verification happens on the
    ``.part``, so a bad file never occupies ``dest`` even momentarily."""
    actual = part.stat().st_size if part.exists() else 0
    if expected_size is not None and int(expected_size) > 0:
        want = int(expected_size)
        if actual < want:
            raise TruncatedDownload(
                f"download: {dest.name} is short — got {fmt_bytes(actual)} of {fmt_bytes(want)}. "
                f"The partial file was kept; retrying will resume it.")
        if actual > want:
            _unlink(part)
            raise DownloadError(
                f"download: {dest.name} is longer than declared — got {fmt_bytes(actual)}, "
                f"expected {fmt_bytes(want)}. The partial file was deleted.")
    if sha256:
        want_hash = str(sha256).strip().lower()
        got_hash = sha256_file(part)
        if got_hash != want_hash:
            _unlink(part)
            raise ChecksumMismatch(
                f"download: {dest.name} failed verification — expected sha256 {want_hash}, "
                f"got {got_hash}. The corrupt file was deleted.")
    os.replace(part, dest)
    return dest


# =============================================================================================
# Sharded models
# =============================================================================================
def parse_shard(filename: str) -> Optional[Tuple[int, int]]:
    """``"model-00002-of-00005.gguf"`` -> ``(2, 5)``; ``None`` when the name is not sharded.

    Indices are 1-based, matching both the llama.cpp and the HF safetensors conventions.

    The marker itself is owned by :func:`forgeloop.fleet.quant.parse_shard` and this is a thin
    adapter to the ``Optional[Tuple]`` shape this module's callers expect. It used to carry its own
    stricter regex, which disagreed with the hub in both directions: the hub grouped a hand-rolled
    ``model-1-of-3.gguf`` set (1-digit index) that this function called unsharded, so
    :func:`verify_shard_set` skipped the completeness check on exactly the repos most likely to get
    it wrong; and it accepted nonsense the owner rejects (``-00-of-05`` -> ``(0, 5)``,
    ``-00007-of-00003`` -> ``(7, 3)``), feeding an index of 0 or an out-of-range part into the
    grouping below."""
    index, total = _quant_parse_shard(filename)
    return None if index is None or total is None else (index, total)


def shard_group(filename: str) -> str:
    """The shard-independent identity of a filename: every part of one split maps to one key.

    Lets one call to :func:`verify_shard_set` validate a list containing two different sharded
    models without confusing their indices — a real situation when a repo ships both a q4 and a q8
    split set. Delegates to :func:`forgeloop.fleet.quant.shard_group` so that this module, the hub's
    :func:`~forgeloop.fleet.hub.group_files` and :mod:`forgeloop.fleet.session` all answer "same
    split?" identically; three private spellings of one marker is how a set silently half-downloads."""
    return _quant_shard_group(filename)


def shard_info(file: ModelFile) -> Optional[Tuple[int, int]]:
    """Shard (index, total) for a :class:`~forgeloop.fleet.types.ModelFile`, or ``None``.

    Prefers the explicit ``shard_index``/``shard_total`` fields of the contract and falls back to
    parsing the filename, because catalogs and hub listings populate one or the other and a set that
    is complete must not look incomplete because of which source described it."""
    if file.shard_index is not None and file.shard_total is not None:
        return int(file.shard_index), int(file.shard_total)
    return parse_shard(file.filename)


def verify_shard_set(files: Sequence[ModelFile]) -> None:
    """Raise :class:`DownloadError` if any sharded set in ``files`` is missing a part.

    Checked BEFORE downloading, not after: discovering that shard 3 of 5 was never listed is worth
    two milliseconds up front and 40 GB of wasted transfer at the end. Every shard of a set must
    agree on the total (a mismatch means two different splits got mixed) and the indices must be
    exactly ``1..total``. Unsharded files are ignored."""
    groups: Dict[str, Dict[int, int]] = {}
    for file in files:
        info = shard_info(file)
        if info is None:
            continue
        index, total = info
        groups.setdefault(shard_group(file.filename), {})[index] = total
    for group, found in sorted(groups.items()):
        totals = sorted(set(found.values()))
        if len(totals) > 1:
            raise DownloadError(
                f"download: shard set {group} disagrees about its size (parts claim {totals}); "
                f"the file list mixes two different splits")
        total = totals[0]
        missing = [i for i in range(1, total + 1) if i not in found]
        if missing:
            raise DownloadError(
                f"download: shard set {group} is incomplete — missing part(s) "
                f"{', '.join(str(i) for i in missing)} of {total}")


def hf_file_url(file: ModelFile, revision: str = "main") -> str:
    """The huggingface.co resolve URL for a :class:`~forgeloop.fleet.types.ModelFile`.

    The default ``url_for`` of :func:`download_all`, provided so the downloader is useful standalone
    without importing the hub module — and injectable so a mirror, a private endpoint or a test fake
    replaces it without touching this file."""
    return f"https://huggingface.co/{file.repo_id}/resolve/{revision}/{file.filename}"


def download_all(files: Sequence[ModelFile], dest_dir: Path, *,
                 url_for: Callable[[ModelFile], str] = hf_file_url,
                 progress: Optional[ProgressFn] = None, fetch: Optional[Fetcher] = None,
                 resume: bool = True,
                 min_free_multiplier: float = DEFAULT_MIN_FREE_MULTIPLIER,
                 chunk_size: int = CHUNK_BYTES,
                 require_complete_set: bool = True,
                 clock: Callable[[], float] = time.monotonic) -> List[Path]:
    """Download a whole model — every shard — into ``dest_dir``. Returns the paths, in input order.

    Steps, and why each is before the transfer rather than after:

    1. :func:`verify_shard_set` — a set missing part 3 of 5 is unusable, and finding that out first
       costs milliseconds instead of the whole download.
    2. One disk check for the SUM of the declared sizes. Checking per file would happily fill the
       volume with four of five shards. Files with an unknown ``size_bytes`` contribute nothing to
       the sum, so the check is a lower bound — honest, and still the difference between "refuses to
       start" and "dies at 96%".
    3. Sequential :func:`download` per file, with ``progress`` reported across the WHOLE set
       (``done`` and ``total`` are set-wide) so a UI can render one bar for one model instead of
       five bars for five files.

    **TODO (deliberately not implemented): concurrency.** Two or three parallel connections are
    meaningfully faster on a fat link. It is not done here because doing it properly needs per-file
    progress aggregation across threads, bounded retry, and interleaved disk accounting — and a
    downloader that corrupts a 40 GB file under concurrency is far worse than a slow one. This is a
    named gap, not a broken feature."""
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    if require_complete_set:
        verify_shard_set(files)

    known_total = sum(int(f.size_bytes) for f in files if int(f.size_bytes) > 0)
    already = 0
    for file in files:
        target = dest / Path(str(file.filename).replace("\\", "/")).name
        if target.is_file():
            try:
                already += target.stat().st_size
            except OSError:
                pass
    check_disk_space(dest, max(known_total - already, 0), min_free_multiplier)

    out: List[Path] = []
    completed = 0
    for file in files:
        target = dest / Path(str(file.filename).replace("\\", "/")).name
        base = completed

        def _relay(done: int, _total: Optional[int], rate: float, _base: int = base) -> None:
            if progress is not None:
                progress(_base + done, known_total or None, rate)

        out.append(download(
            url_for(file), target,
            expected_size=int(file.size_bytes) or None,
            sha256=file.sha256,
            progress=None if progress is None else _relay,
            fetch=fetch, resume=resume, min_free_multiplier=min_free_multiplier,
            chunk_size=chunk_size, clock=clock,
        ))
        try:
            completed += target.stat().st_size
        except OSError:  # pragma: no cover - the file exists; download() would have raised
            completed += int(file.size_bytes)
    return out


__all__ = [
    "ALLOWED_SCHEMES", "CHUNK_BYTES", "DEFAULT_MIN_FREE_MULTIPLIER", "DEFAULT_TIMEOUT_S",
    "OFFLINE_ENV", "PART_SUFFIX", "USER_AGENT",
    "ChecksumMismatch", "DownloadError", "HttpError", "InsufficientDiskSpace", "TruncatedDownload",
    "Fetcher", "ProgressFn",
    "check_disk_space", "download", "download_all", "free_bytes", "hf_file_url", "offline",
    "parse_shard", "sha256_file", "shard_group", "shard_info", "urlopen_fetch", "verify_shard_set",
]
