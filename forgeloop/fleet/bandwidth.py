"""Fleet micro-benchmarks — small, self-limiting, and HONEST about being floors.

The planner would like three numbers the operating system will not tell it: how fast this machine
actually streams RAM, how fast it actually reads the drive the weights sit on, and how fast bytes
cross the PCIe bus. Spec sheets answer all three and lie about all three — peak theoretical DRAM
bandwidth (channels x transfers x width) routinely overstates achievable streaming bandwidth by
30-50%, an "NVMe Gen4 x4, 7 GB/s" drive delivers that only for queue-depth-32 sequential reads that
an mmap'd weight load never issues, and a "PCIe 4.0 x16" link tells you the signalling rate, not the
copy rate. So this module measures. Where it cannot measure, it returns ``None``, and ``None`` is a
first-class answer that the planner is required to handle (see
``types.MemoryInfo.effective_bandwidth_gbps``, which deliberately refuses to substitute a
spec-sheet figure).

**The mechanism, and exactly how much to trust it.**

*RAM.* :func:`measure_ram_bandwidth` moves a buffer with the fastest primitives available to us and
divides bytes by seconds. With numpy importable (optional, guarded) that is ``np.copyto`` for the
copy leg and a single-pass ``uint64`` reduction for the read leg; without it, ``memoryview`` slice
assignment (a ``memcpy``) and ``bytearray.count`` (a ``memchr``-class scan). All four are C loops,
and all four are single-threaded, prefetch-naive and free of non-temporal stores.

**Both backends report a FLOOR, and the gap to reality is large.** On the development laptop
(DDR4-2933, dual channel, rated ~47 GB/s peak) this code measures roughly 3 GB/s for the numpy copy
leg and 0.3 GB/s for the pure-Python read leg. Two things follow, and they are the whole reason
this section exists. First, **these numbers are not this machine's memory bandwidth** and must never
be printed as if they were, nor used as the denominator of an absolute tokens/second prediction —
one thread issuing ordinary loads cannot saturate a modern memory controller, and nothing in the
stdlib can. Second, the shape of the error is not even monotone: under the pure-Python backend the
READ leg comes out several times SLOWER than the COPY leg, which is physically impossible for real
memory traffic (a copy moves twice the bytes) and is the clearest possible proof that what is being
measured is the primitive, not the bus. The numpy read leg is ~8x faster than the ``memchr`` scan
on the same hardware, which is why numpy is preferred when present — a better floor, still a floor.

The legitimate uses are therefore narrow and worth stating: RELATIVE comparison on the same code
path (this machine versus that machine, this run versus the last, DDR4 versus DDR5), and detecting
the catastrophic case where memory is so slow that CPU inference is hopeless. :func:`ram_backend`
names which path ran — the two backends' numbers are not comparable to each other — and
:func:`ram_bandwidth_note` returns the caveat text that ``MemoryInfo.notes`` is meant to carry, so
the distinction survives serialization instead of living in a comment nobody reads.

*Disk.* :func:`measure_disk_read` writes a probe file, ``fsync``\\ s it, and then times sequential
1 MiB reads and 4 KiB reads at deterministic scattered offsets. Two honest caveats. (1) The file was
just written, so on Windows and macOS it is warm in the page cache and the sequential number is an
UPPER bound on cold-read throughput — closer to "how fast can this box hand me cached pages" than
"how fast is the SSD". On Linux we call ``posix_fadvise(DONTNEED)`` first, which usually does evict
it, so the Linux number is the closest to real. (2) Everything here is queue-depth-1 and
single-threaded, which is *representative* of an mmap'd weight stream and *pessimistic* versus the
drive's rated figure. The 4 KiB leg is reported in GB/s for uniformity with the rest of the fleet's
units, but the physically meaningful quantity there is IOPS: divide by 4096.

*PCIe.* :func:`measure_pcie` does NOT measure. There is no stdlib-only way to time a host-to-device
copy without CUDA, and inventing one from the link generation and width would be exactly the kind of
plausible-looking fabrication this repo exists to refuse. It returns ``None`` for ``h2d_gbps`` and
``d2h_gbps`` always, and fills ``p2p_gbps`` only when ``nvidia-smi nvlink -s`` prints per-link rates
the driver itself reports — a rated link speed, an upper bound, never an observed transfer.

**Budgets.** Every entry point takes ``budget_s`` and self-limits against a monotonic clock, so the
total cost of ``detect(quick=False)`` stays around a second. The disk probe additionally aborts its
own write phase when the write alone blows the budget (a slow USB stick or a spinning disk), keeps
whatever it managed to write, and measures that — a smaller sample honestly measured beats a large
one that hangs the CLI. Nothing here is random: the "random" read offsets come from a fixed odd
multiplier walk, so two runs on the same machine touch the same blocks in the same order and are
directly comparable. Determinism is a requirement of the fleet's ranking path, not a nicety.

**Failure is normal.** Out of memory, a read-only directory, a filesystem that refuses ``fsync``, a
free-space budget that will not fit 4x the probe: all of these return ``None``, none of them raise.
The one thing this module will never do is return a number it did not compute from a clock.
"""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, List, Optional, Tuple, Union

from forgeloop.fleet.types import InterconnectInfo
from forgeloop.fleet.util import GIB, KIB, MIB

PathLike = Union[str, "os.PathLike[str]", Path]
Runner = Callable[[List[str], float], str]

# --------------------------------------------------------------------------------------------
# Tunables. All are BUDGETS or SHAPES, not priors about hardware — nothing here encodes a belief
# about how fast anything is.
# --------------------------------------------------------------------------------------------
DEFAULT_BUDGET_S: float = 0.35          # per benchmark; two legs each, so ~0.7 s worst case
DEFAULT_RAM_PROBE_BYTES: int = 64 * MIB  # >> any L3 cache we might meet, so we measure DRAM
DEFAULT_DISK_PROBE_BYTES: int = 64 * MIB
RAM_BLOCK_BYTES: int = 4 * MIB          # copy granularity; big enough that loop overhead is noise
DISK_BLOCK_BYTES: int = 1 * MIB         # sequential read granularity
RANDOM_BLOCK_BYTES: int = 4 * KIB       # the classic small-random unit
DISK_FREE_SPACE_MULTIPLE: int = 4       # refuse to probe unless free >= 4x the probe file

# Knuth's multiplicative-hash constant (2^32 / phi, odd). Used ONLY to walk block indices in a
# fixed, reproducible, non-sequential order — there is no randomness in the fleet.
_SCATTER_MULTIPLIER: int = 2654435761

# Clamps. A caller asking for a 4 GiB RAM probe on a 8 GiB laptop is a bug we refuse rather than
# an instruction we obey.
_MIN_PROBE_BYTES: int = 64 * KIB
_MAX_PROBE_BYTES: int = 1 * GIB


# =============================================================================================
# Optional numpy backend
# =============================================================================================
def _numpy() -> Optional[Any]:
    """Return the ``numpy`` module if it is importable here, else ``None``.

    Imported lazily (inside the function, not at module scope) for two reasons: importing numpy
    costs tens of milliseconds and megabytes, which a ``forgeloop fleet scan`` without ``--bench``
    should not pay; and ``forgeloop/fleet`` is stdlib-only by policy, so numpy must be a
    strictly optional accelerator with a working fallback, never a dependency."""
    try:
        import numpy  # type: ignore
    except Exception:      # ImportError, or a broken install raising something else entirely
        return None
    return numpy


def ram_backend() -> str:
    """``"numpy"`` if the vectorized RAM path is available here, else ``"python"``.

    Callers record this alongside the number. The two backends do not produce comparable results —
    a numpy figure and a pure-Python figure from the same machine can differ by several times — so
    a stored measurement without its backend label is not interpretable."""
    return "numpy" if _numpy() is not None else "python"


def ram_bandwidth_note(backend: Optional[str] = None) -> str:
    """The honesty caveat for a RAM measurement, ready to store in ``MemoryInfo.notes``.

    Returned as text rather than left to the caller so that every place a measurement is persisted
    carries the same warning, in the same words, and a profile read back a month later still says
    what kind of number it is holding."""
    b = backend or ram_backend()
    if b == "numpy":
        return ("RAM bandwidth measured with single-threaded numpy copies/reductions: a FLOOR, "
                "observed ~10x below rated peak on the reference machine. Comparable only to other "
                "numpy-backend measurements; never an absolute figure.")
    return ("RAM bandwidth measured with pure-Python block copies (memcpy + memchr scan): a FLOOR "
            "far below real bandwidth — the read leg can even come out below the copy leg, which "
            "is physically impossible and shows the primitive is the limit, not the bus. Relative "
            "comparison only; never an absolute figure or a tokens/second denominator.")


# =============================================================================================
# RAM
# =============================================================================================
def _gbps(nbytes: int, seconds: float) -> Optional[float]:
    """Bytes/second as binary GB/s (GiB/s, printed as "GB" per the package convention).

    ``None`` when the elapsed time is not strictly positive: a zero-second measurement means the
    clock did not tick, which is a failed measurement and not an infinitely fast machine."""
    if seconds <= 0.0 or nbytes <= 0:
        return None
    return (float(nbytes) / float(GIB)) / float(seconds)


def _clamp_probe(size_bytes: int) -> int:
    """Clamp a requested probe size into a sane range (64 KiB .. 1 GiB)."""
    try:
        n = int(size_bytes)
    except (TypeError, ValueError):
        n = DEFAULT_RAM_PROBE_BYTES
    return max(_MIN_PROBE_BYTES, min(_MAX_PROBE_BYTES, n))


def _measure_ram_numpy(np: Any, budget_s: float, size_bytes: int) -> Tuple[Optional[float], Optional[float]]:
    """Vectorized leg: ``np.copyto`` for copy, a ``uint64`` view reduction for read.

    The read leg views the same uint8 buffer as uint64 and sums it. That is one pass over memory
    with no dtype conversion and no output allocation, which is as close to a pure read as numpy
    offers; the sum's value is discarded and exists only to stop the compiler-equivalent (numpy's
    dispatcher) from eliding the traffic. Measured ~8x faster than the pure-Python ``memchr`` scan
    on the reference machine and still roughly an order of magnitude below rated DRAM peak — better
    floor, same category of number."""
    n = (_clamp_probe(size_bytes) // 8) * 8
    try:
        src = np.zeros(n, dtype=np.uint8)
        dst = np.empty(n, dtype=np.uint8)
    except (MemoryError, ValueError):
        return None, None
    view = src.view(np.uint64)
    np.copyto(dst, src)          # warm-up: fault the pages in before the clock starts
    leg = max(float(budget_s), 0.0) / 2.0

    copied = 0
    t0 = perf_counter()
    while True:
        np.copyto(dst, src)
        copied += n
        if perf_counter() - t0 >= leg:
            break
    copy_gbps = _gbps(copied, perf_counter() - t0)

    read = 0
    t1 = perf_counter()
    while True:
        int(view.sum(dtype=np.uint64))
        read += n
        if perf_counter() - t1 >= leg:
            break
    read_gbps = _gbps(read, perf_counter() - t1)
    return read_gbps, copy_gbps


def _measure_ram_python(budget_s: float, size_bytes: int) -> Tuple[Optional[float], Optional[float]]:
    """Stdlib leg: ``memoryview`` slice assignment (memcpy) and ``bytearray.count`` (memchr scan).

    Both primitives execute entirely in C over the whole buffer, so the interpreter overhead is a
    handful of dispatches per 4 MiB, not per byte. It is still a single thread issuing ordinary
    loads and stores, which is why the module docstring calls this a floor."""
    n = _clamp_probe(size_bytes)
    try:
        src = bytearray(n)
        dst = bytearray(n)
    except MemoryError:
        return None, None
    src_mv = memoryview(src)
    dst_mv = memoryview(dst)
    block = min(RAM_BLOCK_BYTES, n)
    leg = max(float(budget_s), 0.0) / 2.0

    def _one_copy() -> None:
        off = 0
        while off < n:
            end = min(off + block, n)
            dst_mv[off:end] = src_mv[off:end]
            off = end

    _one_copy()  # warm-up: first touch of a fresh allocation is page-fault time, not bandwidth

    copied = 0
    t0 = perf_counter()
    while True:
        _one_copy()
        copied += n
        if perf_counter() - t0 >= leg:
            break
    copy_gbps = _gbps(copied, perf_counter() - t0)

    read = 0
    t1 = perf_counter()
    while True:
        src.count(0)   # full-buffer read-only scan; the count itself is thrown away
        read += n
        if perf_counter() - t1 >= leg:
            break
    read_gbps = _gbps(read, perf_counter() - t1)

    src_mv.release()
    dst_mv.release()
    return read_gbps, copy_gbps


def measure_ram_bandwidth(
    budget_s: float = DEFAULT_BUDGET_S,
    size_bytes: int = DEFAULT_RAM_PROBE_BYTES,
) -> Tuple[Optional[float], Optional[float]]:
    """Measure streaming RAM ``(read_gbps, copy_gbps)`` in binary GB/s. ``(None, None)`` on failure.

    Uses the numpy backend when numpy is importable and the pure-Python backend otherwise; call
    :func:`ram_backend` to learn which ran and :func:`ram_bandwidth_note` for the caveat to store
    with the numbers. **Read the module docstring before using either figure for anything absolute:
    the pure-Python backend reports a floor, not this machine's memory bandwidth.**

    The probe buffer defaults to 64 MiB, comfortably larger than any current L3, so the traffic
    really does reach DRAM rather than bouncing off cache. ``copy_gbps`` counts bytes copied ONCE
    (a copy of N bytes moves N read + N written across the bus, so the bus traffic is double the
    reported figure — stated here because the STREAM convention differs and comparing our number to
    a STREAM Copy number without this note would be an unfair factor of two).

    Total wall clock is ``budget_s`` (split between the two legs) plus one warm-up pass — EXCEPT on
    the first call in a process where numpy is available but not yet imported, which additionally
    pays numpy's import (1.4 s on the development machine). That is loading time, not benchmark
    time, and a caller that cares about the budget can pay it up front by calling
    :func:`ram_backend` first. Allocation
    failure returns ``(None, None)`` rather than raising: on a machine too small for a 64 MiB probe
    the honest answer is "unknown", and a benchmark must never be the thing that kills the CLI."""
    np = _numpy()
    try:
        if np is not None:
            return _measure_ram_numpy(np, budget_s, size_bytes)
        return _measure_ram_python(budget_s, size_bytes)
    except Exception:
        # A benchmark is advisory. Anything unexpected (an exotic numpy build, a hostile
        # allocator) degrades to "we do not know", which the planner already handles.
        return None, None


# =============================================================================================
# Disk
# =============================================================================================
def existing_dir(path: PathLike) -> Optional[Path]:
    """The nearest existing DIRECTORY at or above ``path``, or ``None`` if there is none.

    Detection must never create directories as a side effect of looking at them, so instead of
    ``mkdir``-ing the model cache we walk up to whatever already exists (in the worst case the
    drive root) and measure that volume. Same volume, same numbers.

    Public because the hardware profiler needs exactly this resolution for ``shutil.disk_usage``,
    and two copies of a "walk up to something that exists" rule would drift apart."""
    p = Path(path)
    if p.exists() and p.is_file():
        p = p.parent
    for candidate in [p, *p.parents]:
        try:
            if candidate.is_dir():
                return candidate
        except OSError:
            continue
    return None


def _probe_pattern(block_bytes: int) -> bytes:
    """A fixed, non-uniform 1 MiB-ish block of bytes to write.

    Non-uniform because some filesystems (ZFS, btrfs with compression, and several SSD controllers)
    detect all-zero writes and never store them, which would turn a disk benchmark into a
    measurement of the compressor. A repeating 0..255 ramp is not incompressible, but it is enough
    to defeat zero-block elision, and it is deterministic, which an incompressible random block
    would not be."""
    ramp = bytes(range(256))
    reps = max(1, block_bytes // len(ramp))
    return (ramp * reps)[:block_bytes]


def _drop_page_cache(fd: int) -> None:
    """Best-effort eviction of the probe file from the page cache (Linux only).

    ``posix_fadvise(POSIX_FADV_DONTNEED)`` is the only portable-ish way to ask for this without
    root, and it exists only on Linux. On Windows and macOS the call is absent, we do not attempt a
    substitute, and the sequential number is therefore a warm-cache upper bound — said out loud in
    the module docstring and in :func:`measure_disk_read`'s docstring rather than hidden here."""
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fadvise is None or dontneed is None:
        return
    try:
        fadvise(fd, 0, 0, dontneed)
    except OSError:
        pass


def measure_disk_read(
    path: PathLike,
    budget_s: float = DEFAULT_BUDGET_S,
    size_bytes: int = DEFAULT_DISK_PROBE_BYTES,
) -> Tuple[Optional[float], Optional[float]]:
    """Measure ``(seq_gbps, rand_gbps)`` for the volume holding ``path``. ``(None, None)`` if refused.

    Writes a temp probe file next to ``path`` (or in the nearest existing ancestor directory),
    ``fsync``\\ s it so the bytes are really on the device, asks Linux to drop it from the page
    cache, then times two legs within ``budget_s``: 1 MiB sequential reads, and 4 KiB reads at
    deterministically scattered offsets. The file is always removed in a ``finally``.

    **Refuses** — returning ``(None, None)``, never raising — when the volume has less than
    ``DISK_FREE_SPACE_MULTIPLE`` (4) times the probe size free, when the directory is not writable,
    or when fewer than a few blocks could be written inside the budget. Filling a nearly-full model
    drive to benchmark it would be a hostile act, and the 4x margin exists so that a probe can never
    be the thing that pushes a download over the edge.

    **Interpretation.** Both legs are queue-depth-1 and single-threaded, matching how an mmap'd
    weight file is actually read and understating the drive's rated (deep-queue) figure. The
    sequential leg is warm-cache on Windows/macOS, i.e. an upper bound; on Linux the cache drop
    usually makes it a real device read. ``rand_gbps`` is reported in GB/s for unit consistency —
    the physically meaningful figure is IOPS = rand_gbps * 2^30 / 4096."""
    directory = existing_dir(path)
    if directory is None:
        return None, None
    want = _clamp_probe(size_bytes)
    try:
        usage = shutil.disk_usage(str(directory))
    except OSError:
        return None, None
    if usage.free < DISK_FREE_SPACE_MULTIPLE * want:
        return None, None

    budget = max(float(budget_s), 0.0)
    fd = -1
    tmp_path: Optional[str] = None
    try:
        handle, tmp_path = tempfile.mkstemp(prefix="forgeloop-fleet-diskprobe-", suffix=".bin",
                                            dir=str(directory))
        os.close(handle)

        # ---- write phase: bounded by BOTH the requested size and the budget ------------------
        block = _probe_pattern(DISK_BLOCK_BYTES)
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0)
        fd = os.open(tmp_path, flags)
        written = 0
        t_write = perf_counter()
        while written < want:
            chunk = block if want - written >= len(block) else block[: want - written]
            os.write(fd, chunk)
            written += len(chunk)
            if perf_counter() - t_write >= budget:
                break            # slow media: keep what we wrote and measure that instead
        os.fsync(fd)
        _drop_page_cache(fd)
        os.close(fd)
        fd = -1
        if written < 4 * DISK_BLOCK_BYTES and written < want:
            return None, None    # too small a sample to say anything honest about

        # ---- sequential leg ------------------------------------------------------------------
        fd = os.open(tmp_path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
        leg = budget / 2.0
        seq_read = 0
        t0 = perf_counter()
        while True:
            os.lseek(fd, 0, os.SEEK_SET)
            remaining = written
            while remaining > 0:
                chunk = os.read(fd, min(DISK_BLOCK_BYTES, remaining))
                if not chunk:
                    break
                seq_read += len(chunk)
                remaining -= len(chunk)
                if perf_counter() - t0 >= leg:
                    break
            if perf_counter() - t0 >= leg:
                break
        seq_gbps = _gbps(seq_read, perf_counter() - t0)

        # ---- scattered 4 KiB leg -------------------------------------------------------------
        nblocks = max(1, written // RANDOM_BLOCK_BYTES)
        rand_read = 0
        i = 0
        t1 = perf_counter()
        while True:
            # Deterministic full-coverage-ish walk: multiply the iteration index by a large odd
            # constant and reduce. Same offsets every run on the same file size, so two runs are
            # comparable; no RNG anywhere in the fleet.
            offset = ((i * _SCATTER_MULTIPLIER) % nblocks) * RANDOM_BLOCK_BYTES
            os.lseek(fd, offset, os.SEEK_SET)
            chunk = os.read(fd, RANDOM_BLOCK_BYTES)
            rand_read += len(chunk)
            i += 1
            if perf_counter() - t1 >= leg:
                break
        rand_gbps = _gbps(rand_read, perf_counter() - t1)
        return seq_gbps, rand_gbps
    except (OSError, ValueError):
        return None, None
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


# =============================================================================================
# Interconnect
# =============================================================================================
def parse_nvlink_status(text: str) -> Optional[float]:
    """Sum the per-link rates ``nvidia-smi nvlink -s`` reports for the FIRST GPU, in GB/s.

    Pure and total: any text that does not contain at least one ``Link N: <float> GB/s`` line under
    a ``GPU n:`` header yields ``None``. Only the first GPU's block is summed, because the value
    describes one device's aggregate NVLink capacity and summing across devices would double-count
    a link that connects them.

    This is a DRIVER-REPORTED RATED SPEED, not a measurement. It is the theoretical per-direction
    capacity of the links that exist; a real peer-to-peer copy will come in below it. Callers must
    present it as an upper bound."""
    total = 0.0
    found = False
    seen_gpu = False
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        low = line.lower()
        if low.startswith("gpu "):
            if seen_gpu and found:
                break            # second GPU block starts: stop, we only want the first
            seen_gpu = True
            continue
        if not low.startswith("link "):
            continue
        if "gb/s" not in low:
            continue
        # "Link 0: 14.062 GB/s"
        try:
            value = low.split(":", 1)[1].strip().split()[0]
            total += float(value)
            found = True
        except (IndexError, ValueError):
            continue
    return total if found and total > 0.0 else None


def measure_pcie(runner: Optional[Runner] = None, timeout: float = 4.0) -> InterconnectInfo:
    """Report interconnect rates — ``h2d``/``d2h`` are ALWAYS ``None``; ``p2p`` only if a tool says so.

    There is no stdlib-only way to time a host-to-device copy: that needs CUDA/HIP/Metal, which the
    fleet refuses to depend on. Deriving a number from ``pcie.link.gen`` x ``pcie.link.width``
    would produce a confident, wrong figure (real copies land at 55-75% of signalling rate, and the
    factor depends on pinned versus pageable memory), so this function does not do it. ``None``
    propagates into the planner as "you may not model the PCIe hop", which is the truthful state.

    ``p2p_gbps`` is filled only from ``nvidia-smi nvlink -s`` — the driver's own rated per-link
    speed, summed over the first GPU's links. Still not a measurement; see
    :func:`parse_nvlink_status`. Machines without NVLink (the overwhelming majority) get ``None``
    for all three, which is correct and not a failure."""
    if runner is None:
        # Deferred import: hardware imports this module, so importing it at module scope would be
        # a cycle. By call time hardware is fully initialized.
        from forgeloop.fleet.hardware import default_runner as runner_impl
        runner = runner_impl
    text = runner(["nvidia-smi", "nvlink", "-s"], timeout)
    return InterconnectInfo(h2d_gbps=None, d2h_gbps=None, p2p_gbps=parse_nvlink_status(text))


__all__ = [
    "DEFAULT_BUDGET_S", "DEFAULT_DISK_PROBE_BYTES", "DEFAULT_RAM_PROBE_BYTES",
    "existing_dir", "measure_disk_read", "measure_pcie", "measure_ram_bandwidth",
    "parse_nvlink_status", "ram_backend", "ram_bandwidth_note",
]
